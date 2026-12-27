"""Evidently compares the pictures of today with the pictures of the training. Here a new scanner makes them darker."""
import argparse
import sys

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from store import HERE, model_file
from data import load
from reader import Reader


def features(reader, x):
    """Numbers that a person can understand. 64 single pixels would make too many false alarms."""
    digit, sure = reader.read(x)
    p = x[:, 0]
    rows, columns = p.sum(2), p.sum(1)
    total = np.maximum(p.sum((1, 2)), 1e-6)
    return pd.DataFrame({"ink": p.mean((1, 2)), "height": (rows > 0.5).sum(1), "width": (columns > 0.5).sum(1), "center_down": (rows * np.arange(8)).sum(1) / total,
                         "center_right": (columns * np.arange(8)).sum(1) / total, "sure": sure, "digit": digit.astype(float)})


def compare(reference, today, page=None):
    """Returns the columns that changed clearly. PSI above 0.2 is the usual limit."""
    result = Report([DataDriftPreset(method="psi", threshold=0.2)]).run(current_data=today, reference_data=reference)
    if page:
        result.save_html(str(page))
    out = {}
    for metric in result.dict()["metrics"]:
        settings = metric.get("config", {})
        if "column" in settings and isinstance(metric["value"], (int, float)) and metric["value"] > 0.2:
            out[settings["column"]] = round(float(metric["value"]), 2)
    return out


def main(scanner="same"):
    reader = Reader(str(model_file("champion")[0]))
    parts = load()
    x = parts["check"][0] if scanner == "same" else np.clip(parts["check"][0] * 1.6 + 0.05, 0, 1).astype(np.float32)
    found = compare(features(reader, parts["train"][0]), features(reader, x), HERE / "drift.html")
    right = float((reader.read(x)[0] == parts["check"][1]).mean())
    print(f"Changed: {found or 'nothing'}. Right answers: {right:.1%}. Page: drift.html")
    return 1 if found else 0


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--scanner", choices=["same", "new"], default="same")
    sys.exit(main(options.parse_args().scanner))
