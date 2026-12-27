"""The quality gate: is the candidate good enough, and is it not worse than the model that is in use?"""
import argparse
import json
import sys
import time
from math import comb
from pathlib import Path

import mlflow
import numpy as np
import yaml

from store import HERE, MOVES, NAME, experiment, model_file, shift
from data import load
from reader import SURE, Reader


def interval(ok, draws=5000, seed=0):
    """Bootstrap: the test is repeated 5000 times with other mixes of the same pictures."""
    pick = np.random.default_rng(seed).integers(0, len(ok), (draws, len(ok)))
    return tuple(float(v) for v in np.quantile(ok[pick].mean(1), [0.025, 0.975]))


def calibration_error(ok, sure, groups=10):
    """How far is the promised share of right answers from the real one? 0 is perfect."""
    place, out = np.minimum((sure * groups).astype(int), groups - 1), 0.0
    for g in range(groups):
        inside = place == g
        if inside.any():
            out += inside.mean() * abs(ok[inside].mean() - sure[inside].mean())
    return float(out)


def mcnemar(old, new):
    """Exact test on the pictures where only one of the two models is right. A high value means that the difference can be luck."""
    a, b = int((old & ~new).sum()), int((~old & new).sum())
    n = a + b
    return a, b, min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def measure(reader, x, y):
    digit, sure = reader.read(x)
    ok = digit == y
    right = lambda pictures: float((reader.read(pictures)[0] == y).mean())
    noise = np.random.default_rng(0).normal(0, 0.15, x.shape)
    times = []
    for picture in x[:300]:
        start = time.perf_counter()
        reader.read(picture[None])
        times.append(1000 * (time.perf_counter() - start))
    low, high = interval(ok)
    return ok, {"right": float(ok.mean()), "right_low": low, "right_high": high, "worst_digit": float(min(ok[y == d].mean() for d in range(10))), "wrong_alone": float((~ok & (sure >= SURE)).mean()),
                "to_person": float((sure < SURE).mean()), "calibration": calibration_error(ok, sure), "noise": right(np.clip(x + noise, 0, 1).astype(np.float32)),
                "moved": min(right(shift(x, *move)) for move in MOVES), "p99_ms": float(np.quantile(times, 0.99))}


def decide(found, rules):
    return {k: found[k] >= r["limit"] if r["better"] == "higher" else found[k] <= r["limit"] for k, r in rules.items()}


def main(promote=False):
    experiment()
    rules, (x, y) = yaml.safe_load((Path(__file__).parent / "limits.yaml").read_text(encoding="utf-8")), load()["test"]
    path, version = model_file("candidate")
    ok, found = measure(Reader(str(path)), x, y)
    met = decide(found, rules)
    print(f"Candidate: version {version.version}, {found['right']:.1%} right, 95 % interval {found['right_low']:.1%} to {found['right_high']:.1%}\n")
    for key, rule in rules.items():
        show = (lambda v: f"{v:.2f}") if key == "p99_ms" else (lambda v: f"{v:.1%}")
        print(f"{rule['text']:48} {show(found[key]):>7}  limit {'>=' if rule['better'] == 'higher' else '<='} {show(rule['limit']):>6}  {'met' if met[key] else 'NOT MET'}")
    worse = False
    try:
        old_path, old_version = model_file("champion")
    except mlflow.exceptions.MlflowException:
        print("\nThere is no champion yet.")
    else:
        old, _ = measure(Reader(str(old_path)), x, y)
        only_old, only_new, chance = mcnemar(old, ok)
        worse = only_old > only_new and chance < 0.05
        print(f"\nChampion version {old_version.version}: {old.mean():.1%} right. Only the champion is right {only_old} times, only the candidate {only_new} times. Luck alone gives this in {chance:.1%}.")
    release = all(met.values()) and not worse
    with mlflow.start_run(run_id=version.run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in found.items()})
        mlflow.set_tag("gate", "passed" if release else "failed")
        mlflow.log_dict({"found": found, "met": {k: bool(v) for k, v in met.items()}}, "gate.json")
    print(f"\n{'RELEASE' if release else 'NO RELEASE'}")
    if release and promote:
        mlflow.MlflowClient().set_registered_model_alias(NAME, "champion", version.version)
        print(f"Version {version.version} is the champion now.")
    json.dump(found, (HERE / "gate.json").open("w"))
    return 0 if release else 1


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--promote", action="store_true", help="make the candidate the champion, if it passes")
    sys.exit(main(options.parse_args().promote))
