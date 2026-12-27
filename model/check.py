"""Step 5: test the model against the requirements, with data that it has never seen."""
import json
import sys
import time

import numpy as np

from data import load
from reader import SURE, Reader


def measure(reader, x, y):
    digit, sure = reader.read(x)
    ok, noise = digit == y, np.random.default_rng(0).normal(0, 0.15, x.shape)
    noisy, _ = reader.read(np.clip(x + noise, 0, 1))
    times = []
    for picture in x[:200]:
        start = time.perf_counter()
        reader.read(picture[None])
        times.append(1000 * (time.perf_counter() - start))
    each = {int(d): float(ok[y == d].mean()) for d in np.unique(y)}
    return {"right": float(ok.mean()), "worst_digit": min(each.values()), "wrong_alone": float((~ok & (sure >= SURE)).mean()), "to_person": float((sure < SURE).mean()),
            "right_with_noise": float((noisy == y).mean()), "slowest_ms": float(np.quantile(times, 0.99))}, each


RULES = [("MODEL-001", "Digits read right", "right", ">=", 0.95), ("MODEL-002", "Right for the worst digit", "worst_digit", ">=", 0.90),
         ("MODEL-003", "Wrong and not given to a person", "wrong_alone", "<=", 0.01), ("MODEL-004", "Given to a person", "to_person", "<=", 0.15),
         ("MODEL-005", "Right with noise in the picture", "right_with_noise", ">=", 0.90), ("MODEL-006", "Time for one digit in ms, 99 of 100", "slowest_ms", "<=", 10)]

if __name__ == "__main__":
    x, y = load()["test"]
    found, each = measure(Reader(), x, y)
    missed = 0
    for number, text, key, sign, limit in RULES:
        met = found[key] >= limit if sign == ">=" else found[key] <= limit
        missed += not met
        show = (lambda v: f"{v:.2f}") if key == "slowest_ms" else (lambda v: f"{v:.1%}")
        print(f"{number}  {text:38} {show(found[key]):>7}  limit {sign} {show(limit):>6}  {'met' if met else 'NOT MET'}")
    print("each digit:", ", ".join(f"{d}: {v:.0%}" for d, v in each.items()))
    json.dump({"found": found, "each": each}, open("result.json", "w"))
    sys.exit(1 if missed else 0)
