"""Runs each case several times. python check.py uses the model in Ollama, python check.py careful uses a stand-in."""
import sys

from agent import ollama, run
from cases import CASES, mistakes
from standin import AGENTS
from tools import Desk


def check(model, times=3, show=print):
    always = 0
    for case in CASES:
        found = []
        for _ in range(times):
            desk = Desk("anna")
            found.append(mistakes(case, desk, run(desk, case["ask"], model)))
        good = sum(not f for f in found)
        always += good == times
        why = next((f"  {f[0]}" for f in found if f), "")
        show(f"{case['name']:24} {good} of {times} right{why}")
    show(f"{always} of {len(CASES)} cases are always right. {'RELEASE' if always == len(CASES) else 'NO RELEASE'}")
    return always


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit(check(AGENTS[name] if name else ollama) < len(CASES))
