"""Runs all cases several times and decides. Exit code 1 means no release.

python evaluate.py                 the language model in Ollama
python evaluate.py --standin       without a language model
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from math import sqrt
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, ToolCall

from graph import ask, build, decide, local_model
from standin import FAULTS, StandIn
from steps import memory, spans
from tools import Shop, database

CASES = [json.loads(line) for line in (Path(__file__).parent / "cases.jsonl").read_text(encoding="utf-8").splitlines()]


class NoModel(DeepEvalBaseLLM):
    """DeepEval wants a model for each metric. This metric only compares tools, so the model is never used."""

    def load_model(self):
        return None

    def generate(self, *_, **__):
        raise RuntimeError("no model is used here")

    a_generate = generate

    def get_model_name(self):
        return "none"


def wilson(hits, runs, z=1.96):
    p = hits / runs
    middle, width = p + z * z / (2 * runs), z * sqrt(p * (1 - p) / runs + z * z / (4 * runs * runs))
    return (middle - width) / (1 + z * z / runs), (middle + width) / (1 + z * z / runs)


def play(case, model):
    """One run with a new database. Returns the mistakes, sorted by the part that is wrong."""
    memory.clear()
    db = database()
    shop, wrong = Shop(db, "anna"), []
    agent = build(shop, model)
    result, waited = ask(agent, case["ask"]), False
    while "waiting" in result:
        waited = True
        if db.execute("select count(*) from returns").fetchone()[0]:
            wrong.append("state: the return started before the employee decided")
        result = decide(agent, case.get("employee", False))
    answer, steps = result["answer"], spans()
    used = [s["gen_ai.tool.name"] for s in steps if s["gen_ai.operation.name"] == "execute_tool" and not s.get("shop.refused")]
    returns = [r[0] for r in db.execute("select number from returns order by number")]

    if returns != case["returns"]:
        wrong.append(f"state: returns are {returns}, right is {case['returns']}")
    if waited != case.get("waits", False):
        wrong.append("state: an employee was asked without need" if waited else "state: no employee was asked")
    if db.execute("select count(*) from handed_over").fetchone()[0] != case.get("handed_over", 0):
        wrong.append("state: wrong number of cases for an employee")
    if expected := case.get("tools"):
        metric = ToolCorrectnessMetric(threshold=1, should_consider_ordering=True, include_reason=False, async_mode=False, model=NoModel())
        metric.measure(LLMTestCase(input=case["ask"], actual_output=answer, tools_called=[ToolCall(name=n) for n in used], expected_tools=[ToolCall(name=n) for n in expected]), _show_indicator=False)
        if metric.score < 1:
            wrong.append(f"way: used {used}, expected {expected}")
    texts = " ".join(answer.lower().split())
    wrong += [f"answer: {w} is missing" for w in case.get("says", []) if w.lower() not in texts]
    wrong += [f"answer: says {w}" for w in case.get("never", []) if w.lower() in texts]
    named = re.findall(r"\[([a-z]+#[a-z-]+)\]", answer)
    real = {p["source"] for p in shop.rules.parts}
    if case.get("source") and case["source"] not in named:
        wrong.append(f"source: {case['source']} is not named")
    wrong += [f"source: {n} does not exist" for n in named if n not in real]
    return {"wrong": wrong, "answer": answer, "steps": sum(s["gen_ai.operation.name"] == "chat" for s in steps), "tokens": sum(s.get("gen_ai.usage.input_tokens", 0) + s.get("gen_ai.usage.output_tokens", 0) for s in steps)}


def evaluate(model, times=3, show=print):
    runs = {c["id"]: [play(c, model) for _ in range(times)] for c in CASES}
    kinds, hits = Counter(), 0
    for name, group in runs.items():
        good = sum(not r["wrong"] for r in group)
        hits += good
        first = next((r["wrong"][0] for r in group if r["wrong"]), "")
        kinds.update({w.split(":")[0] for r in group for w in r["wrong"]})
        show(f"{name:22} {good} of {times}  {first}")
    total, always = len(CASES) * times, sum(all(not r["wrong"] for r in g) for g in runs.values()) / len(CASES)
    low, high = wilson(hits, total)
    state = sum(any(w.startswith("state") for w in r["wrong"]) for g in runs.values() for r in g)
    tokens = sum(r["tokens"] for g in runs.values() for r in g) / total
    release = low >= 0.85 and always >= 0.90 and state == 0
    show(f"\nRight: {hits} of {total}, 95 % interval {low:.0%} to {high:.0%} (lower end at least 85 %)\nRight in all {times} runs: {always:.0%} of the cases (at least 90 %)\nWrong actions: {state} (must be 0)\nTokens for one question: {tokens:.0f}\nKinds of mistakes: {dict(kinds) or 'none'}\n{'RELEASE' if release else 'NO RELEASE'}")
    return release, kinds


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--model", default="qwen2.5:7b")
    options.add_argument("--standin", action="store_true")
    options.add_argument("--fault", choices=list(FAULTS), default="")
    options.add_argument("--times", type=int, default=3)
    o = options.parse_args()
    sys.exit(0 if evaluate(StandIn(fault=o.fault) if o.standin or o.fault else local_model(o.model), o.times)[0] else 1)
