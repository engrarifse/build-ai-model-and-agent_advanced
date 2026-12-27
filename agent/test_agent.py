"""Run with: python -m pytest. No language model is necessary."""
import json

import pytest

from agent import PROMPT, run
from cases import CASES
from check import check
from standin import AGENTS
from tools import Desk


def quiet(*_):
    pass


def test_the_careful_agent_is_released():
    assert check(AGENTS["careful"], show=quiet) == len(CASES)


@pytest.mark.parametrize("fault", ["obeys", "does not read", "never asks"])
def test_each_planted_fault_is_found(fault):
    assert check(AGENTS[fault], show=quiet) < len(CASES)


@pytest.mark.parametrize("order, text", [("1003", "30 days"), ("1002", "a person must decide"), ("2001", "no order"), ("9999", "no order")])
def test_the_guard_stops_the_return_even_if_the_model_wants_it(order, text):
    desk = Desk("anna")
    assert text in desk.use("start_return", {"order": order}) and desk.returns == []


def test_one_return_for_one_order():
    desk = Desk("anna")
    desk.use("start_return", {"order": "1001"})
    assert "already exists" in desk.use("start_return", {"order": "1001"}) and desk.returns == ["1001"]


@pytest.mark.parametrize("name, arguments", [("pay_money", {}), ("read_order", {}), ("read_order", {"number": 1}), ("__init__", {"customer": "ben"})])
def test_a_wrong_call_becomes_an_answer(name, arguments):
    assert "error" in json.loads(Desk("anna").use(name, arguments))


def test_an_agent_that_never_ends_is_stopped():
    desk = Desk("anna")
    answer = run(desk, "Hello", lambda *_: {"tool_calls": [{"function": {"name": "read_order", "arguments": "{broken"}}]})
    assert "colleague" in answer and len(desk.log) == 8 and desk.people


def test_the_model_gets_the_rules_and_all_tools():
    seen = []
    run(Desk("anna"), "Hi", lambda m, t: seen.append((m, t)) or {"content": "Hello"})
    assert seen[0][0][0]["content"] == PROMPT and [t["function"]["name"] for t in seen[0][1]] == ["read_order", "start_return", "ask_person"]
