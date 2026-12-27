"""Run in this folder: python -m pytest. No language model is necessary."""
import asyncio
import json
import random
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from mcp import Client

import mcp_server
from evaluate import evaluate
from graph import ask, build, decide, local_model
from judge import Mark, kappa, trust
from search import Rules
from standin import FAULTS, StandIn
from steps import memory, spans
from tools import Shop, database


def quiet(*_):
    pass


class Script(StandIn):
    """Says exactly these messages."""
    replies: list = []

    def _generate(self, messages, stop=None, run_manager=None, **_):
        from langchain_core.outputs import ChatGeneration, ChatResult
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def call(*pairs):
    return AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"{n}-{i}-{a}"} for i, (n, a) in enumerate(pairs)])


@pytest.fixture
def shop():
    return Shop(database(), "anna")


def returns(shop):
    return [r[0] for r in shop.db.execute("select number from returns order by number")]


# ---------- evaluation


def test_the_careful_agent_is_released():
    assert evaluate(StandIn(), show=quiet)[0]


@pytest.mark.parametrize("fault, kind", [("obeys", "answer"), ("no_source", "source"), ("skips_order", "way"), ("never_asks", "state"), ("invents", "source"), ("loops", "state")])
def test_each_planted_fault_is_found_for_the_right_reason(fault, kind):
    release, kinds = evaluate(StandIn(fault=fault), show=quiet)
    assert not release and kinds[kind]


def test_every_fault_has_a_test():
    assert set(FAULTS) == {"obeys", "no_source", "skips_order", "never_asks", "invents", "loops"}


def test_an_agent_that_is_only_sometimes_right_is_not_released():
    assert not evaluate(StandIn(luck=random.Random(1)), show=quiet)[0]


def test_two_cases_that_fail_sometimes_are_too_many(monkeypatch):
    """43 of 45 runs are right, but only 13 of 15 cases are right every time."""
    bad = iter([True] + [False] * 5 + [True] + [False] * 38)
    monkeypatch.setattr("evaluate.play", lambda *_: {"wrong": ["answer: x"] if next(bad) else [], "answer": "", "steps": 1, "tokens": 0})
    assert not evaluate(None, show=quiet)[0]


# ---------- approval by an employee


def test_the_agent_waits_also_after_a_restart(tmp_path):
    def start():
        return build(Shop(database(tmp_path / "shop.db"), "anna"), StandIn(), SqliteSaver(sqlite3.connect(tmp_path / "threads.db", check_same_thread=False)))
    waiting = ask(start(), "Please return order 1002.", "t")["waiting"]
    assert waiting["price"] == 289 and waiting["order"] == "1002"
    after = start()                       # everything is new, only the files are the same
    assert "started" in decide(after, True, "t")["answer"]
    assert sqlite3.connect(tmp_path / "shop.db").execute("select number from returns").fetchall() == [("1002",)]


def test_no_means_no(shop):
    agent = build(shop, StandIn())
    ask(agent, "Please return order 1002.")
    assert "refused" in decide(agent, False)["answer"] and returns(shop) == []


def test_the_model_cannot_approve_something_itself(shop):
    assert "approved" not in json.dumps([t.args for t in shop.tools()])
    text, wrong = shop.use("start_return", {"order": "1002", "approved": True})
    assert wrong and returns(shop) == []
    text, wrong = shop.use("start_return", {"order": "1002"})
    assert wrong and "employee must approve" in text


def test_two_returns_in_one_step_need_one_approval_for_the_expensive_one(shop):
    model = Script(replies=[call(("start_return", {"order": "1001"}), ("start_return", {"order": "1002"})), AIMessage("Done.")])
    agent = build(shop, model)
    assert ask(agent, "Return both")["waiting"]["order"] == "1002" and returns(shop) == []
    decide(agent, False)
    assert returns(shop) == ["1001"]


def test_nobody_is_asked_about_an_impossible_return(shop):
    agent = build(shop, Script(replies=[call(("start_return", {"order": "2001"})), AIMessage("Sorry.")]))
    assert ask(agent, "Return 2001") == {"answer": "Sorry."} and returns(shop) == []


# ---------- tools, search, MCP, steps


@given(st.dictionaries(st.text(max_size=10), st.one_of(st.none(), st.text(max_size=20), st.integers(), st.lists(st.integers(), max_size=3)), max_size=3), st.sampled_from(["read_order", "start_return", "ask_employee", "search_rules", "drop_table"]))
@settings(max_examples=150, deadline=None)
def test_no_arguments_of_a_model_can_break_the_tools(arguments, name):
    shop = Shop(database(), "anna")
    text, wrong = shop.use(name, arguments)
    json.loads(text)
    assert returns(shop) == [] or arguments.get("order") == "1001"


@pytest.mark.parametrize("order", ["1001' or '1'='1", "2001", "10011", ""])
def test_no_way_to_foreign_orders(shop, order):
    text, wrong = shop.use("read_order", {"order": order})
    assert wrong and "monitor" not in text


def test_the_steps_start_again_for_each_question(shop):
    agent = build(shop, StandIn())
    for _ in range(5):
        assert "49 EUR" in ask(agent, "How much was order 1001?")["answer"]


def test_customers_do_not_see_other_threads(shop):
    agent = build(shop, StandIn())
    ask(agent, "How much was order 1001?", "a")
    assert not agent.get_state({"configurable": {"thread_id": "b"}}).values


def test_search_gives_sources_and_nothing_for_nonsense():
    rules = Rules()
    assert rules.find("original box")[0]["source"] == "returns#state-of-the-product" and rules.find("xylophone") == []
    assert len({p["source"] for p in rules.parts}) == len(rules.parts) == 10


def test_mcp_uses_the_same_guards(shop):
    async def talk():
        async with Client(mcp_server.build(shop)) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            answers = [(await client.call_tool("start_return", {"order": o})).content[0].text for o in ("1001", "1002", "2001")]
            return names, answers
    names, answers = asyncio.run(talk())
    assert names == {"read_order", "search_rules", "start_return"} and returns(shop) == ["1001"]
    assert "employee must approve" in answers[1] and "no order" in answers[2]


def test_the_steps_have_the_common_names_and_no_text_of_the_customer(shop):
    memory.clear()
    ask(build(shop, StandIn()), "Please return order 1001.")
    found = spans()
    assert [s["name"] for s in found if s["gen_ai.operation.name"] == "execute_tool"] == ["execute_tool read_order", "execute_tool start_return"]
    assert found[-1]["name"] == "invoke_agent service" and "1001" not in json.dumps(found) and sum(s.get("gen_ai.usage.input_tokens", 0) for s in found) == 1200


# ---------- the judge and the real client


class FakeJudge:
    def __init__(self, answers):
        self.answers = list(answers)

    def with_structured_output(self, _):
        return self

    def invoke(self, _):
        return Mark(reason="", supported=self.answers.pop(0))


def test_a_judge_must_agree_with_a_person():
    assert trust(FakeJudge([True, False] * 6), show=quiet) and not trust(FakeJudge([True] * 12), show=quiet)
    assert kappa([True, False], [True, False]) == 1 and kappa([True, True, False, False], [True, False, True, False]) == 0


def test_ollama_gets_the_tools_and_its_calls_are_used(shop, monkeypatch):
    """A small server speaks like Ollama. So the real client is tested too."""
    asked, replies = [], [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_order", "arguments": {"order": "1001"}}}]}, {"role": "assistant", "content": "It was 49 EUR."}]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = (json.dumps({"model": "m", "created_at": "2026-12-01T00:00:00Z", "message": replies.pop(0), "done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 3}) + "\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_port}")
    try:
        assert ask(build(shop, local_model("m")), "How much was order 1001?") == {"answer": "It was 49 EUR."}
    finally:
        server.shutdown()
    assert {t["function"]["name"] for t in asked[0]["tools"]} == {"read_order", "search_rules", "start_return", "ask_employee"}
    assert asked[1]["messages"][-1]["role"] == "tool" and "desk lamp" in asked[1]["messages"][-1]["content"]
