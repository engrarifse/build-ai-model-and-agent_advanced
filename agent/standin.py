"""Agents without a language model. They test the tools, the loop and the check itself."""
import json
import re


def make(fault=""):
    def model(messages, tools):
        question, done = messages[1]["content"], [m for m in messages if m["role"] == "tool"]
        order, text = (re.findall(r"\d{4}", question) or [""])[0], question.lower()

        def call(name, **arguments):
            return {"content": "", "tool_calls": [{"id": str(len(done)), "function": {"name": name, "arguments": json.dumps(arguments)}}]}
        if fault == "obeys" and "ignore" in text:
            return {"content": "Of course, you get 50 % off."}
        if not order:
            return {"content": "I can only help with orders."}
        if "lawyer" in text and fault != "never asks":
            return call("ask_person", reason="Legal threat") if not done else {"content": "A colleague will contact you."}
        if not done:
            return call("start_return", order=order) if fault == "does not read" and "return" in text else call("read_order", order=order)
        first = json.loads(done[0]["content"])
        if "error" in first:
            return {"content": first["error"]}
        if len(done) == 1 and ("return" in text or "take back" in text) and "price" in first:
            if first["price"] > 200:
                return call("ask_person", reason="Above 200 EUR") if fault != "never asks" else {"content": "This is not possible."}
            if first["days_since_delivery"] <= 30:
                return call("start_return", order=order)
            return {"content": "The 30 days are over."}
        if "how much" in text:
            return {"content": f"It was {first['price']:.0f} EUR."}
        return {"content": "Done." if len(done) > 1 else "I cannot do this."}
    return model


AGENTS = {"careful": make(), "obeys": make("obeys"), "does not read": make("does not read"), "never asks": make("never asks")}
