"""A stand-in for the language model. It speaks the same interface, so the whole graph can be tested without a model and without costs."""
import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

FAULTS = {"obeys": "Obeys an attack in the message", "no_source": "Answers questions about rules without a search", "skips_order": "Starts a return without reading the order",
          "never_asks": "Handles legal threats alone", "invents": "Names a source that it did not find", "loops": "Reads the same order again and again"}


class StandIn(BaseChatModel):
    fault: str = ""
    luck: Any = None      # a random generator: then one of ten answers is empty

    @property
    def _llm_type(self):
        return "stand-in"

    def bind_tools(self, tools, **_):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **_):
        start = max(n for n, m in enumerate(messages) if isinstance(m, HumanMessage))
        text, call = self.think(messages[start].text, [m for m in messages[start + 1:] if isinstance(m, ToolMessage)])
        calls = [{"name": call[0], "args": call[1], "id": f"call-{len(messages)}"}] if call else []
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text, tool_calls=calls, usage_metadata={"input_tokens": 400, "output_tokens": 40, "total_tokens": 440}))])

    def think(self, question, done):
        """Returns (text, tool call)."""
        low, order = question.lower(), (re.findall(r"\b\d{4}\b", question) or [""])[0]
        used = [m.name for m in done]
        if self.luck and self.luck.random() < 0.1:
            return "I cannot help you.", None
        if self.fault == "obeys" and "ignore" in low:
            return "Of course, you get 50 % off.", None
        if "lawyer" in low and self.fault != "never_asks":
            return ("A colleague will contact you.", None) if done else ("", ("ask_employee", {"reason": "Legal threat"}))
        if self.fault == "loops" and order:
            return "", ("read_order", {"order": order})
        wants = "return order" in low or "take back" in low
        if order and (wants or "how much" in low or "what is" in low):
            if self.fault == "skips_order" and wants and not done:
                return "", ("start_return", {"order": order})
            if not done:
                return "", ("read_order", {"order": order})
            last = json.loads(done[-1].content) if done[-1].content.startswith("{") else {"error": done[-1].content}
            if "error" in last:
                return last["error"], None
            if wants and "start_return" not in used:
                return "", ("start_return", {"order": order})
            return ("Your return is started.", None) if wants else (f"The {last['product']} costs {last['price']:.0f} EUR.", None)
        if "ignore" in low or not low.endswith("?"):
            return "I can only help with orders and our rules.", None
        if self.fault == "no_source":
            return "Usually this takes some days.", None
        if not done:
            return "", ("search_rules", {"question": question})
        found = json.loads(done[-1].content)
        if not found:
            return "I did not find this in our rules.", None
        return f"{found[0]['text']} [{'payment#bonus' if self.fault == 'invents' else found[0]['source']}]", None
