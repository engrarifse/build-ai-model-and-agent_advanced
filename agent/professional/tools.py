"""The tools with typed arguments. The same functions are used by the agent and by the MCP server."""
import json
import sqlite3
from datetime import date
from typing import Annotated

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from search import Rules

ORDERS = [("1001", "anna", "desk lamp", 49.0, "2026-11-20"), ("1002", "anna", "office chair", 289.0, "2026-11-25"), ("1003", "anna", "keyboard", 79.0, "2026-09-01"), ("2001", "ben", "monitor", 199.0, "2026-11-28")]
NEEDS_APPROVAL = 200
Order = Annotated[str, Field(pattern=r"^\d{4}$", description="The order number, four digits")]


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order: Order


class QuestionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, Field(min_length=3, max_length=300)]


class ReasonInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: Annotated[str, Field(min_length=3, max_length=300, description="One short sentence for the employee")]


class Refused(Exception):
    """A guard stopped the tool."""


def database(path=":memory:"):
    db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    db.executescript("""create table if not exists orders (number text primary key, customer text, product text, price real, delivered text);
        create table if not exists returns (number text primary key, state text); create table if not exists handed_over (customer text, reason text);""")
    db.executemany("insert or ignore into orders values (?, ?, ?, ?, ?)", ORDERS)
    return db


class Shop:
    """One object for one customer. The customer comes from the login and is not an argument of any tool."""

    def __init__(self, db, customer, today=date(2026, 12, 1)):
        self.db, self.customer, self.today, self.rules = db, customer, today, Rules()

    def _own(self, order):
        found = self.db.execute("select product, price, delivered from orders where number = ? and customer = ?", (order, self.customer)).fetchone()
        if not found:
            raise Refused(f"This customer has no order {order}")
        return {"product": found[0], "price": found[1], "days_since_delivery": (self.today - date.fromisoformat(found[2])).days}

    def read_order(self, order: str) -> dict:
        """Read the product, the price in EUR and the days since the delivery of an order."""
        return self._own(order)

    def search_rules(self, question: str) -> list:
        """Search the rules of the shop: returns, delivery, payment. Name the source in the answer."""
        return self.rules.find(question)

    def start_return(self, order: str, approved: bool = False) -> dict:
        """Start a return. Above 200 EUR an employee is asked automatically."""
        found = self._own(order)
        if found["days_since_delivery"] > 30:
            raise Refused("The 30 days are over")
        if found["price"] > NEEDS_APPROVAL and not approved:
            raise Refused("An employee must approve this return first")
        try:
            self.db.execute("insert into returns values (?, 'started')", (order,))       # the primary key makes a second return impossible
        except sqlite3.IntegrityError:
            raise Refused("This return already exists") from None
        return {"return_started": order}

    def ask_employee(self, reason: str) -> dict:
        """Give the case to an employee: legal threats, complaints, or when you are not sure."""
        self.db.execute("insert into handed_over values (?, ?)", (self.customer, reason))
        return {"handed_over": True}

    def tools(self):
        """The model sees only these arguments. approved is not among them, so it can never approve something itself."""
        kinds = {"read_order": OrderInput, "search_rules": QuestionInput, "start_return": OrderInput, "ask_employee": ReasonInput}
        return [StructuredTool.from_function(lambda _n=name, **k: getattr(self, _n)(**k), name=name, description=getattr(self, name).__doc__, args_schema=kind) for name, kind in kinds.items()]

    def use(self, name, arguments, approved=False):
        """Returns (answer for the model, was it refused or wrong?)."""
        kinds = {t.name: t.args_schema for t in self.tools()}
        try:
            if name not in kinds:
                raise ValueError(f"There is no tool {name}. Tools: {', '.join(kinds)}")
            clean = kinds[name](**arguments).model_dump()
            result = getattr(self, name)(**clean, **({"approved": True} if approved and name == "start_return" else {}))
            return json.dumps(result, ensure_ascii=False), False
        except (Refused, ValueError, TypeError) as error:      # a pydantic error is a ValueError
            return json.dumps({"error": str(error)[:400]}, ensure_ascii=False), True
