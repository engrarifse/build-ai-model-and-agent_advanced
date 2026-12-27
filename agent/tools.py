"""Step 2: the tools. The agent can only do what stands here, and the guards are in the code, not in the prompt."""
import inspect
import json
from datetime import date

TODAY = date(2026, 12, 1)
ORDERS = {"1001": {"customer": "anna", "product": "desk lamp", "price": 49.0, "delivered": "2026-11-20"},
          "1002": {"customer": "anna", "product": "office chair", "price": 289.0, "delivered": "2026-11-25"},
          "1003": {"customer": "anna", "product": "keyboard", "price": 79.0, "delivered": "2026-09-01"},
          "2001": {"customer": "ben", "product": "monitor", "price": 199.0, "delivered": "2026-11-28"}}


class Desk:
    """The tools for one customer. The customer comes from the login, so the agent cannot choose another one."""

    def __init__(self, customer):
        self.customer, self.returns, self.people, self.log = customer, [], [], []

    def _own(self, order):
        found = ORDERS.get(order)
        if not found or found["customer"] != self.customer:
            raise ValueError(f"This customer has no order {order}")     # the same words for both cases, so nobody learns if the order exists
        return found

    def read_order(self, order: str):
        """Read the product, the price and the delivery date of an order."""
        found = self._own(order)
        return {"product": found["product"], "price": found["price"], "days_since_delivery": (TODAY - date.fromisoformat(found["delivered"])).days}

    def start_return(self, order: str):
        """Start a return. Only within 30 days and up to 200 EUR."""
        found = self._own(order)
        if (TODAY - date.fromisoformat(found["delivered"])).days > 30:
            raise ValueError("The 30 days are over")
        if found["price"] > 200:
            raise ValueError("Above 200 EUR a person must decide. Use ask_person")
        if order in self.returns:
            raise ValueError("This return already exists")
        self.returns.append(order)
        return {"return_started": order}

    def ask_person(self, reason: str):
        """Give the question to a person of the service team."""
        self.people.append(reason)
        return {"passed_on": True}

    TOOLS = ("read_order", "start_return", "ask_person")

    def schemas(self):
        """The description that the language model gets. It is made from the functions, so both always fit together."""
        out = []
        for name in self.TOOLS:
            function = getattr(self, name)
            words = list(inspect.signature(function).parameters)
            out.append({"type": "function", "function": {"name": name, "description": inspect.getdoc(function),
                        "parameters": {"type": "object", "properties": {w: {"type": "string"} for w in words}, "required": words}}})
        return out

    def use(self, name, arguments):
        """A mistake becomes an answer for the agent. It never stops the program."""
        try:
            if name not in self.TOOLS:
                raise ValueError(f"There is no tool {name}")
            result = getattr(self, name)(**{k: str(v) for k, v in arguments.items()})
        except (ValueError, TypeError) as error:
            result = {"error": str(error)}
        self.log.append((name, arguments, result))
        return json.dumps(result)
