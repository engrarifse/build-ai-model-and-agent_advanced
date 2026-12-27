"""The same tools for other AI programs, over MCP. The customer comes from the environment, never from the model."""
import os

from mcp.server import MCPServer

from tools import Order, Shop, database


def build(shop):
    server = MCPServer("shop", log_level="ERROR")

    @server.tool(description=Shop.read_order.__doc__)
    def read_order(order: Order) -> str:
        return shop.use("read_order", {"order": order})[0]

    @server.tool(description=Shop.search_rules.__doc__)
    def search_rules(question: str) -> str:
        return shop.use("search_rules", {"question": question})[0]

    @server.tool(description="Start a return up to 200 EUR. More expensive ones are refused here, because there is no employee in this way.")
    def start_return(order: Order) -> str:
        return shop.use("start_return", {"order": order})[0]
    return server


if __name__ == "__main__":
    build(Shop(database("shop.db"), os.environ["SHOP_CUSTOMER"])).run()
