import json
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, ToolMessage

from src.tools.stock_tools import get_stock_price, get_stock_history
from src.graph.state import ResearchState

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5")
tools = [get_stock_price, get_stock_history]
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}


def market_data_agent(state: ResearchState) -> dict:
    prompt = f"""You are a market data specialist.
Fetch current price data and 1 month of price history for this stock.

User question: {state['question']}
Ticker: {state['ticker']}"""

    messages = [HumanMessage(content=prompt)]
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    price_data = {}

    while response.tool_calls:
        for tool_call in response.tool_calls:
            result = tool_map[tool_call["name"]].invoke(tool_call["args"])
            price_data.update(result if isinstance(result, dict) else {})
            messages.append(ToolMessage(
                content=json.dumps(result, default=str),
                tool_call_id=tool_call["id"],
            ))
        response = llm_with_tools.invoke(messages)
        messages.append(response)

    return {"price_data": price_data}
