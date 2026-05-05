import json
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, ToolMessage

from src.tools.news_tools import get_company_news
from src.graph.state import ResearchState

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5")
tools = [get_company_news]
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}


def news_agent(state: ResearchState) -> dict:
    prompt = f"""You are a financial news specialist.
Fetch recent news articles for this stock.

User question: {state['question']}
Ticker: {state['ticker']}"""

    messages = [HumanMessage(content=prompt)]
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    news = []

    while response.tool_calls:
        for tool_call in response.tool_calls:
            result = tool_map[tool_call["name"]].invoke(tool_call["args"])
            news = result if isinstance(result, list) else news
            messages.append(ToolMessage(
                content=json.dumps(result, default=str),
                tool_call_id=tool_call["id"],
            ))
        response = llm_with_tools.invoke(messages)
        messages.append(response)

    return {"news": news}
