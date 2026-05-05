from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

from src.graph.state import ResearchState
from src.agents.market_data_agent import market_data_agent
from src.agents.news_agent import news_agent
from src.agents.technical_analysis_agent import technical_analysis_agent
from src.agents.synthesis_agent import synthesis_agent

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5")


def extract_ticker(state: ResearchState) -> dict:
    prompt = f"""Extract the stock ticker symbol from this question.
Reply with only the ticker symbol in uppercase. Nothing else.

Question: {state['question']}"""

    response = llm.invoke([HumanMessage(content=prompt)])
    ticker = response.content.strip().upper()
    return {"ticker": ticker}


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("extract_ticker", extract_ticker)
    graph.add_node("market_data", market_data_agent)
    graph.add_node("news", news_agent)
    graph.add_node("technical_analysis", technical_analysis_agent)
    graph.add_node("synthesis", synthesis_agent)

    graph.add_edge(START, "extract_ticker")
    graph.add_edge("extract_ticker", "market_data")
    graph.add_edge("extract_ticker", "news")
    graph.add_edge("market_data", "technical_analysis")
    graph.add_edge("news", "technical_analysis")
    graph.add_edge("technical_analysis", "synthesis")
    graph.add_edge("synthesis", END)

    return graph.compile()
