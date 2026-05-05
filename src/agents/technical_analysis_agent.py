from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from src.graph.state import ResearchState

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5")


def technical_analysis_agent(state: ResearchState) -> dict:
    price_data = state["price_data"]

    closes = price_data.get("closes", [])
    dates = price_data.get("dates", [])

    price_table = "\n".join(
        f"{date}: ${price:.2f}" for date, price in zip(dates, closes)
    )

    prompt = f"""You are a technical analysis specialist.
Analyze the price history below and produce a concise technical brief.

Ticker: {price_data.get('ticker')}
Current price: ${price_data.get('current_price')}
52-week high: ${price_data.get('fifty_two_week_high')}
52-week low: ${price_data.get('fifty_two_week_low')}
1-month change: {price_data.get('pct_change')}%

Daily closes (oldest to newest):
{price_table}

Your analysis must cover:
1. Trend direction and strength
2. Key support and resistance levels
3. Momentum (is the move accelerating or fading?)
4. One-line summary: bullish / bearish / neutral with reason"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"technical_analysis": response.content}
