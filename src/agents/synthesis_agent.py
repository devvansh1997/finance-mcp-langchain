from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from src.graph.state import ResearchState

load_dotenv()

llm = ChatAnthropic(model="claude-haiku-4-5")


def synthesis_agent(state: ResearchState) -> dict:
    price_data = state["price_data"]
    news = state.get("news", [])
    technical_analysis = state.get("technical_analysis", "")

    news_block = "\n".join(
        f"- [{a.get('source')}] {a.get('headline')}: {a.get('summary', '')[:200]}"
        for a in news
    )

    prompt = f"""You are a senior investment analyst producing a structured research brief.

User question: {state['question']}

MARKET DATA:
Ticker: {price_data.get('ticker')}
Current price: ${price_data.get('current_price')}
Previous close: ${price_data.get('previous_close')}
Day range: ${price_data.get('day_low')} - ${price_data.get('day_high')}
52-week range: ${price_data.get('fifty_two_week_low')} - ${price_data.get('fifty_two_week_high')}
Market cap: ${price_data.get('market_cap'):,}
1-month change: {price_data.get('pct_change')}%

TECHNICAL ANALYSIS:
{technical_analysis}

RECENT NEWS:
{news_block}

Produce a research brief with these exact sections:
## Market Snapshot
## Technical Picture
## News Sentiment
## Risk Factors
## Strategy Recommendation

Be direct. No disclaimers. End with a clear Buy / Hold / Sell with a one-sentence rationale."""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"final_report": response.content}
