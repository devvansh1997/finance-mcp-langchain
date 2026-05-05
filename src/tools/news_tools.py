import os
import finnhub
from datetime import datetime, timedelta
from langchain_core.tools import tool


def _get_client():
    return finnhub.Client(api_key=os.environ["FINNHUB_API_KEY"])


@tool
def get_company_news(ticker: str, days_back: int = 7) -> list:
    """Get recent news articles for a stock ticker. Returns headlines and summaries."""
    client = _get_client()

    end_date = datetime.today()
    start_date = end_date - timedelta(days=days_back)

    articles = client.company_news(
        ticker,
        _from=start_date.strftime("%Y-%m-%d"),
        to=end_date.strftime("%Y-%m-%d"),
    )

    trimmed = []
    for article in articles[:10]:
        trimmed.append({
            "headline": article.get("headline"),
            "summary": article.get("summary"),
            "source": article.get("source"),
            "url": article.get("url"),
            "datetime": datetime.fromtimestamp(article.get("datetime", 0)).strftime("%Y-%m-%d"),
        })

    return trimmed
