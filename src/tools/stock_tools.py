import yfinance as yf
from langchain_core.tools import tool


@tool
def get_stock_price(ticker: str) -> dict:
    """Get the current price and basic stats for a stock ticker symbol."""
    stock = yf.Ticker(ticker)
    info = stock.info

    return {
        "ticker": ticker.upper(),
        "current_price": info.get("currentPrice"),
        "previous_close": info.get("previousClose"),
        "day_high": info.get("dayHigh"),
        "day_low": info.get("dayLow"),
        "volume": info.get("volume"),
        "market_cap": info.get("marketCap"),
        "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
        "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
    }


@tool
def get_stock_history(ticker: str, period: str = "1mo") -> dict:
    """Get historical price data for a stock. Period options: 1d, 5d, 1mo, 3mo, 6mo, 1y."""
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)

    if hist.empty:
        return {"error": f"No history found for {ticker}"}

    closes = hist["Close"].tolist()
    dates = hist.index.strftime("%Y-%m-%d").tolist()

    return {
        "ticker": ticker.upper(),
        "period": period,
        "dates": dates,
        "closes": closes,
        "start_price": closes[0],
        "end_price": closes[-1],
        "pct_change": round((closes[-1] - closes[0]) / closes[0] * 100, 2),
    }
