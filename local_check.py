"""Free local integration check with live prices and fixture news."""
from datetime import datetime, timezone
from langchain_ollama import ChatOllama
from langsmith import tracing_context
from research import pipeline


def sample_news(symbol, as_of):
    return [dict(id="N1", date=as_of.date().isoformat(), source="Synthetic fixture",
                 title=f"Simulation only: {symbol} announces a developer workshop",
                 url="https://example.com/fixture")]


def main():
    model = ChatOllama(model="llama3.2:3b", temperature=0, num_ctx=6144, num_predict=600)
    with tracing_context(enabled=False):
        graph = pipeline(model, news_feed=sample_news)
        initial = {"symbol": "AAPL", "as_of": datetime.now(timezone.utc).isoformat()}
        for update in graph.stream(initial, stream_mode="updates"):
            for name, data in update.items():
                print(name, data.get("issues", ""), flush=True)
                if name == "render":
                    print("TEST ONLY — synthetic news", data["brief"].replace(
                        "Finnhub headlines", "Synthetic headlines"), sep="\n")


if __name__ == "__main__":
    main()
