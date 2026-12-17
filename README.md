# Multi-agent equity research

Generate a Markdown research brief for a US stock with LangGraph, LangChain and Claude.

Market and news agents call yfinance and Finnhub in parallel. Python calculates moving averages, RSI and MACD. A technical agent interprets the indicators and a synthesis agent writes the brief. LangGraph checks sections and citation IDs and allows up to two revisions. These checks do not verify the claims.

## Try it without API keys

Use Python 3.14 from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

The demo uses synthetic data and scripted responses to show a failed check and a successful revision. For a local model test, install `requirements-local.txt` with pip, run `ollama pull llama3.2:3b`, then run `python local_check.py` with Ollama running. This uses live AAPL prices and synthetic news.

## Generate a live brief

Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` and `FINNHUB_API_KEY`. Claude calls incur usage charges. Optional LangSmith tracing sends run data to LangSmith.

```sh
python research.py AAPL
```

Reports go to `briefs/`. The CLI prints a run ID and saves SQLite checkpoints in `.checkpoints/`. To continue an interrupted run, use `python research.py --resume RUN_ID` with the printed ID.

## Local API

Start the server with `uvicorn src.api.main:app`. The API extracts a ticker from a question and streams progress and the final report as server-sent events.

```sh
curl -N http://127.0.0.1:8000/research -H 'Content-Type: application/json' -d '{"question":"How is Apple doing?"}'
```
