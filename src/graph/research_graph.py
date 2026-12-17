"""Natural-language entry point for the streaming API."""
import os
import re
from datetime import datetime, timezone

from langchain.messages import HumanMessage, SystemMessage
from langchain_anthropic import ChatAnthropic

from research import answer, pipeline


def build_graph(model=None, **feeds):
    if model is None:
        model = ChatAnthropic(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
                              max_tokens=1500, timeout=60, max_retries=2)

    def extract_ticker(state):
        symbol = answer(model, [
            SystemMessage("Extract the US stock ticker from the question. Reply only "
                          "with the ticker. Return ? if the company is ambiguous."),
            HumanMessage(state["question"]),
        ]).upper()
        if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", symbol):
            raise ValueError("Could not identify a ticker")
        return {"symbol": symbol, "as_of": datetime.now(timezone.utc).isoformat()}

    return pipeline(model, entry=extract_ticker, **feeds)
