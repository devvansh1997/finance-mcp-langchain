"""Run the real graph offline with scripted responses and synthetic data."""
from datetime import date, timedelta

from langchain.messages import AIMessage, ToolMessage
from langsmith import tracing_context

from research import pipeline


class ScriptedModel:
    def bind_tools(self, tools, **kwargs):
        return ScriptedTurn(tools[0].name)

    def invoke(self, messages):
        prompt = messages[-1].text
        if "Markdown" not in prompt:
            return AIMessage(content="The synthetic price series is flat.")
        if '"issues"' not in prompt:
            # Leave out Risks to demonstrate the conditional revision edge.
            return AIMessage(content="## Overview\nThe synthetic series is flat.")
        return AIMessage(content="""## Overview
The simulated stock closed at 100 for 50 consecutive observations.

## Technicals
RSI is 50 under the flat-series convention. MACD and its signal are both zero.

## News
The simulated feed returned no headlines.

## Risks
Constant prices hide volatility. This example cannot inform a trading decision.""")


class ScriptedTurn:
    def __init__(self, name):
        self.name = name

    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="Synthetic data received.")
        return AIMessage(content="", tool_calls=[
            {"name": self.name, "args": {}, "id": self.name}])


def demo():
    rows = [((date(2025, 1, 1) + timedelta(days=i)).isoformat(), 100.0)
            for i in range(50)]
    with tracing_context(enabled=False):
        graph = pipeline(ScriptedModel(), price_feed=lambda symbol: rows,
                         news_feed=lambda symbol, as_of: [])
        for update in graph.stream({"symbol": "DEMO", "as_of": "2025-02-20T00:00:00+00:00"},
                                   stream_mode="updates"):
            for node, changes in update.items():
                print(node, *changes.get("issues", []))
                if node == "render":
                    print("\n" + changes["brief"])


if __name__ == "__main__":
    demo()
