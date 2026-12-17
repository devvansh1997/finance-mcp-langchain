import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from langchain.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import indicators
import research as r


VALID = """## Overview
Range-bound.
## Technicals
RSI is neutral and MACD is flat.
## News
No headlines available.
## Risks
Limited coverage.
"""


class PipelineTests(unittest.TestCase):
    def test_metrics(self):
        values = r.metrics([(str(i), i) for i in range(1, 51)])
        self.assertEqual(values["SMA_20"], 40.5)
        self.assertEqual(values["SMA_50"], 25.5)
        self.assertEqual(values["return_20_sessions_pct"], 66.67)

        self.assertEqual(values["RSI_14"], 100)
        self.assertEqual(values["MACD"], 7)
        self.assertEqual(values["MACD_signal"], 7)
        self.assertEqual(values["MACD_histogram"], 0)

    def test_momentum(self):
        self.assertEqual(indicators.rsi([5] * 50), 50)
        self.assertEqual(indicators.rsi(list(range(50, 0, -1))), 0)
        self.assertAlmostEqual(indicators.rsi([0, 1, 0, 1], 2), 75)
        values = r.metrics([("day", 100)] * 49 + [("last", 101)])
        self.assertEqual(values["MACD"], 0.0798)
        self.assertEqual(values["MACD_signal"], 0.016)
        self.assertEqual(values["MACD_histogram"], 0.0638)

    def test_citations(self):
        state = dict(articles=[{"id": "N1"}], attempts=1, draft=VALID)
        self.assertTrue(r.quality(state)["issues"])
        state["draft"] = VALID.replace("No headlines available.", "Event [N9]")
        self.assertTrue(r.quality(state)["issues"])
        state["draft"] = state["draft"].replace("N9", "N1")
        self.assertFalse(r.quality(state)["issues"])

    def test_follow_up_fetch_and_budget(self):
        data = iter([[1], [2]])

        @r.tool(response_format="content_and_artifact")
        def sample():
            """Return a sample."""
            rows = next(data)
            return str(rows), rows

        def generate(messages, **kwargs):
            if kwargs.get("tools"):
                message = AIMessage(content="", tool_calls=[
                    {"name": "sample", "args": {}, "id": str(len(messages))}])
            else:
                results = [m for m in messages if isinstance(m, ToolMessage)]
                self.assertEqual([m.content for m in results], ["[1]", "[2]"])
                self.assertEqual([m.tool_call_id for m in results], ["2", "4"])
                message = AIMessage(content="done")
            return ChatResult(generations=[ChatGeneration(message=message)])

        model = r.ChatAnthropic(model="claude-sonnet-4-6", api_key="dummy")
        with patch.object(r.ChatAnthropic, "_generate", side_effect=generate):
            self.assertEqual(r.collect(model, sample, "fetch"), ([2], "done"))

    def test_missing_evidence_rejected(self):
        @r.tool
        def sample():
            """Return a sample."""
            return []

        model = r.ChatAnthropic(model="claude-sonnet-4-6", api_key="dummy")
        response = ChatResult(generations=[ChatGeneration(message=AIMessage(content="guess"))])
        with patch.object(r.ChatAnthropic, "_generate", return_value=response):
            with self.assertRaisesRegex(ValueError, "Expected evidence"):
                r.collect(model, sample, "fetch")

    def test_resume_after_failure(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / "test.sqlite"
            with self.assertRaisesRegex(RuntimeError, "offline"):
                self.run_graph([RuntimeError("offline")], db)
            result = self.run_graph([VALID], db, resume=True)
            self.assertEqual(result["attempts"], 1)
            self.assertIn("## Overview", result["brief"])
            self.assertEqual(self.run_graph([], db, resume=True)["brief"], result["brief"])

    def test_cli_tracing_opt_in(self):
        from contextlib import chdir
        from langsmith.run_helpers import get_tracing_context

        def inspect_context(*args):
            context = get_tracing_context()
            self.assertEqual(context["enabled"], enabled)
            self.assertEqual(context["project_name"], "demo")
            return dict(symbol="TEST", as_of="2026-01-01", brief="test")

        for enabled in (False, True):
            env = dict(ANTHROPIC_API_KEY="dummy", FINNHUB_API_KEY="dummy",
                       LANGSMITH_PROJECT="demo")
            if enabled:
                env.update(LANGSMITH_TRACING="true", LANGSMITH_API_KEY="dummy")
            with TemporaryDirectory() as folder, chdir(folder), \
                 patch.dict(r.os.environ, env, clear=True), patch.object(r, "load_dotenv"), \
                 patch.object(r.sys, "argv", ["research.py", "TEST"]), \
                 patch.object(r, "ChatAnthropic"), patch("builtins.print"), \
                 patch.object(r, "run_thread", side_effect=inspect_context):
                r.main()

    def test_unknown_thread(self):
        with self.assertRaisesRegex(ValueError, "No saved run"):
            r.run_thread(None, ":memory:", "missing")

    def run_graph(self, drafts, db=None, resume=False):
        drafts = iter(drafts)
        barrier = Barrier(2)

        def generate(messages, **kwargs):
            if kwargs.get("tools") and not isinstance(messages[-1], ToolMessage):
                name = kwargs["tools"][0]["name"]
                message = AIMessage(content="", tool_calls=[
                    {"name": name, "args": {}, "id": "call"}])
            elif isinstance(messages[-1], ToolMessage):
                message = AIMessage(content="received " + messages[-2].tool_calls[0]["name"])
            else:
                prompt = messages[-1].content
                self.assertIn("received market_history", prompt)
                self.assertIn("received company_news", prompt)
                if "Markdown" in prompt:
                    self.assertIn("trend analysis", prompt)
                    if '"attempts"' in prompt:
                        self.assertIn("Discuss RSI in Technicals", prompt)
                    draft = next(drafts)
                    if isinstance(draft, Exception):
                        raise draft
                    message = AIMessage(content=draft)
                else:
                    self.assertFalse(resume, "Repeated technical analysis")
                    message = AIMessage(content="trend analysis")
            return ChatResult(generations=[ChatGeneration(message=message)])

        def fetch(data):
            def run(*args):
                self.assertFalse(resume, "Repeated data retrieval")
                barrier.wait(timeout=5)
                return data
            return run

        model = r.ChatAnthropic(model="claude-sonnet-4-6", api_key="dummy")
        with patch.object(r.ChatAnthropic, "_generate", side_effect=generate), \
             patch.object(r, "history", fetch([("date", 100)] * 50)), \
             patch.object(r, "headlines", fetch([])):
            if db:
                return r.run_thread(model, db, "test-run", None if resume else "TEST")
            result = r.pipeline(model).invoke({"symbol": "TEST", "as_of": "2026-01-01"})
        return result

    def test_revision(self):
        result = self.run_graph(["## Overview", VALID])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["issues"], [])
        self.assertIn("MACD_histogram", result["brief"])

    def test_empty_draft(self):
        self.assertEqual(self.run_graph(["", VALID])["attempts"], 2)

    def test_retry_limit(self):
        with self.assertRaisesRegex(ValueError, "failed after 3 drafts"):
            self.run_graph(["incomplete"] * 3)

    def test_graph(self):
        result = self.run_graph([VALID])
        self.assertEqual(result["attempts"], 1)
        self.assertIn("No matching headlines", result["brief"])
        self.assertIn("## Overview", result["brief"])


if __name__ == "__main__":
    unittest.main()
