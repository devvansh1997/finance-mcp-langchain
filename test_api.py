import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain.messages import AIMessage

from demo import ScriptedModel
from src.api import main
from src.graph.research_graph import build_graph


class QuestionModel(ScriptedModel):
    def invoke(self, messages):
        if messages[-1].text == "How is Apple doing?":
            return AIMessage(content="AAPL")
        return super().invoke(messages)


class ApiTests(unittest.TestCase):
    def test_stream_after_revision(self):
        graph = build_graph(QuestionModel(), price_feed=lambda symbol: [("day", 100)] * 50,
                            news_feed=lambda symbol, as_of: [])
        with patch.object(main, "build_graph", return_value=graph), TestClient(main.app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            response = client.post("/research", json={"question": "How is Apple doing?"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text.count('"type": "report"'), 1)
            self.assertIn("# AAPL equity research", response.text)
            self.assertIn('"type": "done"', response.text)
