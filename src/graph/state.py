from typing import Optional
from langgraph.graph import MessagesState


class ResearchState(MessagesState):
    question: str
    ticker: str
    price_data: Optional[dict]
    news: Optional[list]
    technical_analysis: Optional[str]
    final_report: Optional[str]
