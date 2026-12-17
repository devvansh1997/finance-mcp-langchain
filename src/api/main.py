import json
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from src.graph.research_graph import build_graph

load_dotenv()

graph = None

NODE_MESSAGES = {
    "extract_ticker": "Identifying ticker symbol...",
    "market": "Fetching live market data...",
    "news": "Scanning recent news...",
    "technical": "Running technical analysis...",
    "quality": "Checking the draft...",
    "synthesis": "Generating investment brief...",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global graph
    graph = build_graph()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ResearchRequest(BaseModel):
    question: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/research")
async def research(request: ResearchRequest):
    async def event_stream():
        async for event in graph.astream_events(
            {"question": request.question},
            version="v2",
        ):
            kind = event["event"]
            name = event.get("name", "")

            if kind == "on_chain_start" and name in NODE_MESSAGES:
                yield {
                    "data": json.dumps({
                        "type": "progress",
                        "message": NODE_MESSAGES[name],
                    })
                }

            elif kind == "on_chain_end" and name == "render":
                output = event.get("data", {}).get("output", {})
                report = output.get("brief", "")
                if report:
                    yield {
                        "data": json.dumps({
                            "type": "report",
                            "content": report,
                        })
                    }

        yield {"data": json.dumps({"type": "done"})}

    return EventSourceResponse(event_stream())


frontend = Path(__file__).resolve().parents[2] / "frontend"
if (frontend / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
