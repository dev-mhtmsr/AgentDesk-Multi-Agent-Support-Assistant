"""
Minimal FastAPI wrapper around the AgentDesk graph.

    uvicorn app.api:app --reload

POST /chat  {"message": "...", "thread_id": "optional-session-id"}
"""
import uuid

from fastapi import FastAPI
from pydantic import BaseModel

from app.graph.build_graph import build_graph

app = FastAPI(title="AgentDesk", description="Multi-agent support assistant (BYOK)")
_graph = build_graph()


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None


class ChatResponse(BaseModel):
    thread_id: str
    intent: str | None
    response: str | None


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    thread_id = req.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = _graph.invoke({"user_query": req.message}, config=config)
    return ChatResponse(
        thread_id=thread_id,
        intent=result.get("intent"),
        response=result.get("response"),
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
