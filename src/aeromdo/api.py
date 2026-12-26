"""FastAPI application and interactive Web UI for AeroMDO Copilot."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from aeromdo.agent import AeroMDOCopilotAgent
from aeromdo.physics import run_simulation
from aeromdo.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    AircraftInput,
    RAGResponse,
    SimulationResult,
    SurrogatePrediction,
)


app = FastAPI(
    title="AeroMDO Copilot API",
    version="0.1.0",
    description=(
        "Physics-Informed Surrogate Modeling, Multi-Fidelity PSO, and Agentic RAG Copilot "
        "for SAE AeroDesign Multidisciplinary Design Optimization."
    ),
)

_agent: AeroMDOCopilotAgent | None = None
STATIC_DIR = Path(__file__).resolve().parent / "static"

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_agent() -> AeroMDOCopilotAgent:
    global _agent
    if _agent is None:
        _agent = AeroMDOCopilotAgent()
    return _agent


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Service health and database readiness check."""
    agent = get_agent()
    db_exists = agent.db_path.exists()
    model_loaded = agent.surrogate.load() if db_exists else False
    return {
        "status": "ok",
        "database_ready": db_exists,
        "surrogate_ready": model_loaded,
    }


@app.post("/simulate", response_model=SimulationResult)
def simulate_endpoint(inp: AircraftInput) -> SimulationResult:
    """Run coupled aerodynamic, stability, empty weight (PV), and takeoff simulation."""
    return run_simulation(inp)


@app.post("/surrogate/predict", response_model=SurrogatePrediction)
def surrogate_predict_endpoint(
    inp: AircraftInput,
    solver_target: Literal["LLT", "AVL"] = "LLT",
) -> SurrogatePrediction:
    """Run millisecond XGBoost surrogate inference with constraint feasibility probability."""
    agent = get_agent()
    return agent.surrogate.predict(inp, solver_target=solver_target)


@app.get("/rag/search", response_model=RAGResponse)
def rag_search_endpoint(q: str, top_k: int = 5) -> RAGResponse:
    """Query the Hybrid RAG index over the 2026 Preliminary Design Report & requirements."""
    agent = get_agent()
    return agent.rag.answer_question(q, top_k=top_k)


@app.post("/agent/chat", response_model=AgentChatResponse)
def agent_chat_endpoint(req: AgentChatRequest) -> AgentChatResponse:
    """Main conversational agent endpoint with tool calling, citations, and Human-in-the-Loop."""
    agent = get_agent()
    try:
        return agent.chat(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/agent/approve/{ticket_id}")
def approve_ticket_endpoint(ticket_id: str) -> dict[str, Any]:
    """Approve and execute a pending Human-in-the-Loop batch optimization ticket."""
    agent = get_agent()
    try:
        return agent.approve_ticket(ticket_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def index_dashboard() -> str:
    """Serve lightweight interactive web interface for AeroDesign team members."""
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")
