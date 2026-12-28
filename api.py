from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from rag import PolicyRAG


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load ChromaDB + ONNX reranker once at server startup
    app.state.rag = PolicyRAG()
    yield


app = FastAPI(
    title="Hallucination-Proof Policy & Compliance QA API",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        examples=["What are the rules for children's personal data under the DPDP Act?"],
    )
    use_gate: bool = True


class Citation(BaseModel):
    source: str
    page: int
    score: float | None = None


class AskResponse(BaseModel):
    answer: str
    refused: bool
    top_score: float | None = None
    citations: list[Citation]
    latency_ms: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "indexed_chunks": app.state.rag.collection.count(),
    }


@app.post("/ask", response_model=AskResponse)
def ask_policy(req: AskRequest):
    try:
        return app.state.rag.ask(req.question, use_gate=req.use_gate)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))