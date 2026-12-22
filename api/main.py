# FastAPI app around the engine (run from repo root: uvicorn api.main:app --port 8000)
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.engine import Engine

ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS",
    "https://nfl-nujaimin.github.io,http://localhost:5500,http://127.0.0.1:5500").split(",")
state = {}


@asynccontextmanager
async def lifespan(app):
    eng = Engine()
    t = time.time()
    eng.recommend(saved=["1706.03762"], k=5)
    eng.encode("warm up")
    print(f"warm-up done ({time.time() - t:.1f}s)", flush=True)
    state["engine"] = eng
    yield
    state.clear()


app = FastAPI(title="arXiv recommender API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


def engine() -> Engine:
    return state["engine"]


class RecommendRequest(BaseModel):
    saved: list[str] = Field(default_factory=list, max_length=200)
    dismissed: list[str] = Field(default_factory=list, max_length=500)
    text: Optional[str] = Field(None, max_length=500)
    k: int = Field(20, ge=1, le=50)
    lam: float = Field(0.6, ge=0.4, le=1.0, description="1.0 = focused, 0.4 = explore")


def timed(fn):
    t = time.time()
    items = fn()
    return {"items": items, "ms": round((time.time() - t) * 1000)}


@app.get("/health")
def health():
    e = state.get("engine")
    return {"status": "ok" if e else "loading", "papers": e.n if e else 0}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    return timed(lambda: engine().recommend(saved=req.saved, dismissed=req.dismissed,
                                            text=req.text, k=req.k, lam=req.lam))


@app.get("/related/{paper_id:path}")
def related(paper_id: str, k: int = Query(10, ge=1, le=50)):
    if not len(engine().rows([paper_id])):
        raise HTTPException(404, "paper not found")
    return timed(lambda: engine().related(paper_id, k=k))


@app.get("/paper/{paper_id:path}")
def paper(paper_id: str):
    card = engine().paper(paper_id)
    if card is None:
        raise HTTPException(404, "paper not found")
    return card


@app.get("/trending")
def trending(k: int = Query(20, ge=1, le=50), topic: Optional[int] = None):
    return timed(lambda: engine().trending(k=k, topic=topic))


@app.get("/recent")
def recent(topic: int, k: int = Query(20, ge=1, le=50)):
    return timed(lambda: engine().recent(topic, k=k))


@app.get("/search")
def search(q: str = Query(..., min_length=2, max_length=200), k: int = Query(10, ge=1, le=50)):
    return timed(lambda: engine().search_text(q, k=k))


@app.get("/topics")
def topics():
    return engine().topics()
