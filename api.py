import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field
from rag import Dense, Demo, answer, generator

@asynccontextmanager
async def lifespan(app):
    path = os.getenv("PAPER_INDEX")
    app.state.searcher = Dense(path) if path else Demo()
    app.state.llm = generator() if path else None
    yield

app = FastAPI(lifespan=lifespan)

class Ask(BaseModel):
    question: str = Field(min_length=1,max_length=1200,pattern=r"\S")
    k: int = Field(default=3,ge=1,le=10)

@app.post("/ask")
def ask(data: Ask):
    hits = app.state.searcher.search(data.question,data.k)
    result = answer(data.question,hits,app.state.llm)
    return dict(mode="Claude + Chroma" if app.state.llm else "Offline excerpts",
                answer=result,sources=hits)
