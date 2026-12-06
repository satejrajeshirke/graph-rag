"""FastAPI service for the knowledge graph."""

from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graphrag.answer import GraphQA
from graphrag.extract import CooccurrenceExtractor, LLMExtractor
from graphrag.graph import KnowledgeGraph

app = FastAPI(title="GraphRAG API", version="1.0.0")


def _build() -> tuple[KnowledgeGraph, GraphQA]:
    model = os.getenv("LLM_MODEL", "")
    llm = None
    if model:
        from langchain.chat_models import init_chat_model

        llm = init_chat_model(model, temperature=0)
    kg = KnowledgeGraph(LLMExtractor(llm) if llm else CooccurrenceExtractor())
    return kg, GraphQA(kg, llm)


app.state.kg, app.state.qa = _build()


class IngestIn(BaseModel):
    text: str = Field(min_length=1)


class QueryIn(BaseModel):
    question: str = Field(min_length=3)
    mode: Literal["local", "global"] = "local"


@app.post("/ingest")
def ingest(body: IngestIn) -> dict:
    added = app.state.kg.add_document(body.text)
    app.state.kg.detect_communities()
    return {"relations_added": added, **app.state.kg.stats()}


@app.post("/query")
def query(body: QueryIn) -> dict:
    qa: GraphQA = app.state.qa
    ans = qa.local(body.question) if body.mode == "local" else qa.global_(body.question)
    return ans.__dict__


@app.get("/path")
def path(a: str, b: str) -> list[str]:
    facts = app.state.kg.path(a, b)
    if not facts:
        raise HTTPException(404, f"No path between {a!r} and {b!r}")
    return [str(f) for f in facts]


@app.get("/stats")
def stats() -> dict:
    return app.state.kg.stats()
