# GraphRAG: Knowledge-Graph Retrieval-Augmented Generation

![CI](https://github.com/satejrajeshirke/graph-rag/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![NetworkX](https://img.shields.io/badge/NetworkX-graph-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

Vector RAG retrieves passages that *look like* the question. It struggles with **multi-hop questions** whose answer is spread across documents that never mention each other, such as *"How is Linus Torvalds connected to Satya Nadella?"*. GraphRAG extracts **entities and relations** into a knowledge graph, then answers by **walking the graph**.

```
documents ─► chunks ─► extractor ─► (subject, relation, object) triples ─► NetworkX graph
                       │ LLM: typed triples (structured output)                  │
                       │ offline: co-occurrence baseline                         ├─► Louvain communities
                                                                                 │
question ─► entity matching ─┬─► local search: k-hop neighbourhood + shortest path ─► LLM answer + sources
                             └─► global search: map over communities ─► reduce    ─► themed answer
```

## Features

- **Two extractors.** `LLMExtractor` returns typed triples (`PERSON founded ORG`) through Pydantic structured output. `CooccurrenceExtractor` is an offline baseline that links capitalised entities in the same sentence, handling names like `Guido van Rossum`, `Centrum Wiskunde & Informatica` and `Sebastián Ramírez`.
- **Entity resolution.** Names are normalised (case, possessives, articles) so different mentions merge into one node. The most complete name is kept, and repeated facts increase an edge's weight instead of duplicating it.
- **Local search.** Finds the entities named in a question (longest match first), expands their 2-hop neighbourhood, and for two-entity questions adds the **shortest connecting path** first. Every fact keeps the IDs of the chunks it came from, so answers cite their passages.
- **Global search.** Groups related entities with Louvain community detection, then summarises each group and combines the summaries (map-reduce) for broad questions like "what are the main themes?".
- **FastAPI service and JSON graph export** (nodes and edges) for visualisation tools.

## Example (offline extractor, bundled `data/tech_history.md`)

The bundled corpus is six short paragraphs. It produces 23 entities, 28 relations and 6 communities:

```
GET /path?a=Linus Torvalds&b=Satya Nadella
[
  "Linus Torvalds --related_to--> Git",
  "GitHub --related_to--> Git",
  "Microsoft --related_to--> GitHub",
  "Satya Nadella --related_to--> Microsoft"
]
```

These four facts come from three different paragraphs. With an LLM extractor the edges carry typed relations (`created`, `acquired`, `chief_executive_of`) instead of `related_to`.

The communities it finds: {Python, Guido van Rossum, Python Software Foundation, …}, {Linus Torvalds, Linux, Git, University of Helsinki}, {GitHub, Microsoft, Satya Nadella, Redmond}, {LangChain, Harrison Chase, LangGraph}, {Kubernetes, Google, CNCF}, {FastAPI, Sebastián Ramírez, …}.

## Quick start

```bash
pip install -r requirements.txt
export LLM_MODEL=groq:llama-3.3-70b-versatile   # optional; unset = offline extractor, facts-only answers
uvicorn graphrag.api:app --reload
```

```bash
curl -X POST localhost:8000/ingest -H "Content-Type: application/json" -d "{\"text\": \"$(cat data/tech_history.md)\"}"
curl -X POST localhost:8000/query  -H "Content-Type: application/json" -d '{"question": "How is Linus Torvalds connected to Satya Nadella?"}'
curl -X POST localhost:8000/query  -H "Content-Type: application/json" -d '{"question": "What are the main themes?", "mode": "global"}'
```

| Endpoint | Purpose |
|---|---|
| `POST /ingest` | Extract triples from text, rebuild communities |
| `POST /query` | `mode: local` (entity-centred) or `global` (community map-reduce) |
| `GET /path?a=&b=` | Shortest relation path between two entities |
| `GET /stats` | Entity, relation and community counts, plus the most connected entities |

## Tests

`pytest -q` runs 15 offline tests: name handling (connectors, accents, "and" splitting), entity merging and edge weights, multi-hop paths across paragraphs, the no-path case, community grouping, LLM extraction with a fake model (checking that a 2-hop fact reaches the LLM prompt), global search and the API.

## License

MIT
