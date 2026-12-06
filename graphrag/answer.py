"""Local (entity-neighbourhood) and global (community map-reduce) question answering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from graphrag.graph import Fact, KnowledgeGraph

LOCAL_PROMPT = """Answer the question using ONLY the knowledge-graph facts and source passages.
Follow chains of facts for multi-hop questions. If the answer is not there, say you don't know."""
MAP_PROMPT = "Summarise what this group of related facts says that is relevant to the question. Reply NONE if nothing is relevant."
REDUCE_PROMPT = "Combine these partial answers into one concise, well-organised answer to the question."


@dataclass
class Answer:
    answer: str
    entities: list[str]
    facts: list[str] = field(default_factory=list)
    sources: list[int] = field(default_factory=list)


class GraphQA:
    def __init__(self, kg: KnowledgeGraph, llm: Any | None = None, hops: int = 2) -> None:
        self.kg = kg
        self.llm = llm
        self.hops = hops

    def local(self, question: str) -> Answer:
        seeds = self.kg.match_entities(question)
        if not seeds:
            return Answer("No known entities found in the question.", [])
        facts = self.kg.neighbourhood(seeds, hops=self.hops)
        if len(seeds) >= 2:  # multi-hop: make sure the connecting path is in context
            path = self.kg.path(seeds[0], seeds[1])
            facts = path + [f for f in facts if str(f) not in {str(p) for p in path}]
        chunk_ids = sorted({c for f in facts[:15] for c in f.chunk_ids})[:6]
        labels = [self.kg.g.nodes[s]["label"] for s in seeds]
        fact_lines = [str(f) for f in facts]
        if self.llm is None:
            return Answer("Relevant facts:\n" + "\n".join(f"- {f}" for f in fact_lines[:10]), labels, fact_lines, chunk_ids)
        context = "Facts:\n" + "\n".join(fact_lines) + "\n\nPassages:\n" + "\n\n".join(
            f"[{c}] {self.kg.chunks[c]}" for c in chunk_ids
        )
        text = self.llm.invoke([SystemMessage(LOCAL_PROMPT), HumanMessage(f"{context}\n\nQuestion: {question}")]).content
        return Answer(str(text).strip(), labels, fact_lines, chunk_ids)

    def community_facts(self, community: set[str], limit: int = 25) -> list[Fact]:
        sub = self.kg.g.subgraph(community)
        facts = [Fact(sub.nodes[s]["label"], d["relation"], sub.nodes[o]["label"], sorted(d["chunks"]))
                 for s, o, d in sub.edges(data=True)]
        return sorted(facts, key=lambda f: -len(f.chunk_ids))[:limit]

    def global_(self, question: str, max_communities: int = 8) -> Answer:
        """Map over communities, reduce the partial answers: for broad 'what are the main themes' questions."""
        communities = self.kg.communities or self.kg.detect_communities()
        groups = [self.community_facts(c) for c in communities[:max_communities]]
        groups = [g for g in groups if g]
        if self.llm is None:
            lines = []
            for i, g in enumerate(groups, 1):
                lines.append(f"Theme {i}: " + "; ".join(str(f) for f in g[:5]))
            return Answer("\n".join(lines), [], [str(f) for g in groups for f in g])
        partials = []
        for g in groups:
            facts = "\n".join(str(f) for f in g)
            out = str(self.llm.invoke([SystemMessage(MAP_PROMPT), HumanMessage(f"Question: {question}\n\nFacts:\n{facts}")]).content).strip()
            if out and out.upper() != "NONE":
                partials.append(out)
        if not partials:
            return Answer("I don't know based on the graph.", [])
        final = self.llm.invoke([SystemMessage(REDUCE_PROMPT), HumanMessage(f"Question: {question}\n\n" + "\n\n".join(partials))]).content
        return Answer(str(final).strip(), [], [str(f) for g in groups for f in g])
