"""Knowledge graph construction, community detection and retrieval."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from networkx.algorithms.community import louvain_communities

from graphrag.extract import Extractor


def normalise(name: str) -> str:
    """Canonical node key: lowercase, collapse spaces, drop possessives and leading articles."""
    n = re.sub(r"['’]s\b", "", name.strip().lower())
    n = re.sub(r"^(the|a|an)\s+", "", n)
    return re.sub(r"\s+", " ", n)


@dataclass
class Fact:
    subject: str
    relation: str
    object: str
    chunk_ids: list[int]

    def __str__(self) -> str:
        return f"{self.subject} --{self.relation}--> {self.object}"


class KnowledgeGraph:
    def __init__(self, extractor: Extractor, chunk_size: int = 600) -> None:
        self.extractor = extractor
        self.g = nx.MultiDiGraph()
        self.chunks: list[str] = []
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=60)
        self.communities: list[set[str]] = []

    # ------------------------------------------------------------------ build
    def _add_node(self, name: str, etype: str, chunk_id: int) -> str:
        key = normalise(name)
        if key not in self.g:
            self.g.add_node(key, label=name, types=Counter(), mentions=0, chunks=set())
        node = self.g.nodes[key]
        node["types"][etype] += 1
        node["mentions"] += 1
        node["chunks"].add(chunk_id)
        if len(name) > len(node["label"]):  # keep the most complete surface form
            node["label"] = name
        return key

    def add_document(self, text: str) -> int:
        added = 0
        for chunk in self._splitter.split_text(text):
            cid = len(self.chunks)
            self.chunks.append(chunk)
            for t in self.extractor.extract(chunk):
                s = self._add_node(t.subject, t.subject_type, cid)
                o = self._add_node(t.object, t.object_type, cid)
                if s == o:
                    continue
                existing = [k for k, d in self.g.get_edge_data(s, o, default={}).items() if d["relation"] == t.relation]
                if existing:
                    self.g.edges[s, o, existing[0]]["chunks"].add(cid)
                    self.g.edges[s, o, existing[0]]["weight"] += 1
                else:
                    self.g.add_edge(s, o, relation=t.relation, chunks={cid}, weight=1)
                    added += 1
        self.communities = []
        return added

    def detect_communities(self, seed: int = 42) -> list[set[str]]:
        undirected = nx.Graph()
        undirected.add_nodes_from(self.g.nodes)
        for s, o, d in self.g.edges(data=True):
            w = undirected.get_edge_data(s, o, {}).get("weight", 0)
            undirected.add_edge(s, o, weight=w + d["weight"])
        self.communities = sorted(louvain_communities(undirected, weight="weight", seed=seed), key=len, reverse=True)
        return self.communities

    # ------------------------------------------------------------------ query
    def match_entities(self, question: str) -> list[str]:
        """Nodes whose name appears in the question, longest names first (so 'new york' beats 'york')."""
        q = " " + normalise(re.sub(r"[^\w\s'-]", " ", question)) + " "
        hits = [n for n in self.g.nodes if f" {n} " in q]
        hits.sort(key=len, reverse=True)
        chosen: list[str] = []
        for h in hits:
            if not any(h in c for c in chosen):
                chosen.append(h)
        return chosen

    def neighbourhood(self, seeds: list[str], hops: int = 2, max_facts: int = 40) -> list[Fact]:
        frontier, seen = set(seeds), set(seeds)
        facts: dict[tuple, Fact] = {}
        for _ in range(hops):
            nxt = set()
            for n in frontier:
                for s, o, d in list(self.g.out_edges(n, data=True)) + list(self.g.in_edges(n, data=True)):
                    key = (s, d["relation"], o)
                    if key not in facts:
                        facts[key] = Fact(self.g.nodes[s]["label"], d["relation"], self.g.nodes[o]["label"], sorted(d["chunks"]))
                    nxt.update({s, o} - seen)
            seen |= nxt
            frontier = nxt
        # Facts touching a seed entity first, then by evidence count.
        ranked = sorted(facts.items(), key=lambda kv: (not ({kv[0][0], kv[0][2]} & set(seeds)), -len(kv[1].chunk_ids)))
        return [f for _, f in ranked[:max_facts]]

    def path(self, a: str, b: str) -> list[Fact]:
        """Shortest relation path between two entities (ignoring edge direction); [] if not connected."""
        und = self.g.to_undirected(as_view=True)
        try:
            nodes = nx.shortest_path(und, normalise(a), normalise(b))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []
        out = []
        for x, y in zip(nodes, nodes[1:]):
            if self.g.has_edge(x, y):
                d = next(iter(self.g.get_edge_data(x, y).values()))
                out.append(Fact(self.g.nodes[x]["label"], d["relation"], self.g.nodes[y]["label"], sorted(d["chunks"])))
            else:
                d = next(iter(self.g.get_edge_data(y, x).values()))
                out.append(Fact(self.g.nodes[y]["label"], d["relation"], self.g.nodes[x]["label"], sorted(d["chunks"])))
        return out

    def stats(self) -> dict:
        return {
            "chunks": len(self.chunks),
            "entities": self.g.number_of_nodes(),
            "relations": self.g.number_of_edges(),
            "communities": len(self.communities),
            "top_entities": [self.g.nodes[n]["label"] for n, _ in sorted(self.g.degree, key=lambda x: -x[1])[:10]],
        }

    # ------------------------------------------------------------------ export
    def to_json(self, path: str | Path) -> None:
        data = {
            "nodes": [{"id": n, "label": d["label"], "type": d["types"].most_common(1)[0][0], "mentions": d["mentions"]}
                      for n, d in self.g.nodes(data=True)],
            "edges": [{"source": s, "target": o, "relation": d["relation"], "weight": d["weight"]}
                      for s, o, d in self.g.edges(data=True)],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
