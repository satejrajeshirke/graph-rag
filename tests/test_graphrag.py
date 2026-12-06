from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from graphrag.answer import GraphQA
from graphrag.extract import CooccurrenceExtractor, Extraction, LLMExtractor, Triple, candidate_entities
from graphrag.graph import KnowledgeGraph, normalise

CORPUS = (Path(__file__).resolve().parent.parent / "data" / "tech_history.md").read_text(encoding="utf-8")


class FakeLLM:
    """Structured extraction from a lookup table; free-text answers echo what they were given."""

    TRIPLES = {
        "Ada": [Triple(subject="Ada Lovelace", subject_type="PERSON", relation="worked_with", object="Charles Babbage", object_type="PERSON"),
                Triple(subject="Charles Babbage", subject_type="PERSON", relation="designed", object="Analytical Engine", object_type="PRODUCT")],
    }

    def __init__(self):
        self.calls = []

    def with_structured_output(self, schema):
        assert schema is Extraction
        return RunnableLambda(lambda msgs: Extraction(triples=self.TRIPLES["Ada"] if "Ada" in msgs[-1].content else []))

    def invoke(self, messages):
        self.calls.append(messages[-1].content)
        return AIMessage(content="ANSWER based on: " + messages[-1].content[:60])


@pytest.fixture(scope="module")
def kg():
    g = KnowledgeGraph(CooccurrenceExtractor())
    g.add_document(CORPUS)
    g.detect_communities()
    return g


def test_normalise():
    assert normalise("The Python Software Foundation's") == "python software foundation"


def test_candidate_entities_handles_connectors_and_accents():
    ents = candidate_entities("FastAPI was created by Sebastián Ramírez at the Bank of India.")
    assert ents == ["FastAPI", "Sebastián Ramírez", "Bank of India"]
    assert "Centrum Wiskunde & Informatica" in candidate_entities("He worked at Centrum Wiskunde & Informatica today.")


def test_graph_built_and_deduplicated(kg):
    stats = kg.stats()
    assert stats["entities"] > 15 and stats["relations"] > 20 and stats["communities"] >= 2
    assert "python" in kg.g and kg.g.nodes["python"]["mentions"] >= 3


def test_multi_hop_path_across_paragraphs(kg):
    path = [str(f) for f in kg.path("Linus Torvalds", "Satya Nadella")]
    assert len(path) == 4 and "GitHub" in " ".join(path)


def test_no_path_returns_empty(kg):
    assert kg.path("Guido van Rossum", "Satya Nadella") == []
    assert kg.path("Nobody", "Microsoft") == []


def test_match_entities_prefers_longest(kg):
    assert kg.match_entities("What did the Python Software Foundation do for Python?")[0] == "python software foundation"


def test_local_answer_offline_lists_path_first(kg):
    ans = GraphQA(kg).local("How is Linus Torvalds connected to Satya Nadella?")
    assert ans.entities == ["Linus Torvalds", "Satya Nadella"]
    assert ans.facts[0] == "Linus Torvalds --related_to--> Git"
    assert ans.sources


def test_local_unknown_entities(kg):
    assert "No known entities" in GraphQA(kg).local("what about bananas?").answer


def test_communities_group_related_entities(kg):
    def community_of(name):
        return next(i for i, c in enumerate(kg.communities) if normalise(name) in c)

    assert community_of("Linus Torvalds") == community_of("Linux")
    assert community_of("LangChain") == community_of("Harrison Chase")
    assert community_of("Kubernetes") == community_of("Google")
    assert community_of("FastAPI") != community_of("Kubernetes")


def test_and_splits_entities():
    assert candidate_entities("FastAPI is built on Starlette and Pydantic.") == ["FastAPI", "Starlette", "Pydantic"]


def test_llm_extractor_typed_relations_and_llm_answer():
    llm = FakeLLM()
    g = KnowledgeGraph(LLMExtractor(llm))
    g.add_document("Ada Lovelace worked with Charles Babbage on his engine.")
    assert g.g.edges["ada lovelace", "charles babbage", 0]["relation"] == "worked_with"
    assert g.g.nodes["ada lovelace"]["types"]["PERSON"] == 1
    ans = GraphQA(g, llm).local("What did Ada Lovelace's collaborator design?")
    assert ans.answer.startswith("ANSWER")
    assert "Charles Babbage --designed--> Analytical Engine" in llm.calls[0]  # 2-hop fact reached the LLM


def test_repeated_fact_increases_weight():
    g = KnowledgeGraph(LLMExtractor(FakeLLM()))
    g.add_document("Ada fact one.")
    g.add_document("Ada fact again.")
    assert g.g.edges["ada lovelace", "charles babbage", 0]["weight"] == 2
    assert g.g.number_of_edges() == 2


def test_global_offline_themes(kg):
    ans = GraphQA(kg).global_("What are the main themes?")
    assert ans.answer.startswith("Theme 1:")


def test_export_json(kg, tmp_path):
    kg.to_json(tmp_path / "g.json")
    assert '"relation": "related_to"' in (tmp_path / "g.json").read_text()


def test_api_flow():
    from graphrag.api import app

    c = TestClient(app)
    assert c.post("/ingest", json={"text": CORPUS}).json()["entities"] > 15
    assert len(c.get("/path", params={"a": "Linus Torvalds", "b": "Satya Nadella"}).json()) == 4
    assert c.get("/path", params={"a": "Guido van Rossum", "b": "Satya Nadella"}).status_code == 404
    body = c.post("/query", json={"question": "Who created Linux?"}).json()
    assert "Linus Torvalds" in body["answer"]
