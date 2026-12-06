"""Entity and relation extraction.

* LLMExtractor: typed triples (subject, relation, object) via structured output.
* CooccurrenceExtractor: offline baseline that links capitalised entities appearing in the
  same sentence. Weaker, but needs no API key, so the whole pipeline runs anywhere.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


class Triple(BaseModel):
    subject: str
    subject_type: str = Field(description="PERSON, ORG, PLACE, PRODUCT, TECH, EVENT or CONCEPT")
    relation: str = Field(description="short snake_case verb phrase, e.g. founded, works_at, located_in")
    object: str
    object_type: str


class Extraction(BaseModel):
    triples: list[Triple] = Field(default_factory=list)


class Extractor(Protocol):
    def extract(self, text: str) -> list[Triple]: ...


PROMPT = """Extract a knowledge graph from the text.
Return factual (subject, relation, object) triples that are explicitly stated.
Use the most complete name for each entity (e.g. "Ada Lovelace", not "she" or "Lovelace").
Relations are short snake_case verbs. Do not invent facts."""


class LLMExtractor:
    def __init__(self, llm: Any) -> None:
        self._llm = llm.with_structured_output(Extraction)

    def extract(self, text: str) -> list[Triple]:
        return self._llm.invoke([SystemMessage(PROMPT), HumanMessage(text)]).triples


_SENT_RE = re.compile(r"(?<=[.!?])\s+")
# Runs of capitalised words, allowing connectors like "of", "van", "&" inside ("Bank of India").
# "and" is excluded on purpose: "Starlette and Pydantic" is two entities.
_ENT_RE = re.compile(r"\b[A-Z][\w&.-]*(?:\s+(?:of|de|the|van|von|da|del|&)?\s*[A-Z][\w&.-]*)*")
_STOP = {"The", "A", "An", "In", "On", "It", "He", "She", "They", "This", "That", "After", "Before",
         "During", "When", "While", "Its", "His", "Her", "Their", "Today", "Later", "Since", "Both", "Also"}


def candidate_entities(sentence: str) -> list[str]:
    out = []
    for m in _ENT_RE.finditer(sentence):
        words = m.group(0).split()
        while words and words[0] in _STOP:
            words = words[1:]
        name = " ".join(words).strip(" .")
        if len(name) > 1 and name not in out:
            out.append(name)
    return out


class CooccurrenceExtractor:
    def extract(self, text: str) -> list[Triple]:
        triples = []
        for sentence in _SENT_RE.split(text):
            for a, b in combinations(candidate_entities(sentence), 2):
                triples.append(Triple(subject=a, subject_type="ENTITY", relation="related_to", object=b, object_type="ENTITY"))
        return triples
