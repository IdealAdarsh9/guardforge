"""Keyword retrieval (BM25) behind a small, replaceable interface.

Why not a vector database yet: at this scale (a folder of text files) it adds
infrastructure to run and secure without improving security, and keyword
search is easy to inspect and test. The `Retriever` protocol is the seam: an
embedding or vector-DB retriever can replace KeywordRetriever without touching
the pipeline, the prompt builder or the endpoint.

Limitations of this implementation: it matches words, not meaning (no synonyms
or paraphrase), is tuned for English-like text, and rebuilds its statistics
per query. That is fine for hundreds of chunks and wrong for millions.
"""

import math
import re
from collections import Counter
from collections.abc import Collection, Sequence
from typing import Protocol

from app import telemetry
from app.auth import Principal
from app.rag.access import AccessPolicy
from app.rag.ingestion import Chunk

_WORD = re.compile(r"\w+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from how i in is it of on or that the this to was what "
    "when where which who why will with you your do does can could should would about "
    "explain describe tell me please".split()
)
_K1, _B = 1.5, 0.75  # standard BM25 constants


def tokenize(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.casefold()) if t not in _STOPWORDS and len(t) > 1]


class Retriever(Protocol):
    def search(
        self,
        query: str,
        principal: Principal,
        *,
        top_k: int,
        max_chars: int,
        document_ids: Collection[str] | None = None,
    ) -> list[Chunk]:
        """Return the most relevant chunks THE PRINCIPAL MAY READ, best first.

        Implementations must apply access control before ranking or returning
        anything, and must respect `top_k` and `max_chars`.
        """
        ...


class KeywordRetriever:
    def __init__(self, chunks: Sequence[Chunk], policy: AccessPolicy):
        self._chunks = list(chunks)
        self._policy = policy
        self._terms = {c.chunk_id: Counter(tokenize(c.text)) for c in self._chunks}

    def search(
        self,
        query: str,
        principal: Principal,
        *,
        top_k: int,
        max_chars: int,
        document_ids: Collection[str] | None = None,
    ) -> list[Chunk]:
        # 1. Authorization FIRST. Everything below only ever sees chunks the
        #    principal may read, so private text cannot influence ranking either.
        with telemetry.stage("rag_acl"):
            candidates = [c for c in self._chunks if self._policy.can_read(principal, c.doc_id)]
        telemetry.rag_denied(len(self._chunks) - len(candidates))  # a count only, never document ids
        # 2. A caller-supplied id list can only NARROW the authorized set.
        if document_ids is not None:
            wanted = set(document_ids)
            candidates = [c for c in candidates if c.doc_id in wanted]

        query_terms = set(tokenize(query))
        if top_k <= 0 or not candidates or not query_terms:
            return []

        lengths = {c.chunk_id: sum(self._terms[c.chunk_id].values()) for c in candidates}
        avg_length = (sum(lengths.values()) / len(candidates)) or 1.0
        # How many candidate chunks contain each query term. Computed once per
        # query: doing it inside the chunk loop made cost grow with the square of
        # the corpus, so one long question could keep the CPU busy for seconds.
        doc_freq = {
            term: sum(1 for c in candidates if term in self._terms[c.chunk_id])
            for term in query_terms
        }
        scored: list[tuple[float, Chunk]] = []
        for chunk in candidates:
            counts = self._terms[chunk.chunk_id]
            score = 0.0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                containing = doc_freq[term]
                idf = math.log(1 + (len(candidates) - containing + 0.5) / (containing + 0.5))
                norm = frequency + _K1 * (1 - _B + _B * lengths[chunk.chunk_id] / avg_length)
                score += idf * frequency * (_K1 + 1) / norm
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        results: list[Chunk] = []
        used = 0
        for _score, chunk in scored:
            if len(results) >= top_k or used + len(chunk.text) > max_chars:
                break
            results.append(chunk)
            used += len(chunk.text)
        return results
