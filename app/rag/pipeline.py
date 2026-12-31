"""Ties ingestion, quarantine, access control and retrieval together.

The independent (non-LLM) defenses against malicious documents live here:

1. Quarantine at index time: chunks that match known injection patterns are
   never indexed, so they can never be retrieved or shown to the model.
2. Authorization at retrieval time, enforced by the retriever AND checked again
   in RagPipeline.retrieve, so a buggy or replaced retriever cannot leak a
   private chunk.
3. Hard limits (top_k, total characters) enforced here, not trusted to the
   retriever.

Prompt wording (prompt.py) is an additional layer, not a replacement for these.
"""

import logging
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path

from app import telemetry
from app.auth import Principal
from app.guardrails import Decision, scan_untrusted_text
from app.rag.access import AccessPolicy, load_access_manifest
from app.rag.ingestion import Chunk, load_documents, make_doc_id
from app.rag.retrieval import KeywordRetriever, Retriever

logger = logging.getLogger(__name__)

# Each chunk is scanned together with this much text from its neighbours, so an
# injection phrase split across a chunk boundary is still seen.
_SCAN_MARGIN_CHARS = 200
ACL_MANIFEST_NAME = "acl.json"


@dataclass(frozen=True)
class RagPipeline:
    retriever: Retriever
    policy: AccessPolicy

    def retrieve(
        self,
        question: str,
        principal: Principal,
        *,
        top_k: int,
        max_chars: int,
        document_ids: Collection[str] | None = None,
    ) -> list[Chunk]:
        found = self.retriever.search(
            question, principal, top_k=top_k, max_chars=max_chars, document_ids=document_ids
        )
        accepted: list[Chunk] = []
        used = 0
        for chunk in found:
            if not self.policy.can_read(principal, chunk.doc_id):
                # A retriever returned something the caller may not read.
                # Drop it and make noise: this is a bug that needs fixing.
                logger.error("Retriever returned an unauthorized chunk: %s", chunk.chunk_id)
                continue
            if document_ids is not None and chunk.doc_id not in set(document_ids):
                continue
            if len(accepted) >= top_k or used + len(chunk.text) > max_chars:
                break
            accepted.append(chunk)
            used += len(chunk.text)
        return accepted


def empty_pipeline() -> RagPipeline:
    """Fail-closed fallback: retrieves nothing, so every question gets 'no information'."""
    policy = AccessPolicy({})
    return RagPipeline(retriever=KeywordRetriever([], policy), policy=policy)


def quarantine_suspicious_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Return only the chunks that do not match a BLOCK-level injection rule."""
    by_document: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_document[chunk.doc_id].append(chunk)

    kept: list[Chunk] = []
    for doc_chunks in by_document.values():
        for position, chunk in enumerate(doc_chunks):
            before = doc_chunks[position - 1].text[-_SCAN_MARGIN_CHARS:] if position else ""
            after = (
                doc_chunks[position + 1].text[:_SCAN_MARGIN_CHARS]
                if position + 1 < len(doc_chunks)
                else ""
            )
            verdict = scan_untrusted_text(f"{before}\n{chunk.text}\n{after}")
            if verdict.decision is Decision.BLOCK:
                logger.warning(
                    "Quarantined chunk %s of %s (rules: %s)",
                    chunk.chunk_id,
                    chunk.doc_name,
                    ",".join(verdict.rule_ids),
                )
                telemetry.injection_detected("rag_document")
                continue
            if verdict.decision is Decision.REVIEW:
                logger.warning(
                    "Suspicious but kept chunk %s of %s (rules: %s)",
                    chunk.chunk_id,
                    chunk.doc_name,
                    ",".join(verdict.rule_ids),
                )
                telemetry.injection_detected("rag_document")
                # Keep it for answering, but remember it was suspicious so the
                # /chat flow never offers tools for a request that uses it.
                chunk = replace(chunk, suspicious=True)
            kept.append(chunk)
    return kept


def build_pipeline(docs_dir: str | Path, *, chunk_size: int, max_doc_bytes: int) -> RagPipeline:
    """Load documents, quarantine suspicious chunks, apply the access manifest."""
    root = Path(docs_dir)
    ingested = load_documents(root, chunk_size=chunk_size, max_doc_bytes=max_doc_bytes)

    manifest = load_access_manifest(root / ACL_MANIFEST_NAME)
    policy = AccessPolicy({make_doc_id(name): access for name, access in manifest.items()})

    names = {chunk.doc_name for chunk in ingested.chunks}
    for name in sorted(names - manifest.keys()):
        logger.warning("Document %s is not in %s: nobody can read it", name, ACL_MANIFEST_NAME)

    chunks = quarantine_suspicious_chunks(ingested.chunks)
    logger.info(
        "Index ready: %d documents, %d chunks indexed, %d quarantined, %d files skipped",
        len(names),
        len(chunks),
        len(ingested.chunks) - len(chunks),
        len(ingested.skipped),
    )
    return RagPipeline(retriever=KeywordRetriever(chunks, policy), policy=policy)
