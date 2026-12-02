"""Load local text documents and split them into chunks.

Documents are DATA. This module only reads bytes and decodes text: it never
imports, evaluates, executes or follows anything found inside a document.
It contains no security policy (who may read what, what looks malicious);
that lives in access.py and pipeline.py.
"""

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".md"}
MIN_CHUNK_SIZE = 50


@dataclass(frozen=True)
class Chunk:
    doc_id: str  # stable id of the source document
    doc_name: str  # path relative to the documents folder, for display/citation
    chunk_id: str  # "<doc_id>:<index>", unique across the whole corpus
    index: int  # position of the chunk inside its document
    text: str
    # True when the scanner found a WEAK injection signal (REVIEW) but kept the
    # chunk. Requests that use a flagged chunk are never offered tools.
    suspicious: bool = False


@dataclass
class IngestResult:
    chunks: list[Chunk] = field(default_factory=list)
    # relative path -> short reason code. Never contains document content.
    skipped: dict[str, str] = field(default_factory=dict)


def make_doc_id(relative_path: str) -> str:
    """Deterministic id, so access rules and later citations survive restarts."""
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:12]


def _split_long(paragraph: str, size: int) -> list[str]:
    """Cut a paragraph longer than `size` into pieces, preferring spaces."""
    pieces: list[str] = []
    while len(paragraph) > size:
        cut = paragraph.rfind(" ", 0, size + 1)
        if cut <= 0:
            cut = size  # no space to break on: hard cut
        pieces.append(paragraph[:cut].strip())
        paragraph = paragraph[cut:].strip()
    if paragraph:
        pieces.append(paragraph)
    return pieces


def chunk_text(text: str, size: int) -> list[str]:
    """Pack paragraphs into chunks of at most `size` characters (no overlap)."""
    if size < MIN_CHUNK_SIZE:
        raise ValueError(f"chunk size must be at least {MIN_CHUNK_SIZE}")
    chunks: list[str] = []
    current = ""
    for paragraph in (p.strip() for p in re.split(r"\n\s*\n", text)):
        for piece in _split_long(paragraph, size) if paragraph else []:
            if current and len(current) + 2 + len(piece) <= size:
                current = f"{current}\n\n{piece}"
            else:
                if current:
                    chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks


def _read_document(path: Path, max_bytes: int) -> tuple[str | None, str | None]:
    """Return (text, None) or (None, reason). Never raises for bad files."""
    try:
        with path.open("rb") as handle:
            data = handle.read(max_bytes + 1)  # never read more than the cap
    except OSError:
        return None, "unreadable"
    if len(data) > max_bytes:
        return None, "too_large"
    try:
        text = data.decode("utf-8-sig")  # strict: malformed bytes are rejected
    except UnicodeDecodeError:
        return None, "not_utf8"
    if "\x00" in text:
        return None, "binary_content"
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return None, "empty"
    return text, None


def load_documents(root: Path, *, chunk_size: int, max_doc_bytes: int) -> IngestResult:
    """Read every .txt/.md file under `root` into chunks.

    A missing folder, an empty folder and unreadable files all produce an
    empty or partial result, never an exception.
    """
    result = IngestResult()
    if not root.is_dir():
        logger.warning("Documents folder not found; the index will be empty")
        return result

    resolved_root = root.resolve()
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        relative = path.relative_to(root).as_posix()
        # Symlinks could point at files outside the folder (for example
        # /etc/passwd). Skip them, and double-check the resolved location.
        if path.is_symlink() or not path.resolve().is_relative_to(resolved_root):
            result.skipped[relative] = "symlink_or_outside_root"
            continue
        if not path.is_file():
            continue
        text, reason = _read_document(path, max_doc_bytes)
        if text is None:
            result.skipped[relative] = reason or "unreadable"
            continue

        doc_id = make_doc_id(relative)
        for index, piece in enumerate(chunk_text(text, chunk_size)):
            result.chunks.append(Chunk(doc_id, relative, f"{doc_id}:{index}", index, piece))

    for name, reason in result.skipped.items():
        logger.warning("Skipped document %s (%s)", name, reason)
    return result
