"""The tools the assistant may PROPOSE, with strict argument validation.

Only tools listed in TOOLS can ever be proposed or executed; any other name the
model invents is rejected. Each tool declares the permission it needs, a
function that validates and sanitizes its arguments, and the function that
carries it out. Nothing here runs until a human has approved the action
(see approvals.py and routes.py).
"""

import hashlib
import json
import os
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.pii import redact_pii
from app.validation import strip_images

MAX_TITLE_CHARS = 100
MAX_NOTE_CHARS = 4000

# Control characters other than tab, newline and carriage return.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SAFE_DIR_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")


class CreateNoteArgs(BaseModel):
    # Unknown fields are rejected, not ignored: the model cannot smuggle extras in.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS, description="Short single-line title.")
    content: str = Field(min_length=1, max_length=MAX_NOTE_CHARS, description="The note text.")

    @field_validator("title")
    @classmethod
    def title_is_one_clean_line(cls, value: str) -> str:
        if _CONTROL.search(value) or "\n" in value or "\r" in value or "\t" in value:
            raise ValueError("title must be a single line of plain text")
        return value

    @field_validator("content")
    @classmethod
    def content_has_no_control_characters(cls, value: str) -> str:
        if _CONTROL.search(value):
            raise ValueError("content contains control characters")
        return value


def _prepare_note(raw: object) -> CreateNoteArgs:
    """Validate the model's arguments, then sanitize them like any other output.

    The result is exactly what the approver will see and what will be written.
    Raises pydantic.ValidationError for anything malformed.
    """
    args = CreateNoteArgs.model_validate(raw)
    return CreateNoteArgs(
        title=redact_pii(strip_images(args.title)),
        content=redact_pii(strip_images(args.content)),
    )


def _summarize_note(args: BaseModel) -> str:
    note = CreateNoteArgs.model_validate(args.model_dump())
    return f'Save a note titled "{note.title}" ({len(note.content)} characters)'


def _user_dir_name(user_id: str) -> str:
    """A folder name that cannot escape the notes folder, whatever the user id looks like."""
    if _SAFE_DIR_NAME.fullmatch(user_id):
        return user_id
    return "u-" + hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]


def _execute_note(user_id: str, args: BaseModel, notes_dir: Path) -> str:
    """Write the note as <notes_dir>/<user>/<random id>.md and return its id.

    The file name is random and never derived from the model's text, so the
    title cannot influence the path. The write is atomic: a failure leaves
    no partial file behind.
    """
    note = CreateNoteArgs.model_validate(args.model_dump())
    root = notes_dir.resolve()
    folder = root / _user_dir_name(user_id)
    folder.mkdir(parents=True, exist_ok=True)

    note_id = secrets.token_hex(8)
    target = folder / f"{note_id}.md"
    if not target.resolve().is_relative_to(root):
        raise ValueError("note path escaped the notes folder")

    temp = folder / f".{note_id}.tmp"
    try:
        with open(temp, "x", encoding="utf-8") as handle:
            handle.write(f"# {note.title}\n\n{note.content}\n")
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return note_id


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str  # shown to the model
    permission: str  # the grant the REQUESTING user needs
    args_model: type[BaseModel]
    prepare: Callable[[object], BaseModel]  # validate + sanitize (raises on bad input)
    summarize: Callable[[BaseModel], str]  # one line shown to humans
    execute: Callable[[str, BaseModel, Path], str]  # (user id, args, notes dir) -> result


TOOLS: dict[str, ToolSpec] = {
    "create_note": ToolSpec(
        name="create_note",
        description=(
            "Save a short note for the user. Call this only when the user's question "
            "explicitly asks to save a note. The note is NOT saved until a human approves it."
        ),
        permission="notes.create",
        args_model=CreateNoteArgs,
        prepare=_prepare_note,
        summarize=_summarize_note,
        execute=_execute_note,
    )
}


def tool_schema(spec: ToolSpec) -> dict[str, Any]:
    """The tool description sent to the model (OpenAI-compatible function format)."""
    parameters = spec.args_model.model_json_schema()
    parameters.pop("title", None)
    return {
        "type": "function",
        "function": {"name": spec.name, "description": spec.description, "parameters": parameters},
    }


def canonical_json(args: BaseModel) -> str:
    """Stable text form of validated arguments, so they can be hashed and compared."""
    return json.dumps(args.model_dump(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def arguments_hash(canonical: str) -> str:
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
