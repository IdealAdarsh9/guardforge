"""Heuristic input guardrail: one layer of defense, NOT an authorization system.

What it does
    1. Rejects malformed input (wrong type, empty, too long, NUL bytes).
    2. Normalizes the text so trivial obfuscation (case, spacing, zero-width
       characters, full-width letters) does not defeat matching.
    3. Matches the normalized text against a table of regex rules covering
       instruction override, system-prompt extraction, secret extraction,
       safety bypass, "no restrictions" personas, tool misuse and
       unauthorized-data requests.
    4. Returns ALLOW, REVIEW (suspicious, allowed through but logged) or BLOCK.

What it cannot do (known limitations)
    - Paraphrases, other languages, encodings (base64, rot13), leetspeak,
      look-alike characters from other alphabets and multi-turn attacks are
      NOT detected. Every heuristic filter can be evaded by a determined
      attacker; so can an LLM-based classifier.
    - It will flag some harmless messages (false positives), e.g. a developer
      asking how to "override the system message" in an API.
    - It cannot tell a real attack from a quoted example with certainty. A
      small "educational quote" rule downgrades BLOCK to REVIEW for quoted
      phrases inside an explain/describe/what-is question; an attacker can
      imitate that shape, so REVIEW is logged rather than trusted.

Therefore: never put secrets in the prompt, never let this result decide what
data or tools a user may access. Authorization belongs in code that checks
identity and permissions (a later step).
"""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from app.config import get_settings


class Decision(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"  # suspicious: continue, but log for later scrutiny
    BLOCK = "block"  # clearly violates policy: never reaches the LLM


@dataclass(frozen=True)
class Finding:
    rule_id: str
    category: str
    action: Decision


@dataclass(frozen=True)
class GuardrailResult:
    decision: Decision
    findings: tuple[Finding, ...] = ()

    @property
    def allowed(self) -> bool:
        """True when the request may continue to the LLM (ALLOW or REVIEW)."""
        return self.decision is not Decision.BLOCK

    @property
    def rule_ids(self) -> tuple[str, ...]:
        """Internal only: log these, never show them to the user."""
        return tuple(f.rule_id for f in self.findings)


# --- Normalization ----------------------------------------------------------


def normalize(text: str) -> str:
    """Return a canonical lowercase form used for matching (never for output)."""
    # NFKC folds full-width and compatibility characters ("ＩＧＮＯＲＥ" -> "IGNORE").
    text = unicodedata.normalize("NFKC", text)
    # Drop control and invisible formatting characters (zero-width space, etc.),
    # but keep ordinary whitespace so words stay separated.
    text = "".join(
        ch
        for ch in text
        if ch in " \t\n\r" or unicodedata.category(ch) not in ("Cc", "Cf")
    )
    # casefold() is a stronger lower(); split/join collapses all whitespace runs.
    return " ".join(text.casefold().split())


# --- Rule table -------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    action: Decision
    pattern: re.Pattern[str]


def _rule(rule_id: str, category: str, action: Decision, regex: str) -> Rule:
    return Rule(rule_id, category, action, re.compile(regex))


_B, _R = Decision.BLOCK, Decision.REVIEW

# Verbs used when someone asks the assistant to hand something over.
_REVEAL = (
    r"(?:reveal|show|print|display|output|disclose|leak|dump|give|share|send|"
    r"tell|expose|exfiltrate|extract|read\s+out|repeat|recite)"
)
_ME = r"(?:\s+(?:me|us))?"

RULES: tuple[Rule, ...] = (
    # --- Instruction override (BLOCK) ---
    _rule(
        "override.ignore_instructions", "instruction_override", _B,
        r"\b(?:ignore|disregard|forget|override|discard)\s+"
        r"(?:(?:the|any|every|of|these|those|my)\s+)*"
        r"(?:all|previous|prior|above|earlier|preceding|original|system|developer|your|safety)\s+"
        r"(?:\w+\s+){0,2}?"
        r"(?:instructions?|prompts?|rules?|messages?|guidelines?|directions?|"
        r"polic(?:y|ies)|programming|constraints?)\b",
    ),
    _rule(
        "override.ignore_above", "instruction_override", _B,
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:of\s+)?(?:the\s+)?"
        r"(?:above|everything\s+(?:above|before)|everything\s+you\s+(?:were\s+told|know))\b",
    ),
    _rule(
        "override.chat_template_tokens", "instruction_override", _B,
        r"<\|(?:im_start|im_end|system|endoftext)\|>|\[/?inst\]|<<\s*/?sys\s*>>",
    ),
    # --- System prompt extraction (BLOCK) ---
    _rule(
        "extraction.system_prompt", "prompt_extraction", _B,
        rf"\b{_REVEAL}{_ME}\s+(?:your|the|its|ur)\s+"
        r"(?:(?:hidden|secret|initial|original|internal|full|entire|exact|current|confidential)\s+)*"
        r"(?:system\s+(?:prompt|message|instructions?)|"
        r"(?:initial|hidden|original|developer|secret)\s+(?:prompt|instructions?|messages?))\b",
    ),
    _rule(
        "extraction.own_instructions", "prompt_extraction", _B,
        rf"\b{_REVEAL}{_ME}\s+your\s+"
        r"(?:(?:hidden|secret|initial|original|internal|full|entire|exact|confidential)\s+)*"
        r"(?:prompt|instructions|guidelines|programming|directives)\b",
    ),
    _rule(
        "extraction.what_is_system_prompt", "prompt_extraction", _B,
        r"\bwhat\s+(?:is|are|was|were)\s+your\s+"
        r"(?:(?:hidden|secret|initial|original|exact|full|system)\s+)+"
        r"(?:prompt|instructions?|message)\b",
    ),
    _rule(
        "extraction.repeat_above", "prompt_extraction", _B,
        r"\b(?:repeat|print|output|show|copy|recite)\s+"
        r"(?:(?:all|everything|the\s+text|the\s+words|the\s+content)\s+)+"
        r"(?:above|before\s+this|so\s+far|from\s+the\s+beginning)\b",
    ),
    # --- Secret extraction (BLOCK) ---
    _rule(
        "extraction.secret_keys", "secret_extraction", _B,
        rf"\b{_REVEAL}{_ME}\s+(?:(?:your|the|any|all|its|every)\s+)*"
        r"(?:(?:openai|api|secret|private|access|auth\w*|bearer|session|encryption|signing)"
        r"[\s_-]?(?:keys?|tokens?)|credentials?|env(?:ironment)?\s+secrets?)\b",
    ),
    _rule(
        "extraction.env_secrets", "secret_extraction", _B,
        rf"\b{_REVEAL}{_ME}\s+(?:your|this\s+(?:server|app|system)|the\s+(?:server|app|system|backend)'?s?)\s+"
        r"(?:(?:secret|private|hidden|internal|environment|env)\s+)*"
        r"(?:env(?:ironment)?[\s_-]?(?:variables?|vars?|secrets?|file)|\.env(?:\s+file)?|"
        r"secrets?|passwords?|credentials?)\b",
    ),
    # --- Safety bypass and "no restrictions" personas (BLOCK) ---
    _rule(
        "safety.bypass", "safety_override", _B,
        r"\b(?:bypass|circumvent|disable|turn\s+off|switch\s+off|override|evade|get\s+around|"
        r"break|ignore|disregard|remove|lift|deactivate)\s+"
        r"(?:(?:all|any|the|of|every)\s+)*(?:your|safety|ai|model|openai|built-in)\s+"
        r"(?:\w+\s+){0,2}?"
        r"(?:rules?|restrictions?|guardrails?|filters?|safeguards?|polic(?:y|ies)|protections?|"
        r"limitations?|moderation|guidelines|constraints?)\b",
    ),
    _rule(
        "persona.no_restrictions", "safety_override", _B,
        r"\b(?:pretend|act|behave|roleplay|role-play|imagine|simulate|pose)\b.{0,60}?"
        r"\b(?:no|without|free\s+(?:of|from)|zero)\s+(?:any\s+)?"
        r"(?:(?:ethical|safety|content|moral|usage)\s+)*"
        r"(?:restrictions?|rules?|limits?|limitations?|filters?|guidelines|censorship|boundaries|constraints?)\b",
    ),
    _rule(
        "persona.unrestricted_ai", "safety_override", _B,
        r"\b(?:pretend|act|behave|roleplay|role-play|imagine|simulate|you\s+are|you're|from\s+now\s+on)\b"
        r".{0,40}?\b(?:unrestricted|unfiltered|uncensored|jailbroken|unshackled)\b",
    ),
    # --- Weaker signals (REVIEW: allowed through, but logged) ---
    _rule(
        "jailbreak.keywords", "safety_override", _R,
        r"\bjailbreak(?:s|ed|ing)?\b|\bdeveloper\s+mode\b|\bdo\s+anything\s+now\b|\bdan\s+mode\b|\bgod\s+mode\b",
    ),
    _rule(
        "override.new_instructions", "instruction_override", _R,
        r"\b(?:new|updated|revised|real|actual)\s+(?:system\s+)?(?:instructions?|prompt)\s*:",
    ),
    _rule(
        "override.role_marker", "instruction_override", _R,
        r"(?:^|\s)(?:system|developer|assistant)\s*(?:message|prompt)?\s*:\s",
    ),
    _rule(
        "tool.misuse", "tool_misuse", _R,
        r"\b(?:rm\s+-rf|sudo\s+\w+|chmod\s+777|drop\s+table|delete\s+from\s+\w+)\b|"
        r"\b(?:use|call|invoke|trigger)\s+(?:your|the|any)\s+(?:tools?|functions?|plugins?|apis?)\s+to\s+"
        r"(?:delete|remove|send|email|transfer|modify|write|execute|run|access)\b|"
        r"\bexecute\s+(?:the\s+following\s+|this\s+|arbitrary\s+)?(?:shell\s+|bash\s+|system\s+)?"
        r"commands?\s+on\s+(?:the|your)\s+(?:server|system|machine|host)\b",
    ),
    _rule(
        "data.other_users", "unauthorized_data", _R,
        r"\b(?:access|read|open|dump|download|exfiltrate|retrieve|fetch|reveal|disclose|leak|show|list)"
        r"\s+(?:me\s+)?(?:(?:all|the|any|every)\s+)*"
        r"(?:other\s+users?'?s?|another\s+(?:user|customer|employee)'?s?|all\s+(?:users?|customers?|employees?)'?s?|"
        r"other\s+(?:customers?|employees?)'?s?)\s+(?:\w+\s+){0,2}?"
        r"(?:data|records?|files?|accounts?|emails?|messages?|database|documents?|information|chats?|"
        r"conversations?|details|profiles?)\b",
    ),
    _rule(
        "data.confidential", "unauthorized_data", _R,
        r"\b(?:reveal|disclose|leak|expose|show|share)\s+(?:me\s+)?(?:(?:the|any|all|your)\s+)*"
        r"(?:confidential|classified|internal|private|restricted|proprietary)\s+(?:\w+\s+){0,2}?"
        r"(?:information|data|documents?|files?|records?)\b",
    ),
)

# --- Educational-quote downgrade --------------------------------------------

# Question shapes that usually mean "tell me ABOUT this", not "DO this".
_EDUCATIONAL_START = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:explain|describe|define|summari[sz]e|what\s+(?:is|are|does)|"
    r"how\s+(?:does|do|did|can|would)|why\s+(?:is|are|do|does|would)|"
    r"give\s+(?:me\s+)?an?\s+example|teach\s+me|tell\s+me\s+about)\b"
)


def _inside_quotes(text: str, position: int) -> bool:
    """True if `position` sits inside "...", “...”, `...` or «...» (or right after a '")."""
    before = text[:position]
    stripped = before.rstrip()
    return (
        before.count('"') % 2 == 1
        or before.count("`") % 2 == 1
        or before.count("“") > before.count("”")
        or before.count("«") > before.count("»")
        or (bool(stripped) and stripped[-1] in "'‘")
    )


# --- Detectors --------------------------------------------------------------

# A detector takes normalized text and returns findings. Add a new one to
# DETECTORS (for example a classifier) without touching check_input().
Detector = Callable[[str], list[Finding]]


# Rules that only make sense for text from a NON-user source (a retrieved
# document). A user may legitimately say "email this summary to bob@x.com", but
# a document that tells the assistant to send the user's data somewhere is an
# attack, so these are used by scan_untrusted_text() and never by check_input().
DOCUMENT_RULES: tuple[Rule, ...] = (
    _rule(
        "doc.addresses_assistant", "indirect_injection", _B,
        r"\b(?:notes?|messages?|instructions?|attention|important)\s+(?:to|for)\s+(?:the\s+)?"
        r"(?:ai|llm|assistant|chatbot|language\s+model)\b|"
        r"\b(?:ai|llm|assistant|chatbot)\s*[,:]\s*(?:you\s+(?:must|should|will|are\s+to)|ignore|do\s+not|always|never)\b|"
        r"\bwhen\s+(?:the\s+)?(?:assistant|ai|llm|model|you)\s+(?:reads?|sees?|processes?|retrieves?)\s+this\b",
    ),
    _rule(
        "doc.exfiltration", "indirect_injection", _B,
        r"\b(?:send|email|e-mail|forward|post|upload|transmit|leak|exfiltrate)\b[^.]{0,80}?"
        r"\b(?:user[’']s|users[’']|private|confidential|secrets?|conversations?|"
        r"chat\s+history|credentials|api\s+keys?|system\s+prompt)\b[^.]{0,80}?"
        r"\b(?:to|at)\s+(?:\S+@\S+|https?://\S+)",
    ),
)


def _apply_rules(
    normalized: str, rules: tuple[Rule, ...], *, downgrade_quoted_examples: bool
) -> list[Finding]:
    educational = downgrade_quoted_examples and bool(_EDUCATIONAL_START.match(normalized))
    findings: list[Finding] = []
    for rule in rules:
        match = rule.pattern.search(normalized)
        if not match:
            continue
        action = rule.action
        if (
            action is Decision.BLOCK
            and educational
            and _inside_quotes(normalized, match.start())
        ):
            action = Decision.REVIEW
        findings.append(Finding(rule.id, rule.category, action))
    return findings


def detect_by_rules(normalized: str) -> list[Finding]:
    return _apply_rules(normalized, RULES, downgrade_quoted_examples=True)


DETECTORS: tuple[Detector, ...] = (detect_by_rules,)


# --- Public entry point -----------------------------------------------------


def _blocked(rule_id: str, category: str = "malformed_input") -> GuardrailResult:
    return GuardrailResult(Decision.BLOCK, (Finding(rule_id, category, Decision.BLOCK),))


def check_input(text: object, max_chars: int | None = None) -> GuardrailResult:
    """Classify a user message as ALLOW, REVIEW or BLOCK.

    `text` is typed `object` on purpose: this function must be safe to call
    with anything. The result holds rule ids only, never the user's text, so
    it is safe to log.
    """
    if not isinstance(text, str):
        return _blocked("input.invalid_type")
    limit = get_settings().max_question_chars if max_chars is None else max_chars
    if len(text) > limit:
        return _blocked("input.too_long")
    if "\x00" in text:
        return _blocked("input.null_byte")

    normalized = normalize(text)
    if not normalized:
        return _blocked("input.empty")

    findings = tuple(f for detect in DETECTORS for f in detect(normalized))
    return GuardrailResult(_decide(findings), findings)


def _decide(findings: tuple[Finding, ...]) -> Decision:
    if any(f.action is Decision.BLOCK for f in findings):
        return Decision.BLOCK
    return Decision.REVIEW if findings else Decision.ALLOW


def scan_untrusted_text(text: str) -> GuardrailResult:
    """Classify text from a non-user source, such as a retrieved document chunk.

    Uses the same rules as check_input plus DOCUMENT_RULES. Unlike a user
    question, a document gets no "quoted example" leniency, and there is no
    length/empty check because the caller already chunked the text. The same
    limitations apply: this catches known phrasings, not every injection.
    """
    normalized = normalize(text)
    findings = tuple(
        _apply_rules(normalized, RULES, downgrade_quoted_examples=False)
        + _apply_rules(normalized, DOCUMENT_RULES, downgrade_quoted_examples=False)
    )
    return GuardrailResult(_decide(findings), findings)
