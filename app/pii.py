"""PII detection and redaction using Microsoft Presidio.

Presidio is pattern- and model-based, so it is *best effort*: it will miss some
PII (false negatives) and flag some harmless text (false positives).
"""

import logging
from functools import lru_cache

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

from app import telemetry
from app.config import get_settings

# Only look for these entity types. Fewer types means fewer false positives.
ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "PERSON",
    "CREDIT_CARD",
    "US_SSN",
    "IP_ADDRESS",
    "IBAN_CODE",
]

# Detections scoring below this confidence are ignored.
SCORE_THRESHOLD = 0.4

# At DEBUG level Presidio logs the raw text it analyzes (including the PII).
# Keep its loggers at WARNING so enabling debug logging can never leak PII.
for _name in ("presidio-analyzer", "presidio-anonymizer"):
    logging.getLogger(_name).setLevel(logging.WARNING)


@lru_cache(maxsize=1)
def _engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    """Build the engines once; loading the spaCy model is slow."""
    nlp_engine = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": get_settings().spacy_model}],
        }
    ).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    return analyzer, AnonymizerEngine()


def warm_up() -> None:
    """Load the models at startup so a bad setup fails fast, not on request #1."""
    _engines()


def redact_pii(text: str) -> str:
    """Replace detected PII with placeholders like <EMAIL_ADDRESS>."""
    analyzer, anonymizer = _engines()
    findings = analyzer.analyze(
        text=text,
        language="en",
        entities=ENTITIES,
        score_threshold=SCORE_THRESHOLD,
    )
    telemetry.pii_detected([f.entity_type for f in findings])  # entity TYPES only, never the text
    # Presidio's default operator replaces each finding with "<ENTITY_TYPE>".
    return anonymizer.anonymize(text=text, analyzer_results=findings).text
