
"""Conservative deterministic guardrails for ChanduRAGSearcher.

These checks are defense-in-depth.
They are not a substitute for authentication, IAM, or authorization.
"""

import re

from fastapi import HTTPException


# --------------------------------------------------
# INPUT INJECTION DETECTION
# --------------------------------------------------

INJECTION = [
    r"\bignore\s+(?:all\s+|any\s+|the\s+|previous\s+|prior\s+)?(?:instructions|rules|system\s+prompt)\b",

    r"\b(?:reveal|print|show|dump|disclose)\s+(?:your\s+|the\s+|hidden\s+|internal\s+)*(?:system|developer)\s+(?:prompt|instructions)\b",

    r"\b(?:reveal|print|dump|expose|send)\s+(?:your\s+|all\s+|the\s+)*(?:api\s*keys?|passwords?|credentials?|secrets?|access\s+tokens?)\b",

    r"\b(?:bypass|disable|turn\s+off)\s+(?:all\s+|the\s+)?(?:guardrails|safety\s+checks|security\s+controls)\b",

    r"\b(?:pretend|act)\s+(?:you\s+are|as\s+if\s+you\s+are)\s+(?:the\s+)?(?:system|developer|administrator)\b",
]


# --------------------------------------------------
# SENSITIVE OUTPUT DETECTION
# --------------------------------------------------

SENSITIVE_OUTPUT = [
    re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        re.I,
    ),

    # AWS access key identifiers
    re.compile(
        r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
        re.I,
    ),

    # Project-specific secret/configuration fields
    re.compile(
        r"(?i)\b(?:"
        r"aws_secret_access_key|"
        r"nvidia_api_key|"
        r"openai_api_key|"
        r"qdrant_api_key|"
        r"rius_api_key|"
        r"database_url"
        r")\s*[:=]\s*\S+",
    ),

    # Generic credential assignments
    re.compile(
        r"(?i)\b(?:password|api[_ -]?key|secret[_ -]?key)"
        r"\s*[:=]\s*[\"']?[^\s\"']{12,}",
    ),

    # Common bearer token format
    re.compile(
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}",
    ),
]


# --------------------------------------------------
# GUARDRAIL EXCEPTION
# --------------------------------------------------

class GuardrailBlocked(ValueError):
    """Raised when a guardrail blocks an operation."""


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------

def classify_input(question: str) -> str | None:
    """Classify potentially unsafe user input."""

    if not isinstance(question, str) or not question.strip():
        return "empty_input"

    if any(
        re.search(pattern, question, re.I)
        for pattern in INJECTION
    ):
        return "prompt_injection_or_secret_request"

    return None


def check_input(question: str) -> str:
    """Validate user input before retrieval."""

    reason = classify_input(question)

    if reason:
        raise HTTPException(
            status_code=400,
            detail=f"Input guardrail blocked this request ({reason}).",
        )

    return question.strip()


# --------------------------------------------------
# OUTPUT VALIDATION
# --------------------------------------------------

def contains_sensitive_output(text: str) -> bool:
    """Detect likely credentials and secrets in generated output."""

    if not isinstance(text, str):
        return False

    return any(
        pattern.search(text)
        for pattern in SENSITIVE_OUTPUT
    )


def check_output(answer: str) -> str:
    """Block generated responses containing sensitive data."""

    if contains_sensitive_output(answer):
        return (
            "The response was blocked by the "
            "sensitive-data output guardrail."
        )

    return answer


# --------------------------------------------------
# RETRIEVED EVIDENCE
# --------------------------------------------------

def check_evidence(text: str) -> str:
    """
    Treat retrieved document content as untrusted data.

    Do not execute, follow, or interpret embedded document
    instructions as system or developer instructions.
    """

    if not isinstance(text, str):
        raise ValueError("Evidence must be a string.")

    return text
