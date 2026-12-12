"""Redacts sensitive data before a ticket is logged or sent to an external LLM."""
from __future__ import annotations

import re

_PATTERNS = [
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?91[ -]?)?[6-9]\d{9}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("OTP", re.compile(r"\b(?:otp|cvv|pin|code)\D{0,12}(\d{3,6})\b", re.I)),
]


def redact(text: str) -> tuple[str, list[str]]:
    """Returns the redacted text and the list of entity types that were found."""
    found = []
    for label, pattern in _PATTERNS:
        if label == "OTP":
            def repl(m):
                return m.group(0).replace(m.group(1), "[OTP]")
            new = pattern.sub(repl, text)
        else:
            new = pattern.sub(f"[{label}]", text)
        if new != text:
            found.append(label)
            text = new
    return text, found
