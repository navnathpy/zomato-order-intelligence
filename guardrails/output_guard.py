"""Output guardrail: PII masking (email, phone, card) and domain-allowlisted link filtering."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "help.zomato.com",
}

EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
# Match 16-digit card numbers (contiguous or grouped 4-4-4-4 with spaces/hyphens) BEFORE phone numbers
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)")
# Match 10-digit mobile numbers (optional +91 prefix)
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?\d{10}(?!\d)")
URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)


def _filter_url(match: re.Match[str], removed_links: list[str]) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in ".,!?;:":
        trailing = raw[-1] + trailing
        raw = raw[:-1]

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host in ALLOWED_DOMAINS:
        return raw + trailing
    removed_links.append(raw)
    return "[REMOVED_LINK]" + trailing


def sanitize_output(text: str) -> dict[str, Any]:
    """Mask PII and strip non-allowlisted URLs from assistant responses."""
    emails_masked = len(EMAIL_RE.findall(text))
    out = EMAIL_RE.sub("[REDACTED_EMAIL]", text)

    cards_masked = len(CARD_RE.findall(out))
    out = CARD_RE.sub("[REDACTED_CARD]", out)

    phones_masked = len(PHONE_RE.findall(out))
    out = PHONE_RE.sub("[REDACTED_PHONE]", out)

    removed_links: list[str] = []
    out = URL_RE.sub(lambda m: _filter_url(m, removed_links), out)

    return {
        "sanitized_text": out,
        "emails_masked": emails_masked,
        "cards_masked": cards_masked,
        "phones_masked": phones_masked,
        "links_removed": len(removed_links),
        "modified": out != text,
    }