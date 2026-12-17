"""Structured pipeline logging with traceback capture (quick/260623-irw Task 1)."""

from __future__ import annotations


import re


import traceback as tb


# Env-var-looking strings to redact from log output (T-irw-02).
# Matches KEY=VALUE where KEY is all caps + digits + underscores
# and VALUE is a plausible secret token.
_ENV_VAR_REDACT_RX = re.compile(r"([A-Z][A-Z0-9_]*)=([a-zA-Z0-9+/_\-]{8,})")


# Credential-marker patterns (Tier-A item 5). huggingface_hub / openai
# exceptions embed `Authorization: Bearer <token>`, lowercase `token=...`,
# and credentialed URLs in their repr — none of which the KEY=VALUE rule
# above catches. Each anchors on an explicit credential marker so normal
# log text is left untouched.
_CREDENTIAL_REDACT_RXS = (
    # `Bearer <token>` (Authorization header values). Stop at quote so a JSON
    # `"Bearer hf_..."` value doesn't swallow the closing `"}` (over-redaction).
    re.compile(r'(?i)(bearer)\s+[^\s"\']+'),
    # `token=...`, `api_key: ...`, `authorization=...`, `x-api-key: ...` etc.
    re.compile(r"(?i)\b(token|api[-_]?key|x-api-key|authorization)(\s*[=:]\s*)\S+"),
    # JSON-quoted (double): `"token":"secret"`, `"x-api-key": "secret"` — the
    # key's closing quote sits between the marker and the colon, so the
    # `[=:]`-anchored rule above misses it. huggingface_hub / requests exception
    # reprs embed exactly this shape (JSON headers), a live token-leak path.
    re.compile(r'(?i)("(?:token|api[-_]?key|x-api-key|authorization)"\s*:\s*")[^"]+'),
    # URL userinfo: `://user:secret@host`.
    re.compile(r"(://[^/@\s:]+:)[^/@\s]+(@)"),
    # Python-repr single-quoted: `'token': 'hf_...'`, `'authorization':'Bearer ..'`,
    # `'x-api-key':'sk-...'`. `requests`/`huggingface_hub` exception reprs render
    # header dicts via `repr(dict)`, which uses single quotes — the double-quote
    # rule above never matches them. Same leak shape, single-quote delimiter.
    re.compile(r"(?i)('(?:token|api[-_]?key|x-api-key|authorization)'\s*:\s*')[^']+"),
)


def format_pipeline_abort_traceback(exc: BaseException) -> str:
    """Format the full traceback chain for a PipelineAbort, redacting env-var-like strings."""
    lines = tb.format_exception(type(exc), exc, getattr(exc, "__traceback__", None))
    raw = "".join(lines)
    return _redact_env_vars(raw)


def _redact_env_vars(text: str) -> str:
    text = _ENV_VAR_REDACT_RX.sub(r"\1=[REDACTED]", text)
    text = _CREDENTIAL_REDACT_RXS[0].sub(r"\1 [REDACTED]", text)
    text = _CREDENTIAL_REDACT_RXS[1].sub(r"\1\2[REDACTED]", text)
    text = _CREDENTIAL_REDACT_RXS[2].sub(
        r"\1[REDACTED]", text
    )  # JSON-quoted value (double)
    text = _CREDENTIAL_REDACT_RXS[3].sub(r"\1[REDACTED]\2", text)  # URL userinfo
    text = _CREDENTIAL_REDACT_RXS[4].sub(
        r"\1[REDACTED]", text
    )  # repr-quoted value (single)
    return text
