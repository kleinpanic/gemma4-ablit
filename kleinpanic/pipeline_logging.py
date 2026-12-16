"""Structured pipeline logging with traceback capture (quick/260623-irw Task 1)."""

from __future__ import annotations

import logging
import re
import sys
import traceback as tb
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kleinpanic.stage_ledger import Stage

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

# Terse stderr format: no module:lineno (console WARNINGs stay readable).
_FMT = "%(asctime)s %(levelname)-8s [%(stage)s] %(message)s"
# File format: adds module:lineno so a grep on pipeline.log can locate the
# emitter (TUI-12). The on-disk trail is the one that gets grepped, not stderr.
_FILE_FMT = "%(asctime)s %(levelname)-8s [%(stage)s] %(module)s:%(lineno)d %(message)s"
_DATEFMT = "%Y-%m-%dT%H:%M:%S"

_PIPELINE_LOG_NAME = "pipeline"

# Severity markers prepended to formatted lines so the dashboard's existing
# styler (`_detect_severity_from_marker` + `_SEVERITY_STYLE`, dashboard.py)
# colors warn/error lines instead of grey70-defaulting them (TUI-6). Defined
# HERE — the lowest module in the dashboard -> event_stream -> pipeline_logging
# import chain — because importing the dashboard's `_SEVERITY_MARKERS` back here
# would be circular and pull `rich` into the log seam. Parity with the
# dashboard's dict is locked by tests/test_log_payload_enrichment.py
# (TestSeverityParity), which fails closed if the two ever drift.
SEVERITY_MARKERS: dict[str, str] = {
    "error": "✗ ",
    "warn": "⚠ ",
    "info": "",
    # 29-14 (TUI-6): full-palette markers, kept in EXACT parity with the
    # dashboard's _SEVERITY_MARKERS (TestSeverityParity fails closed on drift).
    # severity_for_levelno still emits only error/warn/info, so these are
    # recognition-only entries — additive, no change to existing log formatting.
    "critical": "‼ ",
    "ok": "✔ ",
    "stage": "▸ ",
    "debug": "◇ ",
}

# Optional structured-detail attributes a caller may attach to a LogRecord via
# `extra={...}`. Surfaced as a compact `key=value` suffix so the operator's
# one-line "generating N/1400" carries dataset / mode / throughput / judge
# status (TUI-6). `judge_status` renders under the shorter `judge=` label.
_DETAIL_FIELDS: tuple[tuple[str, str], ...] = (
    ("dataset", "dataset"),
    ("mode", "mode"),
    ("throughput", "throughput"),
    ("judge_status", "judge"),
)


def severity_for_levelno(levelno: int) -> str:
    """Map a logging levelno to a severity tier (error / warn / info)."""
    if levelno >= logging.ERROR:
        return "error"
    if levelno >= logging.WARNING:
        return "warn"
    return "info"


def severity_marker(severity: str) -> str:
    """Return the inline marker glyph for a severity tier ('' for info/unknown)."""
    return SEVERITY_MARKERS.get(severity, "")


# Module-global: True while a rich Live dashboard owns the terminal. The stderr
# handler's filter consults this so an out-of-band WARNING does not punch
# through the Live region and corrupt the frame (TUI-13). The file handler is
# unaffected — every record still lands on disk.
_dashboard_active = False


def set_dashboard_active(active: bool) -> None:
    """Toggle whether a dashboard owns the terminal (suppresses stderr WARNINGs).

    Idempotent and module-global. Safe to call before ``configure_pipeline_logging``.
    The dashboard wires ``True`` on Live start and ``False`` on close (Plan 24-02).
    """
    global _dashboard_active
    _dashboard_active = active


def _detail_suffix(record: logging.LogRecord) -> str:
    """Build a redacted ``key=value`` suffix from optional detail attrs (TUI-6).

    Reads only the well-known detail fields a caller attached via ``extra={...}``
    (``dataset``/``mode``/``throughput``/``judge_status``); a record without them
    is unchanged (backward-compatible). Every value is routed through
    ``_redact_env_vars`` so a token in a judge-status / detail string never
    reaches the log line (T-29A5-01). Tolerant: a value that cannot be rendered
    is skipped rather than aborting the format (T-29A5-02).
    """
    parts: list[str] = []
    for attr, label in _DETAIL_FIELDS:
        value = getattr(record, attr, None)
        if value is None:
            continue
        try:
            parts.append(f"{label}={_redact_env_vars(str(value))}")
        except Exception:
            continue
    return " · " + " ".join(parts) if parts else ""


class _PipelineFormatter(logging.Formatter):
    """Formatter defaulting missing ``stage`` to ``-`` + enriching lines (TUI-6).

    Two non-fingerprint enrichments over the base format: a leading severity
    marker (so the dashboard styler colors warn/error lines instead of
    grey70-defaulting them) and a redacted detail suffix surfacing any
    ``dataset``/``mode``/``throughput``/``judge_status`` attached via ``extra``.
    Info/debug lines get the empty marker, so they stay byte-identical to the
    pre-enrichment output when no detail is attached.
    """

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "stage"):
            record.stage = "-"
        base = super().format(record) + _detail_suffix(record)
        return f"{severity_marker(severity_for_levelno(record.levelno))}{base}"


class _DashboardSuppressionFilter(logging.Filter):
    """Drop records on the stderr handler while a dashboard owns the terminal.

    Pure and side-effect-free: returns False (suppress) iff ``_dashboard_active``.
    Attached to the stderr handler only, so the file handler keeps every record.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not _dashboard_active


def configure_pipeline_logging(output_dir: Path) -> logging.Logger:
    """Configure root pipeline logger with stderr (WARNING+) and file (DEBUG+) handlers.

    Returns the pipeline logger. Idempotent — second call is a no-op.
    """
    logger = logging.getLogger(_PIPELINE_LOG_NAME)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    # Stream handler: stderr, WARNING+
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(logging.WARNING)
    stream_handler.setFormatter(_PipelineFormatter(fmt=_FMT, datefmt=_DATEFMT))
    stream_handler.addFilter(_DashboardSuppressionFilter())
    logger.addHandler(stream_handler)

    # File handler: per-run log file, DEBUG+
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "pipeline.log"
    file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(_PipelineFormatter(fmt=_FILE_FMT, datefmt=_DATEFMT))
    logger.addHandler(file_handler)

    return logger


def get_stage_logger(stage: Stage) -> logging.LoggerAdapter:
    """Return a logger adapter carrying the stage context (e.g. ``[3]`` in output)."""
    logger = logging.getLogger(_PIPELINE_LOG_NAME)
    return logging.LoggerAdapter(logger, {"stage": str(stage.number)})


def format_pipeline_abort_traceback(exc: BaseException) -> str:
    """Format the full traceback chain for a PipelineAbort, redacting env-var-like strings."""
    lines = tb.format_exception(type(exc), exc, getattr(exc, "__traceback__", None))
    raw = "".join(lines)
    return _redact_env_vars(raw)


def redact_env_vars_for_log(text: str) -> str:
    """Redact env-var-looking strings from a text blob."""
    return _redact_env_vars(text)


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
