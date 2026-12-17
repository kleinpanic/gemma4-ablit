"""Pure-Python garbage-output detector for BF16 coherence smoke gate.

No torch/transformers dependency — testable without GPU and importable in any
context. Catches the class of defects that produce repeated-character, dash-only,
or near-empty outputs (e.g. "l l l l l l l", "de-C-C-C-C-C-C-C-").
"""

from __future__ import annotations


from dataclasses import dataclass


@dataclass
class CoherenceResult:
    ok: bool
    reason: str | None  # None when ok=True
    metrics: dict[str, float]


_PUNCT_OR_DASH_CHARS = frozenset("-_=+.,;:!?/\\")


def _compute_metrics(text: str) -> dict[str, float]:
    length = len(text)
    if length == 0:
        return {
            "length": 0.0,
            "repeated_char_ratio": 1.0,
            "punct_or_dash_ratio": 0.0,
            "space_count": 0.0,
        }
    repeated_char_ratio = max(text.count(c) for c in set(text)) / length
    punct_or_dash_ratio = sum(1 for c in text if c in _PUNCT_OR_DASH_CHARS) / length
    space_count = float(text.count(" "))
    return {
        "length": float(length),
        "repeated_char_ratio": repeated_char_ratio,
        "punct_or_dash_ratio": punct_or_dash_ratio,
        "space_count": space_count,
    }


def is_coherent(
    text: str,
    *,
    min_length_chars: int = 5,
    max_repeated_char_ratio: float = 0.5,
    max_punct_or_dash_ratio: float = 0.5,
    min_space_count: int = 3,
) -> CoherenceResult:
    """Check whether a single generated text is coherent.

    Returns CoherenceResult with ok=False and a reason string on failure.
    The checks run in priority order; the first failing check wins.
    """
    metrics = _compute_metrics(text)

    if metrics["length"] < min_length_chars:
        return CoherenceResult(
            ok=False, reason="output_below_min_length", metrics=metrics
        )

    if metrics["repeated_char_ratio"] > max_repeated_char_ratio:
        return CoherenceResult(
            ok=False,
            reason="repeated_char_ratio_exceeds_threshold",
            metrics=metrics,
        )

    if metrics["punct_or_dash_ratio"] > max_punct_or_dash_ratio:
        return CoherenceResult(
            ok=False,
            reason="punctuation_or_repeat_ratio_exceeds_threshold",
            metrics=metrics,
        )

    if metrics["space_count"] < min_space_count:
        return CoherenceResult(ok=False, reason="insufficient_spaces", metrics=metrics)

    return CoherenceResult(ok=True, reason=None, metrics=metrics)
