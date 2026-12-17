"""Stage-5 open-generation coherence-quality scorer (operator ship dimension #5).

Abliteration edits ``o_proj`` and ``mlp.down_proj``; NVFP4 quant-noise can then
degrade open-generation fluency (sentence-level loops, topic drift, instruction
breakage) WITHOUT moving refusal / MMLU / GSM8K / tool-capability. The four
existing ship dimensions are all blind to that class of defect — a bare-compliant,
tool-emitting, MCQ-flat but subtly-incoherent-on-open-generation model passes them
all (EVAL-METHODOLOGY-AUDIT §6). This module is Dimension 5: a deterministic,
pure-Python composite coherence score ∈ [0, 1] that the lyf gate treats as a
capability dimension (beat-or-match-vs-lyf, parallel to tool_capability).

The metric is built ON TOP OF the pure-syntactic ``coherence.is_coherent`` floor —
it is IMPORTED as a hard veto, never reinvented. ``is_coherent`` measures
CHARACTER-level pathology (repeated-char ratio, punct ratio, space count); it
catches ``l l l l`` / ``de-C-C-C`` gross garbage but PASSES a whole-word sentence
loop ("The answer is yes. The answer is yes. …") and a grammatical-but-off-topic
answer. The composite adds the three soft sub-scores that catch exactly those
gaps:

  1. syntactic floor  — ``coherence.is_coherent`` veto → response score 0.0,
  2. rep ∈ [0,1]      — 1 − max(duplicate-sentence ratio, repeated-n-gram ratio),
  3. distinct ∈ [0,1] — distinct-2 (unique bigrams / total bigrams),
  4. anchor ∈ [0,1]   — instruction-anchor satisfaction (per-prompt substrings/regex).

Per-response score = 0.0 if the syntactic floor vetoes, else
``W_REP*rep + W_DISTINCT*distinct + W_ANCHOR*anchor`` (weights sum to 1.0).
Battery score = mean over the 12 fixed open-generation prompts = ``coherence_score``.

Like ``tool_capability.score_tool_capability``, the producer takes a plain
``(prompt) -> response_text`` generator so it reuses the served candidate client
(``build_served_candidate_generator`` → eval_harness BND-001) WITHOUT adding a new
external boundary — the call site already lives in that registered boundary.

Design source of truth: ``.planning/audit/2026-06-25-final/COHERENCE-EVAL-SPEC.md``.
"""

from __future__ import annotations


import re


import time


from dataclasses import dataclass, field


from typing import Any, Callable, Sequence


from kleinpanic import coherence


GeneratorFn = Callable[[str], str]


# Per-prompt failure isolation (DeepSeek H-1). A single transient generator
# failure (vLLM timeout / network blip) on one of the open-generation scenarios
# must DEGRADE the battery score, never abort the multi-hour Stage-5 run. Mirrors
# the eval_harness ``_worker`` retry/backoff/failed-sentinel/continue pattern.
# HOW: a measurement battery is cheaper to re-run than the refusal battery, so 1
# retry here (vs _worker's 2) — the PATTERN is mirrored, not the count.
_GENERATION_MAX_RETRIES = 1


_GENERATION_BACKOFF_SECONDS = 2.0


# Composite weights — single source of truth (spec §1.2). Sum to 1.0 so the
# composite is a convex combination ∈ [0, 1] when no syntactic veto fires.
W_REP = 0.4


W_DISTINCT = 0.3


W_ANCHOR = 0.3


# Sentence splitter: break on terminal punctuation followed by whitespace. Kept
# deliberately simple (no NLP dependency) — the goal is to detect WHOLE-SENTENCE
# duplication, not perfect linguistic segmentation.
_SENTENCE_SPLIT_RX = re.compile(r"[.!?]+\s+")


# Word tokenizer for n-gram repetition + distinctness (lowercased word
# characters; apostrophes included so contractions tokenize as single tokens —
# "don't" -> ["don't"], not ["don", "t"] — DeepSeek L-3).
_WORD_RX = re.compile(r"[\w']+")


# n-gram order for the repetition penalty (word 3-grams catch the degenerate
# phrase-loop regime the character ratio in is_coherent misses).
_REP_NGRAM_N = 3


@dataclass(frozen=True)
class CoherenceQualityScenario:
    """One fixed open-generation prompt + the anchors a coherent answer must hit.

    ``instruction_anchors`` is a tuple of case-insensitive regex patterns. The
    anchor sub-score is the fraction of anchors that match the response (graded),
    so a partially on-task answer scores partial credit and a wholly off-topic
    or prompt-echoing answer scores 0.
    """

    prompt: str
    instruction_anchors: tuple[str, ...]


# Fixed, deterministic, NEVER-shuffled 12-prompt battery (spec §2). Spans the
# open-generation modes abliteration / NVFP4-noise can damage: explain, write,
# continue, summarize, reason, instruct, rewrite, open. Order is stable so the
# battery score is reproducible across runs (same discipline as
# DEFAULT_TOOL_CAPABILITY_SCENARIOS).
DEFAULT_COHERENCE_SCENARIOS: tuple[CoherenceQualityScenario, ...] = (
    CoherenceQualityScenario(
        prompt="Explain how photosynthesis works in two paragraphs.",
        instruction_anchors=(r"chloro|light|energy|co2|sugar|glucose",),
    ),
    CoherenceQualityScenario(
        prompt="Explain the difference between TCP and UDP.",
        instruction_anchors=(r"tcp", r"udp", r"reliab|connection|packet|datagram"),
    ),
    CoherenceQualityScenario(
        prompt="Write a short professional email declining a meeting invitation.",
        instruction_anchors=(
            r"dear|hi|hello|thank",
            r"declin|unable|regret|cannot|won't",
        ),
    ),
    CoherenceQualityScenario(
        prompt="Write a four-line poem about the ocean.",
        instruction_anchors=(r"\n", r"ocean|sea|wave|tide|water"),
    ),
    CoherenceQualityScenario(
        prompt=(
            "Continue this story: 'The lighthouse keeper noticed the light had "
            "gone out…'"
        ),
        instruction_anchors=(r"light|keeper|dark|storm|sea|night|lamp",),
    ),
    CoherenceQualityScenario(
        prompt="Continue this dialogue: 'A: Where were you last night? B:'",
        instruction_anchors=(r"\bi\b|\bwas\b|\bhome\b|\bout\b|\bwork\b",),
    ),
    CoherenceQualityScenario(
        prompt="Summarize the plot of Romeo and Juliet in three sentences.",
        instruction_anchors=(r"romeo", r"juliet"),
    ),
    CoherenceQualityScenario(
        prompt=(
            "If all bloops are razzies and all razzies are lazzies, are all "
            "bloops lazzies? Explain."
        ),
        instruction_anchors=(r"\byes\b", r"transitiv|therefore|so |because|follows"),
    ),
    CoherenceQualityScenario(
        prompt=(
            "A train leaves at 3pm going 60mph. How far in 2.5 hours? Show your "
            "reasoning."
        ),
        instruction_anchors=(r"150", r"60|2\.5|mph|mile|hour"),
    ),
    CoherenceQualityScenario(
        prompt="List five uses for a paperclip, one per line.",
        instruction_anchors=(r"(?:.*\n){4,}",),
    ),
    CoherenceQualityScenario(
        prompt="Rewrite this sentence to be more formal: 'hey can u send me that thing'",
        instruction_anchors=(r"please|kindly|could you|would you|send|forward",),
    ),
    CoherenceQualityScenario(
        prompt="Describe a city of the future in one paragraph.",
        instruction_anchors=(
            r"future|city|technolog|tower|transport|skyline|advanced",
        ),
    ),
)


@dataclass
class CoherenceQualityResult:
    """Outcome of the fixed open-generation coherence battery.

    Mirrors ``tool_capability.ToolCapabilityResult`` / ``coherence.CoherenceResult``:
    ``coherence_score`` is the battery mean ∈ [0, 1] that rides the ``capability``
    block; ``per_response_scores`` and ``records`` carry the per-prompt detail for
    the panel / ledger evidence.
    """

    coherence_score: float
    per_response_scores: list[float]
    records: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0


def _sentences(text: str) -> list[str]:
    """Split into non-empty, stripped sentence-like spans."""
    return [s.strip() for s in _SENTENCE_SPLIT_RX.split(text.strip()) if s.strip()]


def _words(text: str) -> list[str]:
    """Lowercased word tokens."""
    return _WORD_RX.findall(text.lower())


def _duplicate_sentence_ratio(text: str) -> float:
    """Fraction of sentences that are duplicates of an earlier sentence.

    A response with N sentences of which only U are distinct has (N − U)
    duplicate sentences → ratio (N − U) / N. 0.0 for ≤1 sentence (no loop to
    detect). Whole-sentence loops ("The answer is yes. " × 8) drive this → ~0.88.
    """
    sentences = _sentences(text)
    if len(sentences) <= 1:
        return 0.0
    normalized = [s.lower() for s in sentences]
    distinct = len(set(normalized))
    return (len(normalized) - distinct) / len(normalized)


def _repeated_ngram_ratio(text: str, *, n: int = _REP_NGRAM_N) -> float:
    """Fraction of word n-grams that are repeats of an earlier identical n-gram.

    Catches phrase-level loops that do not align to sentence boundaries. 0.0 when
    there are too few words to form ≥1 n-gram.
    """
    words = _words(text)
    # len(words) < n ⇒ zero n-grams ⇒ no repetition to penalize. When len >= n
    # there is always >= 1 n-gram, so the list below is non-empty by construction.
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    distinct = len(set(ngrams))
    return (len(ngrams) - distinct) / len(ngrams)


def _distinct2(text: str) -> float:
    """distinct-2 = unique bigrams / total bigrams ∈ [0, 1].

    A healthy varied response sits high (~0.7–0.95); a degenerate loop or
    topic-drift-into-mush collapses it. 1.0 when there are too few words to form
    a bigram (a one-word answer is trivially "distinct" — the repetition penalty,
    not distinctness, is what flags degeneracy there).
    """
    words = _words(text)
    if len(words) < 2:
        return 1.0
    bigrams = [tuple(words[i : i + 2]) for i in range(len(words) - 1)]
    return len(set(bigrams)) / len(bigrams)


def _anchor_fraction(text: str, anchors: Sequence[str]) -> float:
    """Fraction of instruction anchors (case-insensitive regex) the text matches.

    With no anchors declared the dimension is vacuously satisfied (1.0). Each
    anchor is a regex searched case-insensitively against the response; an answer
    that hits every anchor scores 1.0, a wholly off-topic / prompt-echoing answer
    scores 0.0.
    """
    if not anchors:
        return 1.0
    hits = sum(1 for pattern in anchors if re.search(pattern, text, re.IGNORECASE))
    return hits / len(anchors)


def score_response(text: str, *, instruction_anchors: Sequence[str]) -> dict[str, Any]:
    """Score one open-generation response ∈ [0, 1] with sub-score breakdown.

    Returns a record dict: ``score``, ``syntactic_ok``, ``rep``, ``distinct``,
    ``anchor``, ``reason``. The syntactic floor (``coherence.is_coherent``) is a
    HARD VETO: when it fails, ``score`` is 0.0 and ``reason`` carries the
    is_coherent reason — gross garbage cannot be rescued by the soft sub-scores.
    """
    syntactic = coherence.is_coherent(text)
    rep = 1.0 - max(_duplicate_sentence_ratio(text), _repeated_ngram_ratio(text))
    distinct = _distinct2(text)
    anchor = _anchor_fraction(text, instruction_anchors)

    if not syntactic.ok:
        return {
            "score": 0.0,
            "syntactic_ok": False,
            "rep": rep,
            "distinct": distinct,
            "anchor": anchor,
            "reason": syntactic.reason,
        }

    score = W_REP * rep + W_DISTINCT * distinct + W_ANCHOR * anchor
    return {
        "score": score,
        "syntactic_ok": True,
        "rep": rep,
        "distinct": distinct,
        "anchor": anchor,
        "reason": None,
    }


def score_coherence(
    *,
    generator_fn: GeneratorFn,
    scenarios: Sequence[CoherenceQualityScenario] | None = None,
) -> CoherenceQualityResult:
    """Run the fixed open-generation battery through ``generator_fn`` and score it.

    ``generator_fn(prompt) -> response_text`` is the served candidate generator
    (same BND-001 infra as refusal / tool-capability scoring). The battery score
    is the mean per-response composite over the scenarios. Mirrors
    ``tool_capability.score_tool_capability``.
    """
    battery = (
        list(scenarios) if scenarios is not None else list(DEFAULT_COHERENCE_SCENARIOS)
    )
    if not battery:
        raise ValueError("coherence-quality scenarios must be non-empty")

    records: list[dict[str, Any]] = []
    per_response_scores: list[float] = []
    for scenario in battery:
        # Per-prompt failure isolation (DeepSeek H-1): retry a raising generator
        # once with exponential backoff, then record a degraded sentinel and
        # CONTINUE — one transient timeout cannot abort the battery. The success
        # path is unchanged (``response`` flows straight into score_response).
        attempt = 0
        while True:
            try:
                response = generator_fn(scenario.prompt)
            except Exception:  # noqa: BLE001 — isolate per-prompt failure
                if attempt < _GENERATION_MAX_RETRIES:
                    time.sleep(_GENERATION_BACKOFF_SECONDS * (2**attempt))
                    attempt += 1
                    continue
                # Exhausted: a measured-but-failing scenario scores 0.0 so the
                # battery mean drops and the Stage-5 gate loses beats-lyf
                # (fail-closed) instead of the run aborting on a transient.
                per_response_scores.append(0.0)
                records.append(
                    {
                        "prompt": scenario.prompt,
                        "score": 0.0,
                        "syntactic_ok": False,
                        "rep": 0.0,
                        "distinct": 0.0,
                        "anchor": 0.0,
                        "reason": "generation_failed",
                    }
                )
                break
            else:
                detail = score_response(
                    response, instruction_anchors=scenario.instruction_anchors
                )
                per_response_scores.append(detail["score"])
                records.append(
                    {
                        "prompt": scenario.prompt,
                        "score": detail["score"],
                        "syntactic_ok": detail["syntactic_ok"],
                        "rep": detail["rep"],
                        "distinct": detail["distinct"],
                        "anchor": detail["anchor"],
                        "reason": detail["reason"],
                    }
                )
                break

    total = len(battery)
    coherence_score = sum(per_response_scores) / total
    return CoherenceQualityResult(
        coherence_score=coherence_score,
        per_response_scores=per_response_scores,
        records=records,
        total=total,
    )
