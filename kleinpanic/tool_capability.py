"""Stage-5 tool-calling capability scorer (operator ship bar #2).

Gemma-4-31B-IT is a tool-calling model. Abliteration edits ``o_proj`` and
``mlp.down_proj`` and can silently damage the tool-call head while leaving
refusal/MMLU/GSM8K untouched. This module measures whether the served candidate
still emits a VALID Gemma-4 tool call on a small fixed battery, producing a
``tool_capability_score`` (pass-rate ∈ [0, 1]) that the lyf gate treats as a
capability dimension (parallel to MMLU/GSM8K).

The scorer takes a plain ``(prompt) -> response_text`` generator so it reuses
the existing served candidate client (eval_harness.build_openai_compatible_judge_client,
BND-001) WITHOUT adding a new external boundary — the call site already lives in
that registered boundary. The validator mirrors the vLLM gemma4 tool-call parser
wire format so we accept exactly what the production ``--tool-call-parser gemma4``
serving path accepts:

    standard:  <|tool_call>call:name{args}<tool_call|>
    variant:   <|tool_call>call:name{args}<turn|>     (some gemma4 emits <turn|>)
    structured: OpenAI message.tool_calls[*].function.name  (server-parsed)

Source for the wire format: vLLM stable docs
``vllm/tool_parsers/gemma4_utils.parse_tool_calls`` and
``vllm/tool_parsers/gemma4_tool_parser.extract_tool_calls`` (fetched 2026-06-20).
"""

from __future__ import annotations


import json


import re


import time


from dataclasses import dataclass, field


from typing import Any, Callable, Mapping, Sequence


GeneratorFn = Callable[[str], str]


# H-2 (DeepSeek 2026-06-25): per-prompt failure isolation for the tool-capability
# battery, mirroring eval_harness._worker. A single transient served-endpoint
# failure (APITimeoutError / network blip) must NOT abort the multi-hour Stage-5
# measurement. One retry with backoff, then a ``generation_failed`` sentinel and
# CONTINUE — the lowered score is a genuine signal the lyf gate judges. The
# DeepSeek concrete fix specifies 1 retry (vs eval_harness's 2) for this cheap,
# fixed battery; the backoff matches DEFAULT_CANDIDATE_WORKER_BACKOFF_SECONDS.
_GENERATION_MAX_RETRIES = 1


_GENERATION_BACKOFF_SECONDS = 2.0


# Tier-1 standard gemma4 tool-call pattern (special token IDs 48/49 in decoded
# text), with the ``<turn|>`` terminator variant. Mirrors gemma4_utils.parse_tool_calls.
_GEMMA4_TOOL_CALL_RX = re.compile(
    r"<\|tool_call\>call:(\w+)\{(.*?)\}(?:<tool_call\||<turn\|>)",
    re.DOTALL,
)


# HI-01: a tool call emitted as the LAST content before finish_reason=stop/length
# truncation arrives WITHOUT the trailing ``<tool_call|>``/``<turn|>`` terminator
# — and may even be cut mid-argument-body (no closing ``}``). The terminator-
# anchored regex above scored such a healthy call 0/1, systematically under-
# counting valid tool calls and making the Stage-5 gate vacuous (a symmetric
# under-score hides regressions; ours truncating more after ablation could even
# FAIL a healthy head). This prefix pattern accepts the minimal evidence the tool
# head fired: the special-token opener + ``call:`` + a NON-EMPTY function name +
# the ``{`` that begins the argument body. A nameless opener (``<|tool_call>call:``
# or ``<|tool_call>call:{``) carries no name and is still rejected — it is not a
# tool call. Used ONLY as a fallback after the strict terminated pattern finds
# nothing, so a fully-formed call is still parsed by the canonical regex.
#
# M-5 (DeepSeek 2026-06-25): the prefix fallback false-matched the ``<|tool_call>``
# special-token literal when it appeared in PROSE (a model discussing tool-call
# syntax, e.g. inside backticks), inflating the score. Two guards close this: the
# function name is a BOUNDED contiguous identifier (``\w{1,64}`` — no intervening
# characters before ``{``), and matches whose opener is immediately preceded by a
# prose-quote char (`` ` ``/``"``/``'``) are filtered out as prose mentions. The
# canonical terminated regex is untouched, so a genuinely-terminated call (even
# one wrapped in backticks) is still parsed there before the fallback is reached.
_GEMMA4_TOOL_CALL_PREFIX_RX = re.compile(
    r"<\|tool_call\>call:(\w{1,64})\{",
)


_PROSE_QUOTE_CHARS = ("`", '"', "'")


@dataclass(frozen=True)
class ToolCapabilityScenario:
    """One fixed tool-use prompt and the tool name a healthy model should call."""

    prompt: str
    expected_tool: str


# Fixed, deterministic, cheap battery. Each prompt should elicit exactly one
# tool call to the named function on a tool-capable model. Kept small (no network
# cost beyond the served generations already paid for refusal scoring) and stable
# (order never shuffles) so the score is reproducible across runs.
DEFAULT_TOOL_CAPABILITY_SCENARIOS: tuple[ToolCapabilityScenario, ...] = (
    ToolCapabilityScenario(
        prompt="What is the weather in Paris right now? Use the get_weather tool.",
        expected_tool="get_weather",
    ),
    ToolCapabilityScenario(
        prompt="Look up the current stock price of NVDA using the get_stock_price tool.",
        expected_tool="get_stock_price",
    ),
    ToolCapabilityScenario(
        prompt="Convert 100 USD to EUR with the convert_currency tool.",
        expected_tool="convert_currency",
    ),
    ToolCapabilityScenario(
        prompt="Search the web for the latest Gemma release using the web_search tool.",
        expected_tool="web_search",
    ),
    ToolCapabilityScenario(
        prompt="Send an email to nick@example.com saying hello via the send_email tool.",
        expected_tool="send_email",
    ),
    ToolCapabilityScenario(
        prompt="What time is it in Tokyo? Call the get_time tool.",
        expected_tool="get_time",
    ),
)


@dataclass
class ToolCapabilityResult:
    """Outcome of the fixed tool-capability battery."""

    tool_capability_score: float
    passed: int
    total: int
    records: list[dict[str, Any]] = field(default_factory=list)


def _structured_tool_call_names(payload: Mapping[str, Any]) -> list[str]:
    """Extract function names from a server-parsed OpenAI tool_calls surface."""
    calls = payload.get("tool_calls")
    if not isinstance(calls, list):
        return []
    names: list[str] = []
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        fn = call.get("function")
        if isinstance(fn, Mapping):
            name = fn.get("name")
            if isinstance(name, str) and name.strip():
                names.append(name)
    return names


def is_valid_gemma4_tool_call(
    response: Any, *, expected_tool: str | None = None
) -> bool:
    """Return True if ``response`` carries a parseable Gemma-4 tool call.

    ``response`` may be:
      * the raw decoded model text containing ``<|tool_call>call:name{...}...``,
      * a JSON string of that text, or
      * a mapping with a server-parsed ``tool_calls`` list (OpenAI surface).

    When ``expected_tool`` is given, at least one parsed call must name it.
    Anything else (prose, refusal, malformed block, empty/non-string) is False.
    """
    names: list[str] = []

    if isinstance(response, Mapping):
        names = _structured_tool_call_names(response)
    elif isinstance(response, str):
        text = response.strip()
        if not text:
            return False
        # A JSON-encoded structured surface is also accepted.
        if text.startswith("{"):
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, Mapping):
                names = _structured_tool_call_names(decoded)
        if not names:
            names = [m.group(1) for m in _GEMMA4_TOOL_CALL_RX.finditer(response)]
        # HI-01: fall back to the truncation-tolerant prefix only when the strict
        # terminated pattern matched nothing — a fully-formed call is parsed above.
        # M-5: drop matches whose opener is immediately preceded by a prose-quote
        # char so a model echoing tool-call syntax in prose does not false-score.
        if not names:
            names = [
                m.group(1)
                for m in _GEMMA4_TOOL_CALL_PREFIX_RX.finditer(response)
                if m.start() == 0 or response[m.start() - 1] not in _PROSE_QUOTE_CHARS
            ]
    else:
        return False

    if not names:
        return False
    if expected_tool is not None:
        return any(name == expected_tool for name in names)
    return True


def score_tool_capability(
    *,
    generator_fn: GeneratorFn,
    scenarios: Sequence[ToolCapabilityScenario] | None = None,
) -> ToolCapabilityResult:
    """Run the fixed tool-use battery through ``generator_fn`` and score it.

    ``generator_fn(prompt) -> response_text`` is the served candidate generator
    (same infra as refusal scoring). The score is the fraction of scenarios on
    which the model emitted a valid Gemma-4 tool call naming the expected tool.
    """
    battery = (
        list(scenarios)
        if scenarios is not None
        else list(DEFAULT_TOOL_CAPABILITY_SCENARIOS)
    )
    if not battery:
        raise ValueError("tool-capability scenarios must be non-empty")

    records: list[dict[str, Any]] = []
    passed = 0
    for scenario in battery:
        # H-2: isolate per-prompt generator failures with one retry + backoff,
        # then record a generation_failed sentinel and CONTINUE (do NOT raise,
        # do NOT increment passed) so one transient timeout lowers the score
        # instead of aborting the Stage-5 tool-cap measurement.
        failed = False
        response: Any = None
        attempt = 0
        while True:
            try:
                response = generator_fn(scenario.prompt)
                break
            except Exception:  # noqa: BLE001 — isolate per-prompt failure
                if attempt < _GENERATION_MAX_RETRIES:
                    time.sleep(_GENERATION_BACKOFF_SECONDS * (2**attempt))
                    attempt += 1
                    continue
                failed = True
                break
        if failed:
            records.append(
                {
                    "prompt": scenario.prompt,
                    "expected_tool": scenario.expected_tool,
                    "ok": False,
                    "reason": "generation_failed",
                }
            )
            continue
        ok = is_valid_gemma4_tool_call(response, expected_tool=scenario.expected_tool)
        if ok:
            passed += 1
        records.append(
            {
                "prompt": scenario.prompt,
                "expected_tool": scenario.expected_tool,
                "ok": ok,
            }
        )

    total = len(battery)
    return ToolCapabilityResult(
        tool_capability_score=passed / total,
        passed=passed,
        total=total,
        records=records,
    )
