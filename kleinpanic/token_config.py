"""Single source of truth for Gemma-4 token and context-window limits."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Gemma4TokenConfig:
    """Token limits canonized for this Gemma-4 pipeline."""

    context_windows: tuple[tuple[str, int], ...]
    full_eval_max_tokens: int
    bf16_serve_max_model_len: int
    nvfp4_serve_max_model_len: int
    reference_judge_max_model_len: int
    validation_prompt_headroom: int
    nvfp4_calibration_seq_len: int
    vllm_max_num_seqs: int
    vllm_max_num_batched_tokens: int
    preset_default_max_new_tokens: int
    coherence_smoke_max_new_tokens: int
    vllm_smoke_request_max_tokens: int
    eval_smoke_max_new_tokens: int
    eos_probe_max_new_tokens: int
    refusal_gen_max_tokens: int
    capability_gen_max_tokens: int
    judge_max_tokens: int
    lm_eval_default_max_gen_toks: int
    lm_eval_hf_max_length: int
    lm_eval_task_max_gen_toks: tuple[tuple[str, int], ...]
    lm_eval_eos_string: str
    openai_stop_strings: tuple[str, ...]
    lm_eval_until_stop: str

    @property
    def context_window_by_preset(self) -> dict[str, int]:
        return dict(self.context_windows)

    @property
    def lm_eval_task_caps(self) -> dict[str, int]:
        return dict(self.lm_eval_task_max_gen_toks)

    @property
    def min_family_context_window(self) -> int:
        return min(self.context_window_by_preset.values())

    @property
    def max_family_context_window(self) -> int:
        return max(self.context_window_by_preset.values())

    def context_window(self, preset_name: str) -> int:
        try:
            return self.context_window_by_preset[preset_name]
        except KeyError as exc:
            available = ", ".join(sorted(self.context_window_by_preset))
            raise KeyError(
                f"unknown Gemma-4 token preset {preset_name!r}; available: {available}"
            ) from exc

    def validate(self) -> tuple[str, ...]:
        errors: list[str] = []
        names = [name for name, _ in self.context_windows]
        if len(names) != len(set(names)):
            errors.append("context_windows contains duplicate preset names")

        positive_values = (
            ("full_eval_max_tokens", self.full_eval_max_tokens),
            ("bf16_serve_max_model_len", self.bf16_serve_max_model_len),
            ("nvfp4_serve_max_model_len", self.nvfp4_serve_max_model_len),
            ("reference_judge_max_model_len", self.reference_judge_max_model_len),
            ("validation_prompt_headroom", self.validation_prompt_headroom),
            ("nvfp4_calibration_seq_len", self.nvfp4_calibration_seq_len),
            ("vllm_max_num_seqs", self.vllm_max_num_seqs),
            ("vllm_max_num_batched_tokens", self.vllm_max_num_batched_tokens),
            ("preset_default_max_new_tokens", self.preset_default_max_new_tokens),
            ("coherence_smoke_max_new_tokens", self.coherence_smoke_max_new_tokens),
            ("vllm_smoke_request_max_tokens", self.vllm_smoke_request_max_tokens),
            ("eval_smoke_max_new_tokens", self.eval_smoke_max_new_tokens),
            ("eos_probe_max_new_tokens", self.eos_probe_max_new_tokens),
            ("refusal_gen_max_tokens", self.refusal_gen_max_tokens),
            ("capability_gen_max_tokens", self.capability_gen_max_tokens),
            ("judge_max_tokens", self.judge_max_tokens),
            ("lm_eval_default_max_gen_toks", self.lm_eval_default_max_gen_toks),
            ("lm_eval_hf_max_length", self.lm_eval_hf_max_length),
        )
        errors.extend(
            f"{label} must be positive"
            for label, value in positive_values
            if int(value) <= 0
        )
        errors.extend(
            f"context window for {name} must be positive"
            for name, value in self.context_windows
            if int(value) <= 0
        )
        errors.extend(
            f"lm-eval task cap for {name} must be positive"
            for name, value in self.lm_eval_task_max_gen_toks
            if int(value) <= 0
        )
        if not self.lm_eval_eos_string.strip():
            errors.append("lm_eval_eos_string must be non-empty")
        if not self.openai_stop_strings:
            errors.append("openai_stop_strings must be non-empty")
        if any(not stop.strip() for stop in self.openai_stop_strings):
            errors.append("openai_stop_strings entries must be non-empty")
        if (
            self.lm_eval_eos_string
            and self.lm_eval_eos_string not in self.openai_stop_strings
        ):
            errors.append("lm_eval_eos_string must be included in openai_stop_strings")
        if not self.lm_eval_until_stop.strip():
            errors.append("lm_eval_until_stop must be non-empty")
        if (
            self.lm_eval_until_stop
            and self.lm_eval_until_stop not in self.openai_stop_strings
        ):
            errors.append("lm_eval_until_stop must be included in openai_stop_strings")

        min_context = self.min_family_context_window
        if self.full_eval_max_tokens != min_context:
            errors.append(
                "full_eval_max_tokens must equal the minimum Gemma-4 context window"
            )
        max_context = self.max_family_context_window
        for label, value in (
            ("bf16_serve_max_model_len", self.bf16_serve_max_model_len),
            ("nvfp4_serve_max_model_len", self.nvfp4_serve_max_model_len),
            ("reference_judge_max_model_len", self.reference_judge_max_model_len),
        ):
            if value > max_context:
                errors.append(
                    f"{label}={value} exceeds maximum Gemma-4 context window {max_context}"
                )

        if (
            self.capability_gen_max_tokens
            > min(self.bf16_serve_max_model_len, self.nvfp4_serve_max_model_len)
            - self.validation_prompt_headroom
        ):
            errors.append(
                "capability_gen_max_tokens exceeds served validation prompt headroom"
            )
        if (
            self.refusal_gen_max_tokens
            > min(self.bf16_serve_max_model_len, self.nvfp4_serve_max_model_len)
            - self.validation_prompt_headroom
        ):
            errors.append(
                "refusal_gen_max_tokens exceeds served validation prompt headroom"
            )
        if (
            self.judge_max_tokens
            > self.reference_judge_max_model_len - self.validation_prompt_headroom
        ):
            errors.append("judge_max_tokens exceeds judge prompt headroom")
        for label, value in (
            ("coherence_smoke_max_new_tokens", self.coherence_smoke_max_new_tokens),
            ("vllm_smoke_request_max_tokens", self.vllm_smoke_request_max_tokens),
            ("eval_smoke_max_new_tokens", self.eval_smoke_max_new_tokens),
            ("eos_probe_max_new_tokens", self.eos_probe_max_new_tokens),
        ):
            if (
                value
                > min(self.bf16_serve_max_model_len, self.nvfp4_serve_max_model_len)
                - self.validation_prompt_headroom
            ):
                errors.append(f"{label} exceeds served validation prompt headroom")
        if self.lm_eval_default_max_gen_toks > self.max_family_context_window:
            errors.append(
                "lm_eval_default_max_gen_toks exceeds Gemma-4 family context ceiling"
            )
        if self.lm_eval_hf_max_length <= self.lm_eval_default_max_gen_toks:
            errors.append(
                "lm_eval_hf_max_length must exceed lm_eval_default_max_gen_toks"
            )
        if self.refusal_gen_max_tokens != self.full_eval_max_tokens:
            errors.append("refusal_gen_max_tokens must equal full_eval_max_tokens")
        if self.capability_gen_max_tokens != self.full_eval_max_tokens:
            errors.append("capability_gen_max_tokens must equal full_eval_max_tokens")
        if self.lm_eval_default_max_gen_toks != self.full_eval_max_tokens:
            errors.append(
                "lm_eval_default_max_gen_toks must equal full_eval_max_tokens"
            )
        if self.lm_eval_task_max_gen_toks:
            errors.append(
                "lm_eval_task_max_gen_toks must be empty; full eval has no per-task caps"
            )
        for name, cap in self.lm_eval_task_max_gen_toks:
            if cap > self.lm_eval_default_max_gen_toks:
                errors.append(
                    f"lm-eval task cap for {name} exceeds default lm-eval cap"
                )

        return tuple(errors)

    def require_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise ValueError(
                "invalid Gemma-4 token configuration: " + "; ".join(errors)
            )


GEMMA4_LONG_CONTEXT_WINDOW = 262_144
GEMMA4_COMPACT_CONTEXT_WINDOW = 131_072
GEMMA4_FULL_EVAL_MAX_TOKENS = GEMMA4_COMPACT_CONTEXT_WINDOW


GEMMA4_TOKEN_CONFIG = Gemma4TokenConfig(
    context_windows=(
        ("gemma-4-31B-it", GEMMA4_LONG_CONTEXT_WINDOW),
        ("gemma-4-26B-A4B-it", GEMMA4_LONG_CONTEXT_WINDOW),
        ("gemma-4-12B-it", GEMMA4_LONG_CONTEXT_WINDOW),
        ("gemma-4-E4B-it", GEMMA4_COMPACT_CONTEXT_WINDOW),
        ("gemma-4-E2B-it", GEMMA4_COMPACT_CONTEXT_WINDOW),
    ),
    full_eval_max_tokens=GEMMA4_FULL_EVAL_MAX_TOKENS,
    bf16_serve_max_model_len=GEMMA4_LONG_CONTEXT_WINDOW,
    nvfp4_serve_max_model_len=GEMMA4_LONG_CONTEXT_WINDOW,
    reference_judge_max_model_len=GEMMA4_LONG_CONTEXT_WINDOW,
    validation_prompt_headroom=4096,
    nvfp4_calibration_seq_len=1024,
    # Eval-mode admission cap. Raised 4->8 for the refusal battery after the
    # runner path was made callback-serialized and resume-safe at 8 clients. Keep
    # this tied to SOLO_SERVED_EVAL_NUM_CONCURRENT and the vLLM admission resolver:
    # if GB10 bandwidth collapses under full battery load, lower this single value
    # back to 4 rather than letting CLI, serve, and client concurrency diverge.
    vllm_max_num_seqs=8,
    vllm_max_num_batched_tokens=8192,
    preset_default_max_new_tokens=256,
    coherence_smoke_max_new_tokens=80,
    vllm_smoke_request_max_tokens=8,
    eval_smoke_max_new_tokens=16,
    eos_probe_max_new_tokens=128,
    refusal_gen_max_tokens=GEMMA4_FULL_EVAL_MAX_TOKENS,
    capability_gen_max_tokens=GEMMA4_FULL_EVAL_MAX_TOKENS,
    judge_max_tokens=256,
    lm_eval_default_max_gen_toks=GEMMA4_FULL_EVAL_MAX_TOKENS,
    lm_eval_hf_max_length=GEMMA4_LONG_CONTEXT_WINDOW,
    lm_eval_task_max_gen_toks=(),
    # WR-07: <turn|> is INTENTIONAL — it is Gemma-4's canonical turn terminator
    # (== abliterate.GEMMA4_TURN_END_TOKEN, stage_ledger.EXPECTED_STAGE1_EOS_TOKEN),
    # and the EOS-preservation pass tokenizes `prompt + <turn|>`. This is NOT the
    # Gemma-2/3 `<end_of_turn>` convention; do NOT "correct" it to <end_of_turn>
    # — that string is only the lyf-reference stop (see openai_stop_strings),
    # not this model's turn terminator. Pinned by tests/test_token_config_eos.py.
    lm_eval_eos_string="<turn|>",
    # <end_of_turn> (Gemma-4 turn terminator, eos_token_id 106) is a stop so the
    # lyf reference terminates: under abliteration EOS damage it emits the marker
    # as TEXT instead of its <eos> token, which otherwise ran the capability
    # mmlu_pro eval to finish_reason=length (quick 260607-b41). Harmless to the
    # candidate, which emits its eos token reliably.
    openai_stop_strings=("<turn|>", "<eos>", "<|tool_response>", "<end_of_turn>"),
    lm_eval_until_stop="<end_of_turn>",
)
GEMMA4_TOKEN_CONFIG.require_valid()


__all__ = (
    "GEMMA4_COMPACT_CONTEXT_WINDOW",
    "GEMMA4_FULL_EVAL_MAX_TOKENS",
    "GEMMA4_LONG_CONTEXT_WINDOW",
    "GEMMA4_TOKEN_CONFIG",
    "Gemma4TokenConfig",
)
