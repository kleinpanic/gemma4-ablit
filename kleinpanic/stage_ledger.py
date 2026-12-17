"""kleinpanic93 artifact-truth StageLedger + require_stage hard-block gate.

Forensic motivation (TUI-PIPELINE-CANONICAL.md §1): GSD reported "Phase 3
complete" (plans=5 summ=6) while the NVFP4 artifact did NOT exist. Stage status
here is a function of disk reality ONLY — checkpoint-artifact existence and
validity per the canonical Stage 0-6 table (TUI-PIPELINE-CANONICAL.md §2) —
never of GSD summary/plan counts. `require_stage(n)` HARD-BLOCKS entry to a
stage when any prerequisite stage lacks a valid checkpoint, raising
``PipelineAbort`` with an operator-actionable message.

Attribution: this project builds on public ideas and operational patterns from
TrevorS, Sumandora, NousResearch, lyf/huihui, mlabonne, Arditi, Lai, Young,
Piras, vllm-project/llm-compressor, and NVIDIA TensorRT Model Optimizer.

Anti-rewrite: Stage 4 NVFP4 validity reuses the existing quantize.py inspectors
``collect_output_summary`` + ``valid_quantization_metadata`` rather than
re-implementing NVFP4 metadata validation. JSON loading reuses
``quantize.optional_json_object``.
"""

from __future__ import annotations


import traceback as tb


from pathlib import Path


class PipelineAbort(RuntimeError):
    """Hard-block raised when a stage's prerequisites are not satisfied.

    Canonical home for the pipeline's abort exception. ``main.py`` re-exports
    this class (``main.PipelineAbort is PipelineAbort``) so a raise from the
    gate is catchable by ``main.run()``'s existing ``except PipelineAbort``.
    """

    def __init__(self, message: str) -> None:
        import sys as _sys

        super().__init__(message)
        self.__traceback__ = _sys.exc_info()[2] or None

    def __str__(self) -> str:
        location = "unknown location"
        if self.__traceback__ is not None:
            frame = tb.extract_tb(self.__traceback__, limit=1)
            # extract_tb of a non-None traceback always yields >= 1 frame, so the
            # empty-frame fallthrough is a defensive guard with no reachable input.
            if frame:  # pragma: no branch
                outer = frame[0]
                location = f"{Path(outer.filename).name}:{outer.lineno}"
        return f"{location} — {super().__str__()}"

    @property
    def traceback_text(self) -> str:
        """Full traceback chain with env-var-like strings redacted for log safety."""
        from kleinpanic.pipeline_logging import format_pipeline_abort_traceback

        return format_pipeline_abort_traceback(self)
