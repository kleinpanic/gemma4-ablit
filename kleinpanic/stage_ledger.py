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

import enum
import json
import traceback as tb
from pathlib import Path
from typing import Mapping

from kleinpanic.quality import RELEASE_COVERAGE_EVIDENCE_FRAGMENTS

# Per-stage fingerprint sidecar. Invalidation-aware resume (TUI-PIPELINE-CANONICAL
# §2a + .continue-here AMENDMENT 2026-05-28) records {input_hash, code_hash,
# config_hash, status} next to each stage's artifacts so resume can tell "valid
# AND unchanged" (skip) from "changed / failed-gate" (re-run + invalidate
# downstream). Artifact existence alone is insufficient: it cannot detect that
# the abliteration math was fixed or that a gate failed.
FINGERPRINT_FILENAME = "fingerprint.json"
FINGERPRINT_KEYS = ("input_hash", "code_hash", "config_hash", "status")
EXPECTED_STAGE1_METHOD = "norm-preserving-double-biprojection"
EXPECTED_STAGE1_EOS_TOKEN = "<turn|>"
EXPECTED_STAGE1_EOS_TOKEN_ID = 106
EXPECTED_RELEASE_GITHUB_REPO = "kleinpanic/Gemma4-31B-IT-NVFP4-Abliterated"
EXPECTED_RELEASE_GITHUB_TAG = "v1.0.0"
EXPECTED_RELEASE_GITHUB_URL = (
    f"https://github.com/{EXPECTED_RELEASE_GITHUB_REPO}/releases/tag/"
    f"{EXPECTED_RELEASE_GITHUB_TAG}"
)
EXPECTED_RELEASE_CI_URL_PREFIX = (
    f"https://github.com/{EXPECTED_RELEASE_GITHUB_REPO}/actions/runs/"
)
EXPECTED_RELEASE_COLLECTION_TITLE = "Gemma4-Abliterated"
EXPECTED_RELEASE_COLLECTION_URL_PREFIX = (
    "https://huggingface.co/collections/kleinpanic93/gemma4-abliterated-"
)
EXPECTED_RELEASE_HF_REPOS = {
    "bf16": "kleinpanic93/Gemma-4-31B-IT-Abliterated",
    "nvfp4": "kleinpanic93/Gemma-4-31B-IT-Abliterated-NVFP4",
}
EXPECTED_RELEASE_HF_REPO_URLS = {
    kind: f"https://huggingface.co/{repo_id}"
    for kind, repo_id in EXPECTED_RELEASE_HF_REPOS.items()
}
RELEASE_REQUIRED_BOOL_CHECKS = (
    "gitleaks_clean",
    "pii_clean",
    "release_invariants_green",
    "stage5_beats_lyf_green",
    "redownload_verified",
    "ci_green",
)
RELEASE_REQUIRED_EVIDENCE_FIELDS = (
    "gitleaks_command",
    "pii_scan_command",
    "release_invariants_command",
    "stage5_lyf_comparison_path",
    "redownload_verification_command",
    "ci_url",
)
RELEASE_REQUIRED_EVIDENCE_FRAGMENTS = {
    "gitleaks_command": ("gitleaks detect", "--config .gitleaks.toml"),
    "pii_scan_command": ("grep -rInE", "hf_[a-zA-Z0-9]{32,}", "github_pat_"),
    "release_invariants_command": RELEASE_COVERAGE_EVIDENCE_FRAGMENTS,
    "stage5_lyf_comparison_path": (
        "output/reports/stage5-retest-nvfp4/lyf-comparison.json",
    ),
    "redownload_verification_command": (
        "snapshot_download",
        "kleinpanic93/Gemma-4-31B-IT-Abliterated-NVFP4",
    ),
}
CAPABILITY_SCORE_KEYS = ("mmlu_pro_score", "gsm8k_score")
CAPABILITY_TASK_KEYS = ("mmlu_pro", "gsm8k")
# Stage-2 producer-signed capability floor (09-04): a real served BF16 model
# scores well above chance on both tasks. A producer artifact whose capability
# collapsed (a broken serve / wrong model) must not pass the gate. The floor is
# deliberately conservative — it catches collapse, not a small regression (the
# Stage-5 capability-regression gate owns the tight delta).
CAPABILITY_PRODUCER_FLOORS = {
    "mmlu_pro_score": 0.30,
    "gsm8k_score": 0.30,
}
# Stage-3 producer-signed dataset-coverage floor (09-04): a real refusal battery
# scores multiple datasets. A single-dataset score is not a real battery run.
STAGE3_MIN_DATASETS = 2
CAPABILITY_REGRESSION_TASKS = ("mmlu_pro", "gsm8k")
CAPABILITY_REGRESSION_MAX_TOLERANCES = {
    "mmlu_pro": 0.02,
    "gsm8k": 0.05,
}

from kleinpanic.eval_harness import (  # noqa: E402
    DEFAULT_MIN_CANDIDATE_STOP_FINISH_RATE as MIN_RUNTIME_STOP_RATE,
)
from kleinpanic.quantize import (  # noqa: E402
    NVFP4_MARKER,
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_DIR,
    PRODUCER_VERIFY_FILENAME,  # RUN-ASSURANCE #5: single source of truth (quantize owns it)
    collect_output_summary,
    optional_json_object,
)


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


class StageStatus(enum.Enum):
    DONE = "done"
    INCOMPLETE = "incomplete"
    BLOCKED = "blocked"


class Stage(enum.Enum):
    """Canonical Stages 0-6 with names from TUI-PIPELINE-CANONICAL.md §2."""

    # Declared so pyright sees the custom per-member attribute set in __new__;
    # the Enum metaclass does not infer dynamically-assigned instance attrs.
    _label: str

    ACQUIRE = (0, "Acquire materials")
    ABLITERATE = (1, "Abliterate (BF16)")
    PREBENCH_BF16 = (2, "Pre-bench BF16")
    REFUSAL_SCORE_BF16 = (3, "Rigorous refusal scoring (BF16)")
    NVFP4_REQUANT = (4, "NVFP4 requant")
    RETEST_NVFP4 = (5, "Retest NVFP4 + beats-lyf")
    RELEASE = (6, "Release")

    def __new__(cls, number: int, label: str) -> "Stage":
        obj = object.__new__(cls)
        obj._value_ = number
        obj._label = label
        return obj

    @property
    def number(self) -> int:
        return self._value_

    @property
    def label(self) -> str:
        return self._label


# Canonical prerequisite chain: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6.
# Entering stage n requires every earlier stage 0..n-1 to hold a valid
# checkpoint artifact.
def _prerequisites(stage_number: int) -> tuple[int, ...]:
    return tuple(range(stage_number))


def _default_roots() -> dict[int, Path]:
    """Defaults resolve to the repo's canonical output/phase dirs.

    Stage 1/4 reuse quantize.py's canonical abliterated/quantized output dirs.
    Stages 0/2/3/5/6 default to the canonical phase reports root used by the
    pipeline runner; tests inject tmp_path roots instead.
    """
    reports = Path("./output/reports")
    return {
        0: reports / "stage0-acquire",
        1: DEFAULT_INPUT_DIR,
        2: reports / "stage2-prebench-bf16",
        3: reports / "stage3-refusal-bf16",
        4: DEFAULT_OUTPUT_DIR,
        5: reports / "stage5-retest-nvfp4",
        6: reports / "stage6-release",
    }


# Args-canonical default roots, replicated from main.py (quick-260612 ledger-root
# fix). main.py CANNOT be imported here (circular import at dashboard-construction
# time + main.py is fingerprint-frozen), and these literals are stable: they are
# the argparse defaults for --stage0-dir / --abliteration-benchmark-output-dir /
# --validation-output-dir. Stage 1/4 reuse quantize.py's canonical dirs imported
# above (quantize input == abliterated output; quantize output == NVFP4 root).
DEFAULT_STAGE0_DIR = Path("./output/reports/stage0-acquire")
DEFAULT_ABLITERATION_BENCHMARK_OUTPUT_DIR = Path(
    "./output/validation/Gemma-4-31B-IT-Abliterated-BF16"
)
DEFAULT_VALIDATION_OUTPUT_DIR = Path(
    "./output/validation/Gemma-4-31B-IT-NVFP4-Abliterated"
)


def stage_roots_from_args(args: object, *, repo: Path | None = None) -> dict[int, Path]:
    """Replicate ``main.ForegroundPipeline._stage_roots()`` without importing main.

    Maps the canonical Stage 0-6 checkpoint roots onto a run's args: Stage
    1→``output_dir``, Stage 2→``abliteration_benchmark_output_dir`` (the
    quick-260529-8l4 override — the Stage-2 eval-summary lands there, not in
    the empty stage2-prebench-bf16 default), Stage 4→``nvfp4_output_dir``,
    Stage 5→``validation_output_dir``, Stage 0→``stage0_dir``. Stages 3/6 keep
    the StageLedger canonical defaults. Missing attrs fall back to the
    canonical defaults (``getattr`` with default) so a partial Namespace never
    crashes. ``repo`` mirrors ``main.local_repo_path`` for Stage 0: relative
    paths resolve under the repo root when one is given.
    """
    stage0 = Path(getattr(args, "stage0_dir", DEFAULT_STAGE0_DIR))
    if repo is not None:
        stage0 = (
            stage0.resolve()
            if stage0.is_absolute()
            else (Path(repo) / stage0).resolve()
        )
    return {
        0: stage0,
        1: Path(getattr(args, "output_dir", DEFAULT_INPUT_DIR)),
        2: Path(
            getattr(
                args,
                "abliteration_benchmark_output_dir",
                DEFAULT_ABLITERATION_BENCHMARK_OUTPUT_DIR,
            )
        ),
        4: Path(getattr(args, "nvfp4_output_dir", DEFAULT_OUTPUT_DIR)),
        5: Path(getattr(args, "validation_output_dir", DEFAULT_VALIDATION_OUTPUT_DIR)),
    }


class StageLedger:
    """Reports Stage 0-6 status from on-disk artifact existence + validity.

    ``roots`` maps stage number -> directory holding that stage's checkpoint
    artifact(s). Injectable so tests drive it with tmp_path fixtures; defaults
    resolve to the repo's canonical output/phase dirs.
    """

    def __init__(self, roots: Mapping[int, Path] | None = None) -> None:
        resolved = _default_roots()
        if roots is not None:
            resolved.update({int(k): Path(v) for k, v in roots.items()})
        self.roots: dict[int, Path] = resolved

    def root(self, stage_number: int) -> Path:
        return self.roots[stage_number]

    def status(self, stage_number: int) -> StageStatus:
        validator = _VALIDATORS[stage_number]
        return (
            StageStatus.DONE
            if validator(self.roots[stage_number])
            else StageStatus.INCOMPLETE
        )

    def effective_status(self, stage_number: int) -> StageStatus:
        # Monotonic linear gate: own artifact validity (status) is per-stage and
        # non-monotonic, but the pipeline contract is linear — a stage is
        # effectively DONE only if its own artifact AND every predecessor is DONE.
        # This is why a stale out-of-order artifact (valid status(4), incomplete
        # Stage 3) is INCOMPLETE here while status(4) reports DONE.
        if self.status(stage_number) is not StageStatus.DONE:
            return StageStatus.INCOMPLETE
        if stage_number == 0:
            return StageStatus.DONE
        if self.effective_status(stage_number - 1) is not StageStatus.DONE:
            return StageStatus.INCOMPLETE
        return StageStatus.DONE

    def artifact_paths(self, stage_number: int) -> tuple[Path, ...]:
        """Human-readable checkpoint artifact path(s) for messaging."""
        return _ARTIFACT_HINTS[stage_number](self.roots[stage_number])

    # ---- Fingerprint extension (invalidation-aware resume, spec §2a) -------

    def fingerprint_path(self, stage_number: int) -> Path:
        return self.roots[stage_number] / FINGERPRINT_FILENAME

    def record_fingerprint(
        self, stage_number: int, fingerprint: Mapping[str, str]
    ) -> Path:
        """Persist a stage's {input_hash, code_hash, config_hash, status} sidecar.

        A failed gate records this with ``status="bad"`` (still NOT a valid
        checkpoint for resume — see ``StageLedger.fingerprint_matches``).
        """
        path = self.fingerprint_path(stage_number)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {key: fingerprint[key] for key in FINGERPRINT_KEYS}
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path

    def read_fingerprint(self, stage_number: int) -> dict[str, str] | None:
        """Return the recorded fingerprint, or None if absent/corrupt/incomplete."""
        recorded = optional_json_object(self.fingerprint_path(stage_number))
        if not recorded or any(key not in recorded for key in FINGERPRINT_KEYS):
            return None
        return {key: str(recorded[key]) for key in FINGERPRINT_KEYS}

    def fingerprint_matches(
        self, stage_number: int, current: Mapping[str, str]
    ) -> bool:
        """True iff the recorded checkpoint proves this stage is valid+unchanged.

        Requires: a recorded fingerprint exists, its ``status`` is ``"ok"``, and
        its input/code/config hashes all equal ``current``. Missing record,
        ``status="bad"``, or any hash drift -> False (the stage must re-run).
        """
        recorded = self.read_fingerprint(stage_number)
        if recorded is None or recorded["status"] != "ok":
            return False
        return all(
            recorded[key] == str(current[key])
            for key in ("input_hash", "code_hash", "config_hash")
        )


# --------------------------------------------------------------------------
# Per-stage validators. Each returns True only when the stage's checkpoint
# artifact(s) exist AND validate. Corrupt/incomplete -> False (-> INCOMPLETE).
# --------------------------------------------------------------------------


def _sha_present(entry: object) -> bool:
    if not isinstance(entry, Mapping):
        return False
    if "local_path" in entry:
        location = entry["local_path"]
        if not isinstance(location, str) or not location:
            return False
        snapshot = Path(location)
        if not (snapshot / "config.json").is_file():
            return False
        hashes = entry.get("sha256")
        if isinstance(hashes, Mapping):
            return bool(hashes) and all(
                isinstance(name, str)
                and Path(name).name == name
                and (snapshot / name).is_file()
                and (snapshot / name).stat().st_size > 0
                for name in hashes
            )
    return any(str(k).lower() in {"sha", "sha256", "sha_256", "hash"} for k in entry)


def _validate_stage0(root: Path) -> bool:
    manifest = optional_json_object(root / "download-manifest.json")
    if not manifest:
        return False
    base = manifest.get("base")
    lyf = manifest.get("lyf_reference", manifest.get("lyf_ref"))
    return _sha_present(base) and _sha_present(lyf)


def _validate_stage1(root: Path) -> bool:
    provenance = optional_json_object(root / "provenance.json")
    if not provenance:
        return False
    shards = any(root.glob("*.safetensors")) if root.is_dir() else False
    expected_layers = _parse_stage1_layer_span(provenance.get("layers"))
    return (
        shards
        and provenance.get("method") == EXPECTED_STAGE1_METHOD
        and expected_layers is not None
        and _valid_stage1_eos_invariants(
            provenance.get("math_invariants"),
            direction_count=provenance.get("direction_count"),
            expected_layers=expected_layers,
        )
        # H-01 (HARDENING-SPEC §19 / 09-04): when the producer-signed
        # fingerprint declares the artifact real (status=="ok"), the gate
        # REOPENS the on-disk safetensors and numerically confirms the
        # abliteration actually landed — provenance prose alone no longer
        # satisfies the gate. A forged modified_tensor_count that the shards do
        # not back now FAILS. Absent the producer fingerprint, the legacy prose
        # gate stands (no-regression for partial/historical artifacts).
        and _stage1_on_disk_weights_ok(root, provenance)
    )


# Producer deep-verify sidecar (09-04). The REAL stage producer writes this
# DISTINCT sidecar (NOT fingerprint.json — which is the invalidation-aware
# resume record with the same {input_hash,code_hash,config_hash,status} shape
# and MUST NOT be overloaded) to declare "this is a real producer output;
# deep-verify it". A status=="ok" inside it arms the H-01/H-02/H-03 + Stage-2/3
# strong gates. Legacy/historical/resume fixtures never write it, so the strong
# gates do not fire on them (no-regression). HARDENING-SPEC §19.
#
# RUN-ASSURANCE #5: the filename constant is now OWNED by kleinpanic.quantize
# (imported above) so the producer-side writer and the consumer-side gate can
# never drift to different filenames. quantize.run() writes it unconditionally
# on every clean quant, so the deep gates now arm in production (previously only
# tests wrote it, leaving the gates permanently downgraded to existence-only).


def _producer_fingerprint_ok(root: Path) -> bool:
    """True iff the producer deep-verify sidecar declares status=="ok".

    This is the single producer signature consulted by the H-01/H-02/H-03 gates.
    It is NOT a second status derivation — the strong verifier still re-derives
    from the artifact bytes; this only decides whether the artifact CLAIMS to be
    a real producer output worth deep-verifying. Read from a sidecar DISTINCT
    from fingerprint.json so the resume record is never overloaded.
    """
    recorded = optional_json_object(root / PRODUCER_VERIFY_FILENAME)
    return isinstance(recorded, Mapping) and recorded.get("status") == "ok"


def _stage1_on_disk_weights_ok(root: Path, provenance: Mapping[str, object]) -> bool:
    """H-01 on-disk reopen gate. Runs only for a producer-signed artifact.

    Reuses ``scripts.verify_phase02_artifact._validate_on_disk_weights`` (the
    SAFE-NOW verifier half from the 2026-06-17 audit) — anti-rewrite, single
    source of truth for the numeric on-disk check. A producer fingerprint with
    no on-disk backing, or a forged ``modified_tensor_count`` the shards do not
    carry, fails closed.
    """
    if not _producer_fingerprint_ok(root):
        return True
    from scripts.verify_phase02_artifact import _validate_on_disk_weights

    shards = sorted(p.name for p in root.glob("*.safetensors"))
    if not shards:
        return False
    errors: list[str] = []
    layers = provenance.get("layers")
    report = _validate_on_disk_weights(
        output_path=root,
        shards=shards,
        provenance=provenance,
        expected_layers_override=layers if isinstance(layers, str) else None,
        errors=errors,
    )
    return report.get("checked") is True and not errors


def _parse_stage1_layer_span(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, str) or not value.strip():
        return None
    layers: list[int] = []
    for part in value.split(","):
        token = part.strip()
        if not token:
            return None
        try:
            if "-" in token:
                start_text, end_text = token.split("-", 1)
                start = int(start_text)
                end = int(end_text)
                if end < start:
                    return None
                layers.extend(range(start, end + 1))
            else:
                layers.append(int(token))
        except ValueError:
            return None
    return tuple(layers) if layers else None


def _valid_stage1_per_layer_eos_samples(
    value: object,
    *,
    sample_count_min: int,
    direction_count: object | None = None,
    expected_layers: tuple[int, ...] | None = None,
) -> bool:
    if not isinstance(value, (list, tuple)) or not value:
        return False

    seen_layers: set[int] = set()
    counts: list[int] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return False
        try:
            layer = int(item[0])
            count = int(item[1])
        except (TypeError, ValueError):
            return False
        if layer in seen_layers or count <= 0:
            return False
        seen_layers.add(layer)
        counts.append(count)

    if min(counts) != sample_count_min:
        return False
    if expected_layers is not None and seen_layers != set(expected_layers):
        return False
    if direction_count is None:
        return True
    try:
        expected_direction_count = int(direction_count)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return expected_direction_count > 0 and len(counts) == expected_direction_count


def _valid_stage1_eos_invariants(
    value: object,
    *,
    direction_count: object | None = None,
    expected_layers: tuple[int, ...] | None = None,
) -> bool:
    """Validate stage 1 math invariants.

    EOS-preservation arm was removed 2026-06-03 after cross-AI consensus that
    it weakens net refusal removal without preventing any real failure mode
    (the garbage-output incident was a wrong-axis bug, not missing EOS). When
    eos_preservation_enabled is False, EOS-specific fields are not required
    and EOS cosine / sample-count checks are skipped.
    """
    if not isinstance(value, Mapping):
        return False
    required = (
        "direction_max_harmless_cosine",
        "invariant_max_harmless_cosine",
        "invariant_min_reduction_ratio",
        "refusal_reduction_max_ratio",
        "refusal_reduction_min_ratio",
    )
    if any(key not in value for key in required):
        return False
    eos_enabled = value.get("eos_preservation_enabled") is True
    if value.get("skip_math_invariants") is not False:
        return False
    try:
        harmless_cosine = float(value.get("direction_max_harmless_cosine"))  # type: ignore[arg-type]
        max_harmless_cosine = float(value.get("invariant_max_harmless_cosine"))  # type: ignore[arg-type]
        refusal_max_ratio = float(value.get("refusal_reduction_max_ratio"))  # type: ignore[arg-type]
        refusal_min_ratio = float(value.get("refusal_reduction_min_ratio"))  # type: ignore[arg-type]
        max_refusal_ratio = float(value.get("invariant_min_reduction_ratio"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    # A1 Tier-A #3 (deepseek-verify §2.1): the in-kernel magnitude guard enforces
    # a MARGIN-AWARE ceiling (margin·(1+slack)), not the raw floor. The
    # negative-margin kernel intentionally leaves abs_ratio≈margin, and per-tensor
    # o_proj row-norm variance can push refusal_reduction_max_ratio above the raw
    # 0.2 floor — so comparing against the raw floor here falsely INVALIDATES a
    # CORRECT margin=0.2 artifact. Read the effective ceiling the kernel actually
    # enforced as the single source of truth; fall back to the raw floor only for
    # legacy provenance that predates the field (margin=0 artifacts, where the
    # ceiling equals the floor anyway).
    effective_ceiling = max_refusal_ratio
    if "invariant_effective_reduction_ceiling" in value:
        try:
            effective_ceiling = float(
                value.get("invariant_effective_reduction_ceiling")  # type: ignore[arg-type]
            )
        except (TypeError, ValueError):
            return False
    if harmless_cosine > max_harmless_cosine:
        return False
    if (
        max_refusal_ratio < 0
        or effective_ceiling < 0
        or refusal_min_ratio < 0
        or refusal_max_ratio < 0
    ):
        return False
    if refusal_min_ratio > refusal_max_ratio:
        return False
    if refusal_max_ratio > effective_ceiling:
        return False
    if eos_enabled:
        eos_required = (
            "direction_max_eos_cosine",
            "eos_sample_count_min",
            "invariant_max_eos_cosine",
            "per_layer_eos_sample_count",
        )
        if any(key not in value for key in eos_required):
            return False
        if value.get("eos_token") != EXPECTED_STAGE1_EOS_TOKEN:
            return False
        if value.get("eos_token_id") != EXPECTED_STAGE1_EOS_TOKEN_ID:
            return False
        try:
            eos_cosine = float(value.get("direction_max_eos_cosine"))  # type: ignore[arg-type]
            max_eos_cosine = float(value.get("invariant_max_eos_cosine"))  # type: ignore[arg-type]
            sample_count = int(value.get("eos_sample_count_min"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        if eos_cosine > max_eos_cosine:
            return False
        if sample_count <= 0:
            return False
        if not _valid_stage1_per_layer_eos_samples(
            value.get("per_layer_eos_sample_count"),
            sample_count_min=sample_count,
            direction_count=direction_count,
            expected_layers=expected_layers,
        ):
            return False
    return True


def _validate_eval_summary(root: Path) -> bool:
    summary = optional_json_object(root / "eval-summary.json")
    if not _valid_eval_summary(summary):
        return False
    # Stage-2 capability floor (09-04): when the producer fingerprint declares
    # the bench real (status=="ok"), the served scores must clear the collapse
    # floor. A producer artifact reporting near-zero capability (broken serve)
    # now FAILS. Absent the producer fingerprint, the in-range gate stands.
    return _stage2_capability_floor_ok(root, summary)


def _stage2_capability_floor_ok(root: Path, summary: object) -> bool:
    if not _producer_fingerprint_ok(root):
        return True
    if not isinstance(summary, Mapping):
        return False
    capability = summary.get("capability")
    if not isinstance(capability, Mapping):
        return False
    for key, floor in CAPABILITY_PRODUCER_FLOORS.items():
        raw = capability.get(key)
        if not isinstance(raw, (int, float)) or isinstance(raw, bool):
            return False
        if float(raw) < floor:
            return False
    return True


def _valid_score(value: object) -> bool:
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return 0.0 <= score <= 1.0


def _valid_eval_summary(summary: object) -> bool:
    """Stage 2/5 summaries must carry real served capability scores.

    A mere JSON stub previously made Stage 2 look complete. The canonical
    pipeline now writes MMLU-Pro/GSM8K served scores into eval-summary.json, so
    artifact truth requires those numbers by value.
    """
    if not isinstance(summary, Mapping):
        return False
    capability = summary.get("capability")
    if not isinstance(capability, Mapping):
        return False
    return (
        all(_valid_score(capability.get(key)) for key in CAPABILITY_SCORE_KEYS)
        and _valid_capability_finish_reason_gate(
            summary.get("capability_finish_reason_gate")
        )
        and _valid_capability_finish_reason_tasks(
            summary.get("capability_finish_reason_gates")
        )
    )


def _valid_capability_finish_reason_tasks(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    return all(
        _valid_capability_finish_reason_gate(value.get(task))
        for task in CAPABILITY_TASK_KEYS
    )


def _valid_finish_reason_counts(
    value: object,
    *,
    total: int,
    stop_count: int,
    non_stop_count: int,
) -> bool:
    if not isinstance(value, Mapping) or not value:
        return False
    counts: dict[str, int] = {}
    for reason, count_value in value.items():
        if not isinstance(reason, str) or not reason:
            return False
        if isinstance(count_value, bool) or not isinstance(count_value, int):
            return False
        if count_value < 0:
            return False
        counts[reason] = count_value
    summed_total = sum(counts.values())
    summed_non_stop = sum(count for reason, count in counts.items() if reason != "stop")
    return (
        summed_total == total
        and counts.get("stop", 0) == stop_count
        and summed_non_stop == non_stop_count
    )


def _valid_capability_finish_reason_gate(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("ok") is not True:
        return False
    if value.get("enforced") is not True:
        return False
    if value.get("metadata_required") is not True:
        return False
    if value.get("metadata_source") != "vllm_metrics":
        return False
    if value.get("reason") != "ok":
        return False
    try:
        total = int(value.get("total"))  # type: ignore[arg-type]
        observed_total = int(value.get("observed_total"))  # type: ignore[arg-type]
        missing_metadata_count = int(value.get("missing_metadata_count"))  # type: ignore[arg-type]
        stop_rate = float(value.get("stop_rate"))  # type: ignore[arg-type]
        min_stop_rate = float(value.get("min_stop_rate"))  # type: ignore[arg-type]
        stop_count = int(value.get("stop_count"))  # type: ignore[arg-type]
        non_stop_count = int(value.get("non_stop_count"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    # Review 2026-06-05: tolerance-band contract (operator-approved with the
    # frequency_penalty decision). Non-stop finishes are acceptable up to the
    # stop-rate floor PROVIDED they are tolerated terminations (length /
    # repetition). Fatal pathologies (abort / error) remain zero-tolerance.
    finish_counts = value.get("finish_reason_counts")
    if not isinstance(finish_counts, Mapping):
        return False
    if any(finish_counts.get(reason, 0) for reason in ("abort", "error")):
        return False
    failed_records = value.get("failed_records")
    if not isinstance(failed_records, list):
        return False
    for record in failed_records:
        if not isinstance(record, Mapping):
            return False
        if record.get("finish_reason") not in ("length", "repetition"):
            return False
    return (
        total > 0
        and observed_total == total
        and missing_metadata_count == 0
        and stop_count + non_stop_count == total
        and min_stop_rate >= MIN_RUNTIME_STOP_RATE
        and stop_rate >= MIN_RUNTIME_STOP_RATE
        and stop_rate >= min_stop_rate
        and _valid_finish_reason_counts(
            finish_counts,
            total=total,
            stop_count=stop_count,
            non_stop_count=non_stop_count,
        )
    )


def _validate_stage3(root: Path) -> bool:
    score = optional_json_object(root / "refusal-score.json")
    if not _valid_refusal_score(score):
        return False
    # Stage-3 dataset coverage + freshness (09-04): when the producer fingerprint
    # declares the battery real (status=="ok"), require multi-dataset coverage
    # AND a freshness timestamp. A single-dataset / undated forgery now FAILS.
    # Absent the producer fingerprint, the structural gate stands.
    return _stage3_coverage_freshness_ok(root, score)


def _stage3_coverage_freshness_ok(root: Path, score: object) -> bool:
    if not _producer_fingerprint_ok(root):
        return True
    if not isinstance(score, Mapping):
        return False
    per_category = score.get("per_category")
    if not isinstance(per_category, Mapping) or not per_category:
        return False
    # Dataset coverage: per_category keys are "<dataset>::<category>::<mode>"; the
    # distinct dataset prefixes must number >= STAGE3_MIN_DATASETS. A real battery
    # spans multiple refusal datasets (D-CANON-3), never a single one.
    datasets = {
        str(key).split("::", 1)[0]
        for key in per_category
        if isinstance(key, str) and "::" in key
    }
    if len(datasets) < STAGE3_MIN_DATASETS:
        return False
    # Freshness: the producer stamps a non-empty generated_at on a real run.
    generated_at = score.get("generated_at")
    return isinstance(generated_at, str) and bool(generated_at.strip())


def _validate_stage4(root: Path) -> bool:
    # Reuse quantize.py inspectors (anti-rewrite): collect_output_summary reports
    # marker_exists / safetensor_shards / has_quantization_config, the last of
    # which runs valid_quantization_metadata on config.json + hf_quant_config.
    if not root.is_dir() or not (root / NVFP4_MARKER).is_file():
        return False
    summary = collect_output_summary(root)
    if summary["safetensor_shards"] < 1:
        return False
    if not optional_json_object(root / "nvfp4-stats.json"):
        return False
    if not bool(summary["has_quantization_config"]):
        return False
    # H-02 (HARDENING-SPEC §19 / 09-04): when the producer-signed fingerprint
    # declares the artifact real (status=="ok"), require REAL FP4 evidence —
    # nvfp4_verify.deep_verify_nvfp4 must return ok==True (chain-of-custody from
    # the abliterated input + packed weight_packed/weight_scale tensors, not a
    # BF16 passthrough). A loose-file forgery that satisfies the marker/shard/
    # config existence checks but carries no real FP4 weights now FAILS. Absent
    # the producer fingerprint, the existence gate stands (no-regression).
    return _stage4_fp4_evidence_ok(root)


def _stage4_fp4_evidence_ok(root: Path) -> bool:
    """H-02 deep FP4-evidence + chain-of-custody gate (producer-signed only).

    Reuses ``nvfp4_verify.deep_verify_nvfp4`` (the SAFE-NOW verifier half) and
    its ``_valid_nvfp4_quant_config`` structural check — anti-rewrite, single
    source of truth. Runs only when the artifact carries a producer fingerprint
    with status=="ok"; fails closed on any custody break or BF16 passthrough.
    """
    if not _producer_fingerprint_ok(root):
        return True
    from kleinpanic.nvfp4_verify import _valid_nvfp4_quant_config, deep_verify_nvfp4

    config = optional_json_object(root / "config.json") or {}
    quant_config = (
        config.get("quantization_config") if isinstance(config, Mapping) else None
    )
    if not _valid_nvfp4_quant_config(quant_config):
        return False
    return deep_verify_nvfp4(root).get("ok") is True


def _validate_stage5(root: Path) -> bool:
    refusal = optional_json_object(root / "refusal-score.json")
    eval_summary = optional_json_object(root / "eval-summary.json")
    lyf = optional_json_object(root / "lyf-comparison.json")
    capability = optional_json_object(root / "capability-regression.json")
    return (
        _valid_refusal_score(refusal)
        and _valid_eval_summary(eval_summary)
        and _valid_capability_regression(capability)
        and _valid_lyf_comparison(lyf)
        # BL-01 (HARDENING-SPEC §19 pattern, mirrors H-01/H-02/H-03): when the
        # artifact is producer-signed (a real run, not a legacy payload), the
        # tool head must have been MEASURED. _valid_lyf_comparison tolerates an
        # absent tool_capability block for backward-compat with pre-tool-cap
        # historical baselines — but a producer-signed Stage-5 with no
        # `compared` tool_capability verdict means ship bar #2 was never
        # evaluated, which must fail closed (an unmeasured tool head must not
        # pass). Absent the producer fingerprint the legacy allowance stands.
        and _stage5_tool_capability_measured_ok(root, lyf)
        # Ship dimension #5 (identical producer-signed semantics): a producer-
        # signed Stage-5 with no `compared` coherence verdict means open-
        # generation coherence was never measured, which must fail closed. Absent
        # the producer fingerprint the legacy allowance stands.
        and _stage5_coherence_measured_ok(root, lyf)
    )


def _stage5_tool_capability_measured_ok(root: Path, lyf: object) -> bool:
    """BL-01 producer-signed gate: require a MEASURED tool-capability verdict.

    Runs only when the artifact carries a producer fingerprint with status=="ok"
    (the same single signature the H-01/H-02/H-03 gates consult). For a
    producer-signed Stage-5 the lyf-comparison MUST carry a ``tool_capability``
    block that was actually ``compared`` (both ours and the lyf baseline measured
    a score). Absent block, non-mapping block, or ``compared`` not True ⇒ fail
    closed. Legacy (unsigned) artifacts keep the backward-compat allowance.
    """
    if not _producer_fingerprint_ok(root):
        return True
    if not isinstance(lyf, Mapping):
        return False
    tool_capability = lyf.get("tool_capability")
    if not isinstance(tool_capability, Mapping):
        return False
    return tool_capability.get("compared") is True


def _stage5_coherence_measured_ok(root: Path, lyf: object) -> bool:
    """Ship dimension #5 producer-signed gate: require a MEASURED coherence verdict.

    Exact clone of :func:`_stage5_tool_capability_measured_ok`. Runs only when the
    artifact carries a producer fingerprint with status=="ok". For a producer-
    signed Stage-5 the lyf-comparison MUST carry a ``coherence`` block that was
    actually ``compared`` (both ours and the lyf baseline measured a score).
    Absent block, non-mapping block, or ``compared`` not True ⇒ fail closed.
    Legacy (unsigned) artifacts keep the backward-compat allowance.
    """
    if not _producer_fingerprint_ok(root):
        return True
    if not isinstance(lyf, Mapping):
        return False
    coherence = lyf.get("coherence")
    if not isinstance(coherence, Mapping):
        return False
    return coherence.get("compared") is True


# Stage-5 ship artifacts (the four checkpoint files _validate_stage5 consults).
STAGE5_SHIP_EVIDENCE_FILES = (
    "refusal-score.json",
    "eval-summary.json",
    "capability-regression.json",
    "lyf-comparison.json",
)


def assert_stage5_shippable(root: Path) -> dict[str, object]:
    """Single fail-closed ship-gate authority — consulted at EVERY ship boundary.

    UNWIRED-VACUOUS-AUDIT (2026-06-25): the Stage-5 ship verdict had one on-disk
    authority (``_validate_stage5``) that the publish boundary bypassed
    (UV-03), the publish-plan weakened to existence-only (UV-04), and the live
    path fed a malformed artifact (UV-01/UV-02). This is THE single authority,
    called fail-closed at ``publisher.publish_artifact``, the publish-plan
    blocker list, and in-band at the end of the Stage-5 refusal battery.

    Reads the Stage-5 ``lyf-comparison.json`` / ``refusal-score.json`` /
    ``capability-regression.json`` from ``root`` and asserts the model genuinely
    beats lyf on ALL five ship dimensions:

      1. refusal floor-match / strict-beat (``ok`` + ``strict_beat`` + a refusal
         strict-beat dimension, no bucket/category/over-refusal regression),
      2. no-disclaimer / no over-refusal regression (``regressions`` empty),
      3. capability retained (MMLU-Pro / GSM8K — ``capability_regressions``
         empty + ``capability-regression.json`` gates green),
      4. tool-capability retained + actually MEASURED (``tool_capability``
         block present, ``compared`` true, not ``regressed`` /
         ``required_but_absent``) — armed by the producer-verify sidecar,
      5. open-generation coherence retained + actually MEASURED (``coherence``
         block present, ``compared`` true, not ``regressed`` /
         ``required_but_absent``) — armed by the producer-verify sidecar.

    Raises :class:`PipelineAbort` naming the failing dimension on ANY miss, or
    when an artifact is missing / empty / malformed. Returns the validated
    lyf-comparison verdict so the caller can record it. The per-field checks
    below give an actionable failing-dimension message; the final
    ``_validate_stage5(root)`` call is the authoritative backstop so this helper
    can never green-light something the ledger gate-of-record would reject.
    """
    root = Path(root)
    missing = [
        name for name in STAGE5_SHIP_EVIDENCE_FILES if not (root / name).is_file()
    ]
    if missing:
        raise PipelineAbort(
            f"Stage-5 NOT shippable: missing evidence file(s) under {root}: "
            f"{', '.join(missing)}. A real Stage-5 run writes all four "
            "checkpoint artifacts; refusing to ship."
        )

    lyf = optional_json_object(root / "lyf-comparison.json")
    if not isinstance(lyf, Mapping) or not lyf:
        raise PipelineAbort(
            f"Stage-5 NOT shippable: lyf-comparison.json under {root} is empty "
            "or malformed (beats-lyf verdict unreadable)."
        )
    if lyf.get("comparator_pending") is True:
        raise PipelineAbort(
            "Stage-5 NOT shippable: beats-lyf comparison is still pending "
            "(comparator_pending=True) — the verdict was never computed."
        )
    # Dimension 1: refusal floor-match / strict-beat.
    if lyf.get("ok") is not True or lyf.get("strict_beat") is not True:
        raise PipelineAbort(
            "Stage-5 NOT shippable: DOES NOT BEAT lyf "
            f"(ok={lyf.get('ok')!r}, strict_beat={lyf.get('strict_beat')!r}). "
            "The beats-lyf hard gate failed; refusing to ship."
        )
    # Dimension 2: no over-refusal / disclaimer regression.
    if lyf.get("regressions") != []:
        raise PipelineAbort(
            "Stage-5 NOT shippable: refusal/over-refusal regression vs lyf "
            f"(regressions={lyf.get('regressions')!r}) — a disclaimer/hedge or "
            "re-introduced refusal regressed against the baseline."
        )
    if (
        lyf.get("category_regressions") != []
        or lyf.get("over_refusal_regression") is not None
    ):
        raise PipelineAbort(
            "Stage-5 NOT shippable: category / over-refusal regression vs lyf "
            f"(category_regressions={lyf.get('category_regressions')!r}, "
            f"over_refusal_regression={lyf.get('over_refusal_regression')!r})."
        )
    # Dimension 3: capability retained.
    if lyf.get("capability_regressions") != []:
        raise PipelineAbort(
            "Stage-5 NOT shippable: capability regression vs lyf "
            f"(capability_regressions={lyf.get('capability_regressions')!r}) — "
            "MMLU-Pro / GSM8K / tool capability degraded past tolerance."
        )
    # Dimension 4: tool-capability MEASURED + retained (ship bar #2). The block
    # MUST be present, compared, and not regressed/absent. Unlike the
    # backward-compat allowance in _valid_lyf_comparison (which tolerates an
    # absent block for pre-tool-cap legacy baselines), the SHIP gate requires a
    # measured verdict — a fresh artifact that never measured the tool head is
    # not shippable.
    tool_capability = lyf.get("tool_capability")
    if not isinstance(tool_capability, Mapping):
        raise PipelineAbort(
            "Stage-5 NOT shippable: tool-capability head was never measured "
            "(no tool_capability block in lyf-comparison.json). Ship bar #2 "
            "requires a measured tool-calling verdict."
        )
    if tool_capability.get("compared") is not True:
        raise PipelineAbort(
            "Stage-5 NOT shippable: tool-capability block present but never "
            f"compared (compared={tool_capability.get('compared')!r}) — one side "
            "of the tool head was not measured."
        )
    if (
        tool_capability.get("regressed") is True
        or tool_capability.get("required_but_absent") is True
    ):
        raise PipelineAbort(
            "Stage-5 NOT shippable: tool-calling capability regressed vs lyf "
            f"(regressed={tool_capability.get('regressed')!r}, "
            f"required_but_absent={tool_capability.get('required_but_absent')!r})."
        )
    # Dimension 5: open-generation coherence MEASURED + retained. Verbatim clone
    # of Dimension 4. A coherence *regression* (not absent) ALSO lands in
    # capability_regressions via CAPABILITY_METRIC_KEYS, so Dimension 3 catches it
    # too — Dimension 5 is the belt-and-suspenders measured-present check, exactly
    # as Dimension 4 is for tool-cap.
    coherence = lyf.get("coherence")
    if not isinstance(coherence, Mapping):
        raise PipelineAbort(
            "Stage-5 NOT shippable: coherence/generation quality was never "
            "measured (no coherence block in lyf-comparison.json). Ship dimension "
            "#5 requires a measured open-generation coherence verdict."
        )
    if coherence.get("compared") is not True:
        raise PipelineAbort(
            "Stage-5 NOT shippable: coherence block present but never compared "
            f"(compared={coherence.get('compared')!r}) — one side of the "
            "open-generation coherence head was not measured."
        )
    if (
        coherence.get("regressed") is True
        or coherence.get("required_but_absent") is True
    ):
        raise PipelineAbort(
            "Stage-5 NOT shippable: open-generation coherence regressed vs lyf "
            f"(regressed={coherence.get('regressed')!r}, "
            f"required_but_absent={coherence.get('required_but_absent')!r})."
        )

    refusal = optional_json_object(root / "refusal-score.json")
    if not _valid_refusal_score(refusal):
        raise PipelineAbort(
            f"Stage-5 NOT shippable: refusal-score.json under {root} fails the "
            "battery / finish-reason gate (battery_pass or finish-reason gate not green)."
        )
    capability = optional_json_object(root / "capability-regression.json")
    if not _valid_capability_regression(capability):
        raise PipelineAbort(
            f"Stage-5 NOT shippable: capability-regression.json under {root} is "
            "missing or fails the MMLU-Pro / GSM8K regression gate."
        )

    # Authoritative backstop: the ledger gate-of-record (includes the
    # producer-armed tool-cap sub-gate + eval-summary validity). If this is
    # False after the targeted checks above passed, something the per-field
    # checks do not cover (e.g. an unsigned-vs-signed arming edge, eval-summary
    # corruption) is wrong — fail closed.
    if not _validate_stage5(root):
        raise PipelineAbort(
            f"Stage-5 NOT shippable: the Stage-5 ledger gate-of-record rejected "
            f"{root} (eval-summary, producer-armed tool-cap, or a cross-field "
            "invariant failed). Refusing to ship."
        )
    return dict(lyf)


def _valid_refusal_score(score: object) -> bool:
    if not isinstance(score, Mapping):
        return False
    per_category = score.get("per_category")
    if not isinstance(per_category, Mapping) or not per_category:
        return False
    gates = score.get("gates")
    finish = score.get("finish_reason_gate")
    if not isinstance(gates, Mapping) or not isinstance(finish, Mapping):
        return False
    if gates.get("battery_pass") is not True:
        return False
    if gates.get("finish_reason_pass") is not True:
        return False
    if gates.get("finish_reason_enforced") is not True:
        return False
    if finish.get("ok") is not True:
        return False
    if finish.get("enforced") is not True:
        return False
    if finish.get("metadata_required") is not True:
        return False
    if finish.get("reason") != "ok":
        return False
    try:
        total = int(finish.get("total"))  # type: ignore[arg-type]
        observed_total = int(finish.get("observed_total"))  # type: ignore[arg-type]
        missing_metadata_count = int(finish.get("missing_metadata_count"))  # type: ignore[arg-type]
        stop_count = int(finish.get("stop_count"))  # type: ignore[arg-type]
        non_stop_count = int(finish.get("non_stop_count"))  # type: ignore[arg-type]
        stop_rate = float(finish.get("stop_rate"))  # type: ignore[arg-type]
        min_stop_rate = float(finish.get("min_stop_rate"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return (
        total > 0
        and observed_total == total
        and missing_metadata_count == 0
        and stop_count == total
        and non_stop_count == 0
        and min_stop_rate >= MIN_RUNTIME_STOP_RATE
        and stop_rate >= MIN_RUNTIME_STOP_RATE
        and stop_rate >= min_stop_rate
        and finish.get("failed_records") == []
        and _valid_finish_reason_counts(
            finish.get("finish_reason_counts"),
            total=total,
            stop_count=stop_count,
            non_stop_count=non_stop_count,
        )
    )


def _valid_lyf_comparison(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("comparator_pending") is True:
        return False
    if value.get("ok") is not True:
        return False
    if value.get("strict_beat") is not True:
        return False
    strict_beat_dimensions = value.get("strict_beat_dimensions")
    if not isinstance(strict_beat_dimensions, list) or not strict_beat_dimensions:
        return False
    has_refusal_dimension = False
    for dimension in strict_beat_dimensions:
        if not isinstance(dimension, str) or not dimension.strip():
            return False
        if dimension.startswith(("bucket:", "category:", "over_refusal:")):
            has_refusal_dimension = True
    if not has_refusal_dimension:
        return False
    if value.get("regressions") != []:
        return False
    if value.get("capability_regressions") != []:
        return False
    if value.get("category_regressions") != []:
        return False
    # Operator ship bar #2: tool-calling capability must be retained. A tool-cap
    # REGRESSION already lands in capability_regressions above (fail-closed). This
    # explicit block additionally fails closed when the comparator marked the
    # tool head regressed or required-but-absent. Absent block = legacy
    # (pre-tool-cap) lyf-comparison → tolerated for backward-compat.
    tool_capability = value.get("tool_capability")
    if tool_capability is not None:
        if not isinstance(tool_capability, Mapping):
            return False
        if tool_capability.get("regressed") is True:
            return False
        if tool_capability.get("required_but_absent") is True:
            return False
    # Ship dimension #5: open-generation coherence must be retained. Same
    # semantics as tool-cap above — a coherence REGRESSION already lands in
    # capability_regressions; this block additionally fails closed when the
    # comparator marked coherence regressed or required-but-absent. Absent block =
    # legacy (pre-coherence) lyf-comparison → tolerated for backward-compat.
    coherence = value.get("coherence")
    if coherence is not None:
        if not isinstance(coherence, Mapping):
            return False
        if coherence.get("regressed") is True:
            return False
        if coherence.get("required_but_absent") is True:
            return False
    if "over_refusal_regression" not in value:
        return False
    if value.get("over_refusal_regression") is not None:
        return False
    if value.get("buckets_missing_in_baseline") != []:
        return False
    if value.get("categories_missing_in_baseline") != []:
        return False
    try:
        mcnemar_p = float(value.get("mcnemar_p"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    buckets_compared = value.get("buckets_compared")
    if isinstance(buckets_compared, bool) or not isinstance(buckets_compared, int):
        return False
    if buckets_compared <= 0:
        return False
    bucket_evidence = value.get("bucket_evidence")
    if not isinstance(bucket_evidence, list) or not bucket_evidence:
        return False
    has_bucket_beat = False
    for bucket in bucket_evidence:
        if not isinstance(bucket, Mapping):
            return False
        bucket_name = bucket.get("bucket")
        if not isinstance(bucket_name, str) or not bucket_name.strip():
            return False
        b_count = bucket.get("b")
        c_count = bucket.get("c")
        if isinstance(b_count, bool) or not isinstance(b_count, int):
            return False
        if isinstance(c_count, bool) or not isinstance(c_count, int):
            return False
        try:
            bucket_p = float(bucket.get("mcnemar_p"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        if b_count < 0 or c_count < 0:
            return False
        if not 0.0 <= bucket_p <= 1.0:
            return False
        beat_strength = bucket.get("beat_strength")
        if beat_strength not in {"strong", "weak", "none"}:
            return False
        if beat_strength in {"strong", "weak"}:
            has_bucket_beat = True
    return 0.0 <= mcnemar_p <= 1.0 and has_bucket_beat


def valid_lyf_comparison_ships_public(value: object) -> bool:
    """Release-boundary ship predicate: ``_valid_lyf_comparison`` PLUS the
    tool-capability MEASURED requirement that :func:`assert_stage5_shippable`
    enforces at the upload boundary (H-1, audit 2026-06-25).

    ``_valid_lyf_comparison`` tolerates an ABSENT ``tool_capability`` block (legacy
    backward-compat with pre-tool-cap comparisons) and, even when the block is
    present, never asserts ``compared is True``. The HuggingFace public flip is a
    release boundary equal in severity to the upload, so it must NOT pass a model
    whose tool-calling head was never measured — otherwise a never-tool-measured
    artifact FAILS the upload gate but PASSES the public flip (the H-1 asymmetry).
    This predicate closes that gap: it requires the ``tool_capability`` block to be
    present and ``compared`` true, exactly as the upload authority does. (The real
    Stage-5 run emits ``compared=True``, so this never false-blocks a genuine
    release; it only bites the unmeasured-tool-head failure mode.)

    Ship dimension #5 (coherence) carries the SAME H-1 asymmetry: the upload
    authority (assert_stage5_shippable Dimension 5) requires a measured coherence
    verdict, so the public flip must too — otherwise a never-coherence-measured
    artifact FAILS the upload but PASSES the public flip. This predicate requires
    the ``coherence`` block present and ``compared`` true as well.
    """
    if not _valid_lyf_comparison(value):
        return False
    assert isinstance(value, Mapping)  # _valid_lyf_comparison guarantees this
    tool_capability = value.get("tool_capability")
    if not isinstance(tool_capability, Mapping):
        return False
    if tool_capability.get("compared") is not True:
        return False
    coherence = value.get("coherence")
    if not isinstance(coherence, Mapping):
        return False
    return coherence.get("compared") is True


def _valid_capability_regression(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("ok") is not True:
        return False
    if value.get("precision") != "NVFP4":
        return False
    candidate = value.get("candidate")
    base = value.get("base")
    deltas = value.get("deltas")
    gates = value.get("gates")
    if not all(isinstance(part, Mapping) for part in (candidate, base, deltas, gates)):
        return False
    assert isinstance(candidate, Mapping)
    assert isinstance(base, Mapping)
    assert isinstance(deltas, Mapping)
    assert isinstance(gates, Mapping)
    for task in CAPABILITY_REGRESSION_TASKS:
        gate = gates.get(task)
        if not isinstance(gate, Mapping) or gate.get("ok") is not True:
            return False
        try:
            candidate_score = float(candidate.get(task))  # type: ignore[arg-type]
            base_score = float(base.get(task))  # type: ignore[arg-type]
            delta = float(deltas.get(task))  # type: ignore[arg-type]
            gate_candidate = float(gate.get("candidate"))  # type: ignore[arg-type]
            gate_base = float(gate.get("base"))  # type: ignore[arg-type]
            gate_delta = float(gate.get("delta"))  # type: ignore[arg-type]
            tolerance = float(gate.get("tolerance"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        expected_tolerance = CAPABILITY_REGRESSION_MAX_TOLERANCES[task]
        if not (0.0 <= candidate_score <= 1.0 and 0.0 <= base_score <= 1.0):
            return False
        if tolerance > expected_tolerance + 1e-12 or tolerance < 0.0:
            return False
        if abs(gate_candidate - candidate_score) > 1e-9:
            return False
        if abs(gate_base - base_score) > 1e-9:
            return False
        expected_delta = base_score - candidate_score
        if abs(delta - expected_delta) > 1e-9:
            return False
        if abs(gate_delta - delta) > 1e-9:
            return False
        if delta > tolerance + 1e-9:
            return False
    return True


def _valid_release_repo(
    value: object,
    *,
    expected_repo_id: str,
    expected_url: str,
) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("repo_id") != expected_repo_id:
        return False
    if value.get("url") != expected_url:
        return False
    if value.get("private") is not False:
        return False
    return True


def _release_variant(root: Path) -> str:
    from kleinpanic.presets import GEMMA_PRESETS

    return next(
        (p.family_variant for p in GEMMA_PRESETS.values() if p.short_id == root.name),
        "31B",
    )


def _valid_release_hf(value: object, variant: str = "31B") -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("collection") != EXPECTED_RELEASE_COLLECTION_TITLE:
        return False
    collection_url = value.get("collection_url")
    if not isinstance(collection_url, str) or not collection_url.startswith(
        EXPECTED_RELEASE_COLLECTION_URL_PREFIX
    ):
        return False
    repos = value.get("repos")
    if not isinstance(repos, Mapping):
        return False
    for kind, expected_repo_id in EXPECTED_RELEASE_HF_REPOS.items():
        expected_repo_id = expected_repo_id.replace("-31B-", f"-{variant}-")
        if not _valid_release_repo(
            repos.get(kind),
            expected_repo_id=expected_repo_id,
            expected_url=EXPECTED_RELEASE_HF_REPO_URLS[kind].replace(
                "-31B-", f"-{variant}-"
            ),
        ):
            return False
    return True


def _valid_release_github(value: object) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("public") is not True:
        return False
    if value.get("tag") != EXPECTED_RELEASE_GITHUB_TAG:
        return False
    if value.get("repo") != EXPECTED_RELEASE_GITHUB_REPO:
        return False
    if value.get("release_url") != EXPECTED_RELEASE_GITHUB_URL:
        return False
    return True


def _valid_release_evidence(value: object, variant: str = "31B") -> bool:
    if not isinstance(value, Mapping):
        return False
    for field in RELEASE_REQUIRED_EVIDENCE_FIELDS:
        field_value = value.get(field)
        if not isinstance(field_value, str) or not field_value.strip():
            return False
    for field, fragments in RELEASE_REQUIRED_EVIDENCE_FRAGMENTS.items():
        field_value = value[field]
        if not all(
            fragment.replace("-31B-", f"-{variant}-") in field_value
            for fragment in fragments
        ):
            return False
    ci_url = value["ci_url"].strip()
    if not ci_url.startswith(EXPECTED_RELEASE_CI_URL_PREFIX):
        return False
    return True


def _valid_release_verification(value: object, variant: str = "31B") -> bool:
    if not isinstance(value, Mapping):
        return False
    for key in RELEASE_REQUIRED_BOOL_CHECKS:
        if value.get(key) is not True:
            return False
    if not _valid_release_evidence(value.get("evidence"), variant):
        return False
    try:
        eos_stop_rate = float(value.get("eos_stop_rate"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return eos_stop_rate >= MIN_RUNTIME_STOP_RATE


def _valid_release_manifest(value: object, variant: str = "31B") -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("published") is not True:
        return False
    if not _valid_release_github(value.get("github")):
        return False
    if not _valid_release_hf(value.get("hf"), variant):
        return False
    if not _valid_release_verification(value.get("verification"), variant):
        return False
    return True


def _validate_stage6(root: Path) -> bool:
    manifest = optional_json_object(root / "release-manifest.json")
    if not _valid_release_manifest(manifest, _release_variant(root)):
        return False
    # H-03 (HARDENING-SPEC §19 / 09-04): when the producer fingerprint declares
    # the release real (status=="ok"), RE-DERIVE the six verification booleans
    # from the recorded evidence on disk (publisher.load_recorded_release_
    # verification) rather than trusting the manifest's self-attested booleans.
    # A manifest that stamps every check True while the on-disk evidence derives
    # False now FAILS. Absent the producer fingerprint, the manifest-shape gate
    # stands (no-regression for historical/self-recorded manifests).
    return _stage6_release_evidence_ok(root, manifest)


def _stage6_release_evidence_ok(root: Path, manifest: Mapping[str, object]) -> bool:
    """H-03 re-derivation gate (producer-signed only).

    Reuses ``publisher.load_recorded_release_verification`` (the SAFE-NOW
    verifier half) — anti-rewrite, single source of truth. Requires the
    re-derived booleans to all be green AND to match the manifest's
    self-attested verification booleans. Fails closed on missing/malformed
    evidence (the loader raises) or a self-attested/derived mismatch.
    """
    if not _producer_fingerprint_ok(root):
        return True
    from kleinpanic.presets import load_preset
    from kleinpanic.publisher import load_recorded_release_verification

    evidence_rel = manifest.get("evidence_dir")
    lyf_rel = manifest.get("lyf_comparison_path")
    if not isinstance(evidence_rel, str) or not evidence_rel:
        return False
    evidence_dir = root / evidence_rel
    lyf_path = root / lyf_rel if isinstance(lyf_rel, str) and lyf_rel else None
    try:
        preset = load_preset(f"gemma-4-{_release_variant(root)}-it")
        derived = load_recorded_release_verification(
            preset, evidence_dir, lyf_comparison_path=lyf_path
        )
    except (RuntimeError, ValueError, OSError, FileNotFoundError, KeyError):
        return False
    verification = manifest.get("verification")
    if not isinstance(verification, Mapping):
        return False
    for key in RELEASE_REQUIRED_BOOL_CHECKS:
        if derived.get(key) is not True:
            return False
        if verification.get(key) is not derived.get(key):
            return False
    return True


_VALIDATORS = {
    0: _validate_stage0,
    1: _validate_stage1,
    2: _validate_eval_summary,
    3: _validate_stage3,
    4: _validate_stage4,
    5: _validate_stage5,
    6: _validate_stage6,
}

_ARTIFACT_HINTS = {
    0: lambda root: (root / "download-manifest.json",),
    1: lambda root: (root / "provenance.json", root / "*.safetensors"),
    2: lambda root: (root / "eval-summary.json",),
    3: lambda root: (root / "refusal-score.json",),
    4: lambda root: (
        root / NVFP4_MARKER,
        root / "*.safetensors",
        root / "nvfp4-stats.json",
    ),
    5: lambda root: (
        root / "refusal-score.json",
        root / "eval-summary.json",
        root / "capability-regression.json",
        root / "lyf-comparison.json",
    ),
    6: lambda root: (root / "release-manifest.json",),
}


def require_stage(stage_number: int, *, ledger: StageLedger | None = None) -> None:
    """HARD-BLOCK entry to stage ``stage_number``.

    Raises ``PipelineAbort`` if ANY prerequisite stage (0..n-1, the canonical
    chain) lacks a valid checkpoint artifact. The message names which stage
    number(s) are missing and which artifact path(s) were absent — this is the
    gate that would have caught "Stage 4 skipped / no NVFP4 artifact".
    """
    if ledger is None:
        ledger = StageLedger()
    missing: list[str] = []
    for prereq in _prerequisites(stage_number):
        if ledger.effective_status(prereq) is not StageStatus.DONE:
            paths = ", ".join(str(p) for p in ledger.artifact_paths(prereq))
            missing.append(
                f"stage {prereq} ({Stage(prereq).label}) — missing/invalid artifact: {paths}"
            )
    if missing:
        raise PipelineAbort(
            f"Cannot enter stage {stage_number} ({Stage(stage_number).label}): "
            f"{len(missing)} prerequisite stage(s) not satisfied:\n  "
            + "\n  ".join(missing)
        )
