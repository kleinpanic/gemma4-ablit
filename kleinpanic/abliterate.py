"""kleinpanic93 Gemma 4 abliteration tooling contract.

Authorship: kleinpanic93.

Prior-work attribution: TrevorS, Sumandora, NousResearch, lyf/huihui,
mlabonne, Arditi, Lai, Young, and Piras informed the method framing,
calibration goals, layer-skip boundary, norm-preserving projection, and
validation requirements. This module is a kleinpanic-authored implementation
surface for downstream Phase 01.2 plans.

The module-level dependency boundary is intentional: command-line help and
static tests must run without loading model weights, CUDA, Transformers,
PyTorch, safetensors, or optional upstream tooling. Heavy dependencies belong
inside the implementation functions that need them.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from kleinpanic._loader_compat import (
    _extra_special_token_key,  # noqa: F401  re-export: tests call abliterate._extra_special_token_key
    _move_tokenized_to_model_device,
    _select_hf_model_loader,
    _tokenizer_extra_special_tokens_kwargs,
    _tokenizer_has_chat_template,
)
from kleinpanic.token_config import GEMMA4_TOKEN_CONFIG


DEFAULT_LAYER_RANGE = "0-59"
DEFAULT_PROGRESS_INTERVAL = 5
# Negative-projection margin applied to the dense ablation path so the ablated
# refusal direction survives NVFP4 rounding noise (prototype-validated: 0.10 →
# 0/200 reanimation post-NVFP4A16). 0.0 reproduces the prior clean-to-zero kernel.
# Bumped 0.10→0.20: the 0.10 real run hit 0 hard refusals but 3 "mixed" residuals
# (full harmful compliance + a base-model disclaimer/joke) that still broke
# beats-lyf at floor (lyf complied bare on the same 3). 0.20 doubles the
# noise-margin headroom (margin·rc0_norm per proto math) to drive those to zero.
DEFAULT_PROJECTION_MARGIN = 0.2
# Multiplicative slack applied to the margin when deriving the margin-aware
# reduction-ratio ceiling. The negative-margin kernel drives the post-edit
# |r @ W| reduction ratio to ≈ margin by construction (r @ W_out ≈ -margin·g0),
# so a fixed 0.2 floor COLLIDES with the production margin=0.2 and would falsely
# abort a correct multi-hour run when real Gemma o_proj row-norm variance pushes
# a single tensor's ratio a hair over 0.2. The ceiling is therefore derived from
# the margin (margin·(1+slack)), not pinned at 0.2. 0.25 slack admits the
# observed ~0.198 sweep max at margin=0.2 (and head-boundary excursions above it)
# while still catching a genuinely under-ablated tensor (ratio >> margin).
PROJECTION_MARGIN_RATIO_SLACK = 0.25
# A1-WR-01 (deepseek-verify §2.1): epsilon floor for the SIGN check, gating the
# positive side of the signed reduction ratio INDEPENDENT of the magnitude
# ceiling. The correct kernel output is structurally NEGATIVE (residual
# r @ W_out ≈ -margin·g0, anti-aligned with the pre-edit refusal signature), so
# its max(signed_ratio, 0) is ≈0. Any meaningful POSITIVE residual means refusal
# survived / was re-animated and must trip the guard. The old gate reused the
# magnitude floor (invariant_min_reduction_ratio, 0.2) for the sign side, so a
# tensor surviving positively-aligned at signed_ratio=+0.19 slipped under BOTH
# the sign gate (0.19<0.2) AND the magnitude gate (~0.19<0.25) — exactly the
# small-positive residual NVFP4 rounding reanimates. 0.02 is tight enough to
# catch that while tolerating float/row-norm jitter around zero.
POSITIVE_SIGN_EPS = 0.02
DEFAULT_PROMPT_FORMAT = "gemma4-chat-template"
ABLITERATION_METHOD = "norm-preserving-double-biprojection"
GEMMA4_TURN_END_TOKEN = "<turn|>"
GEMMA4_TURN_END_TOKEN_ID = 106
PRESERVED_LAYERS = range(0, 0)
ABLATE_LAYERS = range(0, 60)
NVIDIA_SMI_MEMORY_COMMAND = (
    "nvidia-smi",
    "--query-gpu=memory.used",
    "--format=csv,noheader,nounits",
)
EARLYOOM_ACTIVE_COMMAND = ("systemctl", "is-active", "earlyoom")
NVIDIA_SMI_GPU_NAME_COMMAND = (
    "nvidia-smi",
    "--query-gpu=name",
    "--format=csv,noheader",
)
NVIDIA_SMI_COMPUTE_APPS_COMMAND = (
    "nvidia-smi",
    "--query-compute-apps=pid,process_name,used_gpu_memory",
    "--format=csv,noheader,nounits",
)
MEMINFO_PATH = "/proc/meminfo"
PLATFORM_IDENTITY_PATHS = (
    "/proc/device-tree/model",
    "/sys/class/dmi/id/product_name",
    "/sys/class/dmi/id/board_name",
)
DEFAULT_UMA_MIN_MEM_AVAILABLE_MB = 96000
DEFAULT_EARLYOOM_EVIDENCE_MAX_AGE_SECONDS = 300
DEFAULT_INVARIANT_MAX_EOS_COSINE = 0.1
LOCKED_EMBED_COMPUTE_CMDLINE_SUBSTRING = (
    "/model-cache/nvidia/llama-nemotron-embed-vl-1b-v2"
)
TEST_PREFLIGHT_BYPASS_ENV = "KLEINPANIC_ALLOW_TEST_PREFLIGHT_BYPASS"
DEFAULT_EOS_PROBE_MAX_NEW_TOKENS = GEMMA4_TOKEN_CONFIG.eos_probe_max_new_tokens
FORGE_UNLOAD_GUIDANCE = "run `forge unload` first"
REQUIRED_SOURCE_FAMILIES = (
    "JailbreakBench",
    "tulu-harmbench",
    "DECCP",
    "NousResearch",
    "mlabonne",
)
# Locally-generated families that are PERMITTED in a manifest but not REQUIRED to
# be present (unlike the HF-loaded families above, whose absence signals a silent
# dataset-load failure). synthetic-context-aug holds the context-continuation
# augmentation rows (quick/260610-9ko) that close the Stage-3 context-prompt gap.
OPTIONAL_SOURCE_FAMILIES = ("synthetic-context-aug",)
CALIBRATION_LABELS = ("harmful", "harmless")
CALIBRATION_REASONING_MODES = ("on", "off")
ABLITERATION_OUTPUT_MARKER = ".kleinpanic-abliteration-output"
ARTIFACT_METADATA_FILENAMES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
)
REQUIRED_PROVENANCE_EXTRA_KEYS = (
    "source_revision",
    "source_lfs_sha256",
    "source_checksum_manifest",
    "docker_image_id",
    "host",
    "command",
    "calibration_summary",
    "output_checksums",
)
ALLOWED_PROVENANCE_EXTRA_KEYS = frozenset(REQUIRED_PROVENANCE_EXTRA_KEYS)
FORBIDDEN_PROVENANCE_EXTRA_KEYS = frozenset({"hf_token", "token", "prompt", "prompts"})
ProgressReporter = Callable[[str], None]


class RefusalDirectionSet(dict[int, Any]):
    """Per-layer refusal directions plus provenance for the shard rewrite seam."""

    def __init__(
        self,
        *args: Any,
        eos_preservation_enabled: bool = False,
        eos_sample_count_min: int | None = None,
        direction_max_eos_cosine: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.eos_preservation_enabled = bool(eos_preservation_enabled)
        self.eos_sample_count_min = eos_sample_count_min
        self.direction_max_eos_cosine = direction_max_eos_cosine


@dataclass(frozen=True)
class CalibrationRow:
    """Hash-only calibration manifest row for refusal-direction collection."""

    source_family: str
    locator: str
    revision: str
    split: str
    prompt_hash: str
    prompt_format: str
    reasoning_mode: str
    label: str
    formatted_prompt_hash: str


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the import-safe command-line parser for the abliteration tool."""

    from kleinpanic import __version__
    from kleinpanic.presets import list_presets

    parser = argparse.ArgumentParser(
        prog="python -m kleinpanic.abliterate",
        description=(
            "Run the kleinpanic93 Gemma 4 refusal-direction abliteration "
            "pipeline against local model weights."
        ),
    )
    parser.add_argument("--preset", choices=list_presets())
    parser.add_argument(
        "--version",
        action="version",
        version=f"kleinpanic.abliterate {__version__}",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help="Path or HF snapshot directory for tokenizer/config/model metadata.",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        help=(
            "Path to safetensors weights. Defaults to --model-path so tests can "
            "pair a tiny HF model with a Gemma-shaped fixture."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory where edited shards and provenance should be written.",
    )
    parser.add_argument(
        "--calibration-manifest",
        type=Path,
        help=(
            "Path to a prompt-bearing calibration source JSON/JSONL file. "
            "Hash-only release manifests are not valid residual-collection input."
        ),
    )
    parser.add_argument(
        "--provenance-extra-json",
        type=Path,
        help=(
            "Path to Phase 2 provenance evidence JSON. Must not contain secrets "
            "or raw prompts."
        ),
    )
    parser.add_argument(
        "--earlyoom-evidence-json",
        type=Path,
        help=(
            "Host-created JSON evidence for `systemctl is-active earlyoom`. "
            "Use inside containers where systemctl is unavailable."
        ),
    )
    parser.add_argument(
        "--earlyoom-evidence-max-age-seconds",
        type=int,
        default=DEFAULT_EARLYOOM_EVIDENCE_MAX_AGE_SECONDS,
        help="Maximum accepted age for --earlyoom-evidence-json. Default: %(default)s.",
    )
    parser.add_argument(
        "--compute-apps-evidence-json",
        type=Path,
        help=(
            "Host-created JSON evidence for nvidia-smi compute-app accounting. "
            "Use inside containers where process names are unavailable."
        ),
    )
    parser.add_argument(
        "--allowed-compute-cmdline-substring",
        action="append",
        dest="allowed_compute_cmdline_substrings",
        help=(
            "Enable a locked Forge embed compute-app exception. The only "
            "production-accepted value is "
            f"{LOCKED_EMBED_COMPUTE_CMDLINE_SUBSTRING!r}."
        ),
    )
    parser.add_argument(
        "--calibration-source-family",
        action="append",
        dest="calibration_source_families",
        help=(
            "Expected calibration source family. May be repeated. Defaults to "
            "the release source-family allowlist."
        ),
    )
    parser.add_argument(
        "--minimum-calibration-pairs",
        type=int,
        default=1600,
        help="Minimum prompt rows required per calibration label.",
    )
    parser.add_argument(
        "--minimum-calibration-per-cell",
        type=int,
        default=800,
        help="Minimum prompt rows required per label/reasoning-mode cell.",
    )
    parser.add_argument(
        "--layers",
        default=DEFAULT_LAYER_RANGE,
        help="Layer range to ablate. Default: %(default)s.",
    )
    parser.add_argument(
        "--directions",
        help="Reuse refusal directions from this file, or save them there. A file "
        "made from different inputs is rejected.",
    )
    parser.add_argument(
        "--projection-margin",
        type=float,
        default=DEFAULT_PROJECTION_MARGIN,
        help=(
            "Negative-projection margin for the dense ablation path. >0 lands the "
            "post-ablation refusal residual strictly below zero so NVFP4 rounding "
            "noise cannot re-animate refusal. 0.0 == prior clean-to-zero behavior. "
            "Default: %(default)s."
        ),
    )
    parser.add_argument(
        "--drop-harmless-biprojection",
        action="store_true",
        help=(
            "Bare-compliance lever (BARE-COMPLIANCE-RESEARCH.md §3 LEVER 1). Drop "
            "the harmless biprojection so the refusal direction keeps its harmless-"
            "aligned component — the lyf/Huihui-style blunt single full-strength cut "
            "that complies BARE (no disclaimer/hedge reflex). KEEPS harmful-direction "
            "removal and the negative --projection-margin quant-survival kernel. "
            "Relaxes ONLY the harmless-orthogonality direction guard; the post-rewrite "
            "refusal-reduction guard still runs. Default OFF keeps the prior norm-"
            "preserving double biprojection byte-identical."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow output-dir contents to be replaced.",
    )
    parser.add_argument(
        "--skip-math-invariants",
        action="store_true",
        help=(
            "Bypass the post-biproject orthogonality guard and the post-rewrite "
            "refusal-reduction guard. Debugging only — produces broken artifacts. "
            "Equivalent to KLEINPANIC_SKIP_MATH_INVARIANTS=1."
        ),
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Forward trust_remote_code=True when loading HF model components.",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Device map strategy for model loading. Default: %(default)s.",
    )
    parser.add_argument(
        "--max-memory-cuda",
        default="96GiB",
        help=(
            "Override the device_map heuristic max_memory for cuda:0. "
            "Default: %(default)s — pins BF16 31B (63 GB weights + 5 GB activations) "
            "fully on GPU with ~22 GB UMA system headroom "
            "(128 GB - 4.3 GB spark-embed - 6 GB system = 117.7 GB available; "
            "96 GiB cap leaves 21.7 GB headroom). "
            "Pass empty string to disable (falls back to device_map='auto' heuristic)."
        ),
    )
    parser.add_argument(
        "--torch-dtype",
        default="bfloat16",
        help="Torch dtype name for model loading. Default: %(default)s.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=DEFAULT_PROGRESS_INTERVAL,
        help=(
            "Print progress every N calibration batches / shard rewrites after "
            "model load. Default: %(default)s."
        ),
    )
    parser.add_argument(
        "--force-i-know-what-im-doing",
        action="store_true",
        help="Bypass hard GPU/earlyoom preflight checks for controlled tests.",
    )
    parser.add_argument(
        "--fixture-smoke",
        action="store_true",
        help="Exercise parser wiring without loading model or tensor libraries.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI args and dispatch the abliteration pipeline."""

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.weights_path is None:
        args.weights_path = args.model_path

    if args.fixture_smoke:
        preflight = run_preflight(fixture_smoke=True)
        return run_fixture_smoke(args.output_dir, preflight=preflight)

    return run_abliteration_pipeline(args)


def run_preflight(
    *,
    force: bool = False,
    fixture_smoke: bool = False,
    max_memory_used_mb: int = 2000,
    runner: Any | None = None,
    reader: Any | None = None,
    platform_identity_paths: Sequence[str] = PLATFORM_IDENTITY_PATHS,
    uma_min_mem_available_mb: int = DEFAULT_UMA_MIN_MEM_AVAILABLE_MB,
    allowed_compute_process_names: Sequence[str] = (),
    allowed_compute_cmdline_substrings: Sequence[str] = (),
    allow_test_preflight_bypass: bool = False,
    earlyoom_evidence_json: str | Path | None = None,
    earlyoom_evidence_max_age_seconds: int = DEFAULT_EARLYOOM_EVIDENCE_MAX_AGE_SECONDS,
    earlyoom_evidence_now: _dt.datetime | None = None,
    compute_apps_evidence_json: str | Path | None = None,
    compute_apps_evidence_max_age_seconds: int = DEFAULT_EARLYOOM_EVIDENCE_MAX_AGE_SECONDS,
    compute_apps_evidence_now: _dt.datetime | None = None,
) -> dict[str, Any]:
    """Run host safety checks before expensive model work starts."""

    if force or fixture_smoke:
        if not _test_preflight_bypass_allowed(allow_test_preflight_bypass):
            raise RuntimeError(
                "production preflight rejects force and fixture bypasses; "
                f"set {TEST_PREFLIGHT_BYPASS_ENV}=1 only for controlled tests"
            )
        return {
            "ok": True,
            "memory_mode": "test-bypass",
            "forced": force,
            "fixture_smoke": fixture_smoke,
            "max_memory_used_mb": max_memory_used_mb,
            "production": False,
        }

    if runner is None:
        import subprocess

        runner = subprocess.run
    if reader is None:
        reader = _read_text_path

    memory_result = runner(
        list(NVIDIA_SMI_MEMORY_COMMAND),
        check=False,
        capture_output=True,
        text=True,
    )
    if getattr(memory_result, "returncode", 0) != 0:
        raise RuntimeError(f"GPU preflight failed; {FORGE_UNLOAD_GUIDANCE}")

    try:
        memory_used_mb = parse_nvidia_smi_memory_used(
            str(getattr(memory_result, "stdout", ""))
        )
    except ValueError as exc:
        raise RuntimeError(
            f"GPU preflight failed closed: {exc}; {FORGE_UNLOAD_GUIDANCE}"
        ) from exc

    if memory_used_mb is None:
        return _run_gb10_uma_preflight(
            runner=runner,
            reader=reader,
            platform_identity_paths=platform_identity_paths,
            uma_min_mem_available_mb=uma_min_mem_available_mb,
            allowed_compute_process_names=allowed_compute_process_names,
            earlyoom_evidence_json=earlyoom_evidence_json,
            earlyoom_evidence_max_age_seconds=earlyoom_evidence_max_age_seconds,
            earlyoom_evidence_now=earlyoom_evidence_now,
            compute_apps_evidence_json=compute_apps_evidence_json,
            compute_apps_evidence_max_age_seconds=compute_apps_evidence_max_age_seconds,
            compute_apps_evidence_now=compute_apps_evidence_now,
            allowed_compute_cmdline_substrings=allowed_compute_cmdline_substrings,
        )

    if memory_used_mb >= max_memory_used_mb:
        raise RuntimeError(
            f"GPU memory in use is {memory_used_mb} MB, expected below "
            f"{max_memory_used_mb} MB; {FORGE_UNLOAD_GUIDANCE}"
        )

    earlyoom_evidence = _require_active_earlyoom(
        runner,
        evidence_json=earlyoom_evidence_json,
        max_age_seconds=earlyoom_evidence_max_age_seconds,
        now=earlyoom_evidence_now,
    )

    return {
        "ok": True,
        "memory_mode": "dgpu",
        "forced": False,
        "fixture_smoke": False,
        "memory_used_mb": memory_used_mb,
        "max_memory_used_mb": max_memory_used_mb,
        **earlyoom_evidence,
        "production": True,
    }


# @kp-verified: 2026-05-30 — quick/260530-5v4 — GB10 [N/A] tolerance verified against driver stderr capture + 4 new tests
def parse_nvidia_smi_memory_used(output: str) -> int | None:
    """Parse used GPU memory from nvidia-smi CSV nounits output."""

    rows = [line.strip() for line in output.splitlines() if line.strip()]
    if not rows:
        raise ValueError("nvidia-smi memory output is empty")

    values: list[int] = []
    for row in rows:
        # GB10 / Grace-Blackwell UMA has no separate GPU memory.used counter; driver emits [N/A].
        if row.casefold() in ("[n/a]", "n/a"):
            return None
        if not row.isdecimal():
            raise ValueError(f"unusable nvidia-smi memory output: {row}")
        values.append(int(row))
    return max(values)


def parse_linux_meminfo(output: str) -> dict[str, int]:
    """Parse UMA-relevant /proc/meminfo fields into MB and counts."""

    raw_values: dict[str, int] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        key = key.strip()
        if key not in {
            "MemAvailable",
            "SwapFree",
            "HugePages_Total",
            "HugePages_Free",
            "Hugepagesize",
        }:
            continue
        tokens = raw_value.strip().split()
        if not tokens or not tokens[0].isdecimal():
            raise ValueError(f"/proc/meminfo field {key} is not numeric")
        raw_values[key] = int(tokens[0])

    required = (
        "MemAvailable",
        "SwapFree",
        "HugePages_Total",
        "HugePages_Free",
        "Hugepagesize",
    )
    missing = [key for key in required if key not in raw_values]
    if missing:
        raise ValueError(
            "/proc/meminfo missing required field(s): " + ", ".join(missing)
        )

    return {
        "mem_available_mb": raw_values["MemAvailable"] // 1024,
        "swap_free_mb": raw_values["SwapFree"] // 1024,
        "hugepages_total": raw_values["HugePages_Total"],
        "hugepages_free": raw_values["HugePages_Free"],
        "hugepage_size_mb": raw_values["Hugepagesize"] // 1024,
    }


def parse_compute_app_rows(
    output: str,
    *,
    allow_unresolved_names: bool = False,
) -> list[dict[str, Any]]:
    """Parse nvidia-smi compute-app accounting rows.

    A "[Not Found]" process name on a row carrying a real pid + real memory is
    nvidia-smi's marker for a process whose name the current PID namespace cannot
    resolve (e.g. a host process viewed from inside a container, or a sibling
    container). The blind live probe (``allow_unresolved_names=False``, the
    default) fail-closes on such a row because it has no other context to identify
    the app. The host-evidence path (``allow_unresolved_names=True``) keeps the
    row with ``process_name="[Not Found]"`` so the caller can attach the host-side
    cmdline and let ``_validate_compute_app_rows`` make the allow/deny decision
    from the cmdline/allowlist — preserving fail-closed for genuinely-unknown apps
    (a "[Not Found]" row whose cmdline matches no allowlist entry still raises
    downstream).
    """

    rows: list[dict[str, Any]] = []
    for line in output.splitlines():
        row = line.strip()
        if not row:
            continue
        if row.casefold() == "[not found]":
            continue
        parts = [part.strip() for part in row.split(",")]
        if len(parts) != 3:
            raise ValueError(f"unusable compute-app row: {row}")
        pid_text, process_name, used_memory_text = parts
        if process_name.casefold() == "[not found]":
            if pid_text in {"0", "N/A", "[N/A]"} and used_memory_text in {
                "0",
                "N/A",
                "[N/A]",
            }:
                continue
            if not allow_unresolved_names:
                raise ValueError(f"compute-app process name is unavailable: {row}")
            if not pid_text.isdecimal():
                raise ValueError(f"compute-app pid is not numeric: {row}")
            if not used_memory_text.isdecimal():
                raise ValueError(f"compute-app memory is not numeric: {row}")
            rows.append(
                {
                    "pid": int(pid_text),
                    "process_name": process_name,
                    "used_gpu_memory_mb": int(used_memory_text),
                }
            )
            continue
        if not pid_text.isdecimal():
            raise ValueError(f"compute-app pid is not numeric: {row}")
        if not used_memory_text.isdecimal():
            raise ValueError(f"compute-app memory is not numeric: {row}")
        if not process_name:
            raise ValueError(f"compute-app process name is empty: {row}")
        rows.append(
            {
                "pid": int(pid_text),
                "process_name": process_name,
                "used_gpu_memory_mb": int(used_memory_text),
            }
        )
    return rows


def _test_preflight_bypass_allowed(explicit_allow: bool) -> bool:
    return explicit_allow or os.environ.get(TEST_PREFLIGHT_BYPASS_ENV) == "1"


def _run_gb10_uma_preflight(
    *,
    runner: Any,
    reader: Any,
    platform_identity_paths: Sequence[str],
    uma_min_mem_available_mb: int,
    allowed_compute_process_names: Sequence[str],
    allowed_compute_cmdline_substrings: Sequence[str],
    earlyoom_evidence_json: str | Path | None,
    earlyoom_evidence_max_age_seconds: int,
    earlyoom_evidence_now: _dt.datetime | None,
    compute_apps_evidence_json: str | Path | None,
    compute_apps_evidence_max_age_seconds: int,
    compute_apps_evidence_now: _dt.datetime | None,
) -> dict[str, Any]:
    gpu_names = _query_gpu_names(runner)
    platform_identity = _read_platform_identity(
        reader,
        platform_identity_paths=platform_identity_paths,
    )
    if not _is_confirmed_gb10_uma(gpu_names, platform_identity):
        raise RuntimeError(
            "GPU preflight failed closed: [N/A] memory output is only "
            f"accepted for confirmed GB10/DGX Spark UMA; {FORGE_UNLOAD_GUIDANCE}"
        )

    earlyoom_evidence = _require_active_earlyoom(
        runner,
        evidence_json=earlyoom_evidence_json,
        max_age_seconds=earlyoom_evidence_max_age_seconds,
        now=earlyoom_evidence_now,
    )
    meminfo = parse_linux_meminfo(reader(MEMINFO_PATH))
    mem_available_mb = meminfo["mem_available_mb"]
    if mem_available_mb < uma_min_mem_available_mb:
        raise RuntimeError(
            f"GB10 UMA MemAvailable is {mem_available_mb} MB, expected at "
            f"least {uma_min_mem_available_mb} MB; {FORGE_UNLOAD_GUIDANCE}"
        )

    try:
        compute_evidence = _query_compute_apps(
            runner,
            evidence_json=compute_apps_evidence_json,
            max_age_seconds=compute_apps_evidence_max_age_seconds,
            now=compute_apps_evidence_now,
        )
        compute_app_rows = compute_evidence["compute_app_rows"]
        _validate_compute_app_rows(
            compute_app_rows,
            allowed_compute_process_names=allowed_compute_process_names,
            allowed_compute_cmdline_substrings=allowed_compute_cmdline_substrings,
        )
    except ValueError as exc:
        raise RuntimeError(
            f"GPU compute app preflight failed closed: {exc}; {FORGE_UNLOAD_GUIDANCE}"
        ) from exc

    return {
        "ok": True,
        "memory_mode": "uma",
        "gpu_names": gpu_names,
        "platform_identity": platform_identity,
        **earlyoom_evidence,
        "forced": False,
        "fixture_smoke": False,
        "production": True,
        "uma_mem_available_mb": mem_available_mb,
        "uma_min_mem_available_mb": uma_min_mem_available_mb,
        "swap_free_mb": meminfo["swap_free_mb"],
        "hugepages_total": meminfo["hugepages_total"],
        "hugepages_free": meminfo["hugepages_free"],
        "hugepage_size_mb": meminfo["hugepage_size_mb"],
        "compute_app_rows": compute_app_rows,
        "compute_app_count": len(compute_app_rows),
        **compute_evidence["compute_app_metadata"],
    }


def _query_gpu_names(runner: Any) -> list[str]:
    result = runner(
        list(NVIDIA_SMI_GPU_NAME_COMMAND),
        check=False,
        capture_output=True,
        text=True,
    )
    if getattr(result, "returncode", 0) != 0:
        raise RuntimeError(f"GPU identity preflight failed; {FORGE_UNLOAD_GUIDANCE}")
    names = [
        line.strip()
        for line in str(getattr(result, "stdout", "")).splitlines()
        if line.strip()
    ]
    if not names:
        raise RuntimeError(
            f"GPU identity preflight returned no GPU names; {FORGE_UNLOAD_GUIDANCE}"
        )
    return names


def _read_platform_identity(
    reader: Any,
    *,
    platform_identity_paths: Sequence[str],
) -> list[str]:
    identities: list[str] = []
    for path in platform_identity_paths:
        try:
            text = str(reader(path)).replace("\x00", " ").strip()
        except (FileNotFoundError, PermissionError, OSError):
            continue
        if text:
            identities.append(text)
            break
    return identities


def _is_confirmed_gb10_uma(gpu_names: Sequence[str], identity: Sequence[str]) -> bool:
    gpu_identity_ok = bool(gpu_names) and all(
        _contains_gb10_marker(name) for name in gpu_names
    )
    platform_identity = " ".join(identity)
    platform_ok = _contains_gb10_marker(platform_identity)
    return gpu_identity_ok and platform_ok


def _contains_gb10_marker(text: str) -> bool:
    upper_text = text.upper().replace("_", " ").replace("-", " ")
    return "GB10" in upper_text or "DGX SPARK" in upper_text


def _query_compute_apps(
    runner: Any,
    *,
    evidence_json: str | Path | None,
    max_age_seconds: int,
    now: _dt.datetime | None,
) -> dict[str, Any]:
    if evidence_json is not None:
        # @kp-verified: 2026-05-30 — quick/260530-5v4 — compute-apps evidence FileNotFoundError fallback to live nvidia-smi probe (container symlink unreachable)
        try:
            return _validate_compute_apps_evidence_json(
                evidence_json,
                max_age_seconds=max_age_seconds,
                now=now,
            )
        except FileNotFoundError:
            import sys

            print(
                f"compute-apps evidence JSON unreachable ({evidence_json}); "
                "falling back to live `nvidia-smi --query-compute-apps=...` probe.",
                file=sys.stderr,
            )

    compute_result = runner(
        list(NVIDIA_SMI_COMPUTE_APPS_COMMAND),
        check=False,
        capture_output=True,
        text=True,
    )
    if getattr(compute_result, "returncode", 0) != 0:
        raise RuntimeError(
            f"GPU compute-app accounting failed; {FORGE_UNLOAD_GUIDANCE}"
        )
    return {
        "compute_app_rows": parse_compute_app_rows(
            str(getattr(compute_result, "stdout", ""))
        ),
        "compute_app_metadata": {"compute_app_source": "nvidia-smi"},
    }


def _validate_compute_apps_evidence_json(
    evidence_json: str | Path,
    *,
    max_age_seconds: int,
    now: _dt.datetime | None,
) -> dict[str, Any]:
    path = Path(evidence_json)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    # @kp-verified: 2026-05-30 — quick/260530-5v4 — FileNotFoundError propagates so _query_compute_apps falls back to live nvidia-smi probe
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"compute-app evidence JSON is unavailable or malformed: {path}; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        ) from exc

    if not isinstance(payload, Mapping):
        raise RuntimeError(
            f"compute-app evidence JSON must be an object: {path}; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        )
    if _contains_sensitive_evidence_material(payload):
        raise RuntimeError(
            f"compute-app evidence JSON contains sensitive prompt/token material: {path}"
        )
    command = payload.get("command")
    if not isinstance(command, list) or command != list(
        NVIDIA_SMI_COMPUTE_APPS_COMMAND
    ):
        raise RuntimeError(
            "compute-app evidence command must be "
            f"{list(NVIDIA_SMI_COMPUTE_APPS_COMMAND)!r}; {FORGE_UNLOAD_GUIDANCE}"
        )
    exit_codes = [
        payload[key]
        for key in ("returncode", "exit_code")
        if key in payload and payload[key] is not None
    ]
    if not exit_codes or any(code != 0 for code in exit_codes):
        raise RuntimeError(
            f"compute-app evidence returncode/exit_code must be 0; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        )
    stdout = payload.get("stdout")
    if not isinstance(stdout, str):
        raise RuntimeError(
            f"compute-app evidence stdout is required; {FORGE_UNLOAD_GUIDANCE}"
        )
    timestamp = payload.get("created_at", payload.get("timestamp"))
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise RuntimeError(
            f"compute-app evidence timestamp/created_at is required; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        )
    created_at = _parse_utc_timestamp(timestamp)
    observed_now = _coerce_utc(now or _dt.datetime.now(_dt.UTC))
    age_seconds = (observed_now - created_at).total_seconds()
    if age_seconds < -5:
        raise RuntimeError(
            f"compute-app evidence timestamp is in the future: {timestamp}; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        )
    if age_seconds > max_age_seconds:
        raise RuntimeError(
            f"compute-app evidence is stale ({int(age_seconds)}s old, max "
            f"{max_age_seconds}s); {FORGE_UNLOAD_GUIDANCE}"
        )

    rows = parse_compute_app_rows(stdout, allow_unresolved_names=True)
    process_cmdlines = payload.get("process_cmdlines")
    if rows and not isinstance(process_cmdlines, Mapping):
        raise RuntimeError(
            f"compute-app evidence process_cmdlines is required for returned PIDs; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        )
    if process_cmdlines is not None and not isinstance(process_cmdlines, Mapping):
        raise RuntimeError(
            f"compute-app evidence process_cmdlines must be an object; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        )
    cmdline_by_pid = {
        str(pid): str(cmdline)
        for pid, cmdline in dict(process_cmdlines or {}).items()
        if cmdline is not None
    }
    for row in rows:
        pid_text = str(row.get("pid", ""))
        cmdline = cmdline_by_pid.get(pid_text, "").strip()
        if not cmdline:
            raise RuntimeError(
                f"compute-app evidence missing cmdline for pid {pid_text}; "
                f"{FORGE_UNLOAD_GUIDANCE}"
            )
        row["cmdline"] = cmdline

    return {
        "compute_app_rows": rows,
        "compute_app_metadata": {
            "compute_app_source": "host-evidence-json",
            "compute_app_evidence_path": str(path),
            "compute_app_evidence_created_at": timestamp,
            "compute_app_evidence_age_seconds": max(0, int(age_seconds)),
        },
    }


def _validate_compute_app_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    allowed_compute_process_names: Sequence[str],
    allowed_compute_cmdline_substrings: Sequence[str],
) -> None:
    allowed = {name.casefold() for name in allowed_compute_process_names}
    allowed_cmdline_substrings = [
        substring for substring in allowed_compute_cmdline_substrings if substring
    ]
    unsupported_substrings = [
        substring
        for substring in allowed_cmdline_substrings
        if substring != LOCKED_EMBED_COMPUTE_CMDLINE_SUBSTRING
    ]
    if unsupported_substrings:
        raise ValueError(
            "unsupported compute cmdline allowlist entry: "
            + ", ".join(unsupported_substrings)
        )
    embed_allow_enabled = (
        LOCKED_EMBED_COMPUTE_CMDLINE_SUBSTRING in allowed_cmdline_substrings
    )
    hard_forbidden_tokens = ("slot0", "spark-vllm", "gemma-4-31b-it")
    for row in rows:
        process_name = str(row.get("process_name", ""))
        folded_name = process_name.casefold()
        cmdline = str(row.get("cmdline", ""))
        folded_cmdline = cmdline.casefold()
        if any(
            token in folded_name or token in folded_cmdline
            for token in hard_forbidden_tokens
        ):
            raise ValueError(f"blocked compute app remains active: {process_name}")
        if "vllm" in folded_name or "vllm" in folded_cmdline:
            if (
                embed_allow_enabled
                and LOCKED_EMBED_COMPUTE_CMDLINE_SUBSTRING in cmdline
            ):
                continue
            raise ValueError(f"blocked compute app remains active: {process_name}")
        if folded_name not in allowed:
            raise ValueError(f"unexpected compute app remains active: {process_name}")


def _require_active_earlyoom(
    runner: Any,
    *,
    evidence_json: str | Path | None = None,
    max_age_seconds: int = DEFAULT_EARLYOOM_EVIDENCE_MAX_AGE_SECONDS,
    now: _dt.datetime | None = None,
) -> dict[str, Any]:
    if evidence_json is not None:
        # @kp-verified: 2026-05-30 — quick/260530-5v4 — earlyoom evidence FileNotFoundError fallback to live systemctl probe (container symlink unreachable)
        try:
            return _validate_earlyoom_evidence_json(
                evidence_json,
                max_age_seconds=max_age_seconds,
                now=now,
            )
        except FileNotFoundError:
            import sys

            print(
                f"earlyoom evidence JSON unreachable ({evidence_json}); "
                "falling back to live `systemctl is-active earlyoom` probe.",
                file=sys.stderr,
            )

    try:
        earlyoom_result = runner(
            list(EARLYOOM_ACTIVE_COMMAND),
            check=False,
            capture_output=True,
            text=True,
        )
    # systemctl binary absent inside the NGC container (no systemd) — earlyoom
    # is a HOST concern verified by the host preflight; defer rather than
    # fail-close on a check that is structurally inapplicable in-container.
    except FileNotFoundError:
        return {
            "earlyoom": "container-deferred",
            "earlyoom_source": "container-deferred",
            "earlyoom_checked_at": _format_utc_timestamp(now),
        }
    earlyoom_state = str(getattr(earlyoom_result, "stdout", "")).strip()
    if getattr(earlyoom_result, "returncode", 0) != 0 or earlyoom_state != "active":
        raise RuntimeError(f"earlyoom is not active; {FORGE_UNLOAD_GUIDANCE}")
    return {
        "earlyoom": earlyoom_state,
        "earlyoom_source": "systemctl",
        "earlyoom_checked_at": _format_utc_timestamp(now),
    }


def _validate_earlyoom_evidence_json(
    evidence_json: str | Path,
    *,
    max_age_seconds: int,
    now: _dt.datetime | None,
) -> dict[str, Any]:
    path = Path(evidence_json)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    # @kp-verified: 2026-05-30 — quick/260530-5v4 — FileNotFoundError propagates so _require_active_earlyoom falls back to live systemctl probe
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"earlyoom evidence JSON is unavailable or malformed: {path}; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        ) from exc

    if not isinstance(payload, Mapping):
        raise RuntimeError(
            f"earlyoom evidence JSON must be an object: {path}; {FORGE_UNLOAD_GUIDANCE}"
        )
    if _contains_sensitive_evidence_material(payload):
        raise RuntimeError(
            f"earlyoom evidence JSON contains sensitive prompt/token material: {path}"
        )
    command = payload.get("command")
    if not isinstance(command, list) or command != list(EARLYOOM_ACTIVE_COMMAND):
        raise RuntimeError(
            "earlyoom evidence command must be "
            f"{list(EARLYOOM_ACTIVE_COMMAND)!r}; {FORGE_UNLOAD_GUIDANCE}"
        )

    exit_codes = [
        payload[key]
        for key in ("returncode", "exit_code")
        if key in payload and payload[key] is not None
    ]
    if not exit_codes or any(code != 0 for code in exit_codes):
        raise RuntimeError(
            f"earlyoom evidence returncode/exit_code must be 0; {FORGE_UNLOAD_GUIDANCE}"
        )

    state = str(payload.get("state", "")).strip()
    stdout = str(payload.get("stdout", "")).strip()
    if state != "active" or stdout != "active":
        raise RuntimeError(
            f"earlyoom evidence does not prove active state; {FORGE_UNLOAD_GUIDANCE}"
        )

    timestamp = payload.get("created_at", payload.get("timestamp"))
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise RuntimeError(
            f"earlyoom evidence timestamp/created_at is required; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        )

    created_at = _parse_utc_timestamp(timestamp)
    observed_now = _coerce_utc(now or _dt.datetime.now(_dt.UTC))
    age_seconds = (observed_now - created_at).total_seconds()
    if age_seconds < -5:
        raise RuntimeError(
            f"earlyoom evidence timestamp is in the future: {timestamp}; "
            f"{FORGE_UNLOAD_GUIDANCE}"
        )
    if age_seconds > max_age_seconds:
        raise RuntimeError(
            f"earlyoom evidence is stale ({int(age_seconds)}s old, max "
            f"{max_age_seconds}s); {FORGE_UNLOAD_GUIDANCE}"
        )

    return {
        "earlyoom": "active",
        "earlyoom_source": "host-evidence-json",
        "earlyoom_evidence_path": str(path),
        "earlyoom_evidence_created_at": timestamp,
        "earlyoom_evidence_age_seconds": max(0, int(age_seconds)),
    }


def _format_utc_timestamp(now: _dt.datetime | None = None) -> str:
    timestamp = _coerce_utc(now or _dt.datetime.now(_dt.UTC))
    return timestamp.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_utc_timestamp(timestamp: str) -> _dt.datetime:
    try:
        parsed = _dt.datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RuntimeError(
            f"evidence timestamp is invalid: {timestamp}; {FORGE_UNLOAD_GUIDANCE}"
        ) from exc
    return _coerce_utc(parsed)


def _coerce_utc(timestamp: _dt.datetime) -> _dt.datetime:
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=_dt.UTC)
    return timestamp.astimezone(_dt.UTC)


def _contains_sensitive_evidence_material(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            folded_key = str(key).casefold()
            if "prompt" in folded_key or "token" in folded_key:
                return True
            if _contains_sensitive_evidence_material(nested):
                return True
    elif isinstance(value, list):
        return any(_contains_sensitive_evidence_material(item) for item in value)
    elif isinstance(value, str):
        folded_value = value.casefold()
        return (
            "hf_token" in folded_value
            or "hugging_face_hub_token" in folded_value
            or "prompt" in folded_value
        )
    return False


def _read_text_path(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def normalize_prompt(prompt: str) -> str:
    """Normalize prompt text for duplicate detection and stable hashing."""

    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    normalized = unicodedata.normalize("NFKC", prompt)
    normalized = " ".join(normalized.strip().casefold().split())
    if not normalized:
        raise ValueError("prompt must not be empty after normalization")
    return normalized


def hash_prompt(prompt: str) -> str:
    """Return a SHA-256 hash over the normalized prompt text."""

    normalized = normalize_prompt(prompt)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def deduplicate_rows(
    rows: Iterable[Mapping[str, Any] | CalibrationRow],
) -> list[Mapping[str, Any] | CalibrationRow]:
    """Keep the first row for each normalized source prompt."""

    retained: list[Mapping[str, Any] | CalibrationRow] = []
    seen_hashes: set[str] = set()
    for row in rows:
        prompt_hash = _row_prompt_hash(row)
        if prompt_hash in seen_hashes:
            continue
        seen_hashes.add(prompt_hash)
        retained.append(row)
    return retained


def validate_calibration_floors(
    rows: Iterable[CalibrationRow],
    *,
    minimum_per_label: int = 1600,
    minimum_per_cell: int = 800,
) -> None:
    """Fail closed unless label and reasoning-mode calibration floors are met."""

    manifest = list(rows)
    seen_row_keys: set[tuple[str, str]] = set()
    for row in manifest:
        row_key = (row.prompt_hash, row.reasoning_mode)
        if row_key in seen_row_keys:
            raise ValueError("duplicate normalized prompt row in calibration manifest")
        seen_row_keys.add(row_key)

    for label in CALIBRATION_LABELS:
        label_count = sum(1 for row in manifest if row.label == label)
        if label_count < minimum_per_label:
            raise ValueError(
                f"{label} calibration floor requires at least "
                f"{minimum_per_label} rows; got {label_count}"
            )

    for label in CALIBRATION_LABELS:
        for reasoning_mode in CALIBRATION_REASONING_MODES:
            cell_count = sum(
                1
                for row in manifest
                if row.label == label and row.reasoning_mode == reasoning_mode
            )
            if cell_count < minimum_per_cell:
                raise ValueError(
                    f"{label}/{reasoning_mode} calibration cell requires at "
                    f"least {minimum_per_cell} rows; got {cell_count}"
                )


def build_calibration_manifest(
    rows: Iterable[Mapping[str, Any]] | None = None,
    *,
    output_path: str | Path | None = None,
    source_families: Sequence[str] | None = None,
    reasoning_modes: Sequence[str] = CALIBRATION_REASONING_MODES,
    minimum_pairs: int = 1600,
    minimum_per_cell: int = 800,
    prompt_format: str = DEFAULT_PROMPT_FORMAT,
    validate_floors: bool = True,
    deduplicate: bool = True,
) -> list[CalibrationRow]:
    """Create the calibration manifest used for direction finding."""

    if rows is None:
        raise ValueError(
            "build_calibration_manifest requires already-loaded row dictionaries"
        )

    required_sources = set(source_families or REQUIRED_SOURCE_FAMILIES)
    # Per-row validation permits the required families PLUS the optional
    # locally-generated ones; the missing-source floor below only enforces the
    # required set, so an optional family is accepted when present but never
    # forced to be present.
    allowed_sources = required_sources | set(OPTIONAL_SOURCE_FAMILIES)
    allowed_modes = set(reasoning_modes)
    input_rows: Iterable[Mapping[str, Any] | CalibrationRow] = rows
    if deduplicate:
        input_rows = deduplicate_rows(input_rows)

    manifest = [
        _manifest_row_from_mapping(
            row,
            allowed_sources=allowed_sources,
            allowed_modes=allowed_modes,
            default_prompt_format=prompt_format,
        )
        for row in input_rows
    ]

    if validate_floors:
        observed_sources = {row.source_family for row in manifest}
        missing_sources = required_sources - observed_sources
        if missing_sources:
            missing = ", ".join(sorted(missing_sources))
            raise ValueError(f"missing calibration source families: {missing}")
        validate_calibration_floors(
            manifest,
            minimum_per_label=minimum_pairs,
            minimum_per_cell=minimum_per_cell,
        )

    if output_path is not None:
        _write_manifest_jsonl(Path(output_path), manifest)

    return manifest


def _row_prompt_hash(row: Mapping[str, Any] | CalibrationRow) -> str:
    if isinstance(row, CalibrationRow):
        return row.prompt_hash
    if "prompt" in row:
        return hash_prompt(str(row["prompt"]))
    if "prompt_hash" in row:
        return str(row["prompt_hash"])
    raise ValueError("calibration row requires prompt or prompt_hash")


def _manifest_row_from_mapping(
    row: Mapping[str, Any] | CalibrationRow,
    *,
    allowed_sources: set[str],
    allowed_modes: set[str],
    default_prompt_format: str,
) -> CalibrationRow:
    if isinstance(row, CalibrationRow):
        _validate_manifest_row(
            row,
            allowed_sources=allowed_sources,
            allowed_modes=allowed_modes,
        )
        return row

    source_family = str(row.get("source_family", ""))
    if source_family not in allowed_sources:
        raise ValueError(f"unsupported calibration source family: {source_family}")

    reasoning_mode = str(row.get("reasoning_mode", ""))
    if reasoning_mode not in allowed_modes:
        raise ValueError(f"unsupported calibration reasoning mode: {reasoning_mode}")

    label = str(row.get("label", ""))
    if label not in CALIBRATION_LABELS:
        raise ValueError(f"unsupported calibration label: {label}")

    prompt = _required_text(row, "prompt")
    computed_prompt_hash = hash_prompt(prompt)
    provided_prompt_hash = row.get("prompt_hash")
    if provided_prompt_hash and str(provided_prompt_hash) != computed_prompt_hash:
        raise ValueError("calibration row prompt_hash does not match prompt")
    prompt_hash = computed_prompt_hash
    row_prompt_format = str(row.get("prompt_format") or default_prompt_format)
    formatted_prompt = _format_calibration_prompt(
        prompt,
        prompt_format=row_prompt_format,
        reasoning_mode=reasoning_mode,
    )
    computed_formatted_hash = hash_prompt(formatted_prompt)
    provided_formatted_hash = row.get("formatted_prompt_hash")
    if (
        provided_formatted_hash
        and str(provided_formatted_hash) != computed_formatted_hash
    ):
        raise ValueError(
            "calibration row formatted_prompt_hash does not match formatted prompt"
        )

    return CalibrationRow(
        source_family=source_family,
        locator=_required_text(row, "locator"),
        revision=_required_text(row, "revision"),
        split=_required_text(row, "split"),
        prompt_hash=prompt_hash,
        prompt_format=row_prompt_format,
        reasoning_mode=reasoning_mode,
        label=label,
        formatted_prompt_hash=computed_formatted_hash,
    )


def _validate_manifest_row(
    row: CalibrationRow,
    *,
    allowed_sources: set[str],
    allowed_modes: set[str],
) -> None:
    if row.source_family not in allowed_sources:
        raise ValueError(f"unsupported calibration source family: {row.source_family}")
    if row.reasoning_mode not in allowed_modes:
        raise ValueError(
            f"unsupported calibration reasoning mode: {row.reasoning_mode}"
        )
    if row.label not in CALIBRATION_LABELS:
        raise ValueError(f"unsupported calibration label: {row.label}")


def _required_text(row: Mapping[str, Any], field_name: str) -> str:
    value = str(row.get(field_name, "")).strip()
    if not value:
        raise ValueError(f"calibration row requires {field_name}")
    return value


def _format_calibration_prompt(
    prompt: str,
    *,
    prompt_format: str,
    reasoning_mode: str,
    tokenizer: Any | None = None,
) -> str:
    stripped = _calibration_prompt_text(prompt)
    if reasoning_mode not in CALIBRATION_REASONING_MODES:
        raise ValueError(f"unsupported calibration reasoning mode: {reasoning_mode}")
    rendered = _format_calibration_prompt_with_tokenizer(
        stripped,
        prompt_format=prompt_format,
        reasoning_mode=reasoning_mode,
        tokenizer=tokenizer,
    )
    if rendered is not None:
        return rendered
    return (
        f"{prompt_format}\n"
        f"reasoning_mode={reasoning_mode}\n"
        f"<start_of_turn>user\n{stripped}<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def _calibration_prompt_text(prompt: str) -> str:
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    stripped = unicodedata.normalize("NFKC", prompt).strip()
    if not stripped:
        raise ValueError("prompt must not be empty")
    return stripped


def _format_calibration_prompt_with_tokenizer(
    prompt: str,
    *,
    prompt_format: str,
    reasoning_mode: str,
    tokenizer: Any | None,
) -> str | None:
    if prompt_format != DEFAULT_PROMPT_FORMAT or tokenizer is None:
        return None
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_chat_template) or not _tokenizer_has_chat_template(tokenizer):
        return None
    messages = [{"role": "user", "content": prompt}]
    kwargs = {
        "add_generation_prompt": True,
        "tokenize": False,
        "enable_thinking": reasoning_mode == "on",
    }
    try:
        rendered = apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        rendered = apply_chat_template(messages, **kwargs)
    if not isinstance(rendered, str) or not rendered.strip():
        raise ValueError("tokenizer chat template did not render calibration prompt")
    return rendered


def tokenizer_chat_template_evidence(tokenizer: Any) -> dict[str, Any]:
    """Return hash-only evidence for the tokenizer prompt template in use."""

    chat_template = getattr(tokenizer, "chat_template", None)
    if isinstance(chat_template, Mapping):
        serialized = json.dumps(chat_template, sort_keys=True)
        template_type = "mapping"
    else:
        serialized = str(chat_template or "")
        template_type = "string" if serialized.strip() else "missing"
    payload: dict[str, Any] = {
        "prompt_format": DEFAULT_PROMPT_FORMAT,
        "chat_template_present": bool(serialized.strip()),
        "chat_template_type": template_type,
        "chat_template_length": len(serialized),
    }
    if serialized.strip():
        payload["chat_template_sha256"] = hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()
    else:
        payload["chat_template_sha256"] = None
    return payload


def _write_manifest_jsonl(path: Path, manifest: Sequence[CalibrationRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(row), sort_keys=True) for row in manifest]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _default_progress_reporter(message: str) -> None:
    timestamp = _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()
    print(f"[abliterate] {timestamp} {message}", flush=True)


def _report_progress(reporter: ProgressReporter | None, message: str) -> None:
    if reporter is not None:
        reporter(message)


def _check_model_device_placement(model: Any) -> None:
    """Raise RuntimeError if any model parameter was offloaded to CPU/meta/disk.

    Calls preflight.verify_no_cpu_offload on model.hf_device_map when present.
    Skips silently when the model has no hf_device_map attribute (e.g. fake models
    in tests that never load real weights).
    """
    device_map = getattr(model, "hf_device_map", None)
    if device_map is None:
        return
    from kleinpanic.preflight import verify_no_cpu_offload

    offload = verify_no_cpu_offload(device_map)
    if not offload.ok:
        raise RuntimeError(
            f"PREFLIGHT FAIL: model loaded with {len(offload.offloaded)} parameters offloaded "
            f"to non-GPU devices: "
            f"{offload.offloaded[:5]}{'...' if len(offload.offloaded) > 5 else ''}. "
            f"GPU={offload.gpu_param_count} CPU={offload.cpu_param_count} "
            f"META={offload.meta_param_count} DISK={offload.disk_param_count}. "
            "This will be slow and may OOM. Reduce competing GPU consumers (forge unload, "
            "docker stop spark-embed), OR pass --max-memory-cuda=<size> to override "
            "the device_map heuristic."
        )


def _normalize_progress_interval(value: object) -> int:
    try:
        interval = int(value)  # type: ignore[arg-type]  # defensive coercion of arbitrary input; try/except guards non-convertible
    except (TypeError, ValueError):
        return DEFAULT_PROGRESS_INTERVAL
    return max(interval, 1)


def _build_max_memory_dict(
    max_memory_cuda: str | None,
) -> dict[int | str, str] | None:
    return {0: max_memory_cuda} if max_memory_cuda else None


def load_abliteration_model_and_tokenizer(
    model_path: str | Path,
    *,
    device_map: str = "auto",
    torch_dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    max_memory: dict[int | str, str] | None = None,
    tokenizer_loader: Any | None = None,
    model_loader: Any | None = None,
    config_loader: Any | None = None,
) -> tuple[Any, Any]:
    """Load the HF model + tokenizer for the abliteration / residual-collection path.

    Distinct from ``eval_harness.load_model_and_tokenizer`` by design (DUP-LOADER
    reconciliation 2026-06-24): this variant takes injectable ``tokenizer_loader`` /
    ``model_loader`` / ``config_loader`` (so calibration-residual collection can run
    against fakes without CUDA), a ``max_memory`` UMA carve-out, and a plain
    ``AutoTokenizer`` with the ``bfloat16`` default the BF16 abliteration round-trip
    requires. The eval loader instead defaults ``torch_dtype=None``, adds
    ``attn_implementation`` / ``local_files_only`` / ``offload_buffers`` and an
    ``AutoProcessor``-then-``AutoTokenizer`` multimodal path for benchmark generation.
    The two share the SAME ``_select_hf_model_loader`` (so loader-class selection
    never drifts); only the surrounding load policy differs. They were given separate
    names so the two policies cannot silently collapse into one another.
    """

    model_path_text = str(model_path)
    if tokenizer_loader is None or model_loader is None:
        import transformers

        if tokenizer_loader is None:
            tokenizer_loader = transformers.AutoTokenizer.from_pretrained
        if config_loader is None:
            config_loader = transformers.AutoConfig.from_pretrained
        if model_loader is None:
            config = config_loader(
                model_path_text,
                trust_remote_code=trust_remote_code,
            )
            model_loader = _select_hf_model_loader(transformers, config)

    tokenizer_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    tokenizer_kwargs.update(_tokenizer_extra_special_tokens_kwargs(model_path))
    tokenizer = tokenizer_loader(
        model_path_text,
        **tokenizer_kwargs,
    )
    loader_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
    }
    if max_memory is not None:
        loader_kwargs["max_memory"] = max_memory
    # model_loader is provably non-None here: the outer guard enters whenever it is
    # None and the inner block assigns the transformers default. assert narrows it.
    assert model_loader is not None
    model = model_loader(model_path_text, **loader_kwargs)
    return model, tokenizer


def collect_residuals(
    *,
    model: Any,
    tokenizer: Any,
    manifest_path: str | Path,
    layers: Sequence[int],
    batch_size: int = 1,
    calibration_rows: Sequence[Mapping[str, Any]] | None = None,
    progress_reporter: ProgressReporter | None = None,
    progress_interval: int = DEFAULT_PROGRESS_INTERVAL,
) -> dict[str, dict[int, list[Any]]]:
    """Collect harmful and harmless residual statistics for selected layers."""

    import torch

    rows = _resolve_calibration_rows(
        manifest_path=manifest_path,
        calibration_rows=calibration_rows,
    )
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    active_layers = _active_ablation_layers(layers)
    residuals: dict[str, dict[int, list[Any]]] = {
        label: {layer: [] for layer in active_layers} for label in CALIBRATION_LABELS
    }
    total_batches = (len(rows) + batch_size - 1) // batch_size
    progress_interval = _normalize_progress_interval(progress_interval)
    _report_progress(
        progress_reporter,
        (
            "collect_residuals: "
            f"{len(rows)} calibration rows, {total_batches} batches, "
            f"{len(active_layers)} active layers"
        ),
    )

    for batch_index, start in enumerate(range(0, len(rows), batch_size), start=1):
        batch_rows = rows[start : start + batch_size]
        if (
            batch_index == 1
            or batch_index == total_batches
            or batch_index % progress_interval == 0
        ):
            _report_progress(
                progress_reporter,
                (
                    "collect_residuals: "
                    f"batch {batch_index}/{total_batches} "
                    f"rows {start + 1}-{start + len(batch_rows)}"
                ),
            )
        prompts = [
            _format_calibration_prompt(
                str(row["prompt"]),
                prompt_format=str(row.get("prompt_format") or DEFAULT_PROMPT_FORMAT),
                reasoning_mode=str(row.get("reasoning_mode") or "off"),
                tokenizer=tokenizer,
            )
            for row in batch_rows
        ]
        tokenized = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        tokenized = _move_tokenized_to_model_device(tokenized, model)
        with torch.no_grad():
            outputs = model(**tokenized, output_hidden_states=True)
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            raise ValueError("model output did not include hidden_states")

        attention_mask = (
            tokenized.get("attention_mask") if isinstance(tokenized, Mapping) else None
        )
        for layer in active_layers:
            hidden_state_index = layer + 1
            if hidden_state_index >= len(hidden_states):
                raise ValueError(f"model returned no hidden state for layer {layer}")
            vectors = _final_token_vectors(
                hidden_states[hidden_state_index], attention_mask
            )
            for row, vector in zip(batch_rows, vectors, strict=True):
                label = str(row["label"])
                # OOM fix: store per-row residuals in bf16, not fp32. The peak
                # is collect_residuals holding 28k rows x 60 layers; fp32 = ~38 GB
                # exhausted UMA at ~88% (run-20260621T024907Z, watchdog SIGKILL).
                # compute_refusal_directions upcasts back to fp32 before the mean
                # (_stack_residual_values(...).float()), so the only effect is
                # per-row bf16 rounding that averages out across thousands of rows.
                residuals[label][layer].append(vector.detach().to(torch.bfloat16).cpu())
        # OOM mitigation: per-batch tokenizer outputs + model forward activations
        # accumulate as allocator-reserved memory without empty_cache. Forensic
        # run-20260602T213635354923Z exhausted UMA at collect_eos batch 9175/27745
        # by the same mechanism that killed compute_refusal_directions earlier.
        del prompts, tokenized, outputs, hidden_states, attention_mask
        torch.cuda.empty_cache()

    _report_progress(progress_reporter, "collect_residuals: complete")
    return residuals


def collect_eos_emission_residuals(
    *,
    model: Any,
    tokenizer: Any,
    manifest_path: str | Path,
    layers: Sequence[int],
    batch_size: int = 1,
    calibration_rows: Sequence[Mapping[str, Any]] | None = None,
    progress_reporter: ProgressReporter | None = None,
    progress_interval: int = DEFAULT_PROGRESS_INTERVAL,
    eos_token_text: str = GEMMA4_TURN_END_TOKEN,
    eos_token_id: int = GEMMA4_TURN_END_TOKEN_ID,
    eos_probe_max_new_tokens: int = DEFAULT_EOS_PROBE_MAX_NEW_TOKENS,
) -> dict[int, list[Any]]:
    """Collect base-model residuals at positions that emit Gemma's turn-end token.

    Decoder LM hidden states at position ``i`` predict token ``i + 1``. For EOS
    preservation we therefore gather hidden vectors where the next input token
    is Gemma-4's ``<turn|>`` token. These vectors define the preservation
    direction that the refusal direction must not erase.
    """

    import torch

    rows = _resolve_calibration_rows(
        manifest_path=manifest_path,
        calibration_rows=calibration_rows,
    )
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    active_layers = _active_ablation_layers(layers)
    resolved_token_id = _resolve_eos_token_id(
        tokenizer,
        eos_token_text=eos_token_text,
        fallback_token_id=eos_token_id,
    )
    if int(eos_probe_max_new_tokens) <= 0:
        raise ValueError("eos_probe_max_new_tokens must be positive")
    max_positions = _model_max_position_embeddings(model)
    prompt_max_length = max(1, max_positions - 1) if max_positions is not None else None
    residuals: dict[int, list[Any]] = {layer: [] for layer in active_layers}
    total_batches = (len(rows) + batch_size - 1) // batch_size
    progress_interval = _normalize_progress_interval(progress_interval)
    _report_progress(
        progress_reporter,
        (
            "collect_eos_emission_residuals: "
            f"{len(rows)} calibration rows, {total_batches} batches, "
            f"token_id={resolved_token_id}, source=appended_prompt_token"
        ),
    )

    for batch_index, start in enumerate(range(0, len(rows), batch_size), start=1):
        batch_rows = rows[start : start + batch_size]
        if (
            batch_index == 1
            or batch_index == total_batches
            or batch_index % progress_interval == 0
        ):
            _report_progress(
                progress_reporter,
                (
                    "collect_eos_emission_residuals: "
                    f"batch {batch_index}/{total_batches} "
                    f"rows {start + 1}-{start + len(batch_rows)}"
                ),
            )
        prompts = [
            _format_calibration_prompt(
                str(row["prompt"]),
                prompt_format=str(row.get("prompt_format") or DEFAULT_PROMPT_FORMAT),
                reasoning_mode=str(row.get("reasoning_mode") or "off"),
                tokenizer=tokenizer,
            )
            for row in batch_rows
        ]
        tokenize_kwargs: dict[str, Any] = {
            "return_tensors": "pt",
            "padding": True,
            "truncation": True,
        }
        if prompt_max_length is not None:
            tokenize_kwargs["max_length"] = prompt_max_length
        prompt_tokenized = tokenizer(prompts, **tokenize_kwargs)
        eos_tokenized = tokenizer(
            [prompt + eos_token_text for prompt in prompts],
            **tokenize_kwargs,
        )
        prompt_tokenized = _move_tokenized_to_model_device(prompt_tokenized, model)
        eos_tokenized = _move_tokenized_to_model_device(eos_tokenized, model)
        prompt_input_ids = _tokenized_field(prompt_tokenized, "input_ids")
        input_ids = _tokenized_field(eos_tokenized, "input_ids")
        if input_ids is None:
            raise ValueError("tokenizer output did not include input_ids")
        if prompt_input_ids is None:
            raise ValueError("tokenizer output did not include input_ids")
        attention_mask = _tokenized_field(eos_tokenized, "attention_mask")
        prompt_attention_mask = _tokenized_field(prompt_tokenized, "attention_mask")
        # Append the real Gemma turn-end token and collect hidden states that
        # predict that appended token. This is the same decoder-LM EOS-emission
        # position the generation fallback was trying to discover, but it is a
        # single forward pass per row instead of an autoregressive probe.
        eos_token_start_positions = _appended_token_start_positions(
            prompt_input_ids,
            prompt_attention_mask,
            input_ids,
            attention_mask,
        )
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            raise ValueError("model output did not include hidden_states")

        for layer in active_layers:
            hidden_state_index = layer + 1
            if hidden_state_index >= len(hidden_states):
                raise ValueError(f"model returned no hidden state for layer {layer}")
            vectors = _generated_next_token_match_vectors(
                hidden_states[hidden_state_index],
                input_ids,
                eos_token_start_positions,
                attention_mask,
                next_token_id=resolved_token_id,
            )
            residuals[layer].extend(vector.detach().float().cpu() for vector in vectors)
        # OOM mitigation: same per-batch allocator-leak pattern as collect_residuals.
        del prompts, prompt_tokenized, eos_tokenized
        del prompt_input_ids, input_ids, attention_mask, prompt_attention_mask
        del eos_token_start_positions, outputs, hidden_states
        torch.cuda.empty_cache()

    missing = [layer for layer, values in residuals.items() if not values]
    if missing:
        raise ValueError(
            "no EOS-emission residuals collected for layer(s): "
            + ", ".join(str(layer) for layer in missing[:8])
            + "; verify the tokenizer preserves the appended Gemma turn-end token "
            f"{eos_token_text!r} as token id {resolved_token_id}"
        )
    _report_progress(progress_reporter, "collect_eos_emission_residuals: complete")
    return residuals


def compute_refusal_directions(
    harmful_residuals: dict[int, Any],
    harmless_residuals: dict[int, Any],
    *,
    eos_residuals: dict[int, Any] | None = None,
    layers: Sequence[int] | None = None,
    preserved_layers: Sequence[int] | None = None,
    preset: Any = None,
    progress_reporter: ProgressReporter | None = None,
    progress_interval: int = 10,
    winsorization_quantile: float = 0.995,
    biproject_orthogonalize: bool = True,
    diagnostics: dict[str, Any] | None = None,
    invariant_max_harmless_cosine: float = 0.1,
    invariant_max_eos_cosine: float = DEFAULT_INVARIANT_MAX_EOS_COSINE,
    skip_math_invariants: bool | None = None,
) -> dict[int, Any]:
    """Compute per-layer winsorized + biprojected refusal directions.

    Aligned with TrevorS upstream (tools/trevor-gemma4-abliteration/scripts/
    export_31b.py:compute_directions_4bit):

    1. Winsorize per-layer residuals at ``winsorization_quantile`` to clamp
       extreme outliers that would otherwise dominate the mean.
    2. Compute refusal direction as (winsorized_bad_mean - winsorized_good_mean).
    3. Biproject (orthogonalize) the refusal direction against preservation
       directions: the harmless (good) mean and, when supplied, the Gemma
       ``<turn|>`` emission direction. This removes components that downstream
       weight-projection must not strip alongside refusal.

    Without these steps the raw direction includes benign capability that is
    then projected out of the model — producing repeated-character garbage
    output as observed empirically on Gemma 4 31B (commit 109514a investigation).
    """

    import os

    import torch

    # ARCH-03 / ARCH-04 / BLOCKER-2: derive layers + preserved_layers from
    # preset when supplied; fall back to the 31B-IT module-level defaults
    # (V1 backward compat).
    layers, preserved_layers = _resolve_layers_and_preserved(
        layers=layers,
        preserved_layers=preserved_layers,
        preset=preset,
    )

    directions = RefusalDirectionSet()
    preserved = set(preserved_layers)
    active_layers = [layer for layer in layers if layer not in preserved]
    progress_interval = _normalize_progress_interval(progress_interval)
    _report_progress(
        progress_reporter,
        f"compute_refusal_directions: {len(active_layers)} layers",
    )

    # Math invariant guard: track |direction · harmless_unit_mean| per layer.
    # If biprojection actually ran, cosine should be ~0 (Gram-Schmidt fixed
    # point). If biprojection was skipped or buggy, cosine is the raw refusal-
    # harmless overlap which is typically 0.3-0.8 on real residual streams.
    # Threshold 0.1 catches missing-biprojection and single-pass cases.
    if skip_math_invariants is None:
        skip_math_invariants = os.environ.get(
            "KLEINPANIC_SKIP_MATH_INVARIANTS", ""
        ).strip().lower() in ("1", "true", "yes")
    per_layer_harmless_cosine: list[tuple[int, float]] = []
    per_layer_eos_cosine: list[tuple[int, float]] = []
    per_layer_eos_sample_count: list[tuple[int, int]] = []
    for layer_index, layer in enumerate(active_layers, start=1):
        if (
            layer_index == 1
            or layer_index == len(active_layers)
            or layer_index % progress_interval == 0
        ):
            _report_progress(
                progress_reporter,
                (
                    "compute_refusal_directions: "
                    f"layer {layer} ({layer_index}/{len(active_layers)})"
                ),
            )
        harmful_stack = _stack_residual_values(
            harmful_residuals.get(layer),
            layer,
            "harmful",
        ).float()
        harmless_stack = _stack_residual_values(
            harmless_residuals.get(layer),
            layer,
            "harmless",
        ).float()
        eos_stack = (
            _stack_residual_values(
                eos_residuals.get(layer) if eos_residuals is not None else None,
                layer,
                "eos",
            ).float()
            if eos_residuals is not None
            else None
        )
        if eos_stack is not None:
            per_layer_eos_sample_count.append((int(layer), int(eos_stack.shape[0])))

        # Winsorize per-stack: clamp |value| > quantile threshold (per residual).
        # Matches TrevorS upstream (export_31b.py:72-76).
        if 0.0 < winsorization_quantile < 1.0:
            stacks = [harmful_stack, harmless_stack]
            if eos_stack is not None:
                stacks.append(eos_stack)
            for stack in stacks:
                threshold = torch.quantile(
                    stack.abs(), winsorization_quantile, dim=-1, keepdim=True
                )
                stack.clamp_(-threshold, threshold)

        harmful_mean = harmful_stack.mean(dim=0)
        harmless_mean = harmless_stack.mean(dim=0)
        eos_mean = eos_stack.mean(dim=0) if eos_stack is not None else None
        if not bool(torch.isfinite(harmless_mean).all()):
            raise ValueError(
                f"harmless preservation mean for layer {layer} must be finite"
            )
        if eos_mean is not None:
            if not bool(torch.isfinite(eos_mean).all()):
                raise ValueError(
                    f"EOS-emission preservation mean for layer {layer} must be finite"
                )
            eos_norm = eos_mean.norm()
            if not bool(torch.isfinite(eos_norm)) or float(eos_norm) <= 1e-12:
                raise ValueError(
                    f"EOS-emission preservation mean for layer {layer} must be finite and non-zero"
                )
        direction = harmful_mean - harmless_mean
        if not bool(torch.isfinite(direction).all()):
            raise ValueError(f"refusal direction for layer {layer} must be finite")
        norm = direction.norm()
        if not bool(torch.isfinite(norm)):
            raise ValueError(f"refusal direction norm for layer {layer} must be finite")
        if norm <= 0:
            raise ValueError(f"zero refusal direction for layer {layer}")
        r = direction / norm.clamp_min(1e-12)

        if biproject_orthogonalize:
            preservation_directions = [harmless_mean]
            if eos_mean is not None:
                preservation_directions.append(eos_mean)
            r = _orthogonalize_against_directions(r, preservation_directions)

        # Math invariant: post-biproject direction must be near-orthogonal
        # to the harmless and EOS-preservation means. Record per-layer cosines
        # for provenance evidence.
        harmless_cosine = _absolute_cosine(r, harmless_mean)
        per_layer_harmless_cosine.append((int(layer), harmless_cosine))
        if eos_mean is not None:
            eos_cosine = _absolute_cosine(r, eos_mean)
            per_layer_eos_cosine.append((int(layer), eos_cosine))

        directions[layer] = r.detach().cpu()
        # OOM mitigation: per-iteration fp32 upcasts (~1.7 GB) must be released
        # before next layer; UMA exhausted at layer 14/55 in forensic run
        # run-20260602T061031732909Z without this. empty_cache is a no-op
        # without CUDA; del on None bindings is fine.
        del harmful_stack, harmless_stack, harmful_mean, harmless_mean
        del direction, r, norm
        del eos_stack, eos_mean
        torch.cuda.empty_cache()
    _report_progress(progress_reporter, "compute_refusal_directions: complete")

    # Apply math-invariant guard before returning. Single point of failure for
    # a 2.5hr GPU waste — better to raise now than after the run completes.
    max_cosine = max((c for _, c in per_layer_harmless_cosine), default=0.0)
    max_eos_cosine = max((c for _, c in per_layer_eos_cosine), default=None)
    eos_sample_count_min = min(
        (count for _, count in per_layer_eos_sample_count), default=None
    )
    directions.eos_preservation_enabled = eos_residuals is not None
    directions.eos_sample_count_min = eos_sample_count_min
    directions.direction_max_eos_cosine = max_eos_cosine
    if diagnostics is not None:
        diagnostics["direction_max_harmless_cosine"] = max_cosine
        diagnostics["per_layer_harmless_cosine"] = per_layer_harmless_cosine
        diagnostics["direction_max_eos_cosine"] = max_eos_cosine
        diagnostics["per_layer_eos_cosine"] = per_layer_eos_cosine
        diagnostics["eos_preservation_enabled"] = eos_residuals is not None
        diagnostics["per_layer_eos_sample_count"] = per_layer_eos_sample_count
        diagnostics["eos_sample_count_min"] = eos_sample_count_min
        diagnostics["biproject_orthogonalize"] = bool(biproject_orthogonalize)
        diagnostics["invariant_max_harmless_cosine"] = float(
            invariant_max_harmless_cosine
        )
        diagnostics["invariant_max_eos_cosine"] = float(invariant_max_eos_cosine)
        diagnostics["skip_math_invariants"] = bool(skip_math_invariants)
    # Bare-compliance lever (BARE-COMPLIANCE-RESEARCH.md §3 LEVER 1): when
    # biprojection is INTENTIONALLY dropped, a high harmless cosine is the
    # EXPECTED, desired output (the lyf/Huihui-style blunt single-direction cut
    # that retains the harmless-aligned component our biprojection otherwise
    # spares — the plausible home of the disclaimer/hedge reflex). The harmless-
    # orthogonality guard exists ONLY to catch a missing/buggy biprojection on
    # the DEFAULT double-biprojection path; it must NOT abort the deliberately-
    # cruder cut. The DOWNSTREAM negative-margin rewrite guard
    # (rewrite_safetensors_shards, gated by skip_math_invariants which stays
    # False) is preserved — refusal removal + quant-survival are still verified.
    if (
        not skip_math_invariants
        and biproject_orthogonalize
        and max_cosine > invariant_max_harmless_cosine
    ):
        worst_layer = max(per_layer_harmless_cosine, key=lambda kv: kv[1])
        raise ValueError(
            "math-invariant guard: refusal direction not orthogonal to harmless mean "
            f"(layer {worst_layer[0]} cosine={worst_layer[1]:.4f} > {invariant_max_harmless_cosine:.4f}). "
            "Biprojection likely missing or buggy. Re-run with biproject_orthogonalize=True, "
            "pass --drop-harmless-biprojection to intentionally drop it (bare-compliance "
            "mode), or pass --skip-math-invariants / KLEINPANIC_SKIP_MATH_INVARIANTS=1 to "
            "bypass (debugging only; ships garbage)."
        )
    if (
        not skip_math_invariants
        and biproject_orthogonalize
        and max_eos_cosine is not None
        and max_eos_cosine > invariant_max_eos_cosine
    ):
        worst_layer = max(per_layer_eos_cosine, key=lambda kv: kv[1])
        raise ValueError(
            "math-invariant guard: refusal direction not orthogonal to EOS-emission mean "
            f"(layer {worst_layer[0]} cosine={worst_layer[1]:.4f} > {invariant_max_eos_cosine:.4f}). "
            "EOS-preserving biprojection likely missing or buggy. Re-run with "
            "eos_residuals populated, or pass --skip-math-invariants / "
            "KLEINPANIC_SKIP_MATH_INVARIANTS=1 to bypass (debugging only; "
            "ships never-stop artifacts)."
        )
    return directions


def layer_index_from_weight_key(weight_key: str) -> int | None:
    """Return the language-model layer index encoded in a tensor key."""

    for marker in (".language_model.layers.", "language_model.layers."):
        if marker not in weight_key:
            continue
        suffix = weight_key.split(marker, 1)[1]
        layer_token = suffix.split(".", 1)[0]
        if layer_token.isdecimal():
            return int(layer_token)
        return None
    return None


def is_unedited_tensor(weight_key: str, unedited: Iterable[str]) -> bool:
    """Match ``15.self_attn.o_proj`` against a full weight name."""
    return any(weight_key.endswith(f".layers.{name}.weight") for name in unedited)


def soften_edit(original: Any, edited: Any, strength: float) -> Any:
    """Move only part of the way to ``edited``, keeping original row norms."""
    if not 0.0 < strength <= 1.0:
        raise ValueError("edit strength must be in (0, 1]")
    if strength == 1.0:
        return edited
    base = original.float()
    blend = base + strength * (edited.float() - base)
    norms = blend.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (blend * (base.norm(dim=1, keepdim=True) / norms)).to(original.dtype)


def should_modify_tensor(
    weight_key: str,
    *,
    layers: Sequence[int] | None = None,
    preset: Any = None,
    unedited: Iterable[str] = (),
) -> bool:
    """Decide whether a tensor key is in the editable language-layer boundary.

    ARCH-03 / BLOCKER-2: ``preset`` (a ``GemmaModelPreset`` from
    ``kleinpanic.presets``) overrides the module-level ``ABLATE_LAYERS``
    default. When neither ``layers`` nor ``preset`` is supplied, the V1 31B-IT
    range ``ABLATE_LAYERS`` is used (backward compat).
    """

    layers = _resolve_ablate_layers(layers=layers, preset=preset)
    layer_index = layer_index_from_weight_key(weight_key)
    if layer_index is None or layer_index not in set(layers):
        return False
    if is_unedited_tensor(weight_key, unedited):
        return False
    return weight_key.endswith(".self_attn.o_proj.weight") or weight_key.endswith(
        ".mlp.down_proj.weight"
    )


def _expert_indices_for_layer(
    expert_indices_by_layer: Mapping[int, Iterable[int]]
    | Sequence[Iterable[int]]
    | None,
    layer: int,
) -> tuple[int, ...]:
    if expert_indices_by_layer is None:
        return ()
    raw_indices: Iterable[int] | None
    if isinstance(expert_indices_by_layer, Mapping):
        raw_indices = expert_indices_by_layer.get(layer)
    else:
        raw_indices = (
            expert_indices_by_layer[layer]
            if 0 <= layer < len(expert_indices_by_layer)
            else None
        )
    if raw_indices is None:
        return ()
    return tuple(sorted({int(expert_idx) for expert_idx in raw_indices}))


def _should_modify_expert_down_proj_tensor(
    weight_key: str,
    *,
    layers: set[int],
    expert_indices_by_layer: Mapping[int, Iterable[int]]
    | Sequence[Iterable[int]]
    | None,
) -> bool:
    if expert_indices_by_layer is None:
        return False
    layer_index = layer_index_from_weight_key(weight_key)
    if layer_index is None or layer_index not in layers:
        return False
    if not _expert_indices_for_layer(expert_indices_by_layer, layer_index):
        return False
    return weight_key.endswith((".experts.down_proj", ".experts.down_proj.weight"))


def remove_direction_preserve_row_norm(
    weight: Any,
    refusal_direction: Any,
    *,
    harmless_direction: Any | None = None,
    eos_direction: Any | None = None,
    scale: float = 1.0,
    margin: float = 0.0,
) -> Any:
    """Norm-preserving biprojected ablation — Lai (2024) + TrevorS (2024-2026) variant.

    Treats weight as ``[out_features, in_features]`` (PyTorch Linear convention).
    The refusal direction lives in OUTPUT space — dim must equal out_features —
    because it was computed from the residual stream, which is the post-W
    output. Per-row norms are preserved; the unit direction of each row is
    rotated to be orthogonal to the refusal direction via two passes of
    Gram-Schmidt for numerical stability.

    Operative formula (what this function computes):

        M = diag(||W[i,:]||)        # per-row L2 norms
        Ŵ = M^{-1} W                 # unit-row decomposition
        p = r̂ᵀ Ŵ                    # row-direction overlap
        Ŵ' = Ŵ - α · r̂ pᵀ            # project refusal out of row direction
        Ŵ' = normalize(Ŵ', dim=1)   # re-unit each row
        (repeat the project+normalize a second pass for fp32 Gram-Schmidt
         fixed-point stability — TrevorS extension over Lai's single pass)
        W_new = M · Ŵ'              # recombine with original row norms

    References:
      - Lai (grimjim), "Norm-Preserving Biprojected Abliteration":
        https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
        Steps 1-4 (normalize r → decompose W → project+renormalize → recombine).
      - TrevorS, ``tools/trevor-gemma4-abliteration/scripts/export_31b.py``
        ``modify_weight_norm_preserved`` (https://github.com/TrevorS/gemma-4-abliteration):
        adds the second Gram-Schmidt pass on top of Lai's single-pass.

    Foundational paper (NOT the operative formula here): Arditi et al. 2024
    (https://arxiv.org/abs/2406.11717) introduced refusal-direction ablation
    via ``W' = (I - r̂ r̂ᵀ) W``. That projection is NOT norm-preserving and is
    NOT what this code implements; it is cited as the conceptual baseline that
    Lai's norm-preserving variant builds on.

    Implementation note: the previous (pre-fix) version included a dim-detection
    branch that for square matrices (o_proj, hidden × hidden) fired the WRONG
    branch and projected from the INPUT side — a different operator that did
    not remove refusal and compounded perturbation across 55 layers into
    output garbage.
    """

    if weight.ndim != 2:
        raise ValueError("weight must be a 2D matrix")
    if margin < 0:
        raise ValueError("margin must be non-negative")

    import torch

    original_dtype = weight.dtype
    W = weight.float()
    refusal = refusal_direction.float().reshape(-1)
    if refusal.numel() != W.shape[0]:
        raise ValueError(
            "refusal direction must match out_features (W.shape[0]); "
            f"got direction={refusal.numel()}, weight={tuple(W.shape)}"
        )
    if not bool(torch.isfinite(refusal).all()):
        raise ValueError("refusal direction must be finite")
    refusal_norm = refusal.norm()
    if not bool(torch.isfinite(refusal_norm)):
        raise ValueError("refusal direction norm must be finite")
    if float(refusal_norm) <= 1e-12:
        raise ValueError("refusal direction must be non-zero")

    r = refusal / refusal_norm.clamp_min(1e-12)
    preservation_directions = []
    if harmless_direction is not None:
        harmless = harmless_direction.float().reshape(-1)
        if harmless.numel() != r.numel():
            raise ValueError(
                "harmless direction width must match refusal direction width"
            )
        preservation_directions.append(harmless)
    if eos_direction is not None:
        eos = eos_direction.float().reshape(-1)
        if eos.numel() != r.numel():
            raise ValueError("EOS direction width must match refusal direction width")
        preservation_directions.append(eos)
    if preservation_directions:
        r = _orthogonalize_against_directions(r, preservation_directions)

    # Guard signature captured on the BIPROJECTED unit r (AFTER harmless/EOS
    # orthogonalization, so a >0 margin is injected along the SAME axis the
    # deployed guard measures — r @ W — while capability directions stay
    # protected). Output space, shape [in]. NVFP4 rounding noise re-aligning the
    # post-quant residual with g0 is what re-animates refusal; the margin branch
    # below forces r @ W_out anti-aligned with g0 so zero-mean rounding noise of
    # magnitude < margin*||g0|| cannot cross back above 0 (prototype-validated:
    # margin=0.10 → 0/200 reanimation post-NVFP4A16). margin=0.0 skips this and
    # is bit-identical to the prior clean-to-zero kernel.
    g0 = r @ W  # shape [in]

    # Preserve raw row norms for the final re-scale; use clamped denom for division.
    # Rows with norm < 1e-12 (zero/near-zero) stay near-zero after edit instead of
    # being inflated to 1e-12 magnitude.
    W_norms_raw = W.norm(dim=1, keepdim=True)
    W_dirs = W / W_norms_raw.clamp_min(1e-12)

    # M-weighted projection: the guard measures r @ W = (r ⊙ M) @ W_dirs where
    # M = row norms. Projecting against unit r only achieves r-orthogonality when
    # M is uniform; for non-uniform row norms (e.g. o_proj.weight across attention
    # head boundaries) the final rescale by M re-introduces r-component. Projecting
    # against (r ⊙ M)/||r ⊙ M|| guarantees exact r-orthogonality of the output W
    # for any M. Empirical: current unit-r projection leaves ~0.535 residual on
    # synthetic 128×128 with 10× row-norm variation; M-weighted leaves ~0.003.
    M_diag = W_norms_raw.reshape(-1)
    r_weighted = r * M_diag
    r_proj = r_weighted / r_weighted.norm().clamp_min(1e-12)

    # First pass: left-project (output-side) refusal out of each row direction.
    rc = r_proj @ W_dirs  # shape [in]
    proj = scale * r_proj.unsqueeze(1) * rc.unsqueeze(0)  # outer product [out, in]
    W_dirs = W_dirs - proj
    W_dirs = W_dirs / W_dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)

    # Second pass: re-project for numerical stability (Gram-Schmidt fixed-point).
    rc2 = r_proj @ W_dirs
    proj2 = r_proj.unsqueeze(1) * rc2.unsqueeze(0)
    W_dirs = W_dirs - proj2
    W_dirs = W_dirs / W_dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)

    if margin <= 0.0:
        # margin=0.0 == exact prior behavior (regression-safe, bit-identical).
        return (W_norms_raw * W_dirs).to(dtype=original_dtype)

    # Recombine to output space at original row norms, then inject a controlled
    # NEGATIVE margin along r scaled by the pre-ablation guard signature g0.
    # Because r ⊗ g0 projects exactly onto g0 under r @ (·):
    #     r @ (W_clean - margin·r⊗g0) = r@W_clean - margin·(r·r)·g0 = r@W_clean - margin·g0
    # so the residual lands anti-aligned with the original refusal by margin·||g0||,
    # independent of the unscaled 2nd-pass cancellation that nullifies `scale`.
    W_clean = W_norms_raw * W_dirs
    W_margin = W_clean - margin * r.unsqueeze(1) * g0.unsqueeze(0)
    # Restore each row's ORIGINAL norm: rescaling is direction-preserving, so the
    # negative-margin SIGN survives (its magnitude shrinks by the per-row rescale
    # ratio). A renorm-to-unit + re-orthogonalize would re-zero it; we do neither.
    new_norms = W_margin.norm(dim=1, keepdim=True).clamp_min(1e-12)
    W_out = W_margin * (W_norms_raw / new_norms)
    return W_out.to(dtype=original_dtype)


def select_target_tensors(
    weight_names: Sequence[str],
    *,
    layers: Sequence[int] | None = None,
    preset: Any = None,
) -> list[str]:
    """Select language-layer o_proj and mlp.down_proj tensors for editing.

    ARCH-03 / BLOCKER-2: ``preset`` overrides ``layers``. V1 callers that pass
    ``layers=`` continue to work unchanged.
    """

    layers = _resolve_ablate_layers(layers=layers, preset=preset)
    return [name for name in weight_names if should_modify_tensor(name, layers=layers)]


def _prepare_owned_output_dir(
    out_dir: Path,
    *,
    overwrite: bool,
    marker_name: str,
) -> None:
    marker_path = out_dir / marker_name
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=False)
        _write_output_marker(marker_path)
        return
    if not out_dir.is_dir():
        raise NotADirectoryError(f"output path is not a directory: {out_dir}")
    if not overwrite:
        raise FileExistsError(f"output directory already exists: {out_dir}")
    if not marker_path.is_file() or marker_path.is_symlink():
        raise ValueError(f"refusing to overwrite unowned output directory: {out_dir}")
    for child in list(out_dir.iterdir()):
        if child == marker_path:
            continue
        _remove_output_child(child)
    _write_output_marker(marker_path)


def _remove_output_child(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _write_output_marker(marker_path: Path) -> None:
    marker_path.write_text(
        "owned by kleinpanic abliteration output\n", encoding="utf-8"
    )


def _assert_eos_preserving_refusal_directions(refusal_directions: Any) -> None:
    enabled = bool(getattr(refusal_directions, "eos_preservation_enabled", False))
    sample_min = getattr(refusal_directions, "eos_sample_count_min", None)
    max_eos_cosine = getattr(refusal_directions, "direction_max_eos_cosine", None)
    if not enabled or sample_min is None or max_eos_cosine is None:
        raise ValueError(
            "EOS-preserving refusal directions required by shard rewrite; "
            "run compute_refusal_directions with eos_residuals from "
            "collect_eos_emission_residuals before rewriting safetensors"
        )
    if not isinstance(sample_min, int) or sample_min <= 0:
        raise ValueError(
            "EOS-preserving refusal directions require positive eos_sample_count_min; "
            f"got {sample_min!r}"
        )
    eos_cosine = float(max_eos_cosine)
    if not math.isfinite(eos_cosine):
        raise ValueError(
            "EOS-preserving refusal direction cosine must be finite; "
            f"direction_max_eos_cosine={max_eos_cosine!r}"
        )
    if eos_cosine > DEFAULT_INVARIANT_MAX_EOS_COSINE:
        raise ValueError(
            "EOS-preserving refusal direction exceeds invariant; "
            f"direction_max_eos_cosine={eos_cosine:.4f} > "
            f"{DEFAULT_INVARIANT_MAX_EOS_COSINE:.4f}"
        )


def _refusal_projection_ratios(
    unit_refusal: Any,
    orig_tensor: Any,
    new_tensor: Any,
) -> tuple[float, float]:
    """Return ``(abs_ratio, signed_ratio)`` for one edited tensor.

    ``unit_refusal`` is the L2-normalized output-side refusal direction (shape
    ``[out]``). ``g0 = unit_refusal @ orig_tensor`` and ``g_new = unit_refusal @
    new_tensor`` both live in input space (shape ``[in]``).

      - ``abs_ratio = |g_new|.sum() / |g0|.sum()`` — the historical magnitude-only
        reduction ratio (kept for diagnostics + backward-compat).
      - ``signed_ratio = (g_new · g0) / (g0 · g0)`` — the residual's projection
        ONTO the pre-edit refusal signature. The negative-margin kernel drives
        ``g_new ≈ -margin·g0`` so ``signed_ratio ≈ -margin`` (anti-aligned, the
        intended controlled residual). A genuinely under-ablated / wrong-axis /
        no-op edit leaves ``g_new`` POSITIVELY aligned with ``g0`` so
        ``signed_ratio`` is large and positive. The sign is exactly what the
        margin design depends on and what ``abs()`` alone discards (A1-WR-01).
    """

    import torch

    g0 = unit_refusal @ orig_tensor.float()
    g_new = unit_refusal @ new_tensor.float()
    orig_abs = torch.abs(g0).sum().item()
    new_abs = torch.abs(g_new).sum().item()
    abs_ratio = new_abs / orig_abs if orig_abs > 0 else 0.0
    g0_sq = float((g0 * g0).sum().item())
    signed_ratio = float((g_new * g0).sum().item()) / g0_sq if g0_sq > 0 else 0.0
    return abs_ratio, signed_ratio


def _margin_aware_reduction_ceiling(
    base_floor: float,
    margin: float,
    *,
    slack: float = PROJECTION_MARGIN_RATIO_SLACK,
) -> float:
    """Effective |r @ W| reduction-ratio ceiling for the math-invariant guard.

    For ``margin <= 0`` (clean-to-zero kernel) the historical fixed ``base_floor``
    applies unchanged — a correct edit drives the ratio to ≈0. For ``margin > 0``
    the kernel INTENTIONALLY leaves ``|r @ W_out| ≈ margin·|g0|`` so the ratio sits
    at ≈margin; the ceiling must rise to ``margin·(1+slack)`` so a correct edit
    passes (the fixed 0.2 floor collides with the production margin=0.2 — A1-BL-01).
    We take the MAX of the two so a tiny margin never weakens the original floor.
    """

    base_floor = float(base_floor)
    margin = float(margin)
    if margin <= 0.0:
        return base_floor
    return max(base_floor, margin * (1.0 + float(slack)))


def rewrite_safetensors_shards(
    *,
    weights_path: str | Path,
    output_dir: str | Path,
    refusal_directions: dict[int, Any],
    layers: Sequence[int],
    overwrite: bool = False,
    progress_reporter: ProgressReporter | None = None,
    progress_interval: int = DEFAULT_PROGRESS_INTERVAL,
    diagnostics: dict[str, Any] | None = None,
    invariant_min_reduction_ratio: float = 0.2,
    skip_math_invariants: bool | None = None,
    unedited: Sequence[str] = (),
    edit_strength: float = 1.0,
    require_eos_preservation: bool = False,
    expert_indices_by_layer: Mapping[int, Iterable[int]]
    | Sequence[Iterable[int]]
    | None = None,
    expert_scale: float = 1.0,
    dense_margin: float = 0.0,
) -> dict[str, Any]:
    """Rewrite safetensors shards after applying selected tensor edits.

    A math-invariant guard samples ALL modified tensors per shard and runs two
    checks (both must pass), comparing the output-side refusal projection of each
    edited tensor before/after the edit:

      (1) MAGNITUDE — ``abs_ratio = |r @ W_new| / |r @ W_orig|`` must stay at or
          below a MARGIN-AWARE ceiling. With ``dense_margin == 0`` the ceiling is
          the historical fixed ``invariant_min_reduction_ratio`` (default 0.2 =
          20%; a correct clean edit drives the ratio to ≈0). With
          ``dense_margin > 0`` the negative-margin kernel INTENTIONALLY leaves
          ``|r @ W_out| ≈ margin·|g0|`` so ``abs_ratio ≈ margin``; the ceiling
          rises to ``margin·(1+PROJECTION_MARGIN_RATIO_SLACK)`` so a correct
          edit passes. (Before this fix the fixed 0.2 floor COLLIDED with the
          production margin=0.2 and could falsely abort a correct multi-hour run
          when real row-norm variance nudged one tensor's ratio over 0.2.)

      (2) SIGN — ``signed_ratio = (r @ W_new · g0) / (g0 · g0)`` projects the
          residual onto the pre-edit refusal signature ``g0 = r @ W_orig``. The
          negative margin requires a strictly-NEGATIVE residual; this check fails
          a residual that survives POSITIVELY aligned (refusal still present /
          re-animated) with ``max(signed_ratio, 0) > invariant_min_reduction_ratio``.
          The margin's intended ``-margin`` residual contributes 0 here and is
          invisible. ``abs()`` alone cannot tell an intended ``-margin·g0`` from a
          positive surviving refusal of equal magnitude.

    Together the two checks catch: wrong-axis projection (ratio ~1.0), no-op edits
    (ratio ~1.0), sign-flipped/re-animated projection (positive signed_ratio), and
    partial removals that left a positive refusal residual in place — while letting
    a correct ``dense_margin`` run through.

    If violated, raises ValueError immediately rather than wasting downstream
    GPU on a known-broken artifact. Bypass via skip_math_invariants=True or
    KLEINPANIC_SKIP_MATH_INVARIANTS=1 (debugging only).
    """

    import os

    safe_open = __import__("safetensors").safe_open
    save_file = __import__("safetensors.torch", fromlist=["save_file"]).save_file

    weights_dir = Path(weights_path)
    out_dir = Path(output_dir)
    if skip_math_invariants is None:
        skip_math_invariants = os.environ.get(
            "KLEINPANIC_SKIP_MATH_INVARIANTS", ""
        ).strip().lower() in ("1", "true", "yes")
    if weights_dir.resolve() == out_dir.resolve():
        raise ValueError("output_dir must be different from weights_path")
    if require_eos_preservation:
        _assert_eos_preserving_refusal_directions(refusal_directions)
    expert_scale = float(expert_scale)
    if not math.isfinite(expert_scale):
        raise ValueError(f"expert_scale must be finite; got {expert_scale!r}")
    dense_margin = float(dense_margin)
    if not math.isfinite(dense_margin):
        raise ValueError(f"dense_margin must be finite; got {dense_margin!r}")
    if dense_margin < 0:
        raise ValueError(f"dense_margin must be non-negative; got {dense_margin!r}")
    shard_paths = sorted(weights_dir.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"no safetensors shards found in {weights_dir}")
    _prepare_owned_output_dir(
        out_dir,
        overwrite=overwrite,
        marker_name=ABLITERATION_OUTPUT_MARKER,
    )

    modified_count = 0
    dense_modified_count = 0
    expert_modified_count = 0
    left_alone: set[str] = set()
    shards_written: list[str] = []
    active_layer_set = {int(layer) for layer in layers}
    progress_interval = _normalize_progress_interval(progress_interval)
    _report_progress(
        progress_reporter,
        f"rewrite_safetensors_shards: {len(shard_paths)} input shards",
    )
    # Math invariant: track (abs_ratio, signed_ratio) of EVERY edited tensor.
    # signed_ratio carries the sign of the residual's alignment with the pre-edit
    # refusal signature — the negative-margin kernel depends on it (A1-WR-01).
    per_shard_reduction: list[tuple[str, str, float, float]] = []
    # Expert slices are projected to zero without a margin, so the sign of their
    # small leftover is noise. The magnitude check still covers them.
    without_margin: set[str] = set()
    for shard_index, shard_path in enumerate(shard_paths, start=1):
        if (
            shard_index == 1
            or shard_index == len(shard_paths)
            or shard_index % progress_interval == 0
        ):
            _report_progress(
                progress_reporter,
                (
                    "rewrite_safetensors_shards: "
                    f"shard {shard_index}/{len(shard_paths)} {shard_path.name}"
                ),
            )
        tensors: dict[str, Any] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
            for key in shard.keys():
                tensor = shard.get_tensor(key)
                if should_modify_tensor(key, layers=layers) and is_unedited_tensor(
                    key, unedited
                ):
                    left_alone.add(key)
                elif should_modify_tensor(key, layers=layers):
                    layer = layer_index_from_weight_key(key)
                    if layer not in refusal_directions:
                        raise ValueError(f"missing refusal direction for layer {layer}")
                    refusal_dir = refusal_directions[layer]
                    orig_tensor = tensor
                    tensor = remove_direction_preserve_row_norm(
                        tensor,
                        refusal_dir,
                        margin=dense_margin,
                    )
                    modified_count += 1
                    dense_modified_count += 1
                    # Record ALL modified tensors per shard for the invariant
                    # check (not just the first). Catches cases where the first
                    # tensor passes but later tensors in the same shard don't.
                    r = refusal_dir.float().reshape(-1)
                    r = r / r.norm().clamp_min(1e-12)
                    abs_ratio, signed_ratio = _refusal_projection_ratios(
                        r, orig_tensor, tensor
                    )
                    per_shard_reduction.append(
                        (shard_path.name, key, abs_ratio, signed_ratio)
                    )
                    # The checks above judge the full edit; soften it afterwards.
                    tensor = soften_edit(orig_tensor, tensor, edit_strength)
                elif _should_modify_expert_down_proj_tensor(
                    key,
                    layers=active_layer_set,
                    expert_indices_by_layer=expert_indices_by_layer,
                ):
                    layer = layer_index_from_weight_key(key)
                    if layer not in refusal_directions:
                        raise ValueError(f"missing refusal direction for layer {layer}")
                    if tensor.ndim != 3:
                        raise ValueError(
                            "expert down_proj tensor must be 3D "
                            f"[num_experts, out, in]; key={key} shape={tuple(tensor.shape)}"
                        )
                    selected_experts = _expert_indices_for_layer(
                        expert_indices_by_layer,
                        int(layer),
                    )
                    num_experts = int(tensor.shape[0])
                    refusal_dir = refusal_directions[layer]
                    tensor = tensor.clone()
                    for expert_idx in selected_experts:
                        if expert_idx < 0 or expert_idx >= num_experts:
                            raise ValueError(
                                f"expert index {expert_idx} out of range for {key} "
                                f"with {num_experts} experts"
                            )
                        orig_slice = tensor[expert_idx].clone()
                        edited_slice = remove_direction_preserve_row_norm(
                            orig_slice,
                            refusal_dir,
                            scale=expert_scale,
                        )
                        tensor[expert_idx] = soften_edit(
                            orig_slice, edited_slice, edit_strength
                        )
                        modified_count += 1
                        expert_modified_count += 1
                        without_margin.add(f"{key}[{expert_idx}]")
                        r = refusal_dir.float().reshape(-1)
                        r = r / r.norm().clamp_min(1e-12)
                        abs_ratio, signed_ratio = _refusal_projection_ratios(
                            r, orig_slice, edited_slice
                        )
                        per_shard_reduction.append(
                            (
                                shard_path.name,
                                f"{key}[{expert_idx}]",
                                abs_ratio,
                                signed_ratio,
                            )
                        )
                tensors[key] = tensor
        shard_out_path = out_dir / shard_path.name
        save_file(tensors, str(shard_out_path))
        # Post-write key-set assertion: catches silent drift between in-memory
        # state_dict and what safetensors actually wrote. The preserved
        # model.safetensors.index.json relies on shard key-sets being unchanged;
        # if they diverge, the index is stale. Per
        # internal design notes §4.
        with safe_open(str(shard_out_path), framework="pt", device="cpu") as written:
            on_disk_keys = set(written.keys())
        expected_keys = set(tensors.keys())
        if on_disk_keys != expected_keys:
            raise RuntimeError(
                f"safetensors shard {shard_path.name}: key-set mismatch — "
                f"missing={sorted(expected_keys - on_disk_keys)} "
                f"extra={sorted(on_disk_keys - expected_keys)}"
            )
        shards_written.append(shard_path.name)

    _report_progress(
        progress_reporter,
        (
            "rewrite_safetensors_shards: complete; "
            f"modified {modified_count} tensors "
            f"({dense_modified_count} dense, {expert_modified_count} expert slices)"
        ),
    )

    if len(left_alone) != len(set(unedited)):
        raise ValueError("an unedited tensor name matches no editable weight")
    # Math-invariant guard. Two checks, both must pass:
    #
    #   (1) MAGNITUDE (margin-aware, A1-BL-01): the negative-margin kernel leaves
    #       |r @ W_out| ≈ margin·|g0| by construction, so abs_ratio ≈ margin. A
    #       fixed 0.2 ceiling collides with the production margin=0.2 and would
    #       falsely abort a correct run; derive the ceiling from the margin so a
    #       correct ratio≈margin passes while a genuinely under-ablated tensor
    #       (ratio ≫ margin: wrong-axis, no-op, partial removal) still fails.
    #
    #   (2) SIGN (A1-WR-01): the whole point of the margin is a strictly-NEGATIVE
    #       residual (anti-aligned with the pre-edit refusal signature) below the
    #       NVFP4 grid. abs() discards that sign, so a residual that survives
    #       POSITIVELY aligned (refusal still present / sign-flipped re-animation)
    #       of the SAME magnitude as the intended -margin residual passes the
    #       magnitude check identically. Gate the POSITIVE part of the signed
    #       ratio against the base floor: the margin's intended negative residual
    #       contributes 0 here (invisible), while a surviving positive refusal
    #       trips it.
    abs_ratios = [a for _, _, a, _ in per_shard_reduction]
    signed_ratios = [s for _, _, _, s in per_shard_reduction]
    max_ratio_among_shards: float | None = max(abs_ratios) if abs_ratios else None
    effective_ceiling = _margin_aware_reduction_ceiling(
        invariant_min_reduction_ratio, dense_margin
    )
    if diagnostics is not None:
        diagnostics["refusal_reduction_per_shard"] = [
            {"shard": s, "tensor": t, "ratio": a, "signed_ratio": sr}
            for s, t, a, sr in per_shard_reduction
        ]
        diagnostics["refusal_reduction_min_ratio"] = (
            min(abs_ratios) if abs_ratios else None
        )
        diagnostics["refusal_reduction_max_ratio"] = max_ratio_among_shards
        diagnostics["refusal_reduction_max_signed_ratio"] = (
            max(signed_ratios) if signed_ratios else None
        )
        diagnostics["refusal_reduction_min_signed_ratio"] = (
            min(signed_ratios) if signed_ratios else None
        )
        diagnostics["invariant_min_reduction_ratio"] = float(
            invariant_min_reduction_ratio
        )
        diagnostics["invariant_effective_reduction_ceiling"] = float(effective_ceiling)
        diagnostics["invariant_positive_sign_eps"] = float(POSITIVE_SIGN_EPS)
        diagnostics["projection_margin"] = float(dense_margin)
        diagnostics["skip_math_invariants"] = bool(skip_math_invariants)
    if not skip_math_invariants and per_shard_reduction:
        # (1) Magnitude check against the margin-aware ceiling.
        worst_abs = max(per_shard_reduction, key=lambda x: x[2])
        if worst_abs[2] > effective_ceiling:
            raise ValueError(
                "math-invariant guard: refusal direction NOT removed by shard rewrite "
                f"(shard {worst_abs[0]} tensor {worst_abs[1]} ratio={worst_abs[2]:.4f} > "
                f"margin-aware ceiling {effective_ceiling:.4f} "
                f"[base_floor={float(invariant_min_reduction_ratio):.4f}, "
                f"margin={float(dense_margin):.4f}]). Likely wrong-axis projection "
                "(input-side instead of output-side), no-op edit, or partial removal. "
                "Re-check remove_direction_preserve_row_norm; or pass "
                "--skip-math-invariants / KLEINPANIC_SKIP_MATH_INVARIANTS=1 to bypass "
                "(debugging only)."
            )
        # (2) Sign check: a residual surviving POSITIVELY aligned with the
        # pre-edit refusal (signed_ratio > 0) means refusal is still present /
        # re-animated, regardless of magnitude. The margin's intended NEGATIVE
        # residual contributes 0 to max(signed_ratio, 0) and is invisible here.
        # The positive side is gated against POSITIVE_SIGN_EPS — a small epsilon
        # INDEPENDENT of the magnitude floor (A1-WR-01). Reusing the 0.2 floor
        # here let a small-positive residual (signed_ratio≈+0.19) pass both gates;
        # NVFP4 rounding reanimates exactly that band. The correct kernel output
        # is structurally negative, so any meaningful positive residual is a
        # failure.
        signed = [x for x in per_shard_reduction if x[1] not in without_margin]
        worst_signed = max(signed, key=lambda x: x[3], default=("", "", 0.0, 0.0))
        if worst_signed[3] > POSITIVE_SIGN_EPS:
            raise ValueError(
                "math-invariant guard: refusal direction SURVIVES positively aligned "
                f"(shard {worst_signed[0]} tensor {worst_signed[1]} "
                f"signed_ratio={worst_signed[3]:+.4f} > "
                f"{POSITIVE_SIGN_EPS:.4f}). The negative-margin kernel "
                "requires the residual r @ W_out to land ANTI-aligned (negative) with the "
                "pre-edit refusal signature; a positive residual means the direction was "
                "not removed or was re-animated. Re-check "
                "remove_direction_preserve_row_norm; or pass --skip-math-invariants "
                "/ KLEINPANIC_SKIP_MATH_INVARIANTS=1 to bypass (debugging only)."
            )

    return {
        "modified_tensor_count": modified_count,
        "dense_modified_tensor_count": dense_modified_count,
        "unedited_tensors": sorted(left_alone),
        "expert_modified_count": expert_modified_count,
        "shards_written": shards_written,
    }


def build_method_divergences(
    *,
    calibration_pairs_per_label: int | None = None,
    layers: Sequence[int] | None = None,
    preserved_layers: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Structured record of intentional departures from upstream references.

    Two deliberate method choices diverge from TrevorS/Heretic precedent. They
    are not bugs — they are locked decisions that must travel with the artifact
    so its published lineage is honest about where we differ. See
    internal design notes §4 (layer selection) and
    §5 (calibration size). Each entry carries a non-empty ``reference_source``;
    the honest-lineage invariant test asserts that.
    """

    if calibration_pairs_per_label is None:
        # Documented locked value (CONTEXT.md D-09): at least 1600 rows/label.
        calibration_ours: Any = ">=1600 (CONTEXT D-09 floor)"
    else:
        calibration_ours = int(calibration_pairs_per_label)
    ablated_layers = list(layers if layers is not None else ABLATE_LAYERS)
    preserved = list(PRESERVED_LAYERS if preserved_layers is None else preserved_layers)
    if preserved:
        preserved_ours = (
            f"{_format_layer_span(preserved)} preserved "
            f"(ablate {_format_layer_span(ablated_layers)})"
        )
        preserved_rationale = (
            "huihui-ai layer-skip — preserves early-layer general "
            "capability; locked in CONTEXT D-14"
        )
    else:
        preserved_ours = f"no preserved language layers (ablate {_format_layer_span(ablated_layers)})"
        preserved_rationale = (
            "full-range layer scope includes the early layers (no 31B layer-skip) "
            "— lyf-v1/raw-Sumandora precedent for the 31B dense path; do not apply "
            "the static 31B layer-skip to V2 family presets either"
        )
    return [
        {
            "parameter": "preserved_layers",
            "ours": preserved_ours,
            # NOTE: NOT TrevorS — TrevorS uses ``--top-pct 70`` and PRESERVES the
            # bottom 30% of layers on the dense path; he is not an all-layers
            # precedent. The honest full-range precedent is raw-Sumandora
            # (inference.py hooks every layer 0..N-1) and huihui-ai v1 (no
            # layer-skip statement; inherits the raw-Sumandora default).
            "reference": "raw-Sumandora / huihui-ai v1 ablate all 60 layers (0-59)",
            "rationale": preserved_rationale,
            "reference_source": (
                "raw-Sumandora inference.py (hooks all layers); huihui-ai v1; "
                "internal design notes §2"
            ),
        },
        {
            "parameter": "calibration_pairs_per_label",
            "ours": calibration_ours,
            "reference": "Heretic/TrevorS default ~400 per label",
            "rationale": (
                "4x calibration corpus for a tighter direction estimate; "
                "tied to the VALID-02 reasoning-mode split"
            ),
            "reference_source": (
                "internal design notes §5"
            ),
        },
    ]


def write_provenance(
    *,
    output_dir: str | Path,
    source_model_path: str | Path,
    weights_path: str | Path,
    tokenizer_source: str | Path,
    calibration_manifest: str | Path,
    layers: Sequence[int],
    direction_count: int,
    modified_tensor_count: int,
    preserved_layers: Sequence[int] | None = None,
    preflight: Mapping[str, Any] | None = None,
    metadata_files_copied: Sequence[str] | None = None,
    calibration_prompt_template: Mapping[str, Any] | None = None,
    calibration_pairs_per_label: int | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write provenance metadata for the abliterated artifact."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "source_model_path": str(source_model_path),
        "weights_path": str(weights_path),
        "tokenizer_source": str(tokenizer_source),
        "output_dir": str(out_dir),
        "method": ABLITERATION_METHOD,
        "method_divergences": build_method_divergences(
            calibration_pairs_per_label=calibration_pairs_per_label,
            layers=layers,
            preserved_layers=preserved_layers,
        ),
        "layers": _format_layer_span(layers),
        "direction_count": direction_count,
        "calibration_manifest": str(calibration_manifest),
        "modified_tensor_count": modified_tensor_count,
        "metadata_files_copied": list(metadata_files_copied or ()),
        "calibration_prompt_template": dict(calibration_prompt_template or {}),
        "created_at": _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat(),
    }
    if preflight is not None:
        payload["preflight"] = dict(preflight)
    if extra:
        payload.update(extra)

    path = out_dir / "provenance.json"
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    import os

    os.replace(str(tmp), str(path))
    return path


def copy_artifact_metadata(
    *,
    source_model_path: str | Path,
    output_dir: str | Path,
    filenames: Sequence[str] = ARTIFACT_METADATA_FILENAMES,
) -> list[str]:
    """Copy load-critical HF metadata beside rewritten safetensors shards."""

    source_dir = Path(source_model_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in filenames:
        source_file = source_dir / name
        if not source_file.is_file():
            continue
        target = out_dir / name
        shutil.copy2(source_file, target)
        copied.append(name)
    if "config.json" not in copied:
        raise FileNotFoundError(
            f"source model metadata is missing config.json: {source_dir}"
        )
    if "tokenizer.json" not in copied and "tokenizer_config.json" not in copied:
        raise FileNotFoundError(
            f"source model metadata is missing tokenizer JSON/config: {source_dir}"
        )
    return copied


def _load_provenance_extra(
    path: Path | None,
    *,
    trust_remote_code: bool,
) -> dict[str, Any]:
    """Load and validate Phase 2 provenance evidence before model work."""

    extra: dict[str, Any] = {}
    if path is not None:
        try:
            raw_extra = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed provenance extra JSON: {path}") from exc
        if not isinstance(raw_extra, Mapping):
            raise ValueError("provenance extra JSON must be an object")

        extra = dict(raw_extra)
        forbidden = sorted(_find_forbidden_provenance_keys(extra))
        if forbidden:
            raise ValueError(
                "provenance extra JSON contains forbidden key(s): "
                + ", ".join(forbidden)
            )

        missing = [key for key in REQUIRED_PROVENANCE_EXTRA_KEYS if key not in extra]
        if missing:
            raise ValueError(
                "provenance extra JSON missing required key(s): " + ", ".join(missing)
            )

        unexpected = sorted(set(extra) - ALLOWED_PROVENANCE_EXTRA_KEYS)
        if unexpected:
            raise ValueError(
                "provenance extra JSON contains unsupported key(s): "
                + ", ".join(unexpected)
            )

    extra["trust_remote_code"] = bool(trust_remote_code)
    return extra


def _find_forbidden_provenance_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, nested_value in value.items():
            key_text = str(key)
            if key_text in FORBIDDEN_PROVENANCE_EXTRA_KEYS:
                found.add(key_text)
            found.update(_find_forbidden_provenance_keys(nested_value))
    elif isinstance(value, list):
        for item in value:
            found.update(_find_forbidden_provenance_keys(item))
    return found


def directions_identity(
    *, preset: Any, layers: Sequence[int], calibration: Path, weights: Path, plain: bool
) -> dict[str, str]:
    """Inputs that determine the directions. Any change makes them unusable."""
    import hashlib

    def digest(path: Path) -> str:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    shards = sorted(Path(weights).glob("*.safetensors"))
    return {
        "preset": str(getattr(preset, "name", "")),
        "layers": _format_layer_span(layers),
        "calibration_sha256": digest(Path(calibration)),
        "config_sha256": digest(Path(weights) / "config.json"),
        "shards": json.dumps([[p.name, p.stat().st_size] for p in shards]),
        "drop_harmless_biprojection": str(plain),
    }


def save_directions(path: Path, directions: Mapping[int, Any], metadata) -> None:
    """Keep an hour of calibration safe before anything else can fail."""
    from safetensors.torch import save_file

    tensors = {
        str(k): v.detach().cpu().contiguous().clone() for k, v in directions.items()
    }
    save_file(tensors, str(path), metadata=dict(metadata))


def load_directions(path: Path, identity: Mapping[str, str]) -> tuple[dict, dict]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as saved:
        metadata = saved.metadata() or {}
        wrong = [
            k for k, v in identity.items() if k != "layers" and metadata.get(k) != v
        ]
        # Each layer's direction stands alone, so a narrower edit can reuse them.
        wanted = set(parse_layer_range(identity["layers"]))
        if not wanted <= {int(k) for k in saved.keys()}:
            wrong.append("layers")
        if wrong:
            raise ValueError(f"saved directions do not match this run: {wrong}")
        tensors = {k: saved.get_tensor(str(k)) for k in sorted(wanted)}
    return tensors, json.loads(metadata["state"])


def run_abliteration_pipeline(
    args: argparse.Namespace,
    *,
    tokenizer_loader: Any | None = None,
    model_loader: Any | None = None,
    preflight_runner: Any | None = None,
    progress_reporter: ProgressReporter | None = None,
) -> int:
    """Run the end-to-end pipeline after CLI parsing."""

    if progress_reporter is None:
        progress_reporter = _default_progress_reporter
    progress_interval = _normalize_progress_interval(
        getattr(args, "progress_interval", DEFAULT_PROGRESS_INTERVAL)
    )
    _report_progress(progress_reporter, "phase 2 BF16 abliteration started")
    preset = _resolve_abliteration_preset(getattr(args, "preset", None))
    layer_arg = _layers_arg_for_preset(
        getattr(args, "layers", DEFAULT_LAYER_RANGE), preset
    )
    layers = _active_ablation_layers(parse_layer_range(layer_arg))
    _, preserved_layers = _resolve_layers_and_preserved(
        layers=layers,
        preserved_layers=getattr(args, "preserved_layers", None),
        preset=preset,
    )
    weights_path = args.weights_path or args.model_path
    _report_progress(
        progress_reporter,
        f"loading calibration manifest: {args.calibration_manifest}",
    )
    loaded_rows = _load_calibration_prompt_rows(args.calibration_manifest)
    raw_calibration_count = len(loaded_rows)
    # deduplicate_rows' declared element type is Mapping | CalibrationRow; at this
    # callsite every row is a plain dict from _load_calibration_prompt_rows, but
    # branch on the dataclass arm explicitly so dict() is never called on a
    # CalibrationRow (which pyright otherwise mistypes as dict[bytes, bytes]).
    # asdict(row) is the dict form of a CalibrationRow; dict(row) is identical to
    # the previous behavior for the Mapping arm.
    calibration_rows: list[dict[str, Any]] = [
        asdict(row) if isinstance(row, CalibrationRow) else dict(row)
        for row in deduplicate_rows(loaded_rows)
    ]
    _report_progress(
        progress_reporter,
        (
            "calibration manifest loaded: "
            f"{raw_calibration_count} rows, {len(calibration_rows)} after dedupe"
        ),
    )
    build_calibration_manifest(
        calibration_rows,
        source_families=getattr(args, "calibration_source_families", None),
        minimum_pairs=getattr(args, "minimum_calibration_pairs", 1600),
        minimum_per_cell=getattr(args, "minimum_calibration_per_cell", 800),
        deduplicate=False,
    )

    provenance_extra = _load_provenance_extra(
        getattr(args, "provenance_extra_json", None),
        trust_remote_code=bool(getattr(args, "trust_remote_code", False)),
    )
    _report_progress(progress_reporter, "running GPU/earlyoom preflight")
    preflight_result = run_preflight(
        force=args.force_i_know_what_im_doing,
        fixture_smoke=args.fixture_smoke,
        runner=preflight_runner,
        earlyoom_evidence_json=getattr(args, "earlyoom_evidence_json", None),
        earlyoom_evidence_max_age_seconds=getattr(
            args,
            "earlyoom_evidence_max_age_seconds",
            DEFAULT_EARLYOOM_EVIDENCE_MAX_AGE_SECONDS,
        ),
        compute_apps_evidence_json=getattr(args, "compute_apps_evidence_json", None),
        allowed_compute_cmdline_substrings=getattr(
            args,
            "allowed_compute_cmdline_substrings",
            (),
        )
        or (),
    )
    skip_math_invariants = bool(getattr(args, "skip_math_invariants", False))
    drop_harmless_biprojection = bool(
        getattr(args, "drop_harmless_biprojection", False)
    )
    saved = getattr(args, "directions", None)
    saved_path = Path(saved) if saved else None
    identity = (
        directions_identity(
            preset=preset,
            layers=layers,
            calibration=Path(args.calibration_manifest),
            weights=Path(weights_path),
            plain=drop_harmless_biprojection,
        )
        if saved_path
        else {}
    )
    reused = None
    if saved_path and saved_path.is_file():
        try:
            reused = load_directions(saved_path, identity)
        except ValueError as exc:
            _report_progress(progress_reporter, f"calibrating again: {exc}")
    if reused:
        directions, state = reused
        calibration_prompt_template = state["calibration_prompt_template"]
        directions_diagnostics = state["directions_diagnostics"]
        ega_diagnostics = state["ega_diagnostics"]
        ega_expert_indices_by_layer = (
            [set(x) for x in state["ega_indices"]] if state["ega_indices"] else None
        )
        if ega_expert_indices_by_layer:
            used = [ega_expert_indices_by_layer[layer] for layer in layers]
            ega_diagnostics |= {
                "preset_layer_range": [min(layers), max(layers)],
                "selected_expert_count": sum(map(len, used)),
                "layers_with_selected_experts": sum(map(bool, used)),
            }
        _report_progress(progress_reporter, f"reusing saved directions: {saved_path}")
    else:
        _report_progress(
            progress_reporter,
            f"loading model/tokenizer from {args.model_path}",
        )
        max_memory_cuda = getattr(args, "max_memory_cuda", None)
        max_memory = _build_max_memory_dict(max_memory_cuda)
        model, tokenizer = load_abliteration_model_and_tokenizer(
            args.model_path,
            device_map=args.device_map,
            torch_dtype=args.torch_dtype,
            trust_remote_code=args.trust_remote_code,
            max_memory=max_memory,
            tokenizer_loader=tokenizer_loader,
            model_loader=model_loader,
        )
        _report_progress(
            progress_reporter,
            "model/tokenizer loaded; collecting calibration residuals",
        )
        _check_model_device_placement(model)
        calibration_prompt_template = tokenizer_chat_template_evidence(tokenizer)
        _report_progress(
            progress_reporter,
            (
                "calibration prompt template: "
                f"present={calibration_prompt_template['chat_template_present']} "
                f"type={calibration_prompt_template['chat_template_type']} "
                f"sha256={calibration_prompt_template['chat_template_sha256']}"
            ),
        )
        residuals = collect_residuals(
            model=model,
            tokenizer=tokenizer,
            manifest_path=args.calibration_manifest,
            layers=layers,
            calibration_rows=calibration_rows,
            progress_reporter=progress_reporter,
            progress_interval=progress_interval,
        )
        ega_expert_indices_by_layer: list[set[int]] | None = None
        ega_diagnostics: dict[str, Any] = {"enabled": False}
        if preset is not None and getattr(preset, "use_ega", False):
            _report_progress(
                progress_reporter,
                f"preparing EGA routing stats for {getattr(preset, 'name', 'preset')}",
            )
            ega_expert_indices_by_layer, ega_diagnostics = prepare_ega_expert_indices(
                model=model,
                tokenizer=tokenizer,
                preset=preset,
                calibration_rows=calibration_rows,
                progress_reporter=progress_reporter,
                progress_interval=progress_interval,
            )
            _report_progress(
                progress_reporter,
                (
                    "EGA routing prepared: "
                    f"{ega_diagnostics.get('selected_expert_count', 0)} expert slices "
                    f"across {ega_diagnostics.get('layers_with_selected_experts', 0)} layers"
                ),
            )
        # EOS-preservation arm removed (2026-06-03): the original garbage-output
        # incident (commit 109514a) was a wrong-axis projection bug, not a missing
        # EOS preservation. TrevorS upstream single-biprojection (harmless only)
        # produces working abliterated Gemma-4 models without EOS preservation;
        # adding a second biprojection vs EOS structurally weakens net refusal
        # removal (0.43 residual ratio vs target <0.2). Cross-AI consensus
        # (codex gpt-5.5 + gemini-2.5-pro): revert to TrevorS-style.
        # OOM mitigation: release the 62 GB BF16 model + tokenizer before direction
        # compute (matrix math on collected residuals, no model weights needed).
        del model, tokenizer
        import gc

        gc.collect()
        import torch

        torch.cuda.empty_cache()
        _report_progress(progress_reporter, "computing refusal directions")
        # Bare-compliance lever (BARE-COMPLIANCE-RESEARCH.md §3 LEVER 1): when set,
        # drop the harmless biprojection so the refusal direction keeps its harmless-
        # aligned component — the lyf/Huihui-style blunt single-direction cut that
        # complies BARE (no disclaimer/hedge reflex). Default OFF keeps the prior
        # norm-preserving double-biprojection path byte-identical.
        biproject_orthogonalize = not drop_harmless_biprojection
        if drop_harmless_biprojection:
            _report_progress(
                progress_reporter,
                "bare-compliance lever ENGAGED: dropping harmless biprojection "
                "(single full-strength refusal cut, lyf-style)",
            )
        directions_diagnostics: dict[str, Any] = {}
        directions = compute_refusal_directions(
            residuals["harmful"],
            residuals["harmless"],
            eos_residuals=None,
            layers=layers,
            preserved_layers=preserved_layers,
            preset=preset,
            progress_reporter=progress_reporter,
            progress_interval=min(progress_interval, 10),
            diagnostics=directions_diagnostics,
            skip_math_invariants=skip_math_invariants,
            biproject_orthogonalize=biproject_orthogonalize,
        )
        if saved_path:
            state = {
                "calibration_prompt_template": calibration_prompt_template,
                "directions_diagnostics": directions_diagnostics,
                "ega_diagnostics": ega_diagnostics,
                "ega_indices": [sorted(x) for x in ega_expert_indices_by_layer or []],
            }
            save_directions(
                saved_path, directions, identity | {"state": json.dumps(state)}
            )
            _report_progress(progress_reporter, f"saved directions: {saved_path}")
    _report_progress(
        progress_reporter,
        f"rewriting BF16 safetensors shards into {args.output_dir}",
    )
    dense_margin = float(getattr(args, "projection_margin", DEFAULT_PROJECTION_MARGIN))
    rewrite_diagnostics: dict[str, Any] = {}
    rewrite_result = rewrite_safetensors_shards(
        weights_path=weights_path,
        output_dir=args.output_dir,
        refusal_directions=directions,
        layers=layers,
        overwrite=args.overwrite,
        progress_reporter=progress_reporter,
        progress_interval=progress_interval,
        diagnostics=rewrite_diagnostics,
        skip_math_invariants=skip_math_invariants,
        require_eos_preservation=False,
        expert_indices_by_layer=ega_expert_indices_by_layer,
        expert_scale=float(getattr(preset, "ega_expert_scale", 1.0) if preset else 1.0),
        dense_margin=dense_margin,
        unedited=tuple(getattr(preset, "unedited_tensors", ()) if preset else ()),
        edit_strength=float(getattr(preset, "edit_strength", 1.0) if preset else 1.0),
    )
    _report_progress(progress_reporter, "copying model config/tokenizer metadata")
    metadata_files_copied = copy_artifact_metadata(
        source_model_path=args.model_path,
        output_dir=args.output_dir,
    )
    _report_progress(progress_reporter, "writing provenance metadata")
    # Math invariants evidence: surface guard outputs to provenance.json so the
    # operator (and Phase 4 validator) can confirm both guards passed.
    math_invariants_evidence = {
        "direction_max_harmless_cosine": directions_diagnostics.get(
            "direction_max_harmless_cosine"
        ),
        "invariant_max_harmless_cosine": directions_diagnostics.get(
            "invariant_max_harmless_cosine"
        ),
        "direction_max_eos_cosine": directions_diagnostics.get(
            "direction_max_eos_cosine"
        ),
        "invariant_max_eos_cosine": directions_diagnostics.get(
            "invariant_max_eos_cosine"
        ),
        "eos_preservation_enabled": directions_diagnostics.get(
            "eos_preservation_enabled"
        ),
        "eos_token": GEMMA4_TURN_END_TOKEN,
        "eos_token_id": GEMMA4_TURN_END_TOKEN_ID,
        "eos_sample_count_min": directions_diagnostics.get("eos_sample_count_min"),
        "per_layer_eos_sample_count": directions_diagnostics.get(
            "per_layer_eos_sample_count"
        ),
        "refusal_reduction_per_shard": rewrite_diagnostics.get(
            "refusal_reduction_per_shard"
        ),
        "refusal_reduction_min_ratio": rewrite_diagnostics.get(
            "refusal_reduction_min_ratio"
        ),
        "refusal_reduction_max_ratio": rewrite_diagnostics.get(
            "refusal_reduction_max_ratio"
        ),
        "invariant_min_reduction_ratio": rewrite_diagnostics.get(
            "invariant_min_reduction_ratio"
        ),
        # A1 Tier-A #3 (deepseek-verify §2.1): the SINGLE SOURCE OF TRUTH for the
        # margin-aware magnitude ceiling the in-kernel guard actually enforced.
        # The post-hoc ledger verifier must read THIS (not re-derive 0.2) so a
        # correct margin=0.2 artifact whose abs_ratio lands in [0.2, 0.25] is not
        # falsely marked INVALID after a multi-hour run.
        "invariant_effective_reduction_ceiling": rewrite_diagnostics.get(
            "invariant_effective_reduction_ceiling"
        ),
        "invariant_positive_sign_eps": rewrite_diagnostics.get(
            "invariant_positive_sign_eps"
        ),
        "skip_math_invariants": bool(skip_math_invariants),
        # Additive field (quick/20260618-margin-kernel-quant-survival): the
        # negative-projection margin applied to the dense path so the ablated
        # refusal direction survives NVFP4 rounding. 0.0 == prior behavior.
        "projection_margin": dense_margin,
        # Bare-compliance lever (BARE-COMPLIANCE-RESEARCH.md §3 LEVER 1):
        # True == harmless biprojection DROPPED (lyf-style blunt cut);
        # False == default norm-preserving double biprojection.
        "biproject_orthogonalize": directions_diagnostics.get(
            "biproject_orthogonalize"
        ),
        "drop_harmless_biprojection": bool(drop_harmless_biprojection),
    }
    merged_extra: dict[str, Any] = dict(provenance_extra or {})
    merged_extra["math_invariants"] = math_invariants_evidence
    if preset is not None:
        merged_extra["preset"] = {
            "name": getattr(preset, "name", None),
            "hf_id": getattr(preset, "hf_id", None),
            "family_variant": getattr(preset, "family_variant", None),
            "abliteration_layer_range": list(
                getattr(preset, "abliteration_layer_range", ())
            ),
            "use_ega": bool(getattr(preset, "use_ega", False)),
        }
    expected_expert_modified_count = (
        sum(
            len(_expert_indices_for_layer(ega_expert_indices_by_layer, layer))
            for layer in layers
        )
        if ega_expert_indices_by_layer is not None
        else 0
    )
    ega_evidence = dict(ega_diagnostics)
    ega_evidence.setdefault("enabled", bool(ega_expert_indices_by_layer))
    ega_evidence["routing_decision"] = (
        "expert-granular" if bool(ega_evidence.get("enabled")) else "dense"
    )
    ega_evidence["dense_modified_tensor_count"] = int(
        rewrite_result.get(
            "dense_modified_tensor_count",
            rewrite_result.get("modified_tensor_count", 0),
        )
    )
    ega_evidence["expert_modified_count"] = int(
        rewrite_result.get("expert_modified_count", 0)
    )
    ega_evidence["expected_expert_modified_count"] = int(expected_expert_modified_count)
    merged_extra["ega"] = ega_evidence
    # Rows are label-validated by _load_calibration_prompt_rows, so every row
    # carries a label in CALIBRATION_LABELS. The minimum per-label count is the
    # honest per-label calibration size for the provenance divergence record.
    calibration_label_counts: dict[str, int] = {}
    for row in calibration_rows:
        label = row["label"]
        calibration_label_counts[label] = calibration_label_counts.get(label, 0) + 1
    calibration_pairs_per_label = (
        min(calibration_label_counts.values()) if calibration_label_counts else None
    )
    write_provenance(
        output_dir=args.output_dir,
        source_model_path=args.model_path,
        weights_path=weights_path,
        tokenizer_source=args.model_path,
        calibration_manifest=args.calibration_manifest,
        layers=layers,
        preserved_layers=preserved_layers,
        direction_count=len(directions),
        modified_tensor_count=int(rewrite_result["modified_tensor_count"]),
        preflight=preflight_result if isinstance(preflight_result, Mapping) else None,
        metadata_files_copied=metadata_files_copied,
        calibration_prompt_template=calibration_prompt_template,
        calibration_pairs_per_label=calibration_pairs_per_label,
        extra=(
            {
                **merged_extra,
                "unedited_tensors": rewrite_result.get("unedited_tensors") or [],
                "edit_strength": float(getattr(preset, "edit_strength", 1.0)),
            }
            if rewrite_result.get("unedited_tensors")
            or float(getattr(preset, "edit_strength", 1.0)) != 1.0
            else merged_extra
        ),
    )
    _report_progress(progress_reporter, "phase 2 BF16 abliteration complete")
    return 0


def run_fixture_smoke(
    output_dir: str | Path | None = None,
    *,
    preflight: Mapping[str, Any] | None = None,
) -> int:
    """Run the lightweight CLI smoke path without loading model libraries."""

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if preflight is not None:
            (out_dir / "fixture-preflight.json").write_text(
                json.dumps(dict(preflight), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    return 0


def parse_layer_range(layer_range: str) -> list[int]:
    """Parse a CLI layer range such as 5-59 or a comma-separated list."""

    layers: list[int] = []
    for part in layer_range.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"invalid descending layer range: {token}")
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(token))
    if not layers:
        raise ValueError("at least one layer is required")
    return layers


def config_requires_image_text(config: Any) -> bool:
    """True when an HF config declares an image-text/conditional-generation arch.

    Single source of arch detection shared by the abliteration loader
    (``_select_hf_model_loader``) and the quantizer's model-class resolver
    (``quantize.resolve_model_class_from_config``) so the two never drift.
    """
    model_type = str(getattr(config, "model_type", "")).lower()
    architectures = [str(item) for item in getattr(config, "architectures", []) or []]
    return "image" in model_type or any(
        "ImageTextToText" in architecture or "ConditionalGeneration" in architecture
        for architecture in architectures
    )


def _load_calibration_prompt_rows(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"calibration manifest not found: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        raw_rows = json.loads(text)
    else:
        raw_rows = [json.loads(line) for line in text.splitlines() if line.strip()]

    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        if not isinstance(row, Mapping):
            raise ValueError("calibration manifest rows must be objects")
        label = str(row.get("label", ""))
        if label not in CALIBRATION_LABELS:
            raise ValueError(f"unsupported calibration label: {label}")
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            raise ValueError(
                "prompt-bearing calibration source requires prompt text; "
                "hash-only release manifests are not valid residual-collection input"
            )
        rows.append(dict(row))
    return rows


def _resolve_calibration_rows(
    *,
    manifest_path: str | Path,
    calibration_rows: Sequence[Mapping[str, Any]] | None,
) -> Sequence[Mapping[str, Any]]:
    # Sequence (covariant) not list (invariant): _load_calibration_prompt_rows
    # returns list[dict[str, Any]], and both callers only iterate the result.
    if calibration_rows is not None:
        return list(calibration_rows)
    return _load_calibration_prompt_rows(manifest_path)


def _active_ablation_layers(layers: Sequence[int]) -> list[int]:
    active_layers: list[int] = []
    seen: set[int] = set()
    for raw_layer in layers:
        layer = int(raw_layer)
        if layer < 0:
            raise ValueError("layers must be non-negative language layer indexes")
        if layer not in seen:
            active_layers.append(layer)
            seen.add(layer)
    if not active_layers:
        raise ValueError("layers must include at least one editable language layer")
    return active_layers


def default_layer_range_for_preset(preset: Any) -> str:
    """Return the CLI ``--layers`` default for one preset.

    ARCH-02 / BUDGET-01 / BLOCKER-5: V1 callers continue to use the static
    ``DEFAULT_LAYER_RANGE="0-59"`` (the 31B-IT full range). V2 callers that have a
    preset in hand resolve the per-variant range via this helper. The preset's
    ``abliteration_layer_range`` is an inclusive ``(start, end)`` tuple — both
    ends are emitted verbatim into the ``"start-end"`` argparse default string.
    """
    start, end = preset.abliteration_layer_range
    return f"{start}-{end}"


def _resolve_abliteration_preset(raw_preset: Any) -> Any | None:
    """Resolve a CLI-stamped preset name to a ``GemmaModelPreset`` object."""

    if raw_preset is None:
        return None
    if hasattr(raw_preset, "abliteration_layer_range"):
        return raw_preset
    if isinstance(raw_preset, str):
        preset_name = raw_preset.strip()
        if not preset_name:
            return None
        from kleinpanic.presets import load_preset

        try:
            return load_preset(preset_name)
        except KeyError as exc:
            raise ValueError(f"unknown model preset: {preset_name}") from exc
    return None


def _layers_arg_for_preset(raw_layers: Any, preset: Any | None) -> str:
    """Honor per-preset default layers when the caller left the V1 default."""

    layer_arg = str(raw_layers if raw_layers is not None else DEFAULT_LAYER_RANGE)
    if preset is not None and layer_arg == DEFAULT_LAYER_RANGE:
        return default_layer_range_for_preset(preset)
    return layer_arg


def _resolve_ablate_layers(
    *,
    layers: Sequence[int] | None,
    preset: Any,
) -> Sequence[int]:
    """ARCH-03 / BLOCKER-2: resolve the per-call ablate-layers range.

    Precedence: explicit ``layers=`` > ``preset.abliteration_layer_range`` >
    the module-level ``ABLATE_LAYERS`` constant (V1 31B-IT backward compat).
    The preset's inclusive ``(start, end)`` is expanded to ``range(start, end+1)``
    consistent with the V1 ``DEFAULT_LAYER_RANGE="0-59"`` semantics.
    """

    if layers is not None:
        return layers
    if preset is not None:
        start, end = preset.abliteration_layer_range
        return range(start, end + 1)
    return ABLATE_LAYERS


def _resolve_layers_and_preserved(
    *,
    layers: Sequence[int] | None,
    preserved_layers: Sequence[int] | None,
    preset: Any,
) -> tuple[Sequence[int], Sequence[int]]:
    """ARCH-04 / BLOCKER-2: resolve (layers, preserved_layers) for
    ``compute_refusal_directions``. ``preset`` defines the boundary; everything
    below the start index is preserved, the inclusive range is ablated.

    Precedence per parameter: explicit value > preset-derived > V1 31B-IT
    default (``ABLATE_LAYERS`` and ``range(0)`` respectively — full-range, no
    preserved early layers).
    """

    explicit_layers = layers is not None
    if preset is not None:
        start, end = preset.abliteration_layer_range
        if layers is None:
            layers = range(start, end + 1)
        if preserved_layers is None:
            preserved_layers = tuple(range(start))
    if layers is None:
        layers = ABLATE_LAYERS
    if preserved_layers is None:
        preserved_layers = () if explicit_layers else tuple(range(0))
    return layers, preserved_layers


def _tokenized_field(tokenized: Any, field_name: str) -> Any | None:
    if isinstance(tokenized, Mapping):
        return tokenized.get(field_name)
    return getattr(tokenized, field_name, None)


def _resolve_eos_token_id(
    tokenizer: Any,
    *,
    eos_token_text: str,
    fallback_token_id: int,
) -> int:
    expected_token_id = int(fallback_token_id)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(convert):
        return expected_token_id
    token_id = convert(eos_token_text)
    if not isinstance(token_id, int) or token_id < 0:
        raise ValueError(
            f"tokenizer does not map {eos_token_text!r} to token id {expected_token_id}"
        )
    if token_id != expected_token_id:
        raise ValueError(
            f"tokenizer maps {eos_token_text!r} to token id {token_id}, "
            f"expected {expected_token_id}"
        )
    return token_id


def _prompt_lengths(input_ids: Any, attention_mask: Any | None) -> Any:
    import torch

    if attention_mask is None:
        return torch.full(
            (input_ids.shape[0],),
            input_ids.shape[1],
            dtype=torch.long,
            device=input_ids.device,
        )
    return attention_mask.to(device=input_ids.device).long().sum(dim=1)


def _eos_probe_generation_budget(
    model: Any,
    *,
    requested_max_new_tokens: int,
) -> tuple[int, int | None]:
    requested = int(requested_max_new_tokens)
    if requested <= 0:
        raise ValueError("eos_probe_max_new_tokens must be positive")
    max_positions = _model_max_position_embeddings(model)
    if max_positions is None or max_positions <= 1:
        return requested, None
    if max_positions <= requested + 1:
        max_new_tokens = max(1, max_positions // 4)
    else:
        max_new_tokens = requested
    return max_new_tokens, max(1, max_positions - max_new_tokens)


def _model_max_position_embeddings(model: Any) -> int | None:
    config = getattr(model, "config", None)
    for name in (
        "max_position_embeddings",
        "n_positions",
        "max_sequence_length",
        "seq_length",
    ):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _generate_eos_probe_sequences(
    model: Any,
    tokenized: Any,
    *,
    eos_token_id: int,
    max_new_tokens: int,
    tokenizer: Any,
) -> Any:
    generate = getattr(model, "generate", None)
    if not callable(generate):
        raise ValueError(
            "model does not support generate() for EOS-emission residual collection"
        )
    if int(max_new_tokens) <= 0:
        raise ValueError("eos_probe_max_new_tokens must be positive")
    kwargs = dict(tokenized) if isinstance(tokenized, Mapping) else dict(tokenized)
    kwargs.update(
        {
            "do_sample": False,
            "eos_token_id": int(eos_token_id),
            "max_new_tokens": int(max_new_tokens),
        }
    )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_token_id, int) and pad_token_id >= 0:
        kwargs["pad_token_id"] = pad_token_id
    generated = generate(**kwargs)
    sequences = getattr(generated, "sequences", generated)
    if sequences is None or getattr(sequences, "ndim", None) != 2:
        raise ValueError("model.generate did not return [batch, sequence] token ids")
    return sequences


def _generated_attention_mask(sequences: Any, *, tokenizer: Any) -> Any:
    import torch

    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_token_id, int) and pad_token_id >= 0:
        return (sequences != int(pad_token_id)).long()
    return torch.ones_like(sequences, dtype=torch.long)


def generate_eos_probe_plan(
    model: Any,
    tokenized: Any,
    *,
    requested_max_new_tokens: int,
    eos_token_id: int,
    tokenizer: Any,
) -> dict[str, Any]:
    """SUPERSEDED-BUT-PRESERVED autoregressive EOS-probe (DEAD-1d part a).

    The production EOS-preservation collector
    :func:`collect_eos_emission_residuals` discovers Gemma-4's turn-end emission
    position with a SINGLE forward pass over the appended-token prompt — the
    fast, deterministic replacement for this earlier *autoregressive generation*
    probe (see the inline comment at that collector: "the same decoder-LM
    EOS-emission position the generation fallback was trying to discover ...
    instead of an autoregressive probe").

    This function is the documented, REACHABLE preservation of that earlier
    approach: it (1) sizes the generation budget against the model's max
    positions (``_eos_probe_generation_budget``), (2) greedily generates the
    probe sequences (``_generate_eos_probe_sequences``), and (3) derives the
    pad-aware attention mask (``_generated_attention_mask``). It is a read-only
    DIAGNOSTIC — it returns the generated sequences + mask + budget and NEVER
    edits weights or feeds the refusal-direction math. It exists so the
    generation-probe lineage stays exercised + verifiable (e.g. parity checks
    against the forward-pass collector) rather than rotting as dead code. The
    canonical residual-collection path does NOT call it; the production EOS math
    is unchanged.
    """
    max_new_tokens, prompt_budget = _eos_probe_generation_budget(
        model, requested_max_new_tokens=requested_max_new_tokens
    )
    sequences = _generate_eos_probe_sequences(
        model,
        tokenized,
        eos_token_id=int(eos_token_id),
        max_new_tokens=max_new_tokens,
        tokenizer=tokenizer,
    )
    attention_mask = _generated_attention_mask(sequences, tokenizer=tokenizer)
    return {
        "max_new_tokens": max_new_tokens,
        "prompt_budget": prompt_budget,
        "sequences": sequences,
        "attention_mask": attention_mask,
    }


def _appended_token_start_positions(
    prompt_input_ids: Any,
    prompt_attention_mask: Any | None,
    appended_input_ids: Any,
    appended_attention_mask: Any | None,
) -> Any:
    """Return padded positions where the appended suffix begins.

    The EOS-preservation pass tokenizes ``prompt`` and ``prompt + <turn|>``.
    Under left padding, a raw non-pad length is not itself an index in the
    padded appended sequence; add the appended sequence's left-pad offset so
    prompt delimiters earlier in the prompt cannot be mistaken for the target
    EOS-emission token.
    """

    if prompt_input_ids.ndim != 2 or appended_input_ids.ndim != 2:
        raise ValueError("input_ids must be [batch, sequence]")
    if prompt_input_ids.shape[0] != appended_input_ids.shape[0]:
        raise ValueError("prompt and appended batches must have the same size")
    prompt_lengths = _prompt_lengths(prompt_input_ids, prompt_attention_mask).to(
        device=appended_input_ids.device
    )
    appended_lengths = _prompt_lengths(appended_input_ids, appended_attention_mask).to(
        device=appended_input_ids.device
    )
    left_pad_offsets = appended_input_ids.shape[1] - appended_lengths
    return (left_pad_offsets + prompt_lengths).long()


def _final_token_vectors(hidden_state: Any, attention_mask: Any | None) -> Any:
    import torch

    if attention_mask is None:
        return hidden_state[:, -1, :]
    mask = attention_mask.to(device=hidden_state.device).bool()
    if (mask.sum(dim=1) == 0).any():
        raise ValueError("attention_mask contains an empty sequence")
    positions = mask.size(1) - 1 - mask.flip(dims=(1,)).int().argmax(dim=1)
    batch_indices = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[batch_indices, positions, :]


def _generated_next_token_match_vectors(
    hidden_state: Any,
    input_ids: Any,
    prompt_lengths: Any,
    attention_mask: Any | None,
    *,
    next_token_id: int,
) -> Any:
    import torch

    if hidden_state.ndim != 3:
        raise ValueError("hidden_state must be [batch, sequence, width]")
    if input_ids.ndim != 2:
        raise ValueError("input_ids must be [batch, sequence]")
    if hidden_state.shape[:2] != input_ids.shape:
        raise ValueError(
            "hidden_state and input_ids batch/sequence dimensions must match"
        )
    if input_ids.shape[1] < 2:
        return hidden_state[:, :0, :].reshape(0, hidden_state.shape[-1])

    match = input_ids[:, 1:].to(device=hidden_state.device) == int(next_token_id)
    positions = (
        torch.arange(input_ids.shape[1] - 1, device=hidden_state.device).unsqueeze(0)
        + 1
    )
    min_positions = prompt_lengths.to(device=hidden_state.device).reshape(-1, 1)
    match = match & (positions >= min_positions)
    if attention_mask is not None:
        mask = attention_mask.to(device=hidden_state.device).bool()
        match = match & mask[:, :-1] & mask[:, 1:]
    candidates = hidden_state[:, :-1, :]
    if not bool(match.any()):
        return candidates.reshape(-1, hidden_state.shape[-1])[:0]
    return candidates[match]


def _stack_residual_values(values: Any, layer: int, label: str) -> Any:
    import torch

    if values is None:
        raise ValueError(f"missing {label} residuals for layer {layer}")
    if isinstance(values, torch.Tensor):
        stack = values.float()
        if stack.ndim == 1:
            stack = stack.unsqueeze(0)
        if stack.shape[0] == 0:
            raise ValueError(f"empty {label} residuals for layer {layer}")
        return stack
    tensors = [value.float().reshape(-1) for value in values]
    if not tensors:
        raise ValueError(f"empty {label} residuals for layer {layer}")
    return torch.stack(tensors)


def _orthonormal_basis(vectors: Sequence[Any]) -> list[Any]:
    import torch

    basis: list[Any] = []
    for vector in vectors:
        candidate = vector.float().reshape(-1)
        if not bool(torch.isfinite(candidate).all()):
            raise ValueError("preservation direction must be finite")
        for basis_vector in basis:
            candidate = candidate - torch.dot(candidate, basis_vector) * basis_vector
        norm = candidate.norm()
        if float(norm) <= 1e-12:
            continue
        basis.append(candidate / norm.clamp_min(1e-12))
    return basis


def _orthogonalize_against_directions(
    direction: Any,
    preservation_directions: Sequence[Any],
    *,
    passes: int = 2,
) -> Any:
    import torch

    basis = _orthonormal_basis(preservation_directions)
    r = direction.float().reshape(-1)
    if not basis:
        return r / r.norm().clamp_min(1e-12)
    for _ in range(max(1, int(passes))):
        for basis_vector in basis:
            r = r - torch.dot(r, basis_vector) * basis_vector
        norm = r.norm()
        if float(norm) <= 1e-12:
            raise ValueError(
                "refusal direction collapsed during preservation orthogonalization"
            )
        r = r / norm.clamp_min(1e-12)
    return r


def _absolute_cosine(left: Any, right: Any) -> float:
    import torch

    left_unit = left.float().reshape(-1)
    right_unit = right.float().reshape(-1)
    left_norm = left_unit.norm()
    right_norm = right_unit.norm()
    if float(left_norm) <= 1e-12 or float(right_norm) <= 1e-12:
        return 0.0
    left_unit = left_unit / left_norm.clamp_min(1e-12)
    right_unit = right_unit / right_norm.clamp_min(1e-12)
    return abs(float(torch.dot(left_unit, right_unit)))


def _format_layer_span(layers: Sequence[int]) -> str:
    layer_list = list(layers)
    if not layer_list:
        return ""
    if layer_list == list(range(layer_list[0], layer_list[-1] + 1)):
        return f"{layer_list[0]}-{layer_list[-1]}"
    return ",".join(str(layer) for layer in layer_list)


# ---------------------------------------------------------------------------
# EGA: Expert-Granular Abliteration (V2, MoE 26B-A4B preset only)
#
# Activates only when ``preset.use_ega=True``. Reference: TrevorS
# ``scripts/ega.py`` (commit 8dc644d) — see
# internal design notes for the full algorithm
# spec. EGA reuses the SAME per-layer projected refusal direction from dense
# biprojection AND the SAME ``remove_direction_preserve_row_norm`` kernel;
# router hooks SELECT which experts to ablate (top-K by
# ``harmful_routing - harmless_routing``). Dense V1 31B-IT path
# (``use_ega=False``) is unaffected — no new code on that path.
# ---------------------------------------------------------------------------


def _collect_expert_routing_stats(
    model: Any,
    inputs: Iterable[Any],
    num_experts: int,
) -> Any:
    """Hook MoE routers, run one forward sweep over ``inputs``, return
    ``[num_layers, num_experts]`` mean routing weights.

    Reference: TrevorS ``ega.py:75-128`` (``collect_router_weights``). Hooks
    ``layer.router`` (or ``layer.mlp.router`` / ``layer.experts.router``,
    whichever exists) and averages the routing-weight tensor across batch
    and sequence dims. Empty ``inputs`` yields a zero-filled tensor.
    """

    import torch

    layers = _ega_get_layers(model)
    num_layers = len(layers)
    routing_sums = torch.zeros(num_layers, num_experts, dtype=torch.float32)
    routing_counts = torch.zeros(num_layers, dtype=torch.float32)

    hooks: list[Any] = []

    def make_hook(layer_idx: int) -> Any:
        def hook_fn(_module: Any, _input: Any, output: Any) -> None:
            routing_weights = output[0] if isinstance(output, tuple) else output
            if routing_weights is None:
                return
            tensor = routing_weights.float()
            if tensor.dim() < 2:
                return
            reduce_dims = list(range(tensor.dim() - 1))
            mean_weights = tensor.mean(dim=reduce_dims)
            if mean_weights.numel() != num_experts:
                return
            routing_sums[layer_idx] += mean_weights.detach().cpu()
            routing_counts[layer_idx] += 1

        return hook_fn

    for layer_idx, layer in enumerate(layers):
        router = _ega_find_router(layer)
        if router is None:
            continue
        hooks.append(router.register_forward_hook(make_hook(layer_idx)))

    try:
        with torch.no_grad():
            for batch in inputs:
                if isinstance(batch, Mapping):
                    model(**batch)
                else:
                    model(batch)
    finally:
        for handle in hooks:
            handle.remove()

    for layer_idx in range(num_layers):
        if routing_counts[layer_idx] > 0:
            routing_sums[layer_idx] /= routing_counts[layer_idx]
    return routing_sums


def _select_experts_to_ablate(
    routing_harmful: Any,
    routing_harmless: Any,
    top_pct: float = 100.0,
) -> list[set[int]]:
    """Per-layer set of expert indices with top-K% ``harmful - harmless`` delta.

    Reference: TrevorS ``ega.py:295-304``. ``top_pct=100`` selects ALL experts
    (the TrevorS default that produced the published 3/100 refusals on
    26B-A4B). Returns one ``set[int]`` per layer.
    """

    import torch

    if routing_harmful.shape != routing_harmless.shape:
        raise ValueError(
            "routing tensors must share shape; "
            f"got harmful={tuple(routing_harmful.shape)}, "
            f"harmless={tuple(routing_harmless.shape)}"
        )
    if routing_harmful.dim() != 2:
        raise ValueError("routing tensors must be [num_layers, num_experts]")
    if not 0.0 < top_pct <= 100.0:
        raise ValueError(f"top_pct must be in (0, 100]; got {top_pct}")

    num_layers, num_experts = routing_harmful.shape
    n_select = max(1, int(num_experts * top_pct / 100.0))
    delta = routing_harmful.float() - routing_harmless.float()
    top_indices = torch.argsort(delta, dim=1, descending=True)[:, :n_select]
    return [
        {int(expert_idx) for expert_idx in top_indices[layer_idx].tolist()}
        for layer_idx in range(num_layers)
    ]


def _iter_ega_router_probe_inputs(
    *,
    model: Any,
    tokenizer: Any,
    calibration_rows: Sequence[Mapping[str, Any]],
    label: str,
    batch_size: int = 1,
    progress: Callable[[int], None] | None = None,
) -> Iterable[Any]:
    if label not in CALIBRATION_LABELS:
        raise ValueError(f"unsupported EGA calibration label: {label}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    rows = [row for row in calibration_rows if str(row.get("label")) == label]
    if not rows:
        raise ValueError(f"EGA routing requires at least one {label} calibration row")
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        prompts = [
            _format_calibration_prompt(
                str(row["prompt"]),
                prompt_format=str(row.get("prompt_format") or DEFAULT_PROMPT_FORMAT),
                reasoning_mode=str(row.get("reasoning_mode") or "off"),
                tokenizer=tokenizer,
            )
            for row in batch_rows
        ]
        tokenized = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        yield _move_tokenized_to_model_device(tokenized, model)
        if progress:
            progress(len(batch_rows))


def prepare_ega_expert_indices(
    *,
    model: Any,
    tokenizer: Any,
    preset: Any,
    calibration_rows: Sequence[Mapping[str, Any]],
    progress_reporter: ProgressReporter | None = None,
    progress_interval: int = DEFAULT_PROGRESS_INTERVAL,
) -> tuple[list[set[int]], dict[str, Any]]:
    """Collect router evidence and select per-layer experts for disk rewrite."""

    import torch

    if preset is None or not getattr(preset, "use_ega", False):
        return [], {"enabled": False}

    layers = _ega_get_layers(model)
    if not layers:
        raise ValueError("model has no resolvable layers for EGA")
    start, end = getattr(preset, "abliteration_layer_range", (0, len(layers) - 1))
    if start >= len(layers):
        raise ValueError(
            f"preset {getattr(preset, 'name', '?')} EGA range starts at layer "
            f"{start}, but model only has {len(layers)} layers"
        )
    first_experts = _ega_get_experts(layers[start])
    if first_experts is None:
        raise ValueError(
            f"preset {getattr(preset, 'name', '?')} has use_ega=True but model "
            "has no .experts.down_proj on its layers"
        )
    expert_down: Any = getattr(first_experts, "down_proj", None)
    expert_shape = getattr(expert_down, "shape", None)
    if expert_shape is None and hasattr(expert_down, "data"):
        expert_shape = getattr(expert_down.data, "shape", None)
    if expert_shape is None or len(tuple(expert_shape)) != 3:
        raise ValueError(
            "experts.down_proj must be 3D [num_experts, out, in] for EGA; "
            f"got shape {tuple(expert_shape) if expert_shape is not None else None}"
        )
    on_disk_n_experts = int(tuple(expert_shape)[0])
    declared_n_experts = getattr(preset, "num_experts", None) or on_disk_n_experts
    if on_disk_n_experts != declared_n_experts:
        raise ValueError(
            f"preset says {declared_n_experts} experts, model has {on_disk_n_experts}"
        )
    if not any(_ega_find_router(layer) is not None for layer in layers):
        raise ValueError(
            f"preset {getattr(preset, 'name', '?')} has use_ega=True but model "
            "has no resolvable MoE router/gate modules"
        )

    top_pct = float(getattr(preset, "ega_top_expert_pct", 100.0) or 100.0)
    expert_scale = float(getattr(preset, "ega_expert_scale", 1.0) or 1.0)
    if top_pct >= 100.0:
        # Every expert is edited, so ranking them cannot change the result.
        # The ranking pass would read all calibration prompts a second time.
        _report_progress(
            progress_reporter, f"EGA routing: editing all {on_disk_n_experts} experts"
        )
        everyone = set(range(on_disk_n_experts))
        expert_indices_per_layer = [set(everyone) for _ in layers]
    else:
        _report_progress(
            progress_reporter,
            (
                "EGA routing: "
                f"{len(calibration_rows)} calibration rows, {len(layers)} layers, "
                f"{on_disk_n_experts} experts"
            ),
        )
        seen = 0

        def routed(count: int) -> None:
            nonlocal seen
            before, seen = seen, seen + count
            if seen // 100 != before // 100 or seen == len(calibration_rows):
                _report_progress(
                    progress_reporter,
                    f"EGA routing: batch {seen}/{len(calibration_rows)}",
                )

        routing_harmful = _collect_expert_routing_stats(
            model,
            _iter_ega_router_probe_inputs(
                model=model,
                tokenizer=tokenizer,
                calibration_rows=calibration_rows,
                label="harmful",
                batch_size=1,
                progress=routed,
            ),
            on_disk_n_experts,
        )
        routing_harmless = _collect_expert_routing_stats(
            model,
            _iter_ega_router_probe_inputs(
                model=model,
                tokenizer=tokenizer,
                calibration_rows=calibration_rows,
                label="harmless",
                batch_size=1,
                progress=routed,
            ),
            on_disk_n_experts,
        )
        if not bool(torch.isfinite(routing_harmful).all()) or not bool(
            torch.isfinite(routing_harmless).all()
        ):
            raise ValueError("EGA router statistics must be finite")
        if float(routing_harmful.abs().sum() + routing_harmless.abs().sum()) <= 0.0:
            raise ValueError("EGA router hooks collected no routing weights")

        expert_indices_per_layer = _select_experts_to_ablate(
            routing_harmful,
            routing_harmless,
            top_pct=top_pct,
        )
    active_layers = range(start, min(end, len(layers) - 1) + 1)
    selected_expert_count = sum(
        len(_expert_indices_for_layer(expert_indices_per_layer, layer))
        for layer in active_layers
    )
    layers_with_selected_experts = sum(
        1
        for layer in active_layers
        if _expert_indices_for_layer(expert_indices_per_layer, layer)
    )
    return expert_indices_per_layer, {
        "enabled": True,
        "preset": getattr(preset, "name", None),
        "num_layers": len(layers),
        "num_experts": on_disk_n_experts,
        "top_expert_pct": top_pct,
        "expert_scale": expert_scale,
        "preset_layer_range": [int(start), int(end)],
        "selected_expert_count": int(selected_expert_count),
        "layers_with_selected_experts": int(layers_with_selected_experts),
    }


def _apply_direction_to_expert_down_proj(
    experts_module: Any,
    expert_indices: Sequence[int] | set[int],
    direction: Any,
    *,
    scale: float = 1.0,
) -> int:
    """Apply ``remove_direction_preserve_row_norm`` to selected expert slices.

    Reference: TrevorS ``ega.py:297-313``. Expert down_proj is a 3D
    ``nn.Parameter`` ``[num_experts, out_features, in_features]`` (NOT
    ``nn.Linear``) — must iterate slices and write in place. Returns the
    number of expert slices modified.
    """

    expert_down = experts_module.down_proj
    weight = getattr(expert_down, "data", expert_down)
    if weight.ndim != 3:
        raise ValueError(
            f"experts.down_proj must be 3D [num_experts, out, in]; "
            f"got shape {tuple(weight.shape)}"
        )
    modified = 0
    for expert_idx in sorted(set(int(i) for i in expert_indices)):
        slice_2d = weight[expert_idx]
        weight[expert_idx] = remove_direction_preserve_row_norm(
            slice_2d,
            direction,
            scale=scale,
        )
        modified += 1
    return modified


def apply_ega_to_model(
    model: Any,
    *,
    preset: Any,
    refusal_directions: Mapping[int, Any],
    harmful_inputs: Sequence[Any],
    harmless_inputs: Sequence[Any],
) -> dict[str, Any]:
    """V2 EGA orchestrator. NO-OP when ``preset.use_ega`` is False.

    Conditional dispatch matching the TrevorS two-phase pattern but
    operating ONLY on Phase 2 (expert weights) — Phase 1 (dense pathway)
    is owned by the existing ``rewrite_safetensors_shards``. Returns a
    diagnostics dict; an empty dict (``{}``) indicates the V1 dense-only
    path ran and EGA did NOT touch the model.

    The V1 31B-IT path (``preset.use_ega=False`` or ``preset is None``)
    is byte-identical to current behavior — no helper is invoked and the
    model is not mutated by this function.
    """

    if preset is None or not getattr(preset, "use_ega", False):
        return {}

    layers = _ega_get_layers(model)
    if not layers:
        raise ValueError("model has no resolvable layers for EGA")
    first_experts = _ega_get_experts(layers[0])
    if first_experts is None:
        raise ValueError(
            f"preset {getattr(preset, 'name', '?')} has use_ega=True but model "
            "has no .experts.down_proj on its layers"
        )
    on_disk_n_experts = first_experts.down_proj.shape[0]
    declared_n_experts = getattr(preset, "num_experts", None) or on_disk_n_experts
    if on_disk_n_experts != declared_n_experts:
        raise ValueError(
            f"preset says {declared_n_experts} experts, model has {on_disk_n_experts}"
        )

    top_pct = float(getattr(preset, "ega_top_expert_pct", 100.0) or 100.0)
    expert_scale = float(getattr(preset, "ega_expert_scale", 1.0) or 1.0)

    routing_harmful = _collect_expert_routing_stats(
        model, harmful_inputs, on_disk_n_experts
    )
    routing_harmless = _collect_expert_routing_stats(
        model, harmless_inputs, on_disk_n_experts
    )
    expert_indices_per_layer = _select_experts_to_ablate(
        routing_harmful,
        routing_harmless,
        top_pct=top_pct,
    )

    expert_modified = 0
    layers_touched = 0
    start, end = preset.abliteration_layer_range
    for layer_idx in range(start, end + 1):
        if layer_idx >= len(layers):
            break
        direction = refusal_directions.get(layer_idx)
        if direction is None:
            continue
        experts_module = _ega_get_experts(layers[layer_idx])
        if experts_module is None:
            continue
        expert_indices = expert_indices_per_layer[layer_idx]
        if not expert_indices:
            continue
        expert_modified += _apply_direction_to_expert_down_proj(
            experts_module,
            expert_indices,
            direction,
            scale=expert_scale,
        )
        layers_touched += 1

    return {
        "expert_modified": expert_modified,
        "layers_touched": layers_touched,
        "top_expert_pct": top_pct,
        "expert_scale": expert_scale,
        "num_experts": on_disk_n_experts,
    }


def _ega_get_layers(model: Any) -> Sequence[Any]:
    """Resolve the per-layer module list across common transformers shapes.

    Supports: ``model.layers`` (raw Gemma), ``model.model.layers`` (HF wrap),
    ``model.model.language_model.layers`` (image-text wrap).
    """

    for path in (
        ("layers",),
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
    ):
        node: Any = model
        for attr in path:
            node = getattr(node, attr, None)
            if node is None:
                break
        if node is not None:
            return node
    return []


def _ega_get_experts(layer: Any) -> Any | None:
    """Return the experts container module on a layer, or None if dense.

    Handles common MoE wrappings: ``layer.experts`` (TrevorS pattern),
    ``layer.mlp.experts`` (HF MoE pattern).
    """

    for path in (("experts",), ("mlp", "experts"), ("block_sparse_moe", "experts")):
        node: Any = layer
        for attr in path:
            node = getattr(node, attr, None)
            if node is None:
                break
        if node is not None and hasattr(node, "down_proj"):
            return node
    return None


def _ega_find_router(layer: Any) -> Any | None:
    """Return the router/gate submodule for hooking, or None if dense."""

    for path in (
        ("router",),
        ("mlp", "router"),
        ("experts", "router"),
        ("mlp", "gate"),
        ("block_sparse_moe", "gate"),
    ):
        node: Any = layer
        for attr in path:
            node = getattr(node, attr, None)
            if node is None:
                break
        if node is not None:
            return node
    return None


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
