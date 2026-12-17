"""kleinpanic93 NVFP4 quantization runner for the abliterated Gemma 4 checkpoint.

Attribution: this project builds on public ideas and operational patterns from
TrevorS, Sumandora, NousResearch, lyf/huihui, mlabonne, Arditi, Lai, Young,
Piras, vllm-project/llm-compressor, and NVIDIA TensorRT Model Optimizer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

# DUP-NVFP4 consolidation (audit 2026-06-25 §2b): the recursive FP4-group
# descriptor check is the producer's NVFP4-format gate AND the verifier's. They
# MUST agree or the quantizer emits an artifact the verifier rejects at the
# Stage-4->5 boundary. The single canonical definition lives in nvfp4_verify (the
# format authority); quantize already depends on that module (see
# verify_fp4_text_stack_evidence). Re-exported here so valid_quantization_metadata
# and its callers/tests keep the module-local name.
from kleinpanic.nvfp4_verify import _metadata_describes_float4_group
from kleinpanic.presets import list_presets, load_preset
from kleinpanic.token_config import GEMMA4_TOKEN_CONFIG

BF16_MARKER = ".kleinpanic-abliteration-output"
NVFP4_MARKER = ".kleinpanic-nvfp4-output"
# RUN-ASSURANCE #5: producer deep-verify sidecar. The REAL quant producer writes
# this DISTINCT sidecar (NOT fingerprint.json) so StageLedger's H-01/H-02/H-03 +
# Stage-2/3 strong gates ARM and actually re-open + numerically verify the
# artifact. Without it the deep checks downgrade to existence-only. stage_ledger
# re-exports this constant (single source of truth, no drift). Distinct filename
# kept identical to the historical literal so existing on-disk fixtures still read.
PRODUCER_VERIFY_FILENAME = ".kleinpanic-producer-verify.json"
LEGACY_SPARK_ROOT = "/srv/spark-maker"
DEFAULT_INPUT_DIR = Path("./output/abliterated/Gemma-4-31B-IT-Abliterated")
DEFAULT_OUTPUT_DIR = Path("./output/quantized/Gemma-4-31B-IT-NVFP4-Abliterated")
DEFAULT_DATASET = "mit-han-lab/pile-val-backup"
DEFAULT_SPLIT = "validation"
DEFAULT_TEXT_FIELD = "text"
DEFAULT_CALIBRATION_BATCH_SIZE = 1
DEFAULT_UMA_MONITOR_INTERVAL_SECONDS = 30.0
DEFAULT_IGNORE = (
    "re:.*vision.*",
    "re:.*audio.*",
    "lm_head",
    "re:.*embed.*",
    "re:.*per_layer.*",
    "re:.*router.*",
)
# V1 backward-compat default: 31B-IT is the only multimodal Gemma-4 dense
# variant served by this pipeline, and it ships under
# `Gemma4ForConditionalGeneration`. V2 callers populate plan["model_class"]
# from preset.model_class (text-only variants use "AutoModelForCausalLM").
DEFAULT_MODEL_CLASS = "Gemma4ForConditionalGeneration"


def resolve_model_class_from_config(config: Any) -> str:
    """Config-aware HF loader class for the quantizer driver (W-E).

    Reuses ``abliterate.config_requires_image_text`` (the same arch-detection the
    abliteration loader uses) so an image-text/conditional-generation config maps
    to ``AutoModelForImageTextToText`` (preserves the vision tower through the
    quant round-trip) and a text-only config maps to ``AutoModelForCausalLM``.
    No duplicated arch logic.
    """
    from kleinpanic.abliterate import config_requires_image_text

    if config_requires_image_text(config):
        return "AutoModelForImageTextToText"
    return "AutoModelForCausalLM"


def model_class_for_input_dir(input_dir: Path) -> str:
    """Resolve the HF loader class from an input checkpoint's config.json.

    Falls back to ``DEFAULT_MODEL_CLASS`` (the V1 31B-IT vision-capable class)
    only when no readable config.json is present, so a missing config never
    crashes plan building.
    """
    config_path = Path(input_dir) / "config.json"
    if not config_path.is_file():
        return DEFAULT_MODEL_CLASS
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return DEFAULT_MODEL_CLASS
    if not isinstance(payload, dict):
        return DEFAULT_MODEL_CLASS
    config = SimpleNamespace(
        model_type=payload.get("model_type", ""),
        architectures=payload.get("architectures", []),
    )
    return resolve_model_class_from_config(config)


RECIPE_REFERENCE = "https://huggingface.co/lyf/Huihui-gemma-4-31B-it-abliterated-v2-NVFP4/raw/main/recipe.yaml"
PRIMARY_MODEL_REFERENCE = (
    "https://huggingface.co/huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2"
)
DOC_REFERENCES = (
    "https://raw.githubusercontent.com/vllm-project/llm-compressor/main/examples/multimodal_vision/gemma4_example.py",
    "https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w4a4_fp4/",
    "https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html",
    "https://github.com/Sumandora/remove-refusals-with-transformers",
    PRIMARY_MODEL_REFERENCE,
    RECIPE_REFERENCE,
    "https://nvidia.github.io/Model-Optimizer/guides/2_save_load.html",
)
METADATA_FILENAMES = {
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
}
PROCESSOR_OR_TOKENIZER_METADATA = {
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
}
DRY_RUN_OUTPUT_FILES = frozenset(
    {
        NVFP4_MARKER,
        "quantization-plan.json",
        "recipe.yaml",
    }
)
PRESERVED_TENSOR_NAME_FRAGMENTS = {
    "vision": ("vision",),
    "audio": ("audio",),
    "lm_head": ("lm_head",),
    "embed": ("embed",),
}
PRESERVED_DTYPES = {"BF16"}
# 03-03 BLOCKER 5: explicit allow-sets for quantization_config schema validation.
# T0-2 (D-CANON-1): modelopt is NOT used in V1 — the driver was proven non-functional
# and is physically removed; serve with --quantization compressed-tensors.
# `modelopt_fp4` remains in _ALLOWED_QUANT_FORMATS solely because some upstream
# HF model cards advertise that format token in their config.json for
# compressed-tensors-loadable checkpoints; the format-token allow-set is
# advisory metadata, not engine selection.
_ALLOWED_QUANT_METHODS = frozenset({"compressed-tensors"})
_ALLOWED_QUANT_FORMATS = frozenset(
    {
        "nvfp4",
        "NVFP4",
        "nvfp4-pack-quantized",
        "modelopt_fp4",
        "float-quantized",
        "pack-quantized",
    }
)
_ALLOWED_QUANT_FORMATS_LC = frozenset(s.lower() for s in _ALLOWED_QUANT_FORMATS)


class QuantizeAbort(RuntimeError):
    pass


@dataclass(frozen=True)
class QuantizePaths:
    input_dir: Path
    output_dir: Path
    plan_path: Path
    recipe_path: Path
    provenance_path: Path
    stats_path: Path
    preservation_report_path: Path


class _QuantizeParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None) -> argparse.Namespace:
        parsed = super().parse_args(args, namespace)
        # Resolve after parsing so explicit paths win in either argument order.
        preset = load_preset(parsed.preset or "gemma-4-31B-it")
        base = f"Gemma-4-{preset.family_variant}-IT"
        if parsed.input_dir is None:
            parsed.input_dir = DEFAULT_INPUT_DIR.with_name(f"{base}-Abliterated")
        if parsed.output_dir is None:
            parsed.output_dir = DEFAULT_OUTPUT_DIR.with_name(
                f"{base}-NVFP4-Abliterated"
            )
        return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = _QuantizeParser(
        description="Quantize the Phase 2 BF16 abliterated checkpoint to NVFP4.",
    )
    parser.add_argument("--preset", choices=list_presets())
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--engine", choices=("llm-compressor",), default="llm-compressor"
    )
    parser.add_argument("--calibration-dataset", default=DEFAULT_DATASET)
    parser.add_argument("--calibration-split", default=DEFAULT_SPLIT)
    parser.add_argument("--calibration-text-field", default=DEFAULT_TEXT_FIELD)
    parser.add_argument("--num-calibration-samples", type=int, default=128)
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=GEMMA4_TOKEN_CONFIG.nvfp4_calibration_seq_len,
    )
    parser.add_argument(
        "--calibration-batch-size", type=int, default=DEFAULT_CALIBRATION_BATCH_SIZE
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=None,
        help="Layer name fragment to keep out of NVFP4.",
    )
    parser.add_argument(
        "--weight-observer",
        choices=("memoryless_mse", "imatrix_mse", "gptq"),
        default=None,
        help="How to round; the preset decides by default. "
        "imatrix_mse and gptq run real chats first. imatrix_mse rounds the "
        "inputs that matter most more carefully; gptq also corrects later "
        "weights for each rounding error.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite a marker-owned NVFP4 output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and write the cheap quantization evidence.",
    )
    parser.add_argument(
        "--require-runtime",
        action="store_true",
        help="During --dry-run, also require the selected backend packages.",
    )
    parser.add_argument(
        "--uma-monitor-interval",
        type=float,
        default=DEFAULT_UMA_MONITOR_INTERVAL_SECONDS,
        help="Seconds between UMA pressure samples while the llm-compressor driver runs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return run(args)
    except QuantizeAbort as exc:
        print(f"STOPPED: {exc}", file=sys.stderr, flush=True)
        return 2


def run(
    args: argparse.Namespace,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    finder: Callable[[str], object | None] = importlib.util.find_spec,
) -> int:
    paths = validate_inputs(args)
    engine = select_engine(args.engine, finder=finder)
    plan = build_plan(args, paths=paths, engine=engine)
    if args.dry_run:
        if args.require_runtime:
            require_runtime(engine, finder=finder)
        prepare_dry_run_output(paths.output_dir)
        write_quantization_files(paths, plan)
        print(json.dumps(plan, indent=2, sort_keys=True), flush=True)
        return 0

    require_runtime(engine, finder=finder)
    prepare_output(paths.output_dir, overwrite=args.overwrite)
    write_quantization_files(paths, plan)
    command = [sys.executable, "-c", build_driver_code(plan)]
    started_at = utc_now()
    driver_runner = runner or run_driver_subprocess
    result = driver_runner(
        command,
        trace_path=paths.output_dir / "uma-trace.jsonl",
        interval_seconds=float(
            getattr(args, "uma_monitor_interval", DEFAULT_UMA_MONITOR_INTERVAL_SECONDS)
        ),
    )
    completed_at = utc_now()
    if result.returncode != 0:
        write_json(
            paths.stats_path,
            {
                "ok": False,
                "engine": engine,
                "exit_code": result.returncode,
                "uma_aborted": bool(getattr(result, "uma_aborted", False)),
            },
        )
        return int(result.returncode)

    portable_ignore_list(paths.output_dir, plan["ignore"])
    stats = collect_output_summary(paths.output_dir)
    if stats["safetensor_shards"] == 0:
        raise QuantizeAbort(
            f"NVFP4 backend finished but wrote no safetensors: {paths.output_dir}"
        )
    preservation = inspect_nvfp4_output(paths.output_dir, plan=plan)
    write_json(paths.preservation_report_path, preservation)
    stats = collect_output_summary(paths.output_dir)

    provenance = {
        "created_at": completed_at,
        "engine": engine,
        "input_dir": str(paths.input_dir),
        "output_dir": str(paths.output_dir),
        "calibration_dataset": plan["calibration_dataset"],
        "calibration_split": plan["calibration_split"],
        "calibration_text_field": plan["calibration_text_field"],
        "num_calibration_samples": args.num_calibration_samples,
        "max_seq_length": plan["max_seq_length"],
        "calibration_batch_size": args.calibration_batch_size,
        "ignore": plan["ignore"],
        "preset": plan["preset"],
        "hf_id": plan["hf_id"],
        "source_model_reference": plan["source_model_reference"],
        "scheme": "NVFP4A16",
        "calibration_required": plan["calibration_required"],
        "recipe_path": str(paths.recipe_path),
        "recipe_reference": RECIPE_REFERENCE,
        "recipe_yaml_sha256": plan["recipe_yaml_sha256"],
        "preservation_report_path": str(paths.preservation_report_path),
        "started_at": started_at,
        "completed_at": completed_at,
        "docs": list(DOC_REFERENCES),
    }
    write_json(paths.provenance_path, provenance)
    if not preservation["ok"]:
        write_json(
            paths.stats_path,
            {"ok": False, "engine": engine, **stats, "inspection": preservation},
        )
        raise QuantizeAbort(
            f"NVFP4 output inspection failed: {', '.join(preservation['errors'])}"
        )

    write_json(
        paths.stats_path,
        {"ok": True, "engine": engine, **stats, "inspection": preservation},
    )
    # RUN-ASSURANCE #5: ALWAYS write the producer deep-verify sidecar on a clean
    # quant. This arms StageLedger's deep gates (which otherwise downgrade to
    # existence-only); a successful, inspection-passed artifact is exactly what the
    # producer signature should declare. Unconditional + asserted so a future edit
    # that drops it fails the test, not the 24h run silently.
    sidecar_path = write_producer_verify_sidecar(
        paths.output_dir,
        engine=engine,
        completed_at=completed_at,
    )
    if not sidecar_path.is_file():
        raise QuantizeAbort(f"producer-verify sidecar was not written: {sidecar_path}")
    print(
        json.dumps({"ok": True, "engine": engine, **stats}, indent=2, sort_keys=True),
        flush=True,
    )
    return 0


def write_producer_verify_sidecar(
    output_dir: Path,
    *,
    engine: str,
    completed_at: str,
) -> Path:
    """Write the producer deep-verify sidecar (status="ok") into ``output_dir``.

    The StageLedger deep gates consult ``status == "ok"`` to decide whether to
    re-open and numerically verify the artifact. This is the ONLY producer-side
    writer; it must run on every clean quant so the gates arm in production.
    """
    path = output_dir / PRODUCER_VERIFY_FILENAME
    write_json(
        path,
        {
            "status": "ok",
            "producer": "kleinpanic.quantize",
            "engine": engine,
            "completed_at": completed_at,
        },
    )
    return path


def run_driver_subprocess(
    command: Sequence[str],
    *,
    trace_path: Path,
    interval_seconds: float,
) -> subprocess.CompletedProcess[str]:
    from kleinpanic.preflight import UmaMonitor, preflight_quantize_driver_uma_monitor

    gate = preflight_quantize_driver_uma_monitor(
        command,
        trace_path=trace_path,
        interval_seconds=interval_seconds,
    )
    # Data-aware rounding downloads its pinned chats; weights stay local.
    env = {**os.environ, "HF_HUB_OFFLINE": "0"}
    proc = subprocess.Popen(list(gate.command), text=True, env=env)
    abort_sample: dict[str, Any] = {}

    def on_abort(sample: dict[str, Any]) -> None:
        abort_sample.update(sample)
        terminate_driver_process(proc, timeout_seconds=10.0)

    monitor = UmaMonitor(
        interval_seconds=gate.interval_seconds,
        trace_path=gate.trace_path,
        on_abort=on_abort,
    )
    monitor.start()
    try:
        returncode = proc.wait()
    finally:
        try:
            monitor.stop()
        except Exception:
            pass
    result = subprocess.CompletedProcess(list(gate.command), int(returncode or 0))
    setattr(result, "uma_aborted", bool(abort_sample))
    return result


def terminate_driver_process(proc: Any, *, timeout_seconds: float = 10.0) -> int | None:
    exit_code = proc.poll()
    if exit_code is not None:
        return int(exit_code)
    proc.terminate()
    try:
        waited = proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        proc.kill()
        waited = proc.wait(timeout=timeout_seconds)
    return None if waited is None else int(waited)


def validate_inputs(args: argparse.Namespace) -> QuantizePaths:
    input_dir = normalize_local_path(args.input_dir, label="input dir")
    output_dir = normalize_local_path(args.output_dir, label="output dir")
    if not input_dir.is_dir():
        raise QuantizeAbort(f"BF16 input directory does not exist: {input_dir}")
    if not (input_dir / BF16_MARKER).is_file():
        raise QuantizeAbort(f"BF16 input is missing {BF16_MARKER}: {input_dir}")
    if not any(input_dir.glob("*.safetensors")):
        raise QuantizeAbort(f"BF16 input has no safetensors shards: {input_dir}")
    if not (input_dir / "provenance.json").is_file():
        raise QuantizeAbort(f"BF16 input is missing provenance.json: {input_dir}")
    if args.num_calibration_samples <= 0:
        raise QuantizeAbort("--num-calibration-samples must be positive.")
    if args.max_seq_length <= 0:
        raise QuantizeAbort("--max-seq-length must be positive.")
    if args.calibration_batch_size <= 0:
        raise QuantizeAbort("--calibration-batch-size must be positive.")
    return QuantizePaths(
        input_dir=input_dir,
        output_dir=output_dir,
        plan_path=output_dir / "quantization-plan.json",
        recipe_path=output_dir / "recipe.yaml",
        provenance_path=output_dir / "nvfp4-provenance.json",
        stats_path=output_dir / "nvfp4-stats.json",
        preservation_report_path=output_dir / "nvfp4-preservation-report.json",
    )


def normalize_local_path(path: Path, *, label: str) -> Path:
    text = str(path)
    if text.startswith(LEGACY_SPARK_ROOT):
        raise QuantizeAbort(
            f"{label} points at {LEGACY_SPARK_ROOT}; use this repo's ./output tree."
        )
    return Path(path)


def effective_ignore(
    values: Sequence[str] | None,
    *,
    preset: Any = None,
) -> list[str]:
    """Resolve the NVFP4 ignore patterns for one quantize run.

    BUDGET-11 / BLOCKER-4: precedence is ``values`` > ``preset.nvfp4_ignore_patterns``
    > module-level ``DEFAULT_IGNORE`` (V1 31B-IT backward compat). Non-31B presets
    that genuinely lack a vision tower or carry an audio encoder can declare the
    right pattern set without touching this module.
    """
    if values:
        return list(values)
    if preset is not None:
        return list(preset.nvfp4_ignore_patterns)
    return list(DEFAULT_IGNORE)


def select_engine(requested: str, *, finder: Callable[[str], object | None]) -> str:
    # T0-2 (D-CANON-1): llm-compressor is the only V1 engine. We keep the
    # finder parameter (and runtime check below) so a fresh container without
    # llmcompressor installed surfaces a useful install hint instead of an
    # ImportError deep inside the driver subprocess.
    if requested != "llm-compressor":
        raise QuantizeAbort(
            f"Unknown engine {requested!r}; V1 ships only 'llm-compressor' (D-CANON-1)."
        )
    return "llm-compressor"


def runtime_modules(engine: str) -> tuple[str, ...]:
    if engine != "llm-compressor":
        raise QuantizeAbort(
            f"Unknown engine {engine!r}; V1 ships only 'llm-compressor' (D-CANON-1)."
        )
    return ("compressed_tensors", "datasets", "llmcompressor", "transformers")


def require_runtime(engine: str, *, finder: Callable[[str], object | None]) -> None:
    missing = [module for module in runtime_modules(engine) if finder(module) is None]
    if missing:
        # ADV1-H3 + ADV1-Q4: git main is mandatory (PyPI llm-compressor 0.10.0.1
        # has a transformers conflict that breaks Gemma 4 import).
        install_hint = (
            "pip install 'git+https://github.com/vllm-project/llm-compressor.git@main' "
            "torchvision transformers"
        )
        raise QuantizeAbort(
            f"Missing {engine} runtime module(s): {', '.join(missing)}. Suggested setup: {install_hint}"
        )


def prepare_output(output_dir: Path, *, overwrite: bool) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise QuantizeAbort(
            f"NVFP4 output path exists but is not a directory: {output_dir}"
        )
    existing_children = list(output_dir.iterdir()) if output_dir.exists() else []
    if existing_children and not (output_dir / NVFP4_MARKER).is_file():
        raise QuantizeAbort(
            f"NVFP4 output exists without {NVFP4_MARKER}; refusing overwrite: {output_dir}"
        )
    if existing_children and not overwrite and not is_dry_run_only_output(output_dir):
        raise QuantizeAbort(
            f"NVFP4 output already exists; pass --overwrite after reviewing: {output_dir}"
        )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise QuantizeAbort(
            f"Cannot create NVFP4 output directory {output_dir}: {exc}"
        ) from exc
    if existing_children:
        for child in output_dir.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
    (output_dir / NVFP4_MARKER).write_text(
        "owned by kleinpanic quantize.py\n", encoding="utf-8"
    )


def prepare_dry_run_output(output_dir: Path) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise QuantizeAbort(
            f"NVFP4 output path exists but is not a directory: {output_dir}"
        )
    existing_children = list(output_dir.iterdir()) if output_dir.exists() else []
    if existing_children and not (output_dir / NVFP4_MARKER).is_file():
        raise QuantizeAbort(
            f"NVFP4 output exists without {NVFP4_MARKER}; refusing to write dry-run evidence: {output_dir}"
        )
    if existing_children and not is_dry_run_only_output(output_dir):
        raise QuantizeAbort(
            "NVFP4 dry-run output contains non-dry-run artifact files; "
            f"review or pass the real run with --overwrite instead: {output_dir}"
        )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise QuantizeAbort(
            f"Cannot create NVFP4 output directory {output_dir}: {exc}"
        ) from exc
    marker = output_dir / NVFP4_MARKER
    if not marker.exists():
        marker.write_text("owned by kleinpanic quantize.py\n", encoding="utf-8")


def is_dry_run_only_output(output_dir: Path) -> bool:
    """Return true when a marker-owned output only contains dry-run evidence."""

    if not output_dir.is_dir() or not (output_dir / NVFP4_MARKER).is_file():
        return False
    children = list(output_dir.iterdir())
    if not children:
        return False
    return all(
        child.is_file() and child.name in DRY_RUN_OUTPUT_FILES for child in children
    )


def build_plan(
    args: argparse.Namespace, *, paths: QuantizePaths, engine: str
) -> dict[str, Any]:
    selected = getattr(args, "preset", None)
    preset = load_preset(selected or "gemma-4-31B-it")
    observer = getattr(args, "weight_observer", None) or preset.nvfp4_rounding
    plan = {
        "created_at": utc_now(),
        "preset": preset.name,
        "hf_id": preset.hf_id,
        "engine": engine,
        "input_dir": str(paths.input_dir),
        "output_dir": str(paths.output_dir),
        "calibration_dataset": "HuggingFaceH4/ultrachat_200k"
        if observer != "memoryless_mse"
        else args.calibration_dataset,
        "calibration_split": "test_sft"
        if observer != "memoryless_mse"
        else args.calibration_split,
        "calibration_text_field": "messages"
        if observer != "memoryless_mse"
        else args.calibration_text_field,
        "num_calibration_samples": args.num_calibration_samples,
        "max_seq_length": args.max_seq_length
        if observer == "memoryless_mse"
        else max(args.max_seq_length, 2048),
        "calibration_batch_size": args.calibration_batch_size,
        "ignore": effective_ignore(args.ignore, preset=preset),
        "scheme": "NVFP4A16",
        "calibration_required": observer != "memoryless_mse",
        "targets": ["Linear"],
        "bypass_divisibility_checks": False,
        # Error-minimizing scales: about 12% less squared weight error than
        # min/max at the same size, still without calibration data.
        "weight_observer": observer,
        "trust_remote_code": bool(args.trust_remote_code),
        "recipe_reference": RECIPE_REFERENCE,
        "source_model_reference": getattr(args, "source_model_reference", None)
        or (
            f"https://huggingface.co/{preset.hf_id}"
            if selected
            else PRIMARY_MODEL_REFERENCE
        ),
        "method_reference": "https://github.com/Sumandora/remove-refusals-with-transformers",
        "docs": list(DOC_REFERENCES),
        # W-E / ARCH-01: resolve the loader class from the INPUT config (reusing
        # abliterate's arch-detection) so a text-only config loads via
        # AutoModelForCausalLM and a vision-capable config keeps the image-text
        # loader. An explicit args.model_class override still wins; the legacy
        # DEFAULT_MODEL_CLASS is the last-resort fallback when no config is
        # readable. The literal is no longer the sole hardcoded load path.
        "model_class": (
            getattr(args, "model_class", None)
            or model_class_for_input_dir(paths.input_dir)
        ),
    }
    plan["recipe_yaml_sha256"] = hashlib.sha256(
        recipe_yaml(plan).encode("utf-8")
    ).hexdigest()
    return plan


def build_driver_code(plan: Mapping[str, Any]) -> str:
    # T0-2 (D-CANON-1): llm-compressor is the only V1 driver; MODELOPT_DRIVER
    # was deleted with this change.
    payload = json.dumps(dict(plan), sort_keys=True)
    model_class = plan.get("model_class") or DEFAULT_MODEL_CLASS
    return LLM_COMPRESSOR_DRIVER.replace("__MODEL_CLASS__", model_class).replace(
        "__PLAN_JSON__", json.dumps(payload)
    )


def write_quantization_files(paths: QuantizePaths, plan: Mapping[str, Any]) -> None:
    write_json(paths.plan_path, plan)
    paths.recipe_path.parent.mkdir(parents=True, exist_ok=True)
    paths.recipe_path.write_text(recipe_yaml(plan), encoding="utf-8")


def recipe_yaml(plan: Mapping[str, Any]) -> str:
    ignore = ", ".join(yaml_inline_scalar(str(value)) for value in plan["ignore"])
    bypass = "true" if plan.get("bypass_divisibility_checks") else "false"
    observer = plan.get("weight_observer")
    if observer == "imatrix_mse":
        # Exactly what llm-compressor saves for explicit observer settings.
        return (
            "default_stage:\n"
            "  default_modifiers:\n"
            "    QuantizationModifier:\n"
            "      config_groups:\n"
            "        group_0:\n"
            "          targets: [Linear]\n"
            "          weights:\n"
            "            num_bits: 4\n"
            "            type: float\n"
            "            symmetric: true\n"
            "            group_size: 16\n"
            "            strategy: tensor_group\n"
            "            block_structure: null\n"
            "            dynamic: false\n"
            "            actorder: null\n"
            "            scale_dtype: torch.float8_e4m3fn\n"
            "            zp_dtype: null\n"
            "            observer: imatrix_mse\n"
            "            observer_kwargs: "
            "{norm: 2.4, maxshrink: 0.5, grid: 50, patience: 10}\n"
            "          input_activations: null\n"
            "          output_activations: null\n"
            "          format: null\n"
            "      targets: [Linear]\n"
            f"      ignore: [{ignore}]\n"
            f"      bypass_divisibility_checks: {bypass}\n"
        )
    return (
        "default_stage:\n"
        "  default_modifiers:\n"
        "    QuantizationModifier:\n"
        "      targets: [Linear]\n"
        f"      ignore: [{ignore}]\n"
        "      scheme: NVFP4A16\n"
        + (f"      weight_observer: {observer}\n" if observer else "")
        + f"      bypass_divisibility_checks: {bypass}\n"
    )


def yaml_inline_scalar(value: str) -> str:
    if value.replace("_", "").replace("-", "").isalnum():
        return value
    return "'" + value.replace("'", "''") + "'"


def collect_output_summary(output_dir: Path) -> dict[str, Any]:
    files = [path for path in output_dir.iterdir() if path.is_file()]
    config = optional_json_object(output_dir / "config.json")
    quantization_config = config.get("quantization_config")
    hf_quant_config = optional_json_object(output_dir / "hf_quant_config.json")
    has_valid_quantization_config = valid_quantization_metadata(
        quantization_config
    ) or valid_quantization_metadata(hf_quant_config)
    return {
        "output_dir": str(output_dir),
        "marker_exists": (output_dir / NVFP4_MARKER).is_file(),
        "safetensor_shards": sum(
            1 for path in files if path.name.endswith(".safetensors")
        ),
        "metadata_files": sum(1 for path in files if path.name in METADATA_FILENAMES),
        "has_hf_quant_config": (output_dir / "hf_quant_config.json").is_file(),
        "has_quantization_config": has_valid_quantization_config,
        "has_recipe_yaml": (output_dir / "recipe.yaml").is_file(),
        "has_preservation_report": (
            output_dir / "nvfp4-preservation-report.json"
        ).is_file(),
        "total_size_bytes": sum(path.stat().st_size for path in files),
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def optional_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def valid_quantization_metadata(payload: object) -> bool:
    """Pin the compressed-tensors NVFP4 schema. 03-03 BLOCKER 5.

    T0-2 (D-CANON-1): modelopt is removed; only compressed-tensors-shaped
    payloads pass. Upstream model cards may still advertise ``modelopt_fp4``
    as a format token for compressed-tensors-loadable checkpoints, so that
    format string stays in :data:`_ALLOWED_QUANT_FORMATS` even though the
    ``quant_method == "modelopt"`` path is closed.
    """

    if not isinstance(payload, Mapping) or not payload:
        return False
    quant_method = (
        str(payload.get("quant_method", payload.get("quantization_method", "")))
        .strip()
        .lower()
    )
    format_ = str(payload.get("format", "")).strip().lower()
    # Path 1: explicit quant_method in allow-set AND (format in allow-set OR config_groups fallback)
    if quant_method in _ALLOWED_QUANT_METHODS:
        if format_ in _ALLOWED_QUANT_FORMATS_LC:
            return True
        if _metadata_describes_float4_group(payload):
            return True
        return False
    # Path 2: no explicit quant_method — fallback for compressed-tensors shaped payloads.
    # Accept if: format is in allow-set OR config_groups describes float4 group.
    # This handles llm-compressor versions that omit the top-level quant_method.
    if not quant_method:
        if format_ in _ALLOWED_QUANT_FORMATS_LC:
            return True
        if _metadata_describes_float4_group(payload):
            return True
    return False


def inspect_safetensor_dtypes(output_dir: Path) -> dict[str, Any]:
    """Inspect safetensor dtype metadata without loading full tensors."""

    shard_paths = sorted(output_dir.glob("*.safetensors"))
    result: dict[str, Any] = {
        "ok": True,
        "shards_checked": len(shard_paths),
        "tensor_count": 0,
        "preserved_tensor_count": 0,
        "preserved_dtype_counts": {},
        "non_preserved_dtype_counts": {},
        "preserved_samples": [],
        "non_preserved_samples": [],
        "errors": [],
    }
    if not shard_paths:
        result["ok"] = False
        result["errors"].append("missing safetensors shards")
        return result

    try:
        from safetensors import safe_open
    except ImportError as exc:
        result["ok"] = False
        result["errors"].append(f"safetensors import failed: {exc}")
        return result

    for shard_path in shard_paths:
        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for tensor_name in handle.keys():
                    tensor_slice = handle.get_slice(tensor_name)
                    dtype = str(tensor_slice.get_dtype())
                    surface = preserved_surface_for_tensor(tensor_name)
                    result["tensor_count"] += 1
                    if surface is None:
                        counts = result["non_preserved_dtype_counts"]
                        counts[dtype] = int(counts.get(dtype, 0)) + 1
                        if len(result["non_preserved_samples"]) < 20:
                            result["non_preserved_samples"].append(
                                {
                                    "name": tensor_name,
                                    "dtype": dtype,
                                    "shape": tensor_slice.get_shape(),
                                    "shard": shard_path.name,
                                }
                            )
                        continue
                    result["preserved_tensor_count"] += 1
                    counts = result["preserved_dtype_counts"]
                    counts[dtype] = int(counts.get(dtype, 0)) + 1
                    if len(result["preserved_samples"]) < 20:
                        result["preserved_samples"].append(
                            {
                                "name": tensor_name,
                                "surface": surface,
                                "dtype": dtype,
                                "shape": tensor_slice.get_shape(),
                                "shard": shard_path.name,
                            }
                        )
                    if dtype not in PRESERVED_DTYPES:
                        result["errors"].append(
                            f"preserved tensor {tensor_name} has dtype {dtype}, expected BF16"
                        )
        except Exception as exc:
            result["errors"].append(f"{shard_path.name}: {exc}")

    if result["preserved_tensor_count"] == 0:
        result["errors"].append(
            "no preserved-surface tensors found for dtype inspection"
        )
    # WR-02 (was 03-03 BLOCKER 4 / QUANT-04): prove the text stack received FP4
    # quantization with PACKED EVIDENCE, not existence-only. The prior check only
    # asserted a non-preserved tensor exists — a BF16 passthrough mislabeled
    # non-preserved would slip through. Reuse kleinpanic.nvfp4_verify's
    # FP4 packed-evidence scan (weight_packed/weight_scale) so this fails closed
    # on BF16 passthrough. anti-rewrite: do NOT re-implement the header scan.
    if int(result["tensor_count"]) > 0:
        fp4_report = verify_fp4_text_stack_evidence(output_dir)
        result["fp4_evidence"] = fp4_report["fp4_evidence"]
        result["errors"].extend(fp4_report["blockers"])
    result["ok"] = not result["errors"]
    return result


def verify_fp4_text_stack_evidence(output_dir: Path) -> dict[str, Any]:
    """FP4 packed-evidence proof for the text stack, reusing nvfp4_verify.

    Returns ``{"ok": bool, "blockers": list[str], "fp4_evidence": {...}}``. Fails
    closed (ok=False) when the non-preserved text-stack carries no
    weight_packed/weight_scale tensors (BF16 passthrough). Never raises.
    """
    from kleinpanic.nvfp4_verify import _verify_fp4_evidence

    out_dir = Path(output_dir)
    try:
        evidence, blockers = _verify_fp4_evidence(out_dir, sample_layers=4)
    except Exception as exc:  # noqa: BLE001 - proof must never crash the inspector.
        return {
            "ok": False,
            "blockers": [f"fp4: evidence scan failed: {exc}"],
            "fp4_evidence": {},
        }
    return {"ok": not blockers, "blockers": blockers, "fp4_evidence": evidence}


def preserved_surface_for_tensor(tensor_name: str) -> str | None:
    lowered = tensor_name.lower()
    for surface, fragments in PRESERVED_TENSOR_NAME_FRAGMENTS.items():
        if any(fragment in lowered for fragment in fragments):
            return surface
    return None


def inspect_nvfp4_output(
    output_dir: Path, *, plan: Mapping[str, Any]
) -> dict[str, Any]:
    summary = collect_output_summary(output_dir)
    config = optional_json_object(output_dir / "config.json")
    hf_quant_config = optional_json_object(output_dir / "hf_quant_config.json")
    quantization_config = config.get("quantization_config")
    if not valid_quantization_metadata(quantization_config):
        quantization_config = hf_quant_config if hf_quant_config else {}
    dtype_report = inspect_safetensor_dtypes(output_dir)
    recipe_path = output_dir / "recipe.yaml"
    recipe_text = (
        recipe_path.read_text(encoding="utf-8") if recipe_path.is_file() else ""
    )
    expected_recipe = recipe_yaml(plan)
    metadata_names = {
        path.name
        for path in output_dir.iterdir()
        if path.is_file() and path.name in METADATA_FILENAMES
    }
    ignore = [str(value) for value in plan["ignore"]]
    preservation_checks = {
        "vision_ignored": any("vision" in value for value in ignore),
        "audio_ignored": any("audio" in value for value in ignore),
        "lm_head_ignored": any(
            value == "lm_head" or "lm_head" in value for value in ignore
        ),
        "embed_ignored": any("embed" in value for value in ignore),
    }
    errors: list[str] = []
    if not summary["marker_exists"]:
        errors.append(f"missing {NVFP4_MARKER}")
    if summary["safetensor_shards"] == 0:
        errors.append("missing safetensors shards")
    if not (output_dir / "config.json").is_file():
        errors.append("missing config.json")
    if not (metadata_names & PROCESSOR_OR_TOKENIZER_METADATA):
        errors.append("missing processor/tokenizer metadata")
    if not summary["has_quantization_config"]:
        errors.append("missing quantization_config metadata")
    if dtype_report["ok"] is not True:
        errors.extend(str(error) for error in dtype_report["errors"])
    else:
        mismatched = mismatched_fused_scales(output_dir)
        if mismatched:
            errors.append(
                f"{len(mismatched)} fused layers have different global scales: "
                + ", ".join(mismatched[:3])
            )
    if not summary["has_recipe_yaml"]:
        errors.append("missing recipe.yaml")
    elif recipe_text.split() != expected_recipe.split():
        # llm-compressor wraps long lists; line breaks carry no meaning.
        errors.append("recipe.yaml does not match locked NVFP4 recipe")
    failed_preservation = [key for key, ok in preservation_checks.items() if not ok]
    if failed_preservation:
        errors.append(f"missing ignore coverage: {', '.join(failed_preservation)}")
    return {
        "ok": not errors,
        "checked_at": utc_now(),
        "errors": errors,
        "output_dir": str(output_dir),
        "summary": summary,
        "recipe_matches_plan": recipe_text == expected_recipe,
        "recipe_sha256": hashlib.sha256(recipe_text.encode("utf-8")).hexdigest()
        if recipe_text
        else None,
        "expected_recipe_sha256": plan.get("recipe_yaml_sha256"),
        "quantization_config_present": summary["has_quantization_config"],
        "quantization_config_keys": sorted(quantization_config)
        if isinstance(quantization_config, Mapping)
        else [],
        "text_stack_quantized_evidence": {
            "targets": plan.get("targets"),
            "scheme": plan.get("scheme"),
            "config_has_quantization_config": summary["has_quantization_config"],
            "non_preserved_dtype_counts": dtype_report["non_preserved_dtype_counts"],
        },
        "preservation_checks": preservation_checks,
        "safetensor_dtype_report": dtype_report,
        "metadata_files": sorted(metadata_names),
    }


def portable_ignore_list(output_dir: Path, ignore: Sequence[str]) -> bool:
    """Keep the recipe's patterns in config.json beside the expanded names.

    llm-compressor writes Transformers module names. The 12B stores its vision
    input under another name, so vLLM treated that BF16 layer as quantized and
    refused to load the checkpoint. Patterns match under either name.
    """
    path = output_dir / "config.json"
    config = optional_json_object(path)
    section = config.get("quantization_config")
    if not isinstance(section, dict) or not isinstance(section.get("ignore"), list):
        return False
    missing = [p for p in ignore if p.startswith("re:") and p not in section["ignore"]]
    if missing:
        section["ignore"] = [*section["ignore"], *missing]
        path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    return bool(missing)


_FUSED = re.compile(
    r"(?P<owner>.+)\.(?:(?P<qkv>[qkv]_proj)|(?:gate|up)_proj)\.weight_global_scale"
)


def mismatched_fused_scales(output_dir: Path) -> list[str]:
    """Modules whose fused parts carry different NVFP4 global scales.

    vLLM keeps a single global scale per fused layer, so a difference here means
    the served weights are not the weights that were quantized.
    """
    from safetensors import safe_open

    scales: dict[str, set[float]] = {}
    for path in sorted(output_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            for name in shard.keys():
                if match := _FUSED.fullmatch(name):
                    group = "qkv" if match["qkv"] else "gate_up"
                    key = f"{match['owner']}:{group}"
                    values = shard.get_tensor(name).reshape(-1).tolist()
                    scales.setdefault(key, set()).update(values)
    return sorted(key for key, values in scales.items() if len(values) > 1)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


LLM_COMPRESSOR_DRIVER = r"""
import json
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoProcessor, __MODEL_CLASS__

plan = json.loads(__PLAN_JSON__)
model = __MODEL_CLASS__.from_pretrained(
    plan["input_dir"],
    dtype="auto",
    device_map="auto",
    trust_remote_code=plan["trust_remote_code"],
)
processor = AutoProcessor.from_pretrained(plan["input_dir"], trust_remote_code=plan["trust_remote_code"])
# vLLM fuses q/k/v and keeps one global scale. Gemma 4 full-attention layers that
# reuse k as v have no v_proj, and llm-compressor only aligns complete q/k/v sets,
# so q and k would be saved with different scales and one would load wrongly.
import torch
import llmcompressor.modifiers.quantization.quantization.base as _modifier
from compressed_tensors.offload import align_modules, update_offload_parameter
_align_complete_sets = _modifier.update_fused_layer_weight_global_scales


def _align_all_sets(module):
    _align_complete_sets(module)
    pair = [getattr(module, name, None) for name in ("q_proj", "k_proj")]
    if getattr(module, "v_proj", None) is not None or None in pair:
        return
    if not all(hasattr(layer, "weight_global_scale") for layer in pair):
        return
    with align_modules(pair):
        scale = torch.min(
            torch.cat([layer.weight_global_scale.data.reshape(-1) for layer in pair])
        ).reshape([1])
        for layer in pair:
            update_offload_parameter(layer, "weight_global_scale", scale)


_modifier.update_fused_layer_weight_global_scales = _align_all_sets


# The 26B packs its experts; llm-compressor copies each one out permanently but
# keeps the packed tensors too, which needs twice the memory. Drop them at once.
try:
    from llmcompressor.modeling.gemma4 import SequentialGemma4TextExperts as _Experts
except ImportError:
    _Experts = None
if _Experts is not None:
    _unpack = _Experts.__init__

    def _unpack_then_free(self, original, *args, **kwargs):
        _unpack(self, original, *args, **kwargs)
        for packed in (original.gate_up_proj, original.down_proj):
            packed.data = torch.empty(0, dtype=packed.dtype, device=packed.device)

    _Experts.__init__ = _unpack_then_free
# Weight-only RTN observes weights directly; no activation calibration.
groups = {"targets": "Linear", "scheme": "NVFP4A16", "weight_observer": plan["weight_observer"]}
if plan["weight_observer"] == "imatrix_mse":
    # Run ordinary chats (never test questions) and record how strongly each
    # input is used. The observer then weighs rounding error by that.
    from compressed_tensors.quantization import preset_name_to_scheme
    from datasets import load_dataset

    chats = load_dataset(
        "HuggingFaceH4/ultrachat_200k",
        split=f"test_sft[:{plan['num_calibration_samples']}]",
        revision="8049631c405ae6576f93f445c6b8166f76f5505a",
    )
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and "language_model" in name
    }
    seen = {}

    def _watch(name):
        def hook(_, args):
            x = args[0].detach().float().flatten(0, -2)
            total, count = seen.get(name, (0, 0))
            seen[name] = (total + x.pow(2).sum(0).double(), count + len(x))

        return hook

    hooks = [m.register_forward_pre_hook(_watch(n)) for n, m in layers.items()]
    tokenizer = getattr(processor, "tokenizer", processor)
    with torch.inference_mode():
        for chat in chats:
            ids = tokenizer.apply_chat_template(chat["messages"], return_dict=True, return_tensors="pt")
            ids = ids["input_ids"][:, : plan["max_seq_length"]].to(model.device)
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    for hook in hooks:
        hook.remove()
    used = 0
    for name, (total, count) in seen.items():
        if count >= 1024 and torch.isfinite(total).all() and total.sum() > 0:
            layers[name]._imatrix_importance = (total / count).float().clone()
            used += 1
    print(f"importance measured for {used} of {len(layers)} layers", flush=True)
    assert used > len(layers) // 2
    scheme = preset_name_to_scheme("NVFP4A16", ["Linear"])
    scheme.weights.observer = "imatrix_mse"
    scheme.weights.observer_kwargs = {"norm": 2.4, "maxshrink": 0.5, "grid": 50, "patience": 10}
    groups = {"config_groups": {"group_0": scheme}}
if plan["weight_observer"] == "gptq":
    from compressed_tensors.utils import match_named_modules
    from datasets import load_dataset
    from kleinpanic import nvfp4_gptq
    from llmcompressor.observers import Observer

    chats = load_dataset(
        "HuggingFaceH4/ultrachat_200k",
        split=f"test_sft[:{plan['num_calibration_samples']}]",
        revision="8049631c405ae6576f93f445c6b8166f76f5505a",
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    batches = [
        tokenizer.apply_chat_template(chat["messages"], return_dict=True, return_tensors="pt")["input_ids"][:, : plan["max_seq_length"]].to(model.device)
        for chat in chats
    ]
    layers = dict(match_named_modules(model, ["Linear"], plan["ignore"]))
    nvfp4_gptq.apply(model, layers, batches, memory=0.75 * (torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 4e9))
    torch.cuda.empty_cache()

    @Observer.register("gptq")
    class _Chosen(Observer):
        # The weights already sit on the grid; hand back the scales that made it.
        def get_min_max(self, observed):
            scales, shared = self.module()._nvfp4_scales
            edge = nvfp4_gptq.LARGEST * scales / shared
            return -edge, edge

        def get_global_min_max(self, observed):
            edge = nvfp4_gptq.LARGEST * nvfp4_gptq.SCALE_MAX / self.module()._nvfp4_scales[1]
            edge = torch.tensor([edge], device=observed.device)
            return -edge, edge

recipe = QuantizationModifier(
    ignore=plan["ignore"],
    bypass_divisibility_checks=plan["bypass_divisibility_checks"],
    **groups,
)
oneshot(
    model=model,
    recipe=recipe,
    processor=processor,
)
for layer in model.modules():
    if hasattr(layer, "_imatrix_importance"):
        del layer._imatrix_importance
    if hasattr(layer, "_nvfp4_scales"):
        want = layer._nvfp4_scales[0]
        assert torch.equal(layer.weight_scale.float().reshape(want.shape), want), "scales changed"
        del layer._nvfp4_scales
model.save_pretrained(plan["output_dir"], save_compressed=True)
processor.save_pretrained(plan["output_dir"])
"""


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
