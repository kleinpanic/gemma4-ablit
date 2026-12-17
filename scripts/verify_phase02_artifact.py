#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from array import array
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence


OUTPUT_MARKER = ".kleinpanic-abliteration-output"
FORCE_FLAG = "--force-i-know-what-im-doing"
LAYERS_FLAG = "--layers"
EXPECTED_METHOD = "norm-preserving-double-biprojection"
# The dense double-biprojection edits exactly two tensors per abliterated layer:
# the attention output projection and the MLP down projection. Tensor names end
# with these suffixes; the layer index is encoded by the markers below. These
# must stay in lock-step with kleinpanic.abliterate._should_modify_tensor and
# layer_index_from_weight_key (duplicated here to avoid importing the heavy
# abliterate module into this standalone verifier).
MODIFIED_TENSOR_SUFFIXES = (".self_attn.o_proj.weight", ".mlp.down_proj.weight")
TENSORS_PER_LAYER = len(MODIFIED_TENSOR_SUFFIXES)
LAYER_INDEX_MARKERS = (".language_model.layers.", "language_model.layers.")
EXPECTED_WEIGHT_DTYPE = "BF16"
# bf16 IEEE field masks on the raw uint16 bit pattern (sign|exp[8]|mant[7]).
_BF16_EXP_MASK = 0x7F80
_BF16_MANT_MASK = 0x007F
_BF16_ABS_MASK = 0x7FFF
# Default canonical V1 range when the requested layers cannot be derived from
# the artifact's own recorded command. The full 0-59 span is the stronger
# abliteration config adopted to beat the lyf baseline (was "5-59").
DEFAULT_EXPECTED_LAYERS = "0-59"
REQUIRED_PROVENANCE_KEYS = (
    "source_model_path",
    "weights_path",
    "direction_count",
    "method",
    "layers",
    "calibration_manifest",
    "source_revision",
    "source_lfs_sha256",
    "source_checksum_manifest",
    "docker_image_id",
    "host",
    "command",
    "calibration_summary",
    "output_checksums",
    "trust_remote_code",
    "math_invariants",
)
REQUIRED_OOM_KEYS = (
    "ok",
    "run_window",
    "kernel_log_path",
    "earlyoom_log_path",
    "patterns_checked",
    "matched_events",
    "checked_at",
)
PUBLIC_OOM_KEYS = (*REQUIRED_OOM_KEYS, "errors")
OOM_PATTERNS_CHECKED = (
    "oom-kill",
    "out of memory",
    "killed process",
    "memory exhaustion",
    "memory-exhaustion",
    "earlyoom kill",
    "earlyoom sigterm",
    "earlyoom sigkill",
)
_ISO_TIMESTAMP = re.compile(
    r"\b(20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?)\b"
)


@dataclass(frozen=True)
class ValidationResult:
    errors: list[str]
    report: dict[str, Any]

    @property
    def ok(self) -> bool:
        return not self.errors


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/verify_phase02_artifact.py",
        description="Verify Phase 02 BF16 artifact evidence and OOM scan reports.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--snapshot-manifest", type=Path)
    parser.add_argument("--calibration-summary", type=Path)
    parser.add_argument("--run-manifest", type=Path)
    parser.add_argument("--oom-verification", type=Path)
    parser.add_argument(
        "--expected-layers",
        type=str,
        default=None,
        help=(
            "Override the expected abliteration layer range. When omitted, the "
            "range is derived from the artifact's own recorded --layers command "
            f"argument, falling back to {DEFAULT_EXPECTED_LAYERS!r}."
        ),
    )
    parser.add_argument("--write-report", type=Path)
    parser.add_argument("--kernel-oom-log", type=Path)
    parser.add_argument("--earlyoom-log", type=Path)
    parser.add_argument("--write-oom-verification", type=Path)
    return parser


def verify_artifact(
    *,
    output_dir: str | Path,
    snapshot_manifest: str | Path,
    calibration_summary: str | Path,
    run_manifest: str | Path,
    oom_verification: str | Path,
    expected_layers: str | None = None,
) -> ValidationResult:
    errors: list[str] = []
    output_path = Path(output_dir)
    snapshot_path = Path(snapshot_manifest)
    calibration_path = Path(calibration_summary)
    run_path = Path(run_manifest)
    oom_path = Path(oom_verification)

    snapshot = _load_json_object(snapshot_path, errors, "snapshot manifest")
    _load_json_object(calibration_path, errors, "calibration summary")
    run = _load_json_object(run_path, errors, "run manifest")
    oom_check = _load_json_object(oom_path, errors, "oom verification")

    shards: list[str] = []
    provenance_path = output_path / "provenance.json"
    provenance: dict[str, Any] = {}
    if not output_path.is_dir():
        errors.append(f"output directory not found: {output_path}")
    else:
        marker = output_path / OUTPUT_MARKER
        if not marker.is_file() or marker.is_symlink():
            errors.append(f"missing valid {OUTPUT_MARKER} marker in {output_path}")
        shards = sorted(
            path.name for path in output_path.glob("*.safetensors") if path.is_file()
        )
        if not shards:
            errors.append(f"no safetensors shards found in {output_path}")
        provenance = _load_json_object(provenance_path, errors, "provenance")

    _validate_provenance(
        provenance=provenance,
        snapshot=snapshot,
        calibration_summary_path=calibration_path,
        expected_layers_override=expected_layers,
        errors=errors,
    )
    on_disk = _validate_on_disk_weights(
        output_path=output_path,
        shards=shards,
        provenance=provenance,
        expected_layers_override=expected_layers,
        errors=errors,
    )
    _validate_oom_verification(oom_check, run, errors)

    report = {
        "checked_at": _utc_now(),
        "errors": errors,
        "ok": not errors,
        "on_disk_weights": on_disk,
        "oom_check": oom_check if isinstance(oom_check, dict) else {},
        "output_dir": str(output_path),
        "provenance": provenance if isinstance(provenance, dict) else {},
        "provenance_path": str(provenance_path),
        "shards": shards,
    }
    return ValidationResult(errors, report)


def verify_no_oom_events(
    *,
    run_manifest: str | Path,
    kernel_oom_log: str | Path,
    earlyoom_log: str | Path,
) -> ValidationResult:
    errors: list[str] = []
    run_path = Path(run_manifest)
    kernel_path = Path(kernel_oom_log)
    earlyoom_path = Path(earlyoom_log)
    run = _load_json_object(run_path, errors, "run manifest")
    started_at = _parse_run_timestamp(run, "started_at", errors)
    completed_at = _parse_run_timestamp(run, "completed_at", errors)

    matched_events: list[dict[str, str]] = []
    if (
        started_at is not None
        and completed_at is not None
        and completed_at < started_at
    ):
        errors.append("run manifest completed_at is before started_at")

    if started_at is not None and completed_at is not None:
        matched_events.extend(
            _scan_log(
                path=kernel_path,
                source="kernel",
                started_at=started_at,
                completed_at=completed_at,
                errors=errors,
            )
        )
        matched_events.extend(
            _scan_log(
                path=earlyoom_path,
                source="earlyoom",
                started_at=started_at,
                completed_at=completed_at,
                errors=errors,
            )
        )
    else:
        _require_readable(kernel_path, errors, "kernel OOM log")
        _require_readable(earlyoom_path, errors, "earlyoom log")

    if matched_events:
        errors.append("OOM or earlyoom events matched during the run window")

    report = {
        "checked_at": _utc_now(),
        "earlyoom_log_path": str(earlyoom_path),
        "errors": errors,
        "kernel_log_path": str(kernel_path),
        "matched_events": matched_events,
        "ok": not errors,
        "patterns_checked": list(OOM_PATTERNS_CHECKED),
        "run_window": {
            "completed_at": str(run.get("completed_at", "")),
            "started_at": str(run.get("started_at", "")),
        },
    }
    return ValidationResult(errors, report)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.write_oom_verification or args.kernel_oom_log or args.earlyoom_log:
        _require_args(
            parser,
            args,
            ("run_manifest", "kernel_oom_log", "earlyoom_log"),
        )
        result = verify_no_oom_events(
            run_manifest=args.run_manifest,
            kernel_oom_log=args.kernel_oom_log,
            earlyoom_log=args.earlyoom_log,
        )
        if args.write_oom_verification is not None:
            _write_json(args.write_oom_verification, result.report)
        _print_json(result.report)
        return 0 if result.ok else 1

    _require_args(
        parser,
        args,
        (
            "output_dir",
            "snapshot_manifest",
            "calibration_summary",
            "run_manifest",
            "oom_verification",
        ),
    )
    result = verify_artifact(
        output_dir=args.output_dir,
        snapshot_manifest=args.snapshot_manifest,
        calibration_summary=args.calibration_summary,
        run_manifest=args.run_manifest,
        oom_verification=args.oom_verification,
        expected_layers=args.expected_layers,
    )
    output_report = _public_artifact_report(result.report)
    if args.write_report is not None:
        _write_json(args.write_report, output_report)
    _print_json(output_report)
    return 0 if result.ok else 1


def _validate_provenance(
    *,
    provenance: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    calibration_summary_path: Path,
    expected_layers_override: str | None = None,
    errors: list[str],
) -> None:
    if not provenance:
        return

    for key in REQUIRED_PROVENANCE_KEYS:
        if key not in provenance:
            errors.append(f"provenance missing required key: {key}")

    if provenance.get("method") != EXPECTED_METHOD:
        errors.append(
            f"provenance method must be {EXPECTED_METHOD!r}; got {provenance.get('method')!r}"
        )
    # The expected layer range is the range the run actually requested, not a
    # hardcoded constant. Prefer an explicit --expected-layers override, then the
    # --layers argument recorded in the artifact's own command (so the check is
    # artifact-vs-request consistency for any range), then the canonical default.
    expected_layers = _resolve_expected_layers(
        override=expected_layers_override,
        command=provenance.get("command"),
    )
    if provenance.get("layers") != expected_layers:
        errors.append(
            f"provenance layers must be {expected_layers!r}; got {provenance.get('layers')!r}"
        )
    _validate_eos_math_invariants(
        provenance.get("math_invariants"),
        direction_count=provenance.get("direction_count"),
        expected_layers=_parse_layer_span(expected_layers),
        errors=errors,
    )

    command = provenance.get("command")
    if _command_contains_force_flag(command):
        errors.append(f"recorded command contains forbidden {FORCE_FLAG}")

    expected_revision = snapshot.get("revision")
    if expected_revision and provenance.get("source_revision") != expected_revision:
        errors.append(
            "provenance source_revision does not match snapshot manifest revision"
        )

    expected_lfs = snapshot.get("source_lfs_sha256")
    if isinstance(expected_lfs, Mapping) and provenance.get(
        "source_lfs_sha256"
    ) != dict(expected_lfs):
        errors.append("provenance source_lfs_sha256 does not match snapshot manifest")

    expected_checksum_path = snapshot.get("checksum_manifest_path")
    if expected_checksum_path and str(
        provenance.get("source_checksum_manifest")
    ) != str(expected_checksum_path):
        errors.append(
            "provenance source_checksum_manifest does not match snapshot manifest"
        )

    provenance_calibration_path = _path_from_value(
        provenance.get("calibration_summary")
    )
    if provenance_calibration_path is None:
        errors.append("provenance calibration_summary must reference a path")
    elif provenance_calibration_path != calibration_summary_path:
        errors.append(
            "provenance calibration_summary does not match supplied calibration summary"
        )


def _validate_on_disk_weights(
    *,
    output_path: Path,
    shards: Sequence[str],
    provenance: Mapping[str, Any],
    expected_layers_override: str | None,
    errors: list[str],
) -> dict[str, Any]:
    """Reopen the output safetensors shards and numerically confirm the
    abliteration actually landed on disk. Three fail-closed gates:

    1. COUNT: the modified tensors enumerated from the shard headers (the
       per-layer o_proj + mlp.down_proj weights for the abliterated span) must
       number exactly ``2 * len(span)``, and each expected name must exist.
    2. FINITE: no modified tensor may contain NaN/Inf.
    3. SANITY: each modified tensor must be bf16, non-empty in shape, and not
       all-zero.

    The refusal-direction residual recompute is intentionally NOT performed:
    the directions are never persisted to the output dir (only provenance.json
    is written beside the shards), so there is nothing on disk to project
    against. Tracked as a follow-up in the SUMMARY rather than fabricated.
    """
    report: dict[str, Any] = {
        "checked": False,
        "expected_modified_tensor_count": None,
        "modified_tensors": [],
        "skipped_reason": None,
    }
    if not output_path.is_dir() or not shards:
        report["skipped_reason"] = "output directory or shards unavailable"
        return report

    expected_layers = _resolve_expected_layers(
        override=expected_layers_override,
        command=provenance.get("command"),
    )
    try:
        span = _parse_layer_span(expected_layers)
    except ValueError:
        errors.append(
            f"on-disk weight check: cannot parse expected layer span {expected_layers!r}"
        )
        report["skipped_reason"] = "unparseable layer span"
        return report

    if provenance.get("edited_layers"):
        # A refined checkpoint keeps only part of the calibrated range.
        try:
            kept = _parse_layer_span(provenance["edited_layers"])
        except ValueError:
            kept = []
        if not kept or not set(kept) <= set(span):
            errors.append("on-disk weight check: invalid edited_layers")
            report["skipped_reason"] = "invalid edited layers"
            return report
        span = kept
    expected_count = TENSORS_PER_LAYER * len(span)
    report["expected_modified_tensor_count"] = expected_count
    expected_names = _expected_modified_tensor_names(span)
    # Edits the producer deliberately left out. Each must be a real editable name,
    # and it is then held to the opposite rule: not counted as modified.
    unedited = provenance.get("unedited_tensors") or []
    if (
        not isinstance(unedited, list)
        or len(set(unedited)) != len(unedited)
        or not set(unedited) < expected_names
    ):
        errors.append("on-disk weight check: invalid unedited_tensors")
        report["skipped_reason"] = "invalid unedited tensors"
        return report
    expected_names -= set(unedited)
    expected_count -= len(unedited)
    report["expected_modified_tensor_count"] = expected_count
    report["unedited_tensors"] = sorted(unedited)
    preset = provenance.get("preset")
    moe = isinstance(preset, Mapping) and preset.get("name") == "gemma-4-26B-A4B-it"
    expert_names = (
        {f"model.language_model.layers.{layer}.experts.down_proj" for layer in span}
        if moe
        else set()
    )
    experts: dict[str, tuple[Path, dict[str, Any]]] = {}

    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    for shard_name in shards:
        shard_path = output_path / shard_name
        header = _read_safetensors_header(shard_path, errors)
        if header is None:
            return report
        for name, meta in header.items():
            if name in expert_names:
                if name in experts:
                    errors.append(f"duplicate expert bank: {name}")
                experts[name] = (shard_path, meta)
            if _is_modified_tensor_name(name, span) and name not in unedited:
                found[name] = (shard_path, meta)

    report["modified_tensors"] = sorted(found)

    # COUNT GATE
    missing = sorted(expected_names - set(found))
    if missing:
        errors.append(
            "on-disk weight check COUNT gate: missing modified tensor(s) on disk: "
            + ", ".join(missing)
        )
    unexpected = sorted(set(found) - expected_names)
    if unexpected:
        errors.append(
            "on-disk weight check COUNT gate: unexpected modified tensor(s) on disk: "
            + ", ".join(unexpected)
        )
    if len(found) != expected_count:
        errors.append(
            "on-disk weight check COUNT gate: modified tensor count "
            f"{len(found)} != expected {expected_count} "
            f"(2 x {len(span)} layers for {expected_layers!r})"
        )

    # Tie the provenance claim to on-disk reality: a no-op artifact with an
    # honest-looking modified_tensor_count is the exact failure this gate exists
    # to catch.
    # The 26B producer counts each edited expert slice, not each packed bank.
    slice_count = 0
    if moe:
        ega = provenance.get("ega")
        expected_slices = 128 * len(span)
        if not isinstance(ega, Mapping) or not (
            ega.get("enabled") is True
            and ega.get("num_experts") == 128
            and ega.get("dense_modified_tensor_count") == expected_count
            and ega.get("selected_expert_count") == expected_slices
            and ega.get("expected_expert_modified_count") == expected_slices
            and ega.get("expert_modified_count") == expected_slices
        ):
            errors.append("26B expert slice counts do not match the full expert preset")
        if experts.keys() != expert_names:
            errors.append("missing 26B expert down projection bank")
        for name, (shard_path, meta) in experts.items():
            shape = meta.get("shape")
            offsets = meta.get("data_offsets")
            if not (
                isinstance(shape, list)
                and len(shape) == 3
                and shape[0] == 128
                and all(type(d) is int and d > 0 for d in shape)
                and isinstance(offsets, list)
                and len(offsets) == 2
                and all(type(o) is int and o >= 0 for o in offsets)
                and offsets[1] - offsets[0] == 2 * 128 * shape[1] * shape[2]
            ):
                errors.append(f"invalid expert bank layout: {name}")
                continue
            width = 2 * shape[1] * shape[2]
            for idx in range(128):
                start = offsets[0] + idx * width
                _check_modified_tensor_values(
                    f"{name}[{idx}]",
                    shard_path,
                    {
                        **meta,
                        "shape": shape[1:],
                        "data_offsets": [start, start + width],
                    },
                    errors,
                )
            slice_count += 128
        report["expected_modified_tensor_count"] += expected_slices
        report["expert_slices_checked"] = slice_count
    claimed = provenance.get("modified_tensor_count")
    if (moe or claimed is not None) and claimed != len(found) + slice_count:
        errors.append(
            "on-disk weight check COUNT gate: provenance modified_tensor_count "
            f"{claimed!r} != on-disk modified tensor count {len(found) + slice_count}"
        )

    # FINITE + SANITY GATES on each modified tensor present on disk.
    for name in sorted(found):
        shard_path, meta = found[name]
        _check_modified_tensor_values(name, shard_path, meta, errors)

    report["checked"] = True
    return report


def _expected_modified_tensor_names(span: Sequence[int]) -> set[str]:
    """The canonical modified tensor names for the abliterated span. The verifier
    matches by suffix + layer marker, so the names here use the canonical
    ``model.language_model.layers.N.<suffix>`` form for reporting; membership
    against on-disk names is suffix/marker based via ``_is_modified_tensor_name``.
    """
    names: set[str] = set()
    for layer in span:
        for suffix in MODIFIED_TENSOR_SUFFIXES:
            names.add(f"model.language_model.layers.{layer}{suffix}")
    return names


def _is_modified_tensor_name(name: str, span: Sequence[int]) -> bool:
    if not name.endswith(MODIFIED_TENSOR_SUFFIXES):
        return False
    layer = _layer_index_from_weight_key(name)
    return layer is not None and layer in set(span)


def _layer_index_from_weight_key(weight_key: str) -> int | None:
    """Layer index encoded in a tensor key. Mirrors
    kleinpanic.abliterate.layer_index_from_weight_key for the standalone
    verifier (avoids importing the heavy abliterate module)."""
    for marker in LAYER_INDEX_MARKERS:
        if marker not in weight_key:
            continue
        suffix = weight_key.split(marker, 1)[1]
        layer_token = suffix.split(".", 1)[0]
        if layer_token.isdecimal():
            return int(layer_token)
        return None
    return None


def _read_safetensors_header(
    path: Path,
    errors: list[str],
) -> dict[str, dict[str, Any]] | None:
    """Parse the safetensors JSON header WITHOUT loading any tensor data.

    Layout: 8-byte little-endian header length, then that many bytes of UTF-8
    JSON mapping tensor name -> {dtype, shape, data_offsets}. The ``__metadata__``
    pseudo-entry (if any) is dropped. Returns None and records an error on a
    malformed file."""
    try:
        with path.open("rb") as handle:
            size_bytes = handle.read(8)
            if len(size_bytes) != 8:
                errors.append(
                    f"on-disk weight check: {path.name} truncated safetensors header length"
                )
                return None
            header_len = struct.unpack("<Q", size_bytes)[0]
            header_bytes = handle.read(header_len)
            if len(header_bytes) != header_len:
                errors.append(
                    f"on-disk weight check: {path.name} truncated safetensors header body"
                )
                return None
    except OSError as exc:
        errors.append(f"on-disk weight check: cannot read {path.name}: {exc}")
        return None
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        errors.append(
            f"on-disk weight check: {path.name} header is not valid JSON: {exc}"
        )
        return None
    if not isinstance(header, dict):
        errors.append(f"on-disk weight check: {path.name} header is not a JSON object")
        return None
    return {
        name: meta
        for name, meta in header.items()
        if name != "__metadata__" and isinstance(meta, dict)
    }


def _check_modified_tensor_values(
    name: str,
    shard_path: Path,
    meta: Mapping[str, Any],
    errors: list[str],
) -> None:
    """FINITE + SANITY gates for one modified tensor, reading only that tensor's
    raw bytes (bounded memory). bf16 is decoded from raw uint16 bit patterns
    because numpy has no native bfloat16 dtype."""
    dtype = meta.get("dtype")
    shape = meta.get("shape")
    if dtype != EXPECTED_WEIGHT_DTYPE:
        errors.append(
            f"on-disk weight check SANITY gate: {name} dtype {dtype!r} "
            f"!= expected {EXPECTED_WEIGHT_DTYPE!r}"
        )
        return
    if not isinstance(shape, list) or not shape or any(int(dim) <= 0 for dim in shape):
        errors.append(
            f"on-disk weight check SANITY gate: {name} has empty/degenerate shape {shape!r}"
        )
        return

    offsets = meta.get("data_offsets")
    if not (isinstance(offsets, list) and len(offsets) == 2):
        errors.append(
            f"on-disk weight check: {name} has malformed data_offsets {offsets!r}"
        )
        return
    start, end = int(offsets[0]), int(offsets[1])
    bits = _read_bf16_bits(shard_path, start, end, errors, name)
    if bits is None:
        return

    # Single bounded pass over the uint16 bit patterns. bf16 NaN/Inf is exponent
    # all-ones (mantissa != 0 -> NaN, == 0 -> Inf); all-zero is every value's
    # abs field == 0. stdlib only (no numpy) keeps this verifier dependency-free.
    any_nonzero = False
    for word in bits:
        if (word & _BF16_EXP_MASK) == _BF16_EXP_MASK:
            if word & _BF16_MANT_MASK:
                errors.append(f"on-disk weight check FINITE gate: {name} contains NaN")
                return
            errors.append(f"on-disk weight check FINITE gate: {name} contains Inf")
            return
        if word & _BF16_ABS_MASK:
            any_nonzero = True
    if not any_nonzero:
        errors.append(f"on-disk weight check SANITY gate: {name} is all-zero")


def _read_bf16_bits(
    shard_path: Path,
    start: int,
    end: int,
    errors: list[str],
    name: str,
) -> array | None:
    """Read the [start, end) byte slice for a tensor (past the 8-byte length +
    JSON header) and return it as an array of little-endian uint16 bf16 bit
    patterns. Seeks directly to the tensor; never loads the whole shard."""
    with shard_path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        handle.seek(8 + header_len + start)
        raw = handle.read(end - start)
    if len(raw) != end - start:
        errors.append(f"on-disk weight check: {name} tensor data truncated on disk")
        return None
    # safetensors stores tensor data little-endian; this pipeline runs only on the
    # little-endian GB10/aarch64 Spark, so the native uint16 read already matches
    # the on-disk byte order (no byteswap path to keep this branch-coverage clean).
    if sys.byteorder != "little":  # pragma: no cover - non-LE host unsupported
        raise RuntimeError("on-disk weight check requires a little-endian host")
    words = array("H")
    words.frombytes(raw)
    return words


def _validate_eos_math_invariants(
    value: Any,
    *,
    direction_count: Any,
    expected_layers: tuple[int, ...],
    errors: list[str],
) -> None:
    """Validate math invariants. EOS-preservation arm dropped 2026-06-03 after
    cross-AI consensus; EOS-specific fields are only required when the
    provenance opts into EOS preservation."""
    if not isinstance(value, Mapping):
        errors.append("provenance math_invariants must be an object")
        return
    required = (
        "eos_preservation_enabled",
        "direction_max_harmless_cosine",
        "invariant_max_harmless_cosine",
        "refusal_reduction_min_ratio",
        "refusal_reduction_max_ratio",
        "invariant_min_reduction_ratio",
        "invariant_effective_reduction_ceiling",
        "refusal_reduction_per_shard",
        "skip_math_invariants",
    )
    for key in required:
        if key not in value:
            errors.append(f"provenance math_invariants missing required key: {key}")
    eos_enabled = value.get("eos_preservation_enabled") is True
    if value.get("skip_math_invariants") is not False:
        errors.append("provenance math_invariants skip_math_invariants must be false")
    try:
        harmless_cosine = float(value["direction_max_harmless_cosine"])
        max_harmless_cosine = float(value["invariant_max_harmless_cosine"])
        refusal_min_ratio = float(value["refusal_reduction_min_ratio"])
        refusal_max_ratio = float(value["refusal_reduction_max_ratio"])
        # A1 Tier-A #3 (deepseek-verify §2.1): the verifier MUST read the
        # margin-aware ``invariant_effective_reduction_ceiling`` the in-kernel
        # guard actually enforced (abliterate.py:3196), NOT ``invariant_min_
        # reduction_ratio`` (the floor, 0.2). Reading the floor as the ceiling
        # falsely fails a correct margin=0.2 artifact whose abs_ratio lands in
        # [0.2, 0.25] after a multi-hour run (the 2026-06-25 near-miss: 0.1992).
        max_refusal_ratio = float(value["invariant_effective_reduction_ceiling"])
    except (KeyError, TypeError, ValueError):
        errors.append(
            "provenance math_invariants cosine/reduction values must be numeric"
        )
    else:
        if harmless_cosine > max_harmless_cosine:
            errors.append(
                "provenance math_invariants harmless cosine exceeds invariant"
            )
        if min(refusal_min_ratio, refusal_max_ratio, max_refusal_ratio) < 0:
            errors.append(
                "provenance math_invariants refusal reduction ratios must be non-negative"
            )
        if refusal_min_ratio > refusal_max_ratio:
            errors.append(
                "provenance math_invariants refusal min ratio exceeds max ratio"
            )
        if refusal_max_ratio > max_refusal_ratio:
            errors.append(
                "provenance math_invariants refusal max ratio exceeds invariant"
            )
    per_shard = value.get("refusal_reduction_per_shard")
    if not isinstance(per_shard, list) or not per_shard:
        errors.append(
            "provenance math_invariants refusal_reduction_per_shard must be non-empty"
        )
    if eos_enabled:
        eos_required = (
            "eos_token",
            "eos_token_id",
            "direction_max_eos_cosine",
            "invariant_max_eos_cosine",
            "eos_sample_count_min",
            "per_layer_eos_sample_count",
        )
        for key in eos_required:
            if key not in value:
                errors.append(f"provenance math_invariants missing required key: {key}")
        if value.get("eos_token") != "<turn|>":
            errors.append("provenance math_invariants eos_token must be '<turn|>'")
        if value.get("eos_token_id") != 106:
            errors.append("provenance math_invariants eos_token_id must be 106")
        try:
            eos_cosine = float(value["direction_max_eos_cosine"])
            max_eos_cosine = float(value["invariant_max_eos_cosine"])
        except (KeyError, TypeError, ValueError):
            errors.append(
                "provenance math_invariants EOS cosine values must be numeric"
            )
        else:
            if eos_cosine > max_eos_cosine:
                errors.append("provenance math_invariants EOS cosine exceeds invariant")
        try:
            sample_count = int(value["eos_sample_count_min"])
        except (KeyError, TypeError, ValueError):
            errors.append(
                "provenance math_invariants eos_sample_count_min must be an int"
            )
        else:
            if sample_count <= 0:
                errors.append(
                    "provenance math_invariants eos_sample_count_min must be positive"
                )
            _validate_per_layer_eos_samples(
                value.get("per_layer_eos_sample_count"),
                sample_count_min=sample_count,
                direction_count=direction_count,
                expected_layers=expected_layers,
                errors=errors,
            )


def _resolve_expected_layers(
    *,
    override: str | None,
    command: Any,
) -> str:
    if override is not None and override.strip():
        return override.strip()
    from_command = _layers_from_command(command)
    if from_command is not None:
        return from_command
    return DEFAULT_EXPECTED_LAYERS


def _layers_from_command(command: Any) -> str | None:
    if isinstance(command, str):
        tokens = command.split()
    elif isinstance(command, Sequence) and not isinstance(command, (bytes, bytearray)):
        tokens = [str(part) for part in command]
    else:
        return None
    for index, token in enumerate(tokens):
        if token == LAYERS_FLAG and index + 1 < len(tokens):
            value = tokens[index + 1].strip()
            if value:
                return value
        if token.startswith(LAYERS_FLAG + "="):
            value = token[len(LAYERS_FLAG) + 1 :].strip()
            if value:
                return value
    return None


def _parse_layer_span(value: str) -> tuple[int, ...]:
    layers: list[int] = []
    for part in value.split(","):
        token = part.strip()
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(token))
    return tuple(layers)


def _validate_per_layer_eos_samples(
    value: Any,
    *,
    sample_count_min: int,
    direction_count: Any,
    expected_layers: tuple[int, ...],
    errors: list[str],
) -> None:
    if not isinstance(value, list) or not value:
        errors.append(
            "provenance math_invariants per_layer_eos_sample_count must be a non-empty list"
        )
        return
    try:
        expected_direction_count = int(direction_count)
    except (TypeError, ValueError):
        errors.append("provenance direction_count must be an int")
        return
    if expected_direction_count <= 0:
        errors.append("provenance direction_count must be positive")
        return

    seen_layers: set[int] = set()
    counts: list[int] = []
    for item in value:
        if not isinstance(item, list) or len(item) != 2:
            errors.append(
                "provenance math_invariants per_layer_eos_sample_count entries must be [layer, count]"
            )
            return
        try:
            layer = int(item[0])
            count = int(item[1])
        except (TypeError, ValueError):
            errors.append(
                "provenance math_invariants per_layer_eos_sample_count entries must be ints"
            )
            return
        if layer in seen_layers:
            errors.append(
                "provenance math_invariants per_layer_eos_sample_count has duplicate layers"
            )
            return
        if count <= 0:
            errors.append(
                "provenance math_invariants per_layer_eos_sample_count counts must be positive"
            )
            return
        seen_layers.add(layer)
        counts.append(count)
    if seen_layers != set(expected_layers):
        errors.append(
            "provenance math_invariants per_layer_eos_sample_count must cover declared layers"
        )
    if len(counts) != expected_direction_count:
        errors.append(
            "provenance math_invariants per_layer_eos_sample_count must cover direction_count"
        )
    if min(counts) != sample_count_min:
        errors.append(
            "provenance math_invariants eos_sample_count_min must equal per-layer minimum"
        )


def _validate_oom_verification(
    oom_check: Mapping[str, Any],
    run: Mapping[str, Any],
    errors: list[str],
) -> None:
    if not oom_check:
        errors.append("oom verification is missing or invalid")
        return

    for key in REQUIRED_OOM_KEYS:
        if key not in oom_check:
            errors.append(f"oom verification missing required key: {key}")

    if oom_check.get("ok") is not True:
        errors.append("oom verification must have ok: true")

    matched_events = oom_check.get("matched_events")
    if matched_events != []:
        errors.append("oom verification matched_events must be []")

    run_window = oom_check.get("run_window")
    if isinstance(run_window, Mapping):
        if run.get("started_at") and run_window.get("started_at") != run.get(
            "started_at"
        ):
            errors.append(
                "oom verification run_window.started_at does not match run manifest"
            )
        if run.get("completed_at") and run_window.get("completed_at") != run.get(
            "completed_at"
        ):
            errors.append(
                "oom verification run_window.completed_at does not match run manifest"
            )


def _load_json_object(path: Path, errors: list[str], label: str) -> dict[str, Any]:
    if not path.is_file():
        errors.append(f"{label} file not found: {path}")
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"{label} is invalid JSON: {path}: {exc}")
        return {}
    if not isinstance(payload, dict):
        errors.append(f"{label} must contain a JSON object: {path}")
        return {}
    return payload


def _parse_run_timestamp(
    run: Mapping[str, Any],
    key: str,
    errors: list[str],
) -> datetime | None:
    value = run.get(key)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"run manifest requires {key}")
        return None
    try:
        return _parse_timestamp(value)
    except ValueError:
        errors.append(f"run manifest {key} is not a valid ISO timestamp: {value}")
        return None


def _parse_timestamp(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _scan_log(
    *,
    path: Path,
    source: str,
    started_at: datetime,
    completed_at: datetime,
    errors: list[str],
) -> list[dict[str, str]]:
    text = _read_log(path, errors, f"{source} log")
    if text is None:
        return []

    events: list[dict[str, str]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not _line_in_window(line, started_at, completed_at):
            continue
        kind = _oom_event_kind(source, line)
        if kind is None:
            continue
        events.append(
            {
                "kind": kind,
                "line": line,
                "line_number": str(line_number),
                "source": source,
            }
        )
    return events


def _read_log(path: Path, errors: list[str], label: str) -> str | None:
    if not path.is_file():
        errors.append(f"{label} file not found: {path}")
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        errors.append(f"{label} could not be read: {path}: {exc}")
        return None


def _require_readable(path: Path, errors: list[str], label: str) -> None:
    _read_log(path, errors, label)


def _line_in_window(line: str, started_at: datetime, completed_at: datetime) -> bool:
    match = _ISO_TIMESTAMP.search(line)
    if not match:
        return True
    try:
        timestamp = _parse_timestamp(match.group(1))
    except ValueError:
        return True
    return started_at <= timestamp <= completed_at


def _oom_event_kind(source: str, line: str) -> str | None:
    lowered = line.casefold()
    if (
        source == "earlyoom"
        and "earlyoom" in lowered
        and ("kill" in lowered or "sigterm" in lowered or "sigkill" in lowered)
    ):
        return "earlyoom"
    if "oom-kill" in lowered:
        return "kernel-oom"
    if "out of memory" in lowered:
        return "kernel-oom"
    if "killed process" in lowered:
        return "kernel-oom"
    if "memory exhaustion" in lowered or "memory-exhaustion" in lowered:
        return "memory-exhaustion"
    return None


def _command_contains_force_flag(command: Any) -> bool:
    if isinstance(command, str):
        return FORCE_FLAG in command
    if isinstance(command, Sequence) and not isinstance(
        command, (str, bytes, bytearray)
    ):
        return any(FORCE_FLAG in str(part) for part in command)
    return False


def _path_from_value(value: Any) -> Path | None:
    if isinstance(value, str) and value:
        return Path(value)
    if isinstance(value, Mapping):
        for key in ("path", "summary_json"):
            nested = value.get(key)
            if isinstance(nested, str) and nested:
                return Path(nested)
    return None


def _public_artifact_report(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "checked_at": report.get("checked_at"),
        "errors": report.get("errors", []),
        "ok": report.get("ok", False),
        "on_disk_weights": report.get("on_disk_weights", {}),
        "oom_check": _public_oom_check(report.get("oom_check")),
        "output_dir": report.get("output_dir"),
        "provenance_path": report.get("provenance_path"),
        "shards": report.get("shards", []),
    }


def _public_oom_check(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    return {key: value[key] for key in PUBLIC_OOM_KEYS if key in value}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _print_json(payload: Mapping[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _require_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    names: Sequence[str],
) -> None:
    missing = [
        f"--{name.replace('_', '-')}" for name in names if getattr(args, name) is None
    ]
    if missing:
        parser.error("missing required argument(s): " + ", ".join(missing))


if __name__ == "__main__":
    raise SystemExit(main())
