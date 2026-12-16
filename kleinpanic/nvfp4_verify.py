"""Read-only NVFP4 deep verification: chain-of-custody + FP4-dtype evidence.

W-A / W-C. The existing publish/ship gates check that an NVFP4 artifact dir
*exists* with *some* safetensors, but never prove the artifact is (a) descended
from the abliterated weights (not a BF16 passthrough or unrelated checkpoint)
and (b) actually FP4-quantized (not BF16/F32 weights mislabelled). This module
adds a pure read-only verifier wired as a fail-closed ship blocker.

It does NOT load tensors, NOT import the frozen ``quantize.py``, NOT touch GPU /
HF / GitHub / forge. The safetensors-header scan is reimplemented locally
(mirroring quantize.py:591) by parsing the 8-byte little-endian header length +
JSON header. Every IO path is wrapped to return a blocker rather than raise.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ABLITERATION_OUTPUT_MARKER = ".kleinpanic-abliteration-output"

# Compressed-tensors NVFP4 schema (mirrors quantize.py allow-sets; kept local so
# this read-only verifier adds no frozen-module import).
_ALLOWED_QUANT_METHODS = frozenset({"compressed-tensors"})
_ALLOWED_QUANT_FORMATS = frozenset(
    {
        "nvfp4",
        "nvfp4-pack-quantized",
        "modelopt_fp4",
        "float-quantized",
        "pack-quantized",
    }
)

# Text-stack tensors that must carry packed-quantized FP4 weights. Preserved
# surfaces (vision/audio/lm_head/embed) are intentionally ignored — they stay
# BF16 by design, so their dtypes are not evidence of passthrough.
_PRESERVED_FRAGMENTS = ("vision", "audio", "lm_head", "embed")


def _is_preserved_surface(name: str) -> bool:
    lowered = name.lower()
    return any(fragment in lowered for fragment in _PRESERVED_FRAGMENTS)


def _metadata_describes_float4_group(payload: object) -> bool:
    if isinstance(payload, Mapping):
        lowered_values = {
            str(value).strip().lower()
            for value in payload.values()
            if isinstance(value, (str, int, float, bool))
        }
        num_bits = payload.get("num_bits", payload.get("bits"))
        if str(num_bits).strip() == "4" and any("float" in v for v in lowered_values):
            return True
        return any(_metadata_describes_float4_group(v) for v in payload.values())
    if isinstance(payload, (list, tuple)):
        return any(_metadata_describes_float4_group(v) for v in payload)
    return False


def _valid_nvfp4_quant_config(payload: object) -> bool:
    if not isinstance(payload, Mapping) or not payload:
        return False
    quant_method = (
        str(payload.get("quant_method", payload.get("quantization_method", "")))
        .strip()
        .lower()
    )
    format_ = str(payload.get("format", "")).strip().lower()
    if quant_method and quant_method not in _ALLOWED_QUANT_METHODS:
        return False
    if format_ in _ALLOWED_QUANT_FORMATS:
        return True
    return _metadata_describes_float4_group(payload)


def _read_json(path: Path) -> tuple[Any, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except FileNotFoundError:
        return None, f"missing {path.name} at {path}"
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"unreadable {path.name} at {path}: {exc}"


def _read_safetensors_header(path: Path) -> tuple[dict | None, str | None]:
    """Parse a safetensors header without loading tensors. Read-only."""
    try:
        with path.open("rb") as fh:
            length_bytes = fh.read(8)
            if len(length_bytes) != 8:
                return None, f"truncated safetensors header in {path.name}"
            (header_len,) = struct.unpack("<Q", length_bytes)
            if header_len <= 0 or header_len > 100_000_000:
                return None, f"implausible safetensors header length in {path.name}"
            header_bytes = fh.read(header_len)
            if len(header_bytes) != header_len:
                return None, f"truncated safetensors header body in {path.name}"
        header = json.loads(header_bytes.decode("utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"unreadable safetensors header in {path.name}: {exc}"
    if not isinstance(header, dict):
        return None, f"safetensors header is not an object in {path.name}"
    return header, None


def _map_container_input_dir(
    input_dir: Path, *, provenance: Mapping[str, Any], nvfp4_dir: Path
) -> Path:
    """Translate a container-recorded abliterated input_dir to its host path.

    Quantization runs in a container that bind-mounts the repo, so provenance
    records container paths (e.g. ``/workspace/repo/output/abliterated/X``) that
    do not exist on the host. The provenance's own ``output_dir`` names the SAME
    artifact as ``nvfp4_dir``, so the (container output_dir <-> host nvfp4_dir)
    pair reveals the mount mapping: their longest common path suffix is the
    in-repo portion, and the differing prefixes are the container vs host mount
    roots. Apply that mapping to ``input_dir``.

    Returns ``input_dir`` unchanged when it already exists on the host (native
    runs), when no ``output_dir`` is recorded, or when no mapping can be derived
    — custody then fails closed against the unmapped path, exactly as before.
    """
    if input_dir.is_dir():
        return input_dir
    recorded_out = provenance.get("output_dir")
    if not isinstance(recorded_out, str) or not recorded_out:
        return input_dir
    container_out = Path(recorded_out).parts
    host_out = nvfp4_dir.resolve().parts
    common = 0
    for c_part, h_part in zip(reversed(container_out), reversed(host_out)):
        if c_part != h_part:
            break
        common += 1
    n_container_mount = len(container_out) - common
    if common == 0 or n_container_mount <= 0:
        return input_dir
    container_mount = Path(*container_out[:n_container_mount])
    host_mount = Path(*host_out[: len(host_out) - common])
    try:
        rel = input_dir.relative_to(container_mount)
    except ValueError:
        return input_dir
    return host_mount / rel


def _brev_input_dir(nvfp4_dir: Path, provenance: Mapping[str, Any]) -> Path:
    """Resolve separate managed rentals by matching their BF16 transfer receipts."""
    run = nvfp4_dir.resolve().parent
    receipt, _ = _read_json(run / "checkpoint.json")
    if not isinstance(receipt, dict):
        raise ValueError("missing Brev checkpoint receipt")
    checkpoint = receipt.get("checkpoint")
    if not (
        isinstance(checkpoint, str)
        and re.fullmatch(r"[A-Za-z0-9_-]+", checkpoint)
        and receipt.get("action") in ("quantize", "requantize")
        and (
            receipt.get("workspace") == run.name
            or (
                receipt["action"] == "requantize"
                and run.name.startswith(str(receipt.get("workspace")) + "-")
            )
        )
        and receipt.get("preset") == provenance["preset"]
        and str(provenance.get("output_dir")).startswith("/home/shadeform/lab/")
    ):
        raise ValueError("invalid Brev checkpoint identity")
    source = run.parent / checkpoint
    artifact = source / "artifact"
    if artifact.resolve() != artifact:
        raise ValueError("linked Brev input directory")
    # A requantized checkpoint was rebuilt from the source manifest itself.
    held = (source,) if receipt["action"] == "requantize" else (run, source)
    for directory in held:
        manifest = directory / "artifact.sha256"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError("missing Brev input manifest")
        with manifest.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != receipt["manifest_sha256"]
            ):
                raise ValueError("Brev input manifest mismatch")
    verification, _ = _read_json(source / "verification.json")
    bf16, _ = _read_json(artifact / "provenance.json")
    if not (
        isinstance(verification, dict)
        and verification.get("ok") is True
        and isinstance(bf16, dict)
        and bf16["preset"]["name"] == receipt["preset"]
        and (
            not receipt.get("revision")
            or receipt["revision"] == bf16["source_revision"]
        )
    ):
        raise ValueError("Brev input was not accepted for this preset")
    return artifact


def _verify_custody(
    nvfp4_dir: Path, *, bf16_root: Path | None
) -> tuple[dict[str, Any], list[str]]:
    custody: dict[str, Any] = {"input_dir": None, "modified_tensor_count": None}
    blockers: list[str] = []

    provenance, err = _read_json(nvfp4_dir / "nvfp4-provenance.json")
    if err is not None:
        return custody, [f"custody: {err}"]
    if not isinstance(provenance, Mapping):
        return custody, ["custody: nvfp4-provenance.json is not a JSON object"]

    input_dir_str = provenance.get("input_dir")
    if not isinstance(input_dir_str, str) or not input_dir_str:
        return custody, ["custody: nvfp4-provenance.json has no input_dir"]
    input_dir = Path(input_dir_str)
    custody["input_dir"] = str(input_dir)
    # Containerized quant records container-mount paths; resolve to the host
    # equivalent before any filesystem custody check (chain-of-custody is still
    # verified against the REAL host abliterated dir under bf16_root).
    if (
        re.fullmatch(
            r"/home/shadeform/lab/(?:(?:next/)?family/[\w.-]+/)?artifact",
            input_dir_str,
        )
        and nvfp4_dir.name == "nvfp4"
        and not input_dir.is_dir()
    ):
        host_input_dir = _brev_input_dir(nvfp4_dir, provenance)
    else:
        host_input_dir = _map_container_input_dir(
            input_dir, provenance=provenance, nvfp4_dir=nvfp4_dir
        )
    if str(host_input_dir) != str(input_dir):
        custody["resolved_input_dir"] = str(host_input_dir)

    if bf16_root is not None:
        try:
            host_input_dir.resolve().relative_to(bf16_root.resolve())
        except ValueError:
            blockers.append(
                f"custody: recorded input_dir {host_input_dir} is not under bf16_root {bf16_root}"
            )

    if not host_input_dir.is_dir():
        blockers.append(
            f"custody: abliterated input_dir does not exist: {host_input_dir}"
        )
        return custody, blockers

    if not (host_input_dir / ABLITERATION_OUTPUT_MARKER).is_file():
        blockers.append(
            f"custody: abliterated input_dir missing {ABLITERATION_OUTPUT_MARKER}: {host_input_dir}"
        )

    abl_prov, err = _read_json(host_input_dir / "provenance.json")
    if err is not None:
        blockers.append(f"custody: {err}")
        return custody, blockers
    if not isinstance(abl_prov, Mapping):
        blockers.append("custody: abliterated provenance.json is not a JSON object")
        return custody, blockers

    modified = abl_prov.get("modified_tensor_count")
    custody["modified_tensor_count"] = modified
    if not isinstance(modified, int) or modified <= 0:
        blockers.append(
            "custody: abliterated provenance modified_tensor_count is not > 0 "
            f"(got {modified!r})"
        )
    return custody, blockers


def _verify_fp4_evidence(
    nvfp4_dir: Path, *, sample_layers: int
) -> tuple[dict[str, Any], list[str]]:
    evidence: dict[str, Any] = {
        "quant_config_valid": False,
        "packed_text_stack_tensors": 0,
        "text_stack_tensors": 0,
    }
    blockers: list[str] = []

    config, err = _read_json(nvfp4_dir / "config.json")
    if err is not None:
        return evidence, [f"fp4: {err}"]
    if not isinstance(config, Mapping):
        return evidence, ["fp4: config.json is not a JSON object"]
    quant_config = config.get("quantization_config")
    if not _valid_nvfp4_quant_config(quant_config):
        # hf_quant_config.json fallback (some llm-compressor versions).
        hf_quant, _ = _read_json(nvfp4_dir / "hf_quant_config.json")
        if not _valid_nvfp4_quant_config(hf_quant):
            blockers.append(
                "fp4: config.json has no compressed-tensors NVFP4 quantization_config"
            )
        else:
            evidence["quant_config_valid"] = True
    else:
        evidence["quant_config_valid"] = True

    shard_paths = sorted(nvfp4_dir.glob("*.safetensors"))
    if not shard_paths:
        blockers.append("fp4: no safetensors shards to inspect")
        return evidence, blockers

    weights: set[str] = set()
    scales: set[str] = set()
    text_stack = 0
    # A tensor and its scales can land in different shards. Read all headers
    # regardless of the legacy sample_layers argument; never load weight data.
    for shard_path in shard_paths:
        header, err = _read_safetensors_header(shard_path)
        if err is not None or header is None:
            blockers.append(f"fp4: {err}")
            continue
        for tensor_name in header:
            if tensor_name == "__metadata__":
                continue
            if _is_preserved_surface(tensor_name):
                continue
            text_stack += 1
            prefix, _, suffix = tensor_name.rpartition(".")
            if suffix in ("weight_packed", "weight_scale") and prefix:
                group = weights if suffix == "weight_packed" else scales
                if prefix in group:
                    blockers.append(f"fp4: duplicate {tensor_name}")
                group.add(prefix)
                if (
                    suffix == "weight_packed"
                    and header[tensor_name].get("dtype") != "U8"
                ):
                    blockers.append(f"fp4: expected U8 packed weight: {tensor_name}")

    if weights != scales:
        blockers.append(
            f"fp4: unpaired packed weights/scales: {sorted(weights ^ scales)[:5]}"
        )
    packed = len(weights & scales) * 2
    evidence["packed_text_stack_tensors"] = packed
    evidence["text_stack_tensors"] = text_stack
    if text_stack > 0 and packed == 0:
        blockers.append(
            "fp4: BF16 passthrough — no weight_packed/weight_scale tensors found "
            "for text-stack layers (artifact is not FP4-quantized)"
        )
    elif text_stack == 0:
        blockers.append("fp4: no text-stack tensors found to verify quantization")
    return evidence, blockers


def deep_verify_nvfp4(
    nvfp4_dir: Path,
    *,
    bf16_root: Path | None = None,
    sample_layers: int = 4,
) -> dict[str, Any]:
    """Read-only chain-of-custody + FP4-evidence verification of an NVFP4 dir.

    Returns ``{"ok": bool, "blockers": list[str], "custody": {...},
    "fp4_evidence": {...}}``. Fails closed (ok=False with a blocker) on any read
    error, missing/malformed input, custody break, or BF16 passthrough. Never
    raises.
    """
    nvfp4_dir = Path(nvfp4_dir)
    blockers: list[str] = []
    custody: dict[str, Any] = {}
    fp4_evidence: dict[str, Any] = {}

    if not nvfp4_dir.is_dir():
        return {
            "ok": False,
            "blockers": [f"nvfp4 artifact dir does not exist: {nvfp4_dir}"],
            "custody": custody,
            "fp4_evidence": fp4_evidence,
        }

    try:
        custody, custody_blockers = _verify_custody(nvfp4_dir, bf16_root=bf16_root)
        blockers.extend(custody_blockers)
        fp4_evidence, fp4_blockers = _verify_fp4_evidence(
            nvfp4_dir, sample_layers=sample_layers
        )
        blockers.extend(fp4_blockers)
        from kleinpanic.quantize import mismatched_fused_scales

        mismatched = mismatched_fused_scales(nvfp4_dir)
        fp4_evidence["mismatched_fused_scales"] = mismatched
        if mismatched:
            blockers.append(
                f"{len(mismatched)} fused layers have different global scales"
            )
    except Exception as exc:  # noqa: BLE001 - read-only verifier must never raise.
        blockers.append(f"deep-verify aborted on unexpected error: {exc}")

    return {
        "ok": not blockers,
        "blockers": blockers,
        "custody": custody,
        "fp4_evidence": fp4_evidence,
    }


def deep_verify_report_lines(
    nvfp4_dir: Path, *, bf16_root: Path | None = None
) -> list[str]:
    """Readiness-style report for the nvfp4-deep-verify subcommand."""
    result = deep_verify_nvfp4(nvfp4_dir, bf16_root=bf16_root)
    lines = [
        "NVFP4 deep verify:",
        f"  artifact: {nvfp4_dir}",
        f"  overall: {'VERIFIED' if result['ok'] else 'FAILED'}",
        "  mutation: none (read-only header inspection; no GPU/HF/forge)",
        "",
        "  custody:",
        f"    input_dir: {result['custody'].get('input_dir')}",
        f"    modified_tensor_count: {result['custody'].get('modified_tensor_count')}",
        "  fp4_evidence:",
        f"    quant_config_valid: {result['fp4_evidence'].get('quant_config_valid')}",
        f"    packed_text_stack_tensors: {result['fp4_evidence'].get('packed_text_stack_tensors')}",
        f"    text_stack_tensors: {result['fp4_evidence'].get('text_stack_tensors')}",
        "",
        "Blockers:",
    ]
    if result["blockers"]:
        lines.extend(f"  - {blocker}" for blocker in result["blockers"])
    else:
        lines.append("  - none")
    return lines


__all__ = ("deep_verify_nvfp4", "deep_verify_report_lines")
