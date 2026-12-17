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


import json


import struct


from collections.abc import Mapping


from pathlib import Path


from typing import Any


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
