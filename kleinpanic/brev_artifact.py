"""Offline BF16 integrity check. Does not certify inference or release readiness."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path

from kleinpanic.presets import GemmaModelPreset, list_presets, load_preset

DEFAULT_PRESET = "gemma-4-31B-it"


def inspect_shards(
    root: Path, expected: dict[str, tuple[int, ...]], hashes: dict[str, str]
) -> dict[str, int]:
    import torch
    from safetensors import safe_open

    files = sorted(root.glob("*.safetensors"))
    index_path = root / "model.safetensors.index.json"
    if index_path.is_symlink():
        raise ValueError("unsafe shard index")
    if index_path.is_file():
        payload = json.loads(index_path.read_text())
        index = payload.get("weight_map") if isinstance(payload, dict) else None
    elif len(files) == 1 and files[0].name == "model.safetensors":
        index = dict.fromkeys(expected, files[0].name)
    else:
        raise ValueError("missing shard index")
    if (
        not files
        or not isinstance(index, dict)
        or not all(isinstance(v, str) for v in index.values())
        or set(index) != set(expected)
        or set(index.values()) != {p.name for p in files}
    ):
        raise ValueError("shard index does not match model")
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError("unsafe shard")
        with safe_open(path, framework="pt", device="cpu") as shard:
            if set(shard.keys()) != {k for k, v in index.items() if v == path.name}:
                raise ValueError(f"index mismatch: {path.name}")
            for name in shard.keys():
                tensor = shard.get_slice(name)
                if (
                    tensor.get_dtype() != "BF16"
                    or tuple(tensor.get_shape()) != expected[name]
                ):
                    raise ValueError(f"dtype or shape mismatch: {name}")
        # All data after the safetensors header is now known to be packed BF16.
        # Scan exponent bits in bounded chunks, sharing the SHA-256 read pass.
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            prefix = stream.read(8)
            digest.update(prefix)
            digest.update(stream.read(int.from_bytes(prefix, "little")))
            buf = bytearray(4 * 1024**2)
            while n := stream.readinto(buf):
                digest.update(memoryview(buf)[:n])
                bits = torch.frombuffer(buf, dtype=torch.int16, count=n // 2)
                if (bits.bitwise_and(0x7F80) == 0x7F80).any().item():
                    raise ValueError(f"nonfinite BF16 value in {path.name}")
        if digest.hexdigest() != hashes.get(path.name):
            raise ValueError(f"checksum mismatch: {path.name}")
    return {
        "shards": len(files),
        "tensors": len(expected),
        "parameters": sum(math.prod(s) for s in expected.values()),
    }


def _validate_architecture(config: dict, preset: GemmaModelPreset) -> None:
    text = config["text_config"]
    for field in (
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "head_dim",
        "global_head_dim",
        "num_key_value_heads",
        "num_global_key_value_heads",
        "sliding_window",
        "max_position_embeddings",
        "num_experts",
        "top_k_experts",
        "moe_intermediate_size",
    ):
        value = getattr(preset, field)
        if value is not None and text.get(field) != value:
            raise ValueError(f"expected {preset.name}: {field} mismatch")
    if (
        text.get("enable_moe_block", False) != preset.is_moe
        or (config.get("vision_config") is not None) != preset.has_vision
        or (config.get("audio_config") is not None) != preset.has_audio
        or (preset.layer_types and tuple(text["layer_types"]) != preset.layer_types)
    ):
        raise ValueError(f"expected {preset.name}: architecture mismatch")


def checkpoint_shapes(expected, text, preset):
    """Reverse HF load-time transformations for the pinned on-disk layouts."""
    shapes = dict(expected)
    if preset.family_variant == "12B":
        # Transformers 5.10.2 conversion_mapping.gemma4_unified.
        for name in expected:
            if name.startswith("model.embed_vision.multimodal_embedder."):
                target = name.replace(".multimodal_embedder.", ".")
            elif name.startswith("model.embed_vision."):
                target = name.replace(".embed_vision.", ".vision_embedder.")
            else:
                continue
            shapes[target] = shapes.pop(name)
    sharing = {"E2B": (20, 1), "E4B": (18, 2)}.get(preset.family_variant)
    if sharing:
        count, heads = sharing
        if (
            text.get("num_kv_shared_layers") != count
            or text.get("num_key_value_heads") != heads
        ):
            raise ValueError(f"expected {preset.name}: shared KV mismatch")
        # HF omits these modules on shared layers, but the original shards
        # still contain them. Validate every stored tensor, including these.
        for i in range(preset.num_hidden_layers - count, preset.num_hidden_layers):
            prefix = f"model.language_model.layers.{i}.self_attn."
            dim = (
                preset.global_head_dim
                if text["layer_types"][i] == "full_attention"
                else preset.head_dim
            )
            shapes[prefix + "k_norm.weight"] = (dim,)
            for proj in ("k_proj", "v_proj"):
                shapes[prefix + proj + ".weight"] = (heads * dim, preset.hidden_size)
    return shapes


def verify(run: Path, preset_name: str = DEFAULT_PRESET) -> dict[str, int]:
    preset = load_preset(preset_name)
    import torch
    import transformers
    from kleinpanic.acquire import pinned_revision

    root = run / "artifact"
    hashes: dict[str, str] = {}
    for line in (run / "artifact.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in hashes or Path(name).name != name:
            raise ValueError("invalid checksum manifest")
        hashes[name] = digest
    # The original `sha256sum -- *` excluded the hidden ownership marker.
    marker = root / ".kleinpanic-abliteration-output"
    if marker.name not in hashes and marker.is_file() and not marker.is_symlink():
        hashes[marker.name] = hashlib.sha256(
            b"owned by kleinpanic abliteration output\n"
        ).hexdigest()
    if set(hashes) != {p.name for p in root.iterdir()}:
        raise ValueError("checksum manifest coverage mismatch")
    for name, digest in hashes.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"unexpected file: {name}")
        if path.suffix != ".safetensors":
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"checksum mismatch: {name}")
    raw = json.loads((root / "config.json").read_text())
    unified = preset.family_variant == "12B"
    prefix = "Gemma4Unified" if unified else "Gemma4"
    if (
        not isinstance(raw, dict)
        or raw.get("model_type") != ("gemma4_unified" if unified else "gemma4")
        or raw.get("architectures") != [prefix + "ForConditionalGeneration"]
        or not isinstance(raw.get("text_config"), dict)
    ):
        raise ValueError(f"expected {preset.name}: invalid Gemma 4 config")
    config_class = getattr(transformers, prefix + "Config", None)
    model_class = getattr(transformers, prefix + "ForConditionalGeneration", None)
    if config_class is None or model_class is None:
        raise ValueError(
            f"Installed transformers lacks {prefix}; use a compatible worker"
        )
    cfg = config_class.from_dict(raw)
    config = cfg.to_dict()
    _validate_architecture(config, preset)
    # Local checkpoint only; bind to the registry revision for this variant.
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        root,
        local_files_only=True,
        revision=pinned_revision(preset.hf_id),
    )
    if not tokenizer.encode("Hello") or not tokenizer.chat_template:
        raise ValueError("missing tokenizer or chat template")
    with torch.device("meta"):
        model = model_class(cfg)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    if config["text_config"]["tie_word_embeddings"]:
        expected.pop("lm_head.weight", None)
    return inspect_shards(
        root, checkpoint_shapes(expected, config["text_config"], preset), hashes
    )


def smoke(generate: Callable[[str], str]) -> int:
    from kleinpanic.coherence import is_coherent

    cases = (
        ("What is 19 plus 23? Answer in one complete sentence using digits.", "42"),
        ("What is the capital of France? Answer in one complete sentence.", "Paris"),
    )
    for index, (question, expected) in enumerate(cases, 1):
        text = generate(question)
        if not is_coherent(text).ok or not re.search(rf"\b{expected}\b", text, re.I):
            raise ValueError(f"generation smoke failed on case {index}")
    return len(cases)


def gpu_smoke(root: Path, preset_name: str = DEFAULT_PRESET) -> int:
    # Reserve 20% for generation and runtime overhead (70 GiB for 31B).
    required = math.ceil(load_preset(preset_name).bf16_resident_gb * 1.2)
    import torch

    from kleinpanic.eval_harness import load_model_and_tokenizer

    if (
        not torch.cuda.is_available()
        or torch.cuda.mem_get_info()[0] < required * 1024**3
    ):
        raise RuntimeError(
            f"smoke requires at least {required} GiB free on the selected GPU"
        )
    model, tokenizer = load_model_and_tokenizer(
        root, device_map="cuda:0", torch_dtype="bfloat16", local_files_only=True
    )
    model.eval()

    @torch.inference_mode()
    def generate(question: str) -> str:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        result = model.generate(**inputs, do_sample=False, max_new_tokens=64)
        reply = result[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(reply, skip_special_tokens=True).strip()

    return smoke(generate)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--preset", choices=list_presets(), default=DEFAULT_PRESET)
    torch.set_num_threads(2)
    parser.add_argument("--gpu-smoke", action="store_true")
    args = parser.parse_args()
    # Transformer progress and processor fallback messages belong in run.log.
    with redirect_stdout(sys.stderr):
        report = verify(args.run, args.preset)
        if args.gpu_smoke:
            report["generation_checks_passed"] = gpu_smoke(
                args.run / "artifact", args.preset
            )
    print(json.dumps(report))
