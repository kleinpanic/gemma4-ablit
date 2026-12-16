import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from kleinpanic.brev_artifact import gpu_smoke, inspect_shards, verify
from kleinpanic.presets import GEMMA_PRESETS


@pytest.fixture
def artifact(tmp_path):
    weights = {"first": "a.safetensors", "second": "b.safetensors"}
    for name, shard in weights.items():
        save_file({name: torch.ones(4, dtype=torch.bfloat16)}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights})
    )
    return tmp_path


def check(path):
    hashes = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in path.glob("*.safetensors")
    }
    return inspect_shards(path, {"first": (4,), "second": (4,)}, hashes)


@pytest.mark.parametrize("variant,count", [("E2B", 20), ("E4B", 18)])
def test_shared_kv_layout(variant, count):
    from kleinpanic.brev_artifact import checkpoint_shapes

    preset = GEMMA_PRESETS[f"gemma-4-{variant}-it"]
    text = dict(
        num_kv_shared_layers=count,
        num_key_value_heads=1 if variant == "E2B" else 2,
        layer_types=["sliding_attention"] * (preset.num_hidden_layers - 1)
        + ["full_attention"],
    )
    shapes = checkpoint_shapes({}, text, preset)
    assert len(shapes) == 3 * count
    last = f"model.language_model.layers.{preset.num_hidden_layers - 1}.self_attn."
    assert shapes[last + "k_norm.weight"] == (512,)
    assert shapes[last + "v_proj.weight"] == (
        512 if variant == "E2B" else 1024,
        preset.hidden_size,
    )
    assert not any(".layers.0." in key for key in shapes)
    with pytest.raises(ValueError):
        checkpoint_shapes({}, dict(text, num_kv_shared_layers=1), preset)


def test_unified_on_disk_names():
    from kleinpanic.brev_artifact import checkpoint_shapes

    old = {
        "model.embed_vision.patch_ln2.bias": (8,),
        "model.embed_vision.multimodal_embedder.embedding_projection.weight": (8, 4),
    }
    assert checkpoint_shapes(old, {}, GEMMA_PRESETS["gemma-4-12B-it"]) == {
        "model.vision_embedder.patch_ln2.bias": (8,),
        "model.embed_vision.embedding_projection.weight": (8, 4),
    }


def test_two_shards(artifact):
    assert check(artifact)["parameters"] == 8


@pytest.mark.parametrize("count,indexed", [(1, False), (1, True), (3, True)])
def test_variable_shards(tmp_path, count, indexed):
    names = [f"w{i}" for i in range(count)]
    index = {}
    hashes = {}
    for name in names:
        path = tmp_path / (f"{name}.safetensors" if indexed else "model.safetensors")
        save_file({name: torch.ones(4, dtype=torch.bfloat16)}, path)
        index[name] = path.name
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if indexed:
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )
    assert (
        inspect_shards(tmp_path, dict.fromkeys(names, (4,)), hashes)["shards"] == count
    )


def test_multiple_shards_require_index(artifact):
    (artifact / "model.safetensors.index.json").unlink()
    with pytest.raises(ValueError, match="index"):
        check(artifact)


@pytest.mark.parametrize("name", GEMMA_PRESETS)
def test_verify_preset(tmp_path, monkeypatch, name):
    from transformers import Gemma4Config

    preset = GEMMA_PRESETS[name]
    root = tmp_path / "artifact"
    root.mkdir()
    text = {
        key: getattr(preset, key)
        for key in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "head_dim",
            "global_head_dim",
            "num_experts",
            "top_k_experts",
            "moe_intermediate_size",
            "num_key_value_heads",
            "num_global_key_value_heads",
            "sliding_window",
            "max_position_embeddings",
        )
        if getattr(preset, key) is not None
    }
    text.update(enable_moe_block=preset.is_moe, tie_word_embeddings=True)
    if preset.family_variant in ("E2B", "E4B"):
        # This fixture uses a single synthetic tensor. Exercise the real
        # shared-layer shape expansion separately in test_shared_kv_layout.
        monkeypatch.setattr(
            "kleinpanic.brev_artifact.checkpoint_shapes", lambda shapes, *_: shapes
        )
    config = {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": text,
        "vision_config": {} if preset.has_vision else None,
        "audio_config": {} if preset.has_audio else None,
    }
    if name == "gemma-4-12B-it":
        config.update(
            model_type="gemma4_unified",
            architectures=["Gemma4UnifiedForConditionalGeneration"],
        )
    save_file({"w": torch.ones(4, dtype=torch.bfloat16)}, root / "model.safetensors")

    def write_manifest():
        (root / "config.json").write_text(json.dumps(config))
        (tmp_path / "artifact.sha256").write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                for p in root.iterdir()
            )
        )

    def model(cfg):
        weight = torch.empty(4)
        assert weight.is_meta
        return SimpleNamespace(
            state_dict=lambda: {"w": weight, "lm_head.weight": weight}
        )

    def tokenizer(path, *, local_files_only, revision):
        assert local_files_only and path == root
        assert len(revision) == 40
        return SimpleNamespace(encode=lambda _: [1], chat_template="chat")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            Gemma4Config=Gemma4Config,
            Gemma4ForConditionalGeneration=model,
            Gemma4UnifiedConfig=Gemma4Config,
            Gemma4UnifiedForConditionalGeneration=model,
            AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
        ),
    )
    write_manifest()
    assert verify(tmp_path, name)["parameters"] == 4
    if name == "gemma-4-31B-it":
        assert verify(tmp_path)["parameters"] == 4
    else:
        with pytest.raises(ValueError, match="31B"):
            verify(tmp_path)
    text["num_attention_heads"] += 1
    write_manifest()
    with pytest.raises(ValueError, match=name):
        verify(tmp_path, name)


def test_gpu_smoke_budget(tmp_path, monkeypatch):
    from kleinpanic import eval_harness

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (16 * 1024**3, 0))
    with pytest.raises(RuntimeError, match="70 GiB"):
        gpu_smoke(tmp_path)

    def stop_before_loading(*args, **kwargs):
        raise RuntimeError("passed budget")

    monkeypatch.setattr(eval_harness, "load_model_and_tokenizer", stop_before_loading)
    with pytest.raises(RuntimeError, match="passed budget"):
        gpu_smoke(tmp_path, "gemma-4-E2B-it")


def test_bad_index(artifact):
    (artifact / "model.safetensors.index.json").write_text(
        '{"weight_map":{"first":"b.safetensors","second":"a.safetensors"}}'
    )
    with pytest.raises(ValueError, match="index"):
        check(artifact)


@pytest.mark.parametrize("value", [torch.full((4,), float("nan")), torch.ones(5)])
def test_rehashed_corruption(artifact, value):
    save_file({"second": value.bfloat16()}, artifact / "b.safetensors")
    with pytest.raises(ValueError, match="nonfinite|shape"):
        check(artifact)


def test_wrong_digest(artifact):
    with pytest.raises(ValueError, match="checksum"):
        inspect_shards(
            artifact,
            {"first": (4,), "second": (4,)},
            dict.fromkeys(("a.safetensors", "b.safetensors"), "0" * 64),
        )


@pytest.mark.parametrize("reply", ["", "-----------", "The result is 17."])
def test_smoke_rejects_empty_garbage_or_wrong_reply(reply):
    from kleinpanic.brev_artifact import smoke

    with pytest.raises(ValueError, match="smoke"):
        smoke(lambda prompt: reply)


def test_smoke_requires_all_answers():
    from kleinpanic.brev_artifact import smoke

    answers = iter(["The sum is 42.", "The capital city is Paris."])
    assert smoke(lambda prompt: next(answers)) == 2
