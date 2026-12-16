"""Offline Hub and worker fixtures: no credentials or real model data."""

import hashlib
import io
import json

import pytest

from kleinpanic import acquire, brev_source as source
from kleinpanic.presets import GEMMA_PRESETS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_measured_31b_weights():
    repo = GEMMA_PRESETS["gemma-4-31B-it"].hf_id
    assert (
        acquire._base_pin(repo)["revision"]
        == "842da3794eaa0b77d5f08bae87a17459d91ff475"
    )
    assert acquire.load_pinned_base_sha256(repo) == {
        "model-00001-of-00002.safetensors": "eeef8791537bc04f110967c513149e037d2a9ae97d49add7291ebfa62806bbfa",
        "model-00002-of-00002.safetensors": "018912220f559f7025d60333e0996183cd538aa77ad6f4988a89ce47be681f10",
    }


def hub(monkeypatch, name="gemma-4-E2B-it"):
    preset = GEMMA_PRESETS[name]
    repo = preset.hf_id
    revision = acquire._base_pin(repo)["revision"]
    weights = {key: key.encode() for key in acquire.load_pinned_base_sha256(repo)}
    metadata = {
        "config.json": json.dumps(
            {
                "model_type": "gemma4",
                "text_config": {
                    "hidden_size": preset.hidden_size,
                    "num_hidden_layers": preset.num_hidden_layers,
                    "num_experts": preset.num_experts,
                },
            }
        ).encode(),
        "tokenizer.json": b"tokenizer",
        "tokenizer_config.json": b"{}",
        "processor_config.json": b"{}",
        "generation_config.json": b"{}",
        "chat_template.jinja": b"template",
    }
    if len(weights) > 1:
        metadata["model.safetensors.index.json"] = json.dumps(
            {"weight_map": dict(enumerate(weights))}
        ).encode()
    pins = {key: digest(data) for key, data in weights.items()}
    monkeypatch.setattr(acquire, "load_pinned_base_sha256", lambda repo_id: pins)
    info = {
        "id": repo,
        "sha": revision,
        "siblings": [{"rfilename": key} for key in [*metadata, "README.md"]]
        + [{"rfilename": key, "lfs": {"sha256": sha}} for key, sha in pins.items()],
    }
    files = metadata | weights
    fetched = []

    def fetch(url):
        if (
            url
            == f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
        ):
            return io.BytesIO(json.dumps(info).encode())
        assert url.startswith(f"https://huggingface.co/{repo}/resolve/{revision}/")
        key = url.split("/")[-1]
        fetched.append(key)
        return io.BytesIO(files[key])

    monkeypatch.setattr(source, "_open", fetch)
    return info, files, fetched


@pytest.mark.parametrize("name", list(GEMMA_PRESETS))
def test_round_trip(monkeypatch, tmp_path, name):
    info, files, fetched = hub(monkeypatch, name)
    hashes = {key: digest(data) for key, data in files.items()}
    if name == "gemma-4-31B-it":
        with pytest.raises(ValueError, match="31B"):
            source.prepare_source(name, tmp_path)
        monkeypatch.setattr(
            source,
            "_REFERENCE_METADATA",
            {k: v for k, v in hashes.items() if not k.endswith(".safetensors")},
        )
    result = source.prepare_source(name, tmp_path)
    assert not any(key.endswith(".safetensors") for key in fetched)
    assert (
        result
        == json.loads((tmp_path / "source.json").read_text())
        == {
            "preset": name,
            "repo_id": info["id"],
            "revision": info["sha"],
            "layers": "%d-%d" % GEMMA_PRESETS[name].abliteration_layer_range,
            "hashes": hashes,
        }
    )
    source.download_source(tmp_path)
    assert {p.name: p.read_bytes() for p in (tmp_path / "base").iterdir()} == files
    assert (tmp_path / "weights.sha256").read_text().splitlines() == [
        f"{sha}  {key}"
        for key, sha in sorted(hashes.items())
        if key.endswith(".safetensors")
    ]


@pytest.mark.parametrize("invalid", ["revision", "architecture", "pin", "index"])
def test_preflight_rejects_drift(monkeypatch, tmp_path, invalid):
    name = "gemma-4-26B-A4B-it"
    info, files, _ = hub(monkeypatch, name)
    if invalid == "revision":
        info["sha"] = "b" * 40
    elif invalid == "architecture":
        files["config.json"] = (
            b'{"model_type":"gemma4","text_config":{"hidden_size":1}}'
        )
    elif invalid == "pin":
        info["siblings"][-1]["lfs"]["sha256"] = "0" * 64
    else:
        files["model.safetensors.index.json"] = b'{"weight_map":{"x":"other"}}'
    with pytest.raises(ValueError):
        source.prepare_source(name, tmp_path)
    assert not (tmp_path / "source.json").exists()


@pytest.mark.parametrize("bad", ["config.json", "model.safetensors", "../escape"])
def test_worker_fails_closed(monkeypatch, tmp_path, bad):
    _, files, fetched = hub(monkeypatch)
    manifest = source.prepare_source("gemma-4-E2B-it", tmp_path)
    fetched.clear()
    if bad in files:
        files[bad] = b"corrupt"
    else:
        manifest["hashes"][bad] = "0" * 64
        (tmp_path / "source.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        source.download_source(tmp_path)
    if bad not in files:
        assert fetched == []
    assert not (tmp_path / "weights.sha256").exists()
