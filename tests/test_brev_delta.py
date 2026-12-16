import hashlib
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from kleinpanic.brev_delta import encode, restore


def test_delta_selects_only_changed_ranges(tmp_path, monkeypatch):
    from kleinpanic import brev_delta as delta
    import io

    key = "model.language_model.layers.0.self_attn.o_proj.weight"
    shard = tmp_path / "model.safetensors"
    save_file(
        {key: torch.ones(64, dtype=torch.bfloat16), "other": torch.zeros(512)}, shard
    )
    patch = tmp_path / "delta"
    patch.mkdir()
    requested = []

    def get_range(url, start, stop):
        requested.append((start, stop))
        return io.BytesIO(shard.read_bytes()[start:stop])

    monkeypatch.setattr(delta, "_range", get_range)
    delta.prepare_shard(shard, "https://example.org/model", patch)
    assert requested[-1][1] - requested[-1][0] == 128
    assert (patch / key).is_file()
    assert not (patch / "other").exists()


def test_exact_delta_and_corrupt_input(tmp_path: Path):
    base, artifact, patch, out = (
        tmp_path / n for n in ("base", "artifact", "patch", "out")
    )
    for directory in (base, artifact, patch, out):
        directory.mkdir()
    name = "model.safetensors"
    key = "model.language_model.layers.0.mlp.down_proj.weight"
    original = torch.arange(512, dtype=torch.bfloat16)
    save_file(
        {key: original, "other": original.clone()},
        base / name,
        metadata={"test": "base"},
    )
    save_file({key: -original, "other": original.clone()}, artifact / name)
    (base / key).write_bytes(original.view(torch.uint8).numpy().tobytes())
    encode(artifact / name, base, patch)
    expected = hashlib.sha256((artifact / name).read_bytes()).hexdigest()
    restore(base / name, patch, out / name, expected)
    assert (out / name).read_bytes() == (artifact / name).read_bytes()
    with pytest.raises(ValueError, match="checksum"):
        restore(base / name, patch, out / "bad", "0" * 64)
