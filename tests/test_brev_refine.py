"""A refined checkpoint equals one that never received the excluded edits."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from kleinpanic import brev_bf16 as job
from kleinpanic import brev_delta as delta
from kleinpanic import brev_family
from kleinpanic import brev_refine as refine

NAME = "gemma-4-12B-it"
KEY = "model.language_model.layers.{}.{}.weight"
EDITED = [
    KEY.format(i, part)
    for i in (5, 6)
    for part in ("self_attn.o_proj", "mlp.down_proj")
]


@pytest.fixture
def held(tmp_path, monkeypatch):
    torch.manual_seed(0)
    base = {k: torch.randn(8, 16).to(torch.bfloat16) for k in [*EDITED, "other.weight"]}
    edited = {k: (v * 1.5 if k in EDITED else v) for k, v in base.items()}
    ranges = tmp_path / "ranges"
    ranges.mkdir()
    for key in EDITED:
        (ranges / key).write_bytes(base[key].view(torch.int16).numpy().tobytes())
    run = tmp_path / "out/.runs" / ("a" * 20)
    (run / "delta").mkdir(parents=True)
    (run / "bundle").mkdir()
    (run / "bundle/source.json").write_text("{}")
    source = tmp_path / "out/old"
    (source / "artifact").mkdir(parents=True)
    weights = source / "artifact/model.safetensors"
    save_file(edited, str(weights), metadata={"format": "pt"})
    delta.encode(weights, ranges, run / "delta")
    provenance = {"modified_tensor_count": 4, "ega": {"dense_modified_tensor_count": 4}}
    (source / "artifact/provenance.json").write_text(json.dumps(provenance))
    names = [Path("model.safetensors"), Path("provenance.json")]
    manifest = job._manifest(source / "artifact", names, 9e12)
    (source / "artifact.sha256").write_text(manifest)
    for name in ("snapshot.json", "calibration-summary.json", "run.json", "oom.json"):
        (source / name).write_text("{}")
    monkeypatch.setattr(job, "OUTPUT", tmp_path / "out")
    monkeypatch.setattr(job, "RUNS", tmp_path / "out/.runs")
    monkeypatch.setattr(job, "_verify_evidence", lambda final: None)
    entry = dict(
        bf16="old",
        nonce="a" * 20,
        manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
    )
    monkeypatch.setattr(brev_family, "family", lambda: {NAME: entry})
    preset = replace(
        refine.load_preset(NAME),
        unedited_tensors=("5.self_attn.o_proj",),
        edit_strength=1.0,
    )
    monkeypatch.setattr(refine, "load_preset", lambda name: preset)
    save_file(base, str(tmp_path / "base.safetensors"), metadata={"format": "pt"})
    return tmp_path, base, edited


def test_only_the_excluded_edit_returns_to_the_original(held):
    root, base, edited = held
    final = root / "out" / refine.refine(NAME)
    result = load_file(str(final / "artifact/model.safetensors"))
    for key in base:
        want = base if key == EDITED[0] else edited
        assert torch.equal(result[key], want[key]), key
    provenance = json.loads((final / "artifact/provenance.json").read_text())
    assert provenance["unedited_tensors"] == [EDITED[0]]
    assert provenance["modified_tensor_count"] == 3


def test_saved_differences_rebuild_the_refined_file(held, tmp_path):
    root, *_ = held
    final = root / "out" / refine.refine(NAME)
    receipt = json.loads((final / "refined.json").read_text())
    digest = hashlib.sha256(
        (final / "artifact/model.safetensors").read_bytes()
    ).hexdigest()
    (root / "b").mkdir()
    (root / "base.safetensors").rename(root / "b/model.safetensors")
    patch = root / "out/.runs" / receipt["nonce"] / "delta"
    # Raises if one byte differs from the accepted hash.
    delta.restore(root / "b/model.safetensors", patch, root / "again", digest)


def test_abliteration_skips_exactly_the_named_weights():
    from kleinpanic.abliterate import should_modify_tensor

    kept = [
        k
        for k in EDITED
        if should_modify_tensor(k, layers=[5, 6], unedited=["5.self_attn.o_proj"])
    ]
    assert kept == EDITED[1:]
    # "5" must not match layer 15.
    fifteen = KEY.format(15, "self_attn.o_proj")
    assert should_modify_tensor(fifteen, layers=[15], unedited=["5.self_attn.o_proj"])


def test_softer_edit_matches_the_pipeline_and_rebuilds_exactly(held, monkeypatch):
    from kleinpanic.abliterate import soften_edit

    root, base, edited = held
    preset = replace(refine.load_preset(NAME), edit_strength=0.5)
    monkeypatch.setattr(refine, "load_preset", lambda name: preset)
    final = root / "out" / refine.refine(NAME)
    result = load_file(str(final / "artifact/model.safetensors"))
    assert torch.equal(result[EDITED[0]], base[EDITED[0]])
    for key in EDITED[1:]:
        assert torch.equal(result[key], soften_edit(base[key], edited[key], 0.5))
    receipt = json.loads((final / "refined.json").read_text())
    weights = final / "artifact/model.safetensors"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    (root / "b").mkdir()
    (root / "base.safetensors").rename(root / "b/model.safetensors")
    patch = root / "out/.runs" / receipt["nonce"] / "delta"
    delta.restore(root / "b/model.safetensors", patch, root / "again", digest)


def test_softening_keeps_row_norms_and_rejects_bad_strength():
    from kleinpanic.abliterate import soften_edit

    a, b = torch.randn(64, 32), torch.randn(64, 32)
    soft = soften_edit(a, b, 0.83)
    assert torch.allclose(soft.norm(dim=1), a.norm(dim=1), rtol=1e-5)
    for bad in (0.0, 1.2):
        with pytest.raises(ValueError):
            soften_edit(a, b, bad)


def test_a_second_refinement_starts_from_the_full_edit(held, monkeypatch):
    root, base, edited = held
    entry = brev_family.family()[NAME]
    (root / "out/made").mkdir()
    (root / "out/made/checkpoint.json").write_text(
        json.dumps({"preset": NAME, "checkpoint": "old", **entry})
    )
    first = refine.refine(NAME)
    made = json.loads((root / "out" / first / "refined.json").read_text())
    entry |= {"bf16": first, **{k: made[k] for k in ("nonce", "manifest_sha256")}}
    with pytest.raises(job.BrevError, match="already refined"):
        refine.refine(NAME)
    softer = replace(refine.load_preset(NAME), edit_strength=0.5)
    monkeypatch.setattr(refine, "load_preset", lambda name: softer)
    second = refine.refine(NAME)
    assert (first, second) == ("old-refined", "old-refined50")
    result = load_file(str(root / "out" / second / "artifact/model.safetensors"))
    want = refine.soften_edit(base[EDITED[1]], edited[EDITED[1]], 0.5)
    assert torch.equal(result[EDITED[1]], want)


def test_a_narrower_range_restores_the_layers_outside_it(held, monkeypatch):
    root, base, edited = held
    first = refine.refine(NAME)
    made = json.loads((root / "out" / first / "refined.json").read_text())
    entry = brev_family.family()[NAME]
    entry |= {"bf16": first, **{k: made[k] for k in ("nonce", "manifest_sha256")}}
    narrow = replace(refine.load_preset(NAME), abliteration_layer_range=(5, 5))
    monkeypatch.setattr(refine, "load_preset", lambda name: narrow)
    final = root / "out" / refine.refine(NAME)
    result = load_file(str(final / "artifact/model.safetensors"))
    for key in base:
        want = edited if key == EDITED[1] else base
        assert torch.equal(result[key], want[key]), key
    provenance = json.loads((final / "artifact/provenance.json").read_text())
    assert (provenance["edited_layers"], provenance["modified_tensor_count"]) == (
        "5-5",
        1,
    )
