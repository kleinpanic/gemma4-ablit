import hashlib
import io
import json

import pytest

from kleinpanic import brev_bf16 as job
from kleinpanic import brev_evaluate as ev
from kleinpanic import brev_family as fam

NAME = "gemma-4-E2B-it"


@pytest.fixture
def held(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    monkeypatch.setattr(job, "RUNS", tmp_path / ".runs")
    manifest = "a" * 64 + "  config.json\n"
    (tmp_path / "bf").mkdir()
    (tmp_path / "bf/artifact.sha256").write_text(manifest)
    (tmp_path / "nv").mkdir()
    (tmp_path / "nv/nvfp4-check.json").write_text('{"ok": true}')
    (tmp_path / "nv/nvfp4.sha256").write_text("b" * 64 + "  model.safetensors\n")
    (tmp_path / "nv/checkpoint.json").write_text(
        json.dumps(
            dict(
                preset=NAME,
                checkpoint="bf",
                nonce="c" * 20,
                manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
            )
        )
    )
    run = tmp_path / ".runs" / ("c" * 20)
    (run / "delta").mkdir(parents=True)
    (run / "delta/x").write_text("x")
    (run / "bundle").mkdir()
    (run / "bundle/source.json").write_text("{}")
    return tmp_path


def test_preview_lists_models_and_never_rents(held, monkeypatch):
    monkeypatch.setattr(job, "_start", lambda *a, **k: pytest.fail("rented"))
    answers = iter(["", "3"])
    out = io.StringIO()
    assert fam.control(lambda _: next(answers), out, True) == 0
    assert f"original of each: {NAME}\n" in out.getvalue()


def test_changed_checkpoint_is_not_evaluated(held):
    assert fam.available() == [NAME]
    (held / "bf/artifact.sha256").write_text("changed")
    assert fam.available() == []


def test_bundle_and_incomplete_scores(held, monkeypatch):
    monkeypatch.setattr(ev, "load_prompts", lambda: [])
    monkeypatch.setattr("kleinpanic.brev_check.prompts", lambda: [])
    seen = []
    monkeypatch.setattr(job, "_bundle_code", lambda d, files, end: seen.extend(files))
    request = dict(models=[NAME])
    run = held / ".runs/new"
    run.mkdir()
    fam.prepare(run, request, 9e9)
    assert (run / "upload" / NAME / "family" / NAME / "delta/x").read_text() == "x"
    assert all((run / "bundle" / p).is_file() for p in seen)
    assert request["evaluated"][NAME]["bf16"] == "bf"
    (held / "nv/evaluation.json").write_text(
        json.dumps({f"{NAME}-nvfp4": {"status": {"gsm8k": {"ok": True}}}})
    )
    assert "partial" in fam.table() and "complete" not in fam.table()


def test_rebuilt_weights_must_match(tmp_path):
    (tmp_path / "nvfp4").mkdir()
    (tmp_path / "nvfp4/model.safetensors").write_bytes(b"w")
    good = hashlib.sha256(b"w").hexdigest()
    expected = tmp_path / "nvfp4.expected"
    expected.write_text(f"{good}  model.safetensors\n{'0' * 64}  nvfp4-stats.json\n")
    assert ev.rebuilt_matches(tmp_path) == []
    expected.write_text(f"{'0' * 64}  model.safetensors\n")
    assert ev.rebuilt_matches(tmp_path) == ["model.safetensors"]
