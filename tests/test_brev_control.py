import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kleinpanic.presets import list_presets


def test_quantized_transfer_detects_corruption(tmp_path):
    from kleinpanic import brev_control as control

    root = tmp_path / "nvfp4"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"corrupt")
    (tmp_path / "nvfp4.sha256").write_text("a" * 64 + "  model.safetensors\n")
    with pytest.raises(control.job.BrevError, match="checksum"):
        control._verify_quantized(tmp_path, "gemma-4-E2B-it", float("inf"))


def test_parallel_batch_stops_after_failed_wave(tmp_path, monkeypatch):
    import threading
    from kleinpanic import brev_control as control

    monkeypatch.chdir(tmp_path)
    names = list(list_presets())[:3]
    barrier = threading.Barrier(2, timeout=5)
    started = {}

    def start(quote, cap, *, request):
        started[request["preset"]] = request["nonce"]
        barrier.wait()
        if request["preset"] == names[1]:
            raise control.job.BrevError("failed evidence")

    monkeypatch.setattr(
        control.shutil, "disk_usage", lambda _: SimpleNamespace(free=1e12)
    )
    monkeypatch.setattr(control.job, "_start", start)
    answers = iter(["batch", ",".join(names[1:]), "2", "4"])
    output = io.StringIO()

    def answer(prompt):
        return prompt[5:-2] if prompt.startswith("Type ") else next(answers)

    assert (
        control.run_control(names[0], input_func=answer, output=output, dry_run=False)
        == 1
    )
    assert set(started) == set(names[:2])
    assert len(set(started.values())) == 2
    assert "20.592" in output.getvalue()
    assert "failed evidence" in output.getvalue()


@pytest.mark.parametrize("width", ["0", "3", "2"])
def test_batch_preview_never_rents(tmp_path, monkeypatch, width):
    from kleinpanic import brev_control as control

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(control.job, "_start", lambda *a, **k: pytest.fail("paid job"))
    answers = iter(["batch", "gemma-4-E2B-it", width, "3"])
    rc = control.run_control(
        "gemma-4-31B-it",
        input_func=lambda _: next(answers),
        output=io.StringIO(),
        dry_run=True,
    )
    assert (rc == 0) == (width == "2")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", list_presets())
def test_preview_selected_model(name, tmp_path, monkeypatch):
    from kleinpanic.brev_control import run_control

    monkeypatch.chdir(tmp_path)
    output = io.StringIO()
    assert (
        run_control(name, input_func=lambda _: "smoke", output=output, dry_run=True)
        == 0
    )
    assert name in output.getvalue()
    assert not list(tmp_path.iterdir())


def test_wrong_checkpoint_before_spend(tmp_path, monkeypatch):
    from kleinpanic.brev_control import run_control

    monkeypatch.chdir(tmp_path)
    root = Path("output/brev/test/artifact")
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps({"text_config": {"hidden_size": 5376, "num_hidden_layers": 60}})
    )
    answers = iter(["smoke", "test"])
    assert (
        run_control(
            "gemma-4-E2B-it",
            input_func=lambda _: next(answers),
            output=io.StringIO(),
            dry_run=False,
        )
        != 0
    )
    assert not Path("output/brev/.runs").exists()


def test_journal_status_does_not_mix_models(tmp_path, monkeypatch):
    from kleinpanic.brev_control import run_control

    monkeypatch.chdir(tmp_path)
    for digit, variant in [("1", "31B"), ("2", "E2B")]:
        nonce = digit * 20
        root = Path("output/brev/.runs") / nonce
        root.mkdir(parents=True)
        (root / "journal.json").write_text(
            json.dumps(
                dict(
                    nonce=nonce,
                    name="bf16-" + nonce,
                    preset=f"gemma-4-{variant}-it",
                    action="smoke",
                    id="w" + digit,
                    deadline=1800000000,
                    rate="1.716",
                    start=1799990000,
                    delete_at=1799999100,
                )
            )
        )
    output = io.StringIO()
    assert (
        run_control(
            "gemma-4-E2B-it",
            input_func=lambda _: "status",
            output=output,
            dry_run=False,
        )
        == 0
    )
    assert "2" * 20 in output.getvalue() and "1" * 20 not in output.getvalue()
    assert "unconfirmed" in output.getvalue()


def _accepted(name, checkpoint, *, ok=True):
    from kleinpanic.presets import load_preset

    preset = load_preset(name)
    root = Path("output/brev") / checkpoint
    artifact = root / "artifact"
    artifact.mkdir(parents=True)
    text = dict(
        hidden_size=preset.hidden_size, num_hidden_layers=preset.num_hidden_layers
    )
    (artifact / "config.json").write_text(json.dumps({"text_config": text}))
    for item in ("provenance.json", "tokenizer.json", "model.safetensors"):
        (artifact / item).write_text("{}")
    (root / "artifact.sha256").write_text(
        "".join(f"{'a' * 64}  {p.name}\n" for p in sorted(artifact.iterdir()))
    )
    (artifact / ".kleinpanic-abliteration-output").touch()
    (root / "verification.json").write_text(json.dumps({"ok": ok}))


QUANT = ["gemma-4-31B-it", "gemma-4-26B-A4B-it", "gemma-4-E2B-it"]


def _quantize_batch(
    monkeypatch, start, *, width="2", hours="3", cap="15.444", ids=None, **options
):
    """Drive the real TUI action. Only the paid launcher is replaced."""
    from kleinpanic import brev_control as control

    monkeypatch.setattr(control.job, "_start", start)
    ids = ids or ["c0", "c1", "c2"]
    answers = iter(["quantize-batch", ",".join(QUANT[1:]), width, hours, *ids, cap])
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        if prompt.startswith("Type "):
            return options.get("confirm", prompt[5:-2])
        return next(answers)

    output = io.StringIO()
    rc = control.run_control(
        QUANT[0],
        input_func=answer,
        output=output,
        dry_run=options.get("dry_run", False),
    )
    return rc, output.getvalue(), any(p.startswith("Type ") for p in prompts)


@pytest.fixture
def accepted(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=10**12))
    for index, name in enumerate(QUANT):
        _accepted(name, f"c{index}")


def _no_spend(*args, **kwargs):
    pytest.fail("paid job")


@pytest.mark.parametrize("failed", [None, QUANT[1]])
def test_quantize_batch_runs_waves_and_stops_on_failure(accepted, monkeypatch, failed):
    import threading

    # Passing the barrier proves that both first-wave jobs are in flight together.
    barrier = threading.Barrier(2, timeout=5)
    finished = []
    requests = {}

    def start(quote, cap, *, request):
        name = request["preset"]
        requests[name] = request
        assert quote is None and str(cap) == "5.148"
        if name == QUANT[2]:
            assert set(finished) == set(QUANT[:2])
        else:
            barrier.wait()
        finished.append(name)
        if name == failed:
            raise ValueError("failed evidence")

    rc, text, confirmed = _quantize_batch(monkeypatch, start)
    assert confirmed and "$15.444" in text
    assert rc == (1 if failed else 0)
    assert ("failed evidence" in text) == bool(failed)
    assert set(requests) == set(QUANT[:2] if failed else QUANT)
    assert len({r["nonce"] for r in requests.values()}) == len(requests)
    for index, name in enumerate(QUANT):
        if name in requests:
            request = dict(requests[name])
            assert "bf16-" + request.pop("nonce") in text
            assert request == dict(
                action="smoke",
                quantize=True,
                delta=name != "gemma-4-26B-A4B-it",
                preset=name,
                checkpoint=f"c{index}",
                accept_unquoted_disk=True,
            )


def test_quantize_batch_width_one_is_serial(accepted, monkeypatch):
    import threading
    import time

    running = threading.Lock()
    order = []

    def start(quote, cap, *, request):
        assert running.acquire(blocking=False), "overlapping rentals"
        time.sleep(0.02)
        order.append(request["preset"])
        running.release()

    rc, _, _ = _quantize_batch(monkeypatch, start, width="1")
    assert rc == 0 and order == QUANT


@pytest.mark.parametrize(
    "cap",
    ["15.443", "0", "-20", "NaN", "Infinity", "1e9", "", "abc", "$20", "20.", "２０"],
)
def test_quantize_batch_rejects_cap_before_confirmation(accepted, monkeypatch, cap):
    rc, text, confirmed = _quantize_batch(monkeypatch, _no_spend, cap=cap)
    assert rc == 1 and not confirmed
    assert "cap" in text
    assert not Path("output/brev/.runs").exists()


@pytest.mark.parametrize(
    "options", [{"width": "0"}, {"width": "3"}, {"hours": "1"}, {"hours": "6"}]
)
def test_quantize_batch_rejects_limits(accepted, monkeypatch, options):
    rc, text, confirmed = _quantize_batch(monkeypatch, _no_spend, cap="99", **options)
    assert rc == 1 and not confirmed and "Invalid batch limits" in text


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("unaccepted", "acceptance required"),
        ("missing-report", "verification.json"),
        ("wrong-model", "does not match gemma-4-E2B-it"),
        ("duplicate", "Duplicate checkpoint"),
        ("incomplete", "Incomplete checkpoint"),
        ("path", "Invalid checkpoint ID"),
    ],
)
def test_quantize_batch_checks_last_checkpoint_before_spend(
    accepted, monkeypatch, damage, reason
):
    root = Path("output/brev/c2")
    ids = ["c0", "c1", "c2"]
    if damage == "unaccepted":
        (root / "verification.json").write_text('{"ok": false}')
    elif damage == "missing-report":
        (root / "verification.json").unlink()
    elif damage == "wrong-model":
        _accepted("gemma-4-E4B-it", "other")
        ids[2] = "other"
    elif damage == "duplicate":
        ids[2] = "c0"
    elif damage == "incomplete":
        (root / "artifact/tokenizer.json").unlink()
    else:
        ids[2] = "../brev/c2"
    rc, text, confirmed = _quantize_batch(monkeypatch, _no_spend, ids=ids)
    assert rc == 1 and not confirmed and reason in text
    assert not Path("output/brev/.runs").exists()


def test_quantize_batch_preview_and_cancel_never_rent(accepted, monkeypatch):
    rc, text, confirmed = _quantize_batch(monkeypatch, _no_spend, dry_run=True)
    assert rc == 0 and not confirmed
    assert all(f"c{i}" in text for i in range(3))
    rc, _, confirmed = _quantize_batch(monkeypatch, _no_spend, confirm="yes")
    assert rc == 2 and confirmed
    assert not Path("output/brev/.runs").exists()
