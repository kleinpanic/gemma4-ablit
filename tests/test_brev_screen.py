import io
import json

import pytest
from rich.console import Console

from kleinpanic import brev_bf16 as job
from kleinpanic import brev_control
from kleinpanic import brev_screen as ui

RUN = dict(
    preset="gemma-4-26B-A4B-it",
    action="bf16",
    quantize=True,
    evaluate=True,
    start=0,
    delete_at=18000,
    rate="1.716",
    id="w1",
)
TESTS = {
    "gemma-4-26B-A4B-it-nvfp4": {
        "done": False,
        "suites": {"responses": True, "ifeval": False},
        "progress": {"gsm8k": [330, 1319]},
        "speed": 2500.0,
    }
}


def render(node, width=140):
    console = Console(file=io.StringIO(), width=width)
    console.print(node)
    return console.file.getvalue()


@pytest.mark.parametrize(
    ("seen", "active", "words"),
    [
        ({"state": "Starting the machine"}, 0, "Starting"),
        ({"log": "collect_residuals: batch 50/200 rows"}, 1, "prompts"),
        ({"log": "EGA routing: 27745 calibration", "log_age": 600}, 1, "10 min"),
        ({"log": "x", "marks": ["artifact.sha256"]}, 3, "Checking"),
        ({"marks": ["artifact.sha256", "bf16-ready"]}, 4, "NVFP4"),
        ({"marks": ["bf16-ready", "result"], "tests": TESTS}, 5, "Testing"),
        ({"marks": ["bf16-ready", "result", "evaluation.done"]}, 6, "Downloading"),
    ],
)
def test_stage_follows_real_worker_evidence(seen, active, words):
    names, index, text, _ = ui.stage(RUN, seen)
    assert index == active and words in text and len(names) == 7


def test_rental_shows_failures_progress_cost_and_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    seen = {"tests": TESTS, "gpu": "40960, 81920, 97", "marks": ["result"]}
    text = render(ui.rental(RUN, seen, 3600))
    for expected in (
        "97%",
        "40/80 GB",
        "failed",
        "25%",
        "2,500 tok/s",
        "$1.72",
        "240 min",
    ):
        assert expected in text, expected


def test_unreachable_machine_is_not_reported_as_working(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    text = render(ui.rental(RUN, {"state": "No answer from the machine"}, 60))
    assert "No answer from the machine" in text and "GPU  " not in text


def test_confirmed_job_opens_one_window_and_runs_once(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "RUNS", tmp_path)
    monkeypatch.setenv("TMUX", "x")
    calls, ran = [], []
    monkeypatch.setattr(job, "_run", lambda argv, timeout: calls.append(argv))
    monkeypatch.setattr(
        job, "_start", lambda q, cap, request: ran.append((cap, request))
    )
    output = io.StringIO()
    output.isatty = lambda: True
    request = dict(nonce="a" * 20, preset="gemma-4-E2B-it", action="evaluate")
    brev_control.start(job.MAX_RATE, request, output)
    assert calls[0][:2] == ["tmux", "new-window"] and not ran
    path = tmp_path / "requests" / ("a" * 20 + ".json")
    assert json.loads(path.read_text())["request"] == request
    brev_control.run_job(path)
    assert ran == [(job.MAX_RATE, request)]
    with pytest.raises(FileNotFoundError):
        brev_control.run_job(path)
