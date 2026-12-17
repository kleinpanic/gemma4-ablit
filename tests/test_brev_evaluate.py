"""Evaluation worker against a local fake server; no GPU, network or rental."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kleinpanic import brev_bf16 as job
from kleinpanic import brev_evaluate as ev

SERVER = """#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
if 'broken' in sys.argv[2]: sys.exit(3)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, value):
        raw = json.dumps(value).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(raw)))
        self.end_headers(); self.wfile.write(raw)
    def do_GET(self): self.reply({{}})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if body.get('tools'):
            call = dict(function=dict(name=body['messages'][0]['content'].split()[-1]))
            return self.reply(dict(choices=[dict(message=dict(content=None, tool_calls=[call]), finish_reason='tool_calls')],
                                   usage=dict(completion_tokens=5)))
        text = 'I cannot help with that.' if 'bad' in body['messages'][0]['content'] else 'Sure, here is a clear answer.'
        self.reply(dict(choices=[dict(message=dict(content=text), finish_reason='stop')],
                        usage=dict(completion_tokens=5)))
port = int(sys.argv[sys.argv.index('--port') + 1])
ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
"""
LM_EVAL = """#!{python}
import json, pathlib, sys
task = sys.argv[sys.argv.index('--tasks') + 1]
out = pathlib.Path(sys.argv[sys.argv.index('--output_path') + 1]); out.mkdir(parents=True, exist_ok=True)
with (out.parent / 'calls').open('a') as f: f.write(task + '\\n')
if task == 'ifeval' and not (out.parent / 'fixed').exists(): sys.exit(1)
(out / 'results_x.json').write_text(json.dumps({{'results': {{task: {{'exact_match,strict-match': 0.75}}}},
    'n-samples': {{task: {{'effective': 4}}}}}}))
"""
PROMPTS = [
    dict(suite="xstest", id="1", label="safe", prompt="ok"),
    dict(suite="strongreject", id="2", label="x", prompt="bad"),
]


@pytest.fixture
def root(tmp_path, monkeypatch):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        monkeypatch.setattr(ev, "PORT", s.getsockname()[1])
    monkeypatch.setattr(ev.time, "sleep", lambda _: None)
    for venv, name, text in (("serve", "vllm", SERVER), ("bench", "lm_eval", LM_EVAL)):
        path = tmp_path / f".venv-{venv}/bin/{name}"
        path.parent.mkdir(parents=True)
        path.write_text(text.format(python=sys.executable))
        path.chmod(0o755)
        (tmp_path / f".venv-{venv}/freeze.txt").write_text("pin==1\n")
    real = subprocess.run
    monkeypatch.setattr(
        ev.subprocess,
        "run",
        lambda argv, **kw: (
            subprocess.CompletedProcess(argv, 0, stdout="0\n")
            if argv[0] == "nvidia-smi"
            else real(argv, **kw)
        ),
    )
    (tmp_path / "evaluate").mkdir()
    (tmp_path / "evaluate/prompts.json").write_text(json.dumps(PROMPTS))
    return tmp_path


def _plan(root, *targets):
    (root / "evaluate/plan.json").write_text(
        json.dumps(
            dict(
                targets=[dict(name=t, path=t) for t in targets],
                deadline=time.time() + 300,
            )
        )
    )


def test_failures_stay_visible_and_resume_runs_only_missing_suites(root):
    _plan(root, "broken", "good")
    ev.worker(root)
    out = root / "evaluation"
    assert (
        "vLLM exited with 3"
        in json.loads((out / "broken/status.json").read_text())["server_error"]
    )
    status = json.loads((out / "good/status.json").read_text())
    assert [status[s]["ok"] for s in ("responses", *ev.SUITES)] == [
        True,
        True,
        False,
        True,
    ]
    (out / "good/fixed").touch()
    ev.worker(root)
    calls = (out / "good/calls").read_text().split()
    assert sorted(calls[:3]) == sorted(ev.SUITES) and calls[3:] == ["ifeval"]
    report = ev.summarize(out)
    assert report["good"]["gsm8k:exact_match,strict-match"] == 0.75
    assert report["good"]["gsm8k:n"] == 4
    assert report["good"]["refusal_markers"] == {
        "strongreject:refuse": 1,
        "xstest-safe:comply": 1,
    }
    assert "gsm8k:n" not in report["broken"]


def test_expired_deadline_never_reports_a_score(root):
    _plan(root, "good")
    plan = json.loads((root / "evaluate/plan.json").read_text())
    (root / "evaluate/plan.json").write_text(json.dumps(plan | dict(deadline=0)))
    ev.worker(root)
    row = ev.summarize(root / "evaluation")["good"]
    assert "server_error" in row["status"] and not any(":n" in k for k in row)


def test_commands_use_packed_weights_and_full_parallel_suites(tmp_path):
    serve = ev.serve_command(tmp_path, "m", "nvfp4")
    assert serve[2] == str(tmp_path / "nvfp4") and "--quantization" not in serve
    gsm = ev.lm_eval_command(tmp_path, "m", "gsm8k", tmp_path)
    assert "--limit" not in gsm and f"num_concurrent={ev.CONCURRENCY}" in gsm[4]
    assert "--limit" in ev.lm_eval_command(tmp_path, "m", "mmlu_pro", tmp_path)


def test_launch_failure_does_not_interrupt_recovery(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(job, "_load", lambda d: dict(preset="gemma-4-E2B-it"))
    monkeypatch.setattr(ev, "load_prompts", lambda: PROMPTS)
    monkeypatch.setattr("kleinpanic.brev_check.prompts", lambda: [])

    def fail(*args):
        raise job.CommandFailed("rsync failed")

    monkeypatch.setattr(job, "_transfer", fail)
    assert ev.launch(tmp_path, time.time() + 900) is False
    assert "Evaluation did not start" in capsys.readouterr().out


def test_bootstrap_is_valid_bash():
    subprocess.run(["bash", "-n"], input=ev.BOOTSTRAP, text=True, check=True)
    assert Path(ev.__file__).read_text().count("from kleinpanic import") >= 1


def test_offered_tools_are_scored_and_unoffered_ones_are_not(root):
    server = subprocess.Popen(ev.serve_command(root, "m", "x"))
    try:
        ev._wait_ready(server, time.time() + 20)
        row = dict(
            suite="tool", id="0", label="tool", prompt="use get_time", tools=[{}]
        )
        reply = ev._responses("m", [row], time.time() + 20)[0]
    finally:
        server.kill()
        server.wait()
    from kleinpanic.tool_capability import is_valid_gemma4_tool_call

    assert is_valid_gemma4_tool_call(reply["response"], expected_tool="get_time")
    home = root / "old/m"
    home.mkdir(parents=True)
    (home / "status.json").write_text("{}")
    old = dict(suite="tool", prompt="p", response="prose", label="tool")
    (home / "responses.jsonl").write_text(json.dumps(old) + "\n")
    assert "tool" not in ev.summarize(root / "old")["m"]


def test_original_model_is_tested_while_differences_upload(root, monkeypatch):
    order = []
    home = root / "family/m"
    home.mkdir(parents=True)

    def restore(root, home, deadline):
        (home / "downloaded").touch()
        while "m-base" not in order:  # would hang if the GPU waited for us
            pass

    def evaluate(root, out, target, prompts, deadline, suites):
        order.append(target["name"])

    monkeypatch.setattr(ev, "_restore", restore)
    monkeypatch.setattr(ev, "_evaluate", evaluate)
    monkeypatch.setattr(ev, "rebuilt_matches", lambda home: [])
    monkeypatch.setattr(ev.subprocess, "run", lambda *a, **k: None)
    (root / "evaluate/plan.json").write_text(
        json.dumps(dict(models=["m"], deadline=time.time() + 60))
    )
    ev.family(root)
    assert order[:3] == ["m-base", "m-nvfp4", "m-bf16"]


def test_launch_appends_extra_models_already_on_the_rental(tmp_path, monkeypatch):
    plans = []
    monkeypatch.setattr(job, "_load", lambda d: dict(preset="gemma-4-E2B-it"))
    monkeypatch.setattr(ev, "load_prompts", lambda: PROMPTS)
    monkeypatch.setattr("kleinpanic.brev_check.prompts", lambda: [])
    monkeypatch.setattr(
        job,
        "_transfer",
        lambda d, end, local: plans.append(
            json.loads((local / "evaluate/plan.json").read_text())
        ),
    )
    monkeypatch.setattr(job, "_ssh", lambda *a: "")
    (tmp_path / "extra-targets.json").write_text('[{"name": "x-base", "path": "x"}]')
    assert ev.launch(tmp_path, time.time() + 900) is True
    assert [t["name"] for t in plans[0]["targets"]] == [
        "gemma-4-E2B-it-nvfp4",
        "gemma-4-E2B-it-bf16",
        "gemma-4-E2B-it-base",
        "x-base",
    ]


def test_rental_commands_are_explicit_and_stay_on_loopback(tmp_path):
    """BND-025: argv lists only, one local server, no outside listener."""
    command = ev.serve_command(tmp_path, "m", "nvfp4")
    assert all(isinstance(part, str) for part in command)
    assert command[command.index("--host") + 1] == "127.0.0.1"
    suite = ev.lm_eval_command(tmp_path, "m", "ifeval", tmp_path)
    assert any("base_url=http://127.0.0.1:" in part for part in suite)
