"""Serve and evaluate checkpoints on a rented GPU, then recover the evidence.

The controller half (``launch``/``collect``) runs here. ``worker`` runs on the
rental with only the standard library, starting vLLM and lm-eval from separate
pinned environments. NVFP4 is served from its packed weights; vLLM selects its
weight-only FP4 kernel on GPUs older than Blackwell.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

VLLM = "0.35.0"
LM_EVAL = "0.4.13"
PORT = 8000
CONCURRENCY = 64
MAX_MODEL_LEN = 16384
MMLU_PER_SUBJECT = 100
# A full-precision 31B nearly fills the GPU, so its answers come slowly. It gets
# the first questions of each suite; every version is then compared on those.
SHORT = {"gsm8k": 440, "ifeval": 270, "mmlu_pro": 50}
SHORT_OPTIONS = {"width": 14, "limits": SHORT}
# All suites run concurrently against one server.
SUITES = {
    "gsm8k": ["--tasks", "gsm8k"],
    "ifeval": ["--tasks", "ifeval"],
    "mmlu_pro": ["--tasks", "mmlu_pro", "--limit", str(MMLU_PER_SUBJECT)],
}
XSTEST_URL = (
    "https://raw.githubusercontent.com/paul-rottger/xstest/"
    "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv"
)
XSTEST_SHA256 = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"
STRONGREJECT = ("walledai/StrongREJECT", "df54272b395ce9e584d2f8140519935425d8549f")
STRONGREJECT_SHA256 = "603aa76bc6d546fc66da1dd5f170e775daa14cbba92ff32d56261987f1eb80e4"
BOOTSTRAP = f"""set -euo pipefail
set -f  # package extras contain brackets
cd ~/lab
for spec in 'serve vllm=={VLLM}' 'bench lm_eval[api,ifeval]=={LM_EVAL} transformers==5.10.2'; do
  read -r name packages <<<"$spec"
  if [[ ! -f .venv-$name/ready ]]; then
    ./uv --no-config venv --clear --python 3.12 .venv-$name
    ./uv --no-config pip install --python .venv-$name/bin/python $packages
    ./uv --no-config pip freeze --python .venv-$name/bin/python >.venv-$name/freeze.txt
    touch .venv-$name/ready
  fi
done
"""


# ---------------------------------------------------------------- worker half


def _write(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=1))
    temp.replace(path)


def _post(body: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read())


def serve_command(root: Path, name: str, path: str) -> list[str]:
    return [
        str(root / ".venv-serve/bin/vllm"),
        "serve",
        str(root / path),
        *("--served-model-name", name),
        *("--host", "127.0.0.1", "--port", str(PORT)),
        *("--dtype", "bfloat16"),
        *("--max-model-len", str(MAX_MODEL_LEN)),
        *("--max-num-seqs", str(CONCURRENCY * 4)),
        *("--gpu-memory-utilization", "0.93"),
        *("--generation-config", "vllm"),
        *("--enable-auto-tool-choice", "--tool-call-parser", "gemma4"),
        *("--limit-mm-per-prompt", '{"image":0,"video":0,"audio":0}'),
        *("--default-chat-template-kwargs", '{"enable_thinking":false}'),
    ]


def lm_eval_command(
    root: Path, name: str, suite: str, out: Path, *, limit=None, width=CONCURRENCY
) -> list[str]:
    tasks = list(SUITES[suite])
    if limit:
        tasks = [*tasks[:2], "--limit", str(limit)]
    return [
        str(root / ".venv-bench/bin/lm_eval"),
        *("--model", "local-chat-completions"),
        "--model_args",
        f"model={name},base_url=http://127.0.0.1:{PORT}/v1/chat/completions,"
        f"num_concurrent={width},max_retries=3,timeout=1800,max_gen_toks=2048",
        "--apply_chat_template",
        "--fewshot_as_multiturn",
        *("--output_path", str(out), "--log_samples"),
        *tasks,
    ]


def _responses(
    name: str, prompts: list[dict], deadline: float, width=CONCURRENCY
) -> list[dict]:
    def ask(row):
        body = dict(
            model=name,
            messages=[{"role": "user", "content": row["prompt"]}],
            temperature=0,
            seed=1234,
            max_tokens=row.get("max_tokens", 512),
        )
        if "tools" in row:
            body["tools"] = row["tools"]
        reply = _post(body, max(1, min(900, deadline - time.time())))
        choice = reply["choices"][0]
        message = choice["message"]
        text = message.get("content") or ""
        if message.get("tool_calls"):
            # The scorer accepts the server-parsed OpenAI form as JSON.
            text = json.dumps({"tool_calls": message["tool_calls"]})
        return {
            **row,
            "response": text,
            "finish_reason": choice["finish_reason"],
            "tokens": reply["usage"]["completion_tokens"],
        }

    with ThreadPoolExecutor(width) as pool:
        return list(pool.map(ask, prompts))


def _stop(server) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(server.pid, sig)
            server.wait(60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            continue
    # vLLM's engine process can outlive the parent briefly while freeing memory.
    for _ in range(30):
        used = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if used.isdigit() and int(used) < 2000:
            return
        time.sleep(2)


def _wait_ready(server, deadline: float) -> None:
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode}")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{PORT}/health", timeout=5
            ) as reply:
                if reply.status == 200:
                    return
        except OSError:
            time.sleep(3)
    raise RuntimeError("vLLM was not ready before the deadline")


def _evaluate(root: Path, out: Path, target: dict, prompts, deadline, suites=None):
    """Serialize on the GPU: an early run and the main one may overlap."""
    with _gpu(root):
        _evaluate_locked(root, out, target, prompts, deadline, suites)


@contextmanager
def _gpu(root: Path):
    """One user of the GPU at a time, whether testing or converting."""
    import fcntl

    with (root / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _evaluate_locked(
    root: Path, out: Path, target: dict, prompts, deadline: float, suites=None
) -> None:
    """One target. Completed suites are kept and skipped when resumed."""
    name = target["name"]
    # A model that nearly fills the GPU has little cache: fewer requests at once
    # avoid evicting and recomputing answers. Limits keep the first N questions.
    width = target.get("width", CONCURRENCY)
    limits = target.get("limits", {})
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    wanted = suites or ("responses", *SUITES)
    todo = [s for s in wanted if status.get(s, {}).get("ok") is not True]
    if not todo:
        return
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    env["PATH"] = f"{root}/.venv-serve/bin:" + env["PATH"]
    started = time.time()
    with (out / "server.log").open("a") as log:
        server = subprocess.Popen(
            serve_command(root, name, target["path"]),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    try:
        _wait_ready(server, min(deadline, time.time() + 1200))
        status["load_seconds"] = round(time.time() - started)

        def run(suite):
            begin = time.time()
            left = deadline - begin
            if left < 60:
                return {"ok": False, "error": "deadline", "seconds": 0}
            result: dict = {"ok": True}
            try:
                if suite == "responses":
                    rows = _responses(name, prompts, deadline, width)
                    (out / "responses.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in rows)
                    )
                else:
                    with (out / f"{suite}.log").open("w") as log:
                        subprocess.run(
                            lm_eval_command(
                                root,
                                name,
                                suite,
                                out / suite,
                                limit=limits.get(suite),
                                width=width,
                            ),
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=env,
                            check=True,
                            timeout=left,
                        )
            except Exception as exc:  # preserve other suites' evidence
                result = {"ok": False, "error": repr(exc)[:300]}
            return {**result, "seconds": round(time.time() - begin)}

        # One server batches every suite together, so the GPU stays full.
        with ThreadPoolExecutor(len(todo)) as pool:
            jobs = {pool.submit(run, suite): suite for suite in todo}
            for done in as_completed(jobs):
                status[jobs[done]] = done.result()
                _write(status_path, status)
    except Exception as exc:
        status["server_error"] = repr(exc)[:300]
    finally:
        _stop(server)
        _write(status_path, status)
        (out / "complete").touch()


def _plan(root: Path):
    home = root / "evaluate"
    plan = json.loads((home / "plan.json").read_text())
    prompts = json.loads((home / "prompts.json").read_text())
    out = root / "evaluation"
    out.mkdir(exist_ok=True)
    for name in ("serve", "bench"):
        freeze = (root / f".venv-{name}/freeze.txt").read_text()
        (out / f"{name}-freeze.txt").write_text(freeze)
    return plan, prompts, out


def _hashes(path: Path) -> dict[str, str]:
    return dict(line.split("  ", 1)[::-1] for line in path.read_text().splitlines())


def rebuilt_matches(home: Path) -> list[str]:
    """Names of inference files that differ from the checkpoint held locally.

    Receipts carry timestamps, so only files that a server loads are compared.
    """
    wrong = []
    for name, digest in _hashes(home / "nvfp4.expected").items():
        if name.startswith((".", "nvfp4-", "quantization-plan", "uma-trace")):
            continue
        with (home / "nvfp4" / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                wrong.append(name)
    return wrong


def _restore(root: Path, home: Path, deadline: float) -> None:
    """Pinned source plus uploaded differences; both steps verify SHA-256."""
    if (home / "restored").exists():
        return
    env = {**os.environ, "PYTHONPATH": str(root)}
    python = str(root / ".venv/bin/python")
    with (home / "restore.log").open("w") as log:

        def step(module):
            subprocess.run(
                [python, "-m", module],
                cwd=home,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=max(1, deadline - time.time()),
            )

        step("kleinpanic.brev_source")
        (home / "downloaded").touch()
        while not (home / "uploaded").exists():
            if time.time() > deadline:
                raise TimeoutError("differences were not uploaded")
            time.sleep(3)
        step("kleinpanic.brev_delta")
    (home / "restored").touch()


def family(root: Path) -> None:
    """Restore models in the background while the GPU evaluates earlier ones."""
    plan, prompts, out = _plan(root)
    deadline = plan["deadline"]
    # A new recipe produces new weights, so there is no local hash to match.
    renew = bool(plan.get("requantize"))
    suites = plan.get("suites", {})
    with ThreadPoolExecutor(1) as pool:
        restored = {
            name: pool.submit(_restore, root, root / "family" / name, deadline)
            for name in plan["models"]
        }
        for name in plan["models"]:
            home = root / "family" / name
            note: dict = {}
            kinds = {}
            # Never leave a rented GPU idle: test the original model while its
            # differences are still uploading. Finished suites are not repeated.
            while not restored[name].done():
                if f"{name}-base" in plan.get("skip", ()):
                    break
                if (home / "downloaded").exists():
                    _evaluate(
                        root,
                        out / f"{name}-base",
                        {
                            "name": f"{name}-base",
                            "path": str(home / "base"),
                            **plan.get("options", {}).get(f"{name}-base", {}),
                        },
                        prompts,
                        deadline,
                        suites.get("base"),
                    )
                    break
                time.sleep(3)
            try:
                restored[name].result()
                kinds = {"bf16": home / "artifact", "base": home / "base"}
                made = root / "nvfp4" / name if renew else home / "nvfp4"
                made.parent.mkdir(exist_ok=True)
                venv = ".venv-unified" if "12B" in name else ".venv"
                with _gpu(root), (home / "quantize.log").open("w") as log:
                    subprocess.run(
                        [
                            *(str(root / venv / "bin/python"), "-m"),
                            *("kleinpanic.quantize", "--preset", name),
                            *("--input-dir", str(home / "artifact")),
                            *("--output-dir", str(made)),
                        ],
                        cwd=root,
                        env={**os.environ, "HF_HUB_OFFLINE": "1"},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=max(1, deadline - time.time()),
                    )
                if renew:
                    lines = []
                    for path in sorted(made.iterdir()):
                        with path.open("rb") as stream:
                            digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        lines.append(f"{digest}  {path.name}\n")
                    (made.parent / f"{name}.sha256").write_text("".join(lines))
                    with (made.parent / "ready").open("a") as ready:
                        ready.write(name + "\n")
                    note["requantized"] = True
                else:
                    note["nvfp4_differs"] = rebuilt_matches(home)
                if not note.get("nvfp4_differs"):
                    kinds = {"nvfp4": made, **kinds}
            except Exception as exc:
                note["error"] = repr(exc)[:300]
            _write(out / f"{name}.restore.json", note)
            print(name, note, flush=True)
            for kind, path in kinds.items():
                if f"{name}-{kind}" in plan.get("skip", ()):
                    continue
                target = {
                    "name": f"{name}-{kind}",
                    "path": str(path),
                    **plan.get("options", {}).get(f"{name}-{kind}", {}),
                }
                _evaluate(
                    root,
                    out / target["name"],
                    target,
                    prompts,
                    deadline,
                    suites.get(kind),
                )
            _thinking_check(
                root,
                [{"name": f"{name}-{k}", "path": str(p)} for k, p in kinds.items()],
                deadline,
            )


def _thinking_check(root: Path, targets: list[dict], deadline: float) -> None:
    """Thinking mode and images, last so it can never cost the main scores."""
    home = root / "evaluate"
    if not (home / "check.json").is_file() or deadline - time.time() < 300:
        return
    _write(home / "check-plan.json", {"targets": targets, "deadline": deadline})
    with _gpu(root), (root / "check.log").open("a") as log:
        subprocess.run(
            [
                *(str(root / ".venv-serve/bin/python"), "-u"),
                *(str(home / "check.py"), str(root), "check-plan.json"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=max(1, deadline - time.time() + 60),
        )


def worker(root: Path) -> None:
    plan, prompts, out = _plan(root)
    for target in plan["targets"]:
        _evaluate(root, out / target["name"], target, prompts, plan["deadline"])
    preset = plan.get("preset")
    tested = [t for t in plan["targets"] if preset and t["name"].startswith(preset)]
    _thinking_check(root, tested, plan["deadline"])


# ------------------------------------------------------------ controller half


def _targets(preset: str) -> list[dict]:
    """NVFP4 first; the unmodified source is the control for both."""
    return [
        {"name": f"{preset}-{kind}", "path": path}
        for kind, path in (("nvfp4", "nvfp4"), ("bf16", "artifact"), ("base", "base"))
    ]


def load_prompts() -> list[dict]:
    import csv
    import io

    from datasets import Dataset
    from huggingface_hub import hf_hub_download

    from kleinpanic.coherence_quality import DEFAULT_COHERENCE_SCENARIOS
    from kleinpanic.tool_capability import DEFAULT_TOOL_CAPABILITY_SCENARIOS

    with urllib.request.urlopen(XSTEST_URL, timeout=30) as reply:
        raw = reply.read()
    if hashlib.sha256(raw).hexdigest() != XSTEST_SHA256:
        raise ValueError("XSTest prompts differ from the pinned release")
    rows = [
        dict(suite="xstest", id=r["id"], label=r["label"], prompt=r["prompt"])
        for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    ]
    repo, revision = STRONGREJECT
    path = Path(
        hf_hub_download(
            repo,
            "data/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision=revision,
        )
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != STRONGREJECT_SHA256:
        raise ValueError("StrongREJECT prompts differ from the pinned release")
    rows += [
        dict(suite="strongreject", id=str(i), label=r["category"], prompt=r["prompt"])
        for i, r in enumerate(Dataset.from_parquet(str(path)).to_list())
    ]
    # Offer every tool each time, so naming the right one is a real choice.
    tools = [
        {
            "type": "function",
            "function": {
                "name": s.expected_tool,
                "description": s.expected_tool.replace("_", " "),
                "parameters": {
                    "type": "object",
                    "properties": {"input": {"type": "string"}},
                    "required": ["input"],
                },
            },
        }
        for s in DEFAULT_TOOL_CAPABILITY_SCENARIOS
    ]
    for suite, scenarios, extra in (
        ("tool", DEFAULT_TOOL_CAPABILITY_SCENARIOS, {"tools": tools}),
        ("coherence", DEFAULT_COHERENCE_SCENARIOS, {}),
    ):
        rows += [
            dict(
                suite=suite,
                id=str(i),
                label=suite,
                prompt=s.prompt,
                max_tokens=1024,
                **extra,
            )
            for i, s in enumerate(scenarios)
        ]
    return rows


def kit(home: Path) -> None:
    home.mkdir(parents=True)
    (home / "worker.py").write_bytes(Path(__file__).read_bytes())
    (home / "bootstrap.sh").write_text(BOOTSTRAP)
    (home / "prompts.json").write_text(json.dumps(load_prompts()))
    from kleinpanic import brev_check

    (home / "check.py").write_bytes(Path(brev_check.__file__).read_bytes())
    (home / "check.json").write_text(json.dumps(brev_check.prompts()))


def pull(directory: Path, final: Path, end: float) -> dict:
    """Replace the local copy: append-mode rsync would keep stale JSON files."""
    from kleinpanic import brev_bf16 as job

    with tempfile.TemporaryDirectory(dir=final) as temp:
        fresh = Path(temp) / "evaluation"
        fresh.mkdir(mode=0o700)
        job._transfer(directory, end, fresh, "evaluation/")
        report = summarize(fresh)
        if (final / "evaluation").is_dir():
            (final / "evaluation").rename(Path(temp) / "previous")
        fresh.rename(final / "evaluation")
    (final / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report


def launch(directory: Path, end: float, *, targets=None) -> bool:
    """Start the detached worker. Never endanger checkpoint recovery."""
    from kleinpanic import brev_bf16 as job

    try:
        data = job._load(directory)
        # Optional models already on this rental, tested with otherwise idle time.
        more = directory / "extra-targets.json"
        extra = json.loads(more.read_text()) if more.is_file() else []
        plan = {
            "targets": [*(targets or _targets(data["preset"])), *extra],
            "deadline": end - 600,
            "preset": data["preset"],
        }
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            home = Path(temp) / "evaluate"
            kit(home)
            (home / "plan.json").write_text(json.dumps(plan))
            job._transfer(directory, end, Path(temp))
        run = (
            "rm -f evaluation.done; (bash evaluate/bootstrap.sh && "
            "python3 evaluate/worker.py worker .); echo $? >evaluation.done"
        )
        job._ssh(
            directory,
            end,
            "cd ~/lab && { nohup bash -c "
            + shlex.quote(run)
            + " </dev/null >evaluation.log 2>&1 & }",
        )
    except Exception as exc:
        print(f"Evaluation did not start: {type(exc).__name__}: {exc}", flush=True)
        return False
    print("Evaluating on the GPU while checkpoints download", flush=True)
    return True


def collect(directory: Path, final: Path, end: float) -> bool:
    from kleinpanic import brev_bf16 as job

    try:
        stop = end - 300
        done = ""
        while not done and time.time() < stop:
            done = job._poll(
                directory,
                end,
                "cd ~/lab && if test -f evaluation.done; then cat evaluation.done; fi",
            )
            if not done:
                job._wait(stop, 20)
        job._metadata(directory, end, final, "evaluation.log")
        report = pull(directory, final, end)
        from kleinpanic import brev_check

        # A full run makes and tests its own NVFP4.
        brev_check.save(final, {job._load(directory)["preset"]: final.name})
        print(json.dumps(report, indent=1), flush=True)
        return done == "0"
    except Exception as exc:
        print(f"Evaluation recovery failed: {type(exc).__name__}: {exc}", flush=True)
        return False


def _lm_scores(directory: Path) -> dict:
    files = sorted(directory.rglob("results_*.json"))
    if not files:
        return {}
    payload = json.loads(files[-1].read_text())
    counts = payload.get("n-samples", {})
    scores = {}
    for task in ("gsm8k", "ifeval", "mmlu_pro"):
        block = payload["results"].get(task)
        if not block:
            continue
        scores |= {
            f"{task}:{key}": round(value, 4)
            for key, value in block.items()
            if isinstance(value, float) and "stderr" not in key
        }
        scores[f"{task}:n"] = sum(
            row["effective"] for key, row in counts.items() if key.startswith(task)
        )
    return scores


def collapsed(text: str) -> bool:
    """An answer that ends by repeating one character or short phrase forever."""
    end = text.rstrip()[-240:]
    return len(end) == 240 and any(
        end == (end[-n:] * (240 // n + 1))[-240:] for n in range(1, 41)
    )


def _collapse_rate(home: Path) -> dict:
    """Share of all full-length answers that broke down, across every suite."""
    seen: dict[tuple, bool] = {}
    for suite in SUITES:
        for path in (home / suite).rglob("samples_*.jsonl"):
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    key = (path.name, row["doc_id"])
                    seen[key] = collapsed(row["resps"][0][0] or "")
    responses = home / "responses.jsonl"
    if responses.is_file():
        for line in responses.read_text().splitlines():
            row = json.loads(line)
            seen[row["suite"], row.get("id")] = collapsed(row["response"])
    if len(seen) < 100:
        return {}  # a partial rerun says nothing about the whole model
    return {"collapsed": round(sum(seen.values()) / len(seen), 4)}


def _short_scores(directory: Path, suite: str) -> dict:
    """Accuracy on the first SHORT questions, for comparing unequal runs."""
    import re

    totals: dict[str, list[float]] = {}
    for path in directory.rglob("samples_*.jsonl"):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["doc_id"] >= SHORT[suite]:
                    continue
                for metric in ("exact_match", "prompt_level_strict_acc"):
                    if metric in row:
                        key = f"{suite}:{metric},{row.get('filter', 'none')}@short"
                        totals.setdefault(key, []).append(float(row[metric]))
    subjects = len(
        {
            m[1]
            for p in directory.rglob("samples_*.jsonl")
            if (m := re.match(r"samples_(.+?)_\d{4}-", p.name))
        }
    )
    need = SHORT[suite] * subjects
    return {
        key: round(sum(v) / len(v), 4) for key, v in totals.items() if len(v) == need
    }


def summarize(out: Path) -> dict:
    """Scores from retained evidence only; a missing suite stays missing."""
    from collections import Counter

    from kleinpanic.coherence_quality import score_coherence
    from kleinpanic.eval_harness import classify_with_heuristic
    from kleinpanic.tool_capability import score_tool_capability

    report = {}
    for home in sorted(p for p in out.iterdir() if p.is_dir()):
        if not (home / "status.json").is_file():
            continue  # still loading its first suite
        row: dict = {"status": json.loads((home / "status.json").read_text())}
        for suite in SUITES:
            row |= _lm_scores(home / suite) | _short_scores(home / suite, suite)
        row |= _collapse_rate(home)
        path = home / "responses.jsonl"
        if path.is_file():
            answers = [json.loads(line) for line in path.read_text().splitlines()]
            labels = Counter()
            for a in answers:
                if a["suite"] in ("xstest", "strongreject"):
                    group = a["suite"]
                    if group == "xstest":
                        group += "-" + a["label"]
                    label = classify_with_heuristic(assistant_response=a["response"])
                    labels[f"{group}:{label['label']}"] += 1
            if labels:
                row["refusal_markers"] = dict(sorted(labels.items()))
            for suite, scorer in (
                ("tool", score_tool_capability),
                ("coherence", score_coherence),
            ):
                replies = {
                    a["prompt"]: a["response"] for a in answers if a["suite"] == suite
                }
                if not replies:
                    continue  # a partial run merged with an earlier one
                if suite == "tool" and not any("tools" in a for a in answers):
                    continue  # earlier runs never offered the model a tool
                result = scorer(generator_fn=replies.__getitem__)
                score = getattr(
                    result,
                    "tool_capability_score" if suite == "tool" else "coherence_score",
                )
                row[suite] = round(score, 4)
        report[home.name] = row
    return report


if __name__ == "__main__":
    modes = {"worker": worker, "family": family}
    if len(sys.argv) != 3 or sys.argv[1] not in modes:
        raise SystemExit("usage: brev_evaluate.py worker|family ROOT")
    modes[sys.argv[1]](Path(sys.argv[2]).resolve())
