"""Interactive Brev actions inside the family control tree."""

import json
import os
import re
import secrets
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from kleinpanic import brev_bf16 as job
from kleinpanic.presets import load_preset


def _checkpoint(name, preset):
    job._require(re.fullmatch(r"[A-Za-z0-9_-]+", name), "Invalid checkpoint ID")
    root = job.OUTPUT / name
    artifact = root / "artifact"
    job._require(artifact.absolute() == artifact.resolve(), "Linked checkpoint")
    config = job._json((artifact / "config.json").read_text())["text_config"]
    job._require(
        (config["num_hidden_layers"], config["hidden_size"])
        == (preset.num_hidden_layers, preset.hidden_size),
        f"Checkpoint does not match {preset.name}",
    )
    job._require((root / "artifact.sha256").is_file(), "Missing checksum manifest")
    return root


def checkpoint_ids(preset):
    for root in sorted(job.OUTPUT.glob("*/artifact")):
        try:
            _checkpoint(root.parent.name, preset)
        except (ValueError, OSError, KeyError, TypeError):
            continue
        yield root.parent.name


def _checked_inputs(checkpoint, preset, *, quantize=False):
    """Read-only checks shared by batch preflight and bundle preparation."""
    root = _checkpoint(checkpoint, preset)
    manifest = root / "artifact.sha256"
    job._require(not manifest.is_symlink(), "Linked manifest")
    entries = manifest.read_text().splitlines()
    names = set()
    for line in entries:
        match = re.fullmatch(r"[a-f0-9]{64}  ([a-zA-Z0-9_.-]+)", line)
        if not match or match[1] in names:
            raise job.BrevError("Invalid checkpoint manifest")
        names.add(match[1])
    files = list((root / "artifact").iterdir())
    job._require(
        {p.name for p in files} == names | {".kleinpanic-abliteration-output"}
        and {"config.json", "provenance.json", "tokenizer.json"} <= names
        and any(n.endswith(".safetensors") for n in names)
        and all(p.is_file() and not p.is_symlink() for p in files),
        "Incomplete checkpoint",
    )
    if quantize:
        job._require(
            job._json((root / "verification.json").read_text()).get("ok") is True,
            "BF16 acceptance required before conversion",
        )
    return root, files


def prepare_smoke(directory, request, end):
    root, files = _checked_inputs(
        request["checkpoint"],
        load_preset(request["preset"]),
        quantize=bool(request.get("quantize")),
    )
    bundle = directory / "bundle"
    bundle.mkdir()
    shutil.copyfile(root / "artifact.sha256", bundle / "artifact.sha256")
    request["manifest_sha256"] = job._digest(bundle / "artifact.sha256", end)
    (bundle / "smoke-preset").write_text(request["preset"] + "\n")
    inputs = [Path("artifact.sha256"), Path("smoke-preset")]
    if request.get("quantize"):
        (bundle / "quantize-request").touch()
        inputs.append(Path("quantize-request"))
    if request.get("delta"):
        from kleinpanic.brev_delta import prepare_shard
        from kleinpanic.brev_source import prepare_source

        source = prepare_source(request["preset"], bundle)
        request["revision"] = source["revision"]
        patch = directory / "delta"
        patch.mkdir(mode=0o700)
        for path in files:
            if path.suffix == ".safetensors":
                job._require(path.name in source["hashes"], "Unrecognized source shard")
                url = f"https://huggingface.co/{source['repo_id']}/resolve/{source['revision']}/{path.name}"
                prepare_shard(path, url, patch)
            else:
                shutil.copyfile(path, patch / path.name)
        inputs.append(Path("source.json"))
    job._bundle_code(directory, inputs, end)


def _verify_quantized(stage, name, end):
    from kleinpanic import quantize
    from kleinpanic.brev_artifact import _validate_architecture

    root = stage / "nvfp4"
    job._require(root.is_dir() and not root.is_symlink(), "Invalid quantized output")
    files = [p.relative_to(root) for p in root.iterdir()]
    job._require(
        all(re.fullmatch(r"[A-Za-z0-9_.-]+", p.name) for p in files)
        and job._manifest(root, files, end) == (stage / "nvfp4.sha256").read_text(),
        "NVFP4 checksum mismatch",
    )
    plan = job._json((root / "quantization-plan.json").read_text())
    _validate_architecture(
        job._json((root / "config.json").read_text()), load_preset(name)
    )
    producer = job._json((root / quantize.PRODUCER_VERIFY_FILENAME).read_text())
    job._require(
        plan["preset"] == name
        and plan["hf_id"] == load_preset(name).hf_id
        and plan["scheme"] == "NVFP4A16"
        and plan["engine"] == "llm-compressor"
        and producer.get("status") == "ok"
        and producer.get("producer") == "kleinpanic.quantize"
        and producer.get("engine") == plan["engine"],
        "NVFP4 producer mismatch",
    )
    report = quantize.inspect_nvfp4_output(root, plan=plan)
    (stage / "nvfp4-check.json").write_text(json.dumps(report))
    job._require(report["ok"] is True, "NVFP4 inspection failed")


def recover_smoke(directory, data, *, launch):
    work, end = data["work_end"], data["delete_at"]
    preset = load_preset(data["preset"])
    job._wait_for_ssh(directory, work if launch else end)
    data = job._load(directory)
    if launch:
        root = _checkpoint(data["checkpoint"], preset)
        job._ssh(directory, work, "umask 077 && mkdir ~/lab")
        job._transfer(directory, work, directory / "bundle")
        job._ssh(
            directory,
            work,
            "cd ~/lab && { nohup bash scripts/brev_bf16_remote.sh </dev/null >bootstrap.log 2>&1 & }",
        )
        print(
            f"Uploading {preset.name} while the worker installs dependencies",
            flush=True,
        )
        ssh, alias = job._transport(directory, work)
        upload = directory / "delta" if data.get("delta") else root / "artifact"
        job._call(
            work,
            "rsync",
            "-rt",
            "--partial",
            "--append-verify",
            "--timeout=180",
            "-e",
            job.shlex.join(ssh),
            str(upload) + "/",
            alias + ":lab/" + upload.name + "/",
            limit=work - time.time(),
        )
        job._ssh(directory, work, "cd ~/lab && touch upload-complete")
    while time.time() < work:
        if job._ssh(
            directory, work, "cd ~/lab && if test -f result; then cat result; fi"
        ).strip():
            break
        job._wait(work, 15)
    stage = job.OUTPUT / (".partial-" + data["id"])
    final = job.OUTPUT / data["id"]
    job._require(
        not os.path.lexists(final) and not stage.is_symlink(), "Unsafe destination"
    )
    stage.mkdir(mode=0o700, exist_ok=True)
    job._metadata(directory, end, stage, "result", "run.log")
    job._require(
        (stage / "result").read_text().strip() == "complete"
        and (stage / "run.log").read_text().splitlines()[-1:] == ["exit_status=0"],
        f"Worker failed; inspect {stage}/run.log",
    )
    job._metadata(directory, end, stage, "smoke.json", "artifact.sha256")
    report = job._json((stage / "smoke.json").read_text())
    job._require(
        report.get("generation_checks_passed") == 2
        and job._digest(stage / "artifact.sha256", end) == data["manifest_sha256"],
        "Smoke evidence mismatch",
    )
    if data.get("quantize"):
        job._metadata(directory, end, stage, "nvfp4.sha256")
        dest = stage / "nvfp4"
        job._require(not dest.is_symlink(), "Linked NVFP4 destination")
        dest.mkdir(exist_ok=True)
        job._require(
            all(
                p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1
                for p in dest.iterdir()
            ),
            "Unsafe partial NVFP4 output",
        )
        job._fetch(directory, end, dest, "nvfp4/")
        _verify_quantized(stage, preset.name, end)
    _write_checkpoint(stage, data)
    stage.rename(final)
    print(f"{preset.name} GPU smoke: {report} → {final}", flush=True)
    return final


def accept_conversion(stage, data, end):
    """NVFP4 produced from this rental's own accepted BF16 checkpoint."""
    _verify_quantized(stage, data["preset"], end)
    manifest = job._digest(stage / "artifact.sha256", end)
    _write_checkpoint(
        stage, data | {"checkpoint": data["id"], "manifest_sha256": manifest}
    )


def _write_checkpoint(stage, data):
    (stage / "checkpoint.json").write_text(
        json.dumps(
            {
                "preset": data["preset"],
                "checkpoint": data["checkpoint"],
                "nonce": data["nonce"],
                "revision": data.get("revision"),
                "manifest_sha256": data["manifest_sha256"],
                "workspace": data["id"],
                "action": "quantize" if data.get("quantize") else "smoke",
            }
        )
    )


def _journal_status(preset_name, output):
    print("Local rental journals · provider state may differ", file=output)
    for path in sorted(job.RUNS.glob("*/journal.json")):
        if (
            path.is_symlink()
            or path.parent.is_symlink()
            or not re.fullmatch("[a-f0-9]{20}", path.parent.name)
        ):
            continue
        data = job._load(path.parent)
        if data.get("preset", "gemma-4-31B-it") != preset_name:
            continue
        deadline = datetime.fromtimestamp(data["delete_at"], UTC).isoformat()
        status = "absence confirmed" if "absent_at" in data else "deletion unconfirmed"
        print(
            f"  {data['nonce']}  {data.get('action', 'bf16')}  {data.get('id', 'unbound')}  "
            f"${data['rate']}/h  cleanup {deadline}  {status}",
            file=output,
        )


def _accepted_checkpoints(names, input_func, output):
    """Select and check every conversion input before any rental."""
    selected = {}
    for name in names:
        preset = load_preset(name)
        for checkpoint_id in checkpoint_ids(preset):
            print(f"  {name} checkpoint: {checkpoint_id}", file=output)
        checkpoint = input_func(f"{name} checkpoint ID> ").strip()
        job._require(checkpoint not in selected.values(), "Duplicate checkpoint")
        _checked_inputs(checkpoint, preset, quantize=True)
        selected[name] = checkpoint
    return selected


def _batch(first, input_func, output, dry_run, *, quantize=False):
    kind = "NVFP4 conversion" if quantize else "BF16"
    extra = input_func(f"Additional {kind} presets (comma separated)> ")
    names = [first, *(load_preset(s.strip()).name for s in extra.split(","))]
    job._require(len(set(names)) == len(names), "Duplicate model")
    width = int(input_func("Concurrent instances (1–2)> "))
    hours = int(input_func("Maximum hours per model (2–5)> "))
    job._require(width in (1, 2) and 2 <= hours <= 5, "Invalid batch limits")
    cap = job.MAX_RATE * hours
    checkpoints = {}
    if quantize:
        checkpoints = _accepted_checkpoints(names, input_func, output)
        total = input_func("Aggregate compute cap in USD, excluding disk> ").strip()
        # Plain digits only: Decimal also accepts NaN, infinities and exponents.
        job._require(
            re.fullmatch(r"[0-9]+(?:\.[0-9]{1,8})?", total) and Decimal(total) > 0,
            "Invalid aggregate compute cap",
        )
        job._require(
            cap * len(names) <= Decimal(total),
            f"Batch needs up to ${cap * len(names)} compute; cap is ${total}",
        )
    runs = {name: secrets.token_hex(10) for name in names}
    for name, nonce in runs.items():
        source = f" from checkpoint {checkpoints[name]}" if quantize else ""
        print(f"{name}: bf16-{nonce}{source}", file=output)
    print(
        f"{width} concurrent {job.TYPE} instances maximum, {hours}h each. "
        f"Up to ${cap * len(names)} compute plus unquoted disk charges. "
        "Each job deletes its VM and disk on exit or 15 min before deadline.",
        file=output,
    )
    if dry_run:
        return 0
    confirm = f"RENT AND DELETE {len(names)} JOBS {runs[first]}"
    if input_func(f"Type {confirm}> ") != confirm:
        return 2
    job._require(
        shutil.disk_usage(".").free >= len(names) * 75 * 10**9,
        "Reserve 75 GB per output",
    )

    def run(name):
        request = dict(
            action="bf16",
            preset=name,
            nonce=runs[name],
            accept_unquoted_disk=True,
        )
        if quantize:
            request.update(
                action="smoke",
                quantize=True,
                delta=not load_preset(name).is_moe,
                checkpoint=checkpoints[name],
            )
        job._start(None, cap, request=request)

    # All jobs in a wave must finish acceptance and cleanup before more spend.
    job.RUNS.mkdir(parents=True, exist_ok=True)
    with job._locked(job.RUNS, "batch.lock"), ThreadPoolExecutor(width) as pool:
        for offset in range(0, len(names), width):
            list(pool.map(run, names[offset : offset + width]))
    return 0


_STEPS = """  bf16            Acquire and run BF16 only
  batch           Run BF16 presets on one or two concurrent rentals
  quantize        Convert an accepted BF16 to NVFP4
  quantize-batch  Convert several on one or two concurrent rentals
  refine          Rebuild BF16 here with the preset's gentler edit, no GPU
  smoke / delta   Two-question GPU check of a recovered BF16
"""


ACTIONS = (
    ("full", "Make BF16 and NVFP4, test both, download, then delete the GPU"),
    ("evaluate", "Test models you already have, then delete the GPU"),
    ("requantize", "Rebuild NVFP4 with the current recipe, test and download it"),
    ("publish", "Check the scores, then release both formats on Hugging Face"),
    ("pages", "Refresh every published model page; weights stay untouched"),
    ("check", "Test the published NVFP4 models with thinking on and with images"),
    ("monitor", "Live view of every GPU, test, download and cost"),
    ("recover", "Resume an interrupted job"),
    ("cleanup", "Delete an interrupted job's GPU"),
    ("more", "Individual steps"),
    ("back", "Choose another model"),
)


def start(cap, request, output):
    """Give the job its own tmux window so the app stays in control."""
    if not os.environ.get("TMUX") or not output.isatty():
        return job._start(None, cap, request=request)
    path = job.RUNS / "requests" / f"{request['nonce']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump({"cap": str(cap), "request": request}, stream)
    label = request["preset"].removeprefix("gemma-4-").removesuffix("-it")
    job._run(
        [
            *("tmux", "new-window", "-d", "-n", f"{label}-{request['action']}"),
            *("-c", str(Path.cwd()), sys.executable, "-m", "kleinpanic.app"),
            *("--job", str(path)),
        ],
        15,
    )
    print("Started in its own tmux window. Choose monitor to watch it.", file=output)


def run_job(path: Path) -> None:
    """One confirmed request. The file is consumed so it cannot rent twice."""
    data = job._json(path.read_text())
    path.unlink()
    job._start(None, Decimal(data["cap"]), request=data["request"])


def run_control(preset_name, *, input_func, output, dry_run):
    preset = load_preset(preset_name)
    from kleinpanic import brev_family

    if output.isatty():
        from rich.console import Console

        from kleinpanic.brev_screen import menu

        Console(file=output).print(menu(ACTIONS, f"[bold]{preset.name}[/]"))
    else:
        print(f"Brev · selected: {preset.name}", file=output)
        for key, text in ACTIONS:
            print(f"  {key:<11} {text}", file=output)
    try:
        action = input_func("Action> ").strip().lower()
        if action == "more":
            print(_STEPS, file=output)
            action = input_func("Action> ").strip().lower()
        if action == "back":
            return 0
        if action == "refine":
            from kleinpanic import brev_refine

            if dry_run:
                print(f"Preview: refine · {preset.name} · no rental", file=output)
                return 0
            print(f"New BF16: {brev_refine.refine(preset.name)}", file=output)
            print("Next: requantize", file=output)
            return 0
        if action == "publish":
            from kleinpanic import brev_release

            return brev_release.control(preset.name, input_func, output, dry_run)
        if action in {"evaluate", "requantize"}:
            return brev_family.control(
                input_func, output, dry_run, requantize=action == "requantize"
            )
        if action == "pages":
            from kleinpanic import brev_release

            if dry_run:
                print("Preview: pages · no upload", file=output)
                return 0
            if input_func("Type PUBLISH to update the public pages> ") != "PUBLISH":
                return 2
            for repo in brev_release.refresh_cards():
                print(f"https://huggingface.co/{repo}", file=output)
            return 0
        if action == "check":
            return brev_family.check(input_func, output, dry_run)
        if action == "monitor":
            from kleinpanic.brev_dashboard import monitor

            return monitor(input_func, output, dry_run)
        if action in {"batch", "quantize-batch"}:
            return _batch(
                preset.name,
                input_func,
                output,
                dry_run,
                quantize=action == "quantize-batch",
            )
        if action == "status":
            _journal_status(preset.name, output)
            return 0
        job._require(
            action
            in {"full", "smoke", "delta", "quantize", "bf16", "recover", "cleanup"},
            "Unknown action",
        )
        delta = action == "delta" or (action == "quantize" and not preset.is_moe)
        if delta:
            job._require(not preset.is_moe, "Use smoke for expert checkpoints")
        if dry_run:
            print(f"Preview: {action} · {preset.name} · no rental", file=output)
            return 0
        if action in {"recover", "cleanup"}:
            _journal_status(preset.name, output)
            nonce = input_func("Run ID> ").strip()
            job._require(re.fullmatch("[a-f0-9]{20}", nonce), "Invalid ID")
            data = job._load(job.RUNS / nonce)
            job._require(
                data.get("preset", "gemma-4-31B-it") == preset.name, "Wrong model"
            )
            if (
                input_func(f"Type DELETE {data['name']} to accept teardown> ")
                != "DELETE " + data["name"]
            ):
                return 2
            return job.main([action, nonce, *job.CONSENT])
        checkpoint = None
        if action in {"smoke", "delta", "quantize"}:
            for checkpoint_id in checkpoint_ids(preset):
                print("  checkpoint:", checkpoint_id, file=output)
            checkpoint = input_func("Checkpoint ID> ").strip()
            _checkpoint(checkpoint, preset)
        nonce = input_func("Run ID (blank to generate)> ").strip() or secrets.token_hex(
            10
        )
        job._require(re.fullmatch("[a-f0-9]{20}", nonce), "Invalid run ID")
        hours = int(input_func("Maximum hours (2–5)> "))
        job._require(2 <= hours <= 5, "Invalid hours")
        name = "bf16-" + nonce
        print(
            f"{name} · {job.TYPE} · up to ${job.MAX_RATE}/h × {hours} = "
            f"${job.MAX_RATE * hours} compute plus unquoted disk charges. "
            "Delete VM and disk on completion, failure or 15 min before deadline.",
            file=output,
        )
        if input_func(f"Type RENT AND DELETE {name}> ") != "RENT AND DELETE " + name:
            return 2
        start(
            job.MAX_RATE * hours,
            dict(
                action="smoke" if checkpoint else "bf16",
                quantize=action in {"quantize", "full"},
                evaluate=action == "full",
                delta=delta,
                preset=preset.name,
                checkpoint=checkpoint,
                nonce=nonce,
                accept_unquoted_disk=True,
            ),
            output,
        )
        return 0
    except (
        ValueError,
        KeyError,
        OSError,
        TypeError,
        EOFError,
        KeyboardInterrupt,
    ) as exc:
        print(f"Brev: {exc}. Check output/brev/.runs for cleanup status.", file=output)
        return 1
