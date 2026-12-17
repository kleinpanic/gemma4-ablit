"""Family view and one-rental evaluation of checkpoints already held locally."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from kleinpanic import brev_bf16 as job
from kleinpanic import brev_evaluate as evaluate
from kleinpanic.presets import list_presets, load_preset

ORDER = (
    "gemma-4-E2B-it",
    "gemma-4-E4B-it",
    "gemma-4-12B-it",
    "gemma-4-26B-A4B-it",
    "gemma-4-31B-it",
)


def _json(path: Path):
    try:
        value = job._json(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def family() -> dict[str, dict]:
    """Newest accepted BF16 and NVFP4 per preset, and its newest evaluation."""
    found: dict[str, dict] = {name: {} for name in ORDER if name in list_presets()}
    roots = [p for p in job.OUTPUT.glob("*") if p.is_dir() and not p.is_symlink()]
    for root in sorted(roots, key=lambda p: p.stat().st_mtime):
        if root.name.startswith("."):
            continue
        receipt = _json(root / "checkpoint.json")
        if _json(root / "nvfp4-check.json").get("ok") is True:
            if (entry := found.get(receipt.get("preset", ""))) is not None:
                # The conversion names the exact BF16 it came from.
                entry["bf16"] = receipt["checkpoint"]
                entry["nvfp4"] = root.name
                entry["nonce"] = receipt["nonce"]
                entry["manifest_sha256"] = receipt["manifest_sha256"]
        elif _json(root / "verification.json").get("ok") is True:
            provenance = _json(root / "artifact/provenance.json")
            name = (provenance.get("preset") or {}).get("name", "")
            if name in found:
                refined = _json(root / "refined.json")
                if refined.get("preset") == name:
                    # Replaces the older edit; its NVFP4 no longer applies.
                    found[name] = {
                        "bf16": root.name,
                        **{k: refined[k] for k in ("nonce", "manifest_sha256")},
                    }
                else:
                    found[name].setdefault("bf16", root.name)
    for root in sorted(roots, key=lambda p: p.stat().st_mtime):
        evaluated = _json(root / "evaluated.json")
        for target, row in _json(root / "evaluation.json").items():
            match = re.fullmatch(r"(.+)-(nvfp4|bf16|base)", target)
            if not match or match[1] not in found or not isinstance(row, dict):
                continue
            name, kind = match.groups()
            entry = found[name]
            tested = evaluated.get(name, {"bf16": root.name, "nvfp4": root.name})
            # Scores belong to the exact checkpoint that produced them.
            if kind != "base" and tested.get(kind) != entry.get(kind):
                continue
            scores = entry.setdefault("scores", {})
            old = scores.get(kind, {})
            status = {**old.get("status", {}), **row.get("status", {})}
            scores[kind] = {**old, **row, "status": status}
    return found


def complete(row: dict) -> bool:
    status = row.get("status", {})
    return all(
        status.get(s, {}).get("ok") is True for s in ("responses", *evaluate.SUITES)
    )


def table() -> str:
    lines = [
        f"{'Model':<20} {'BF16':<9} {'NVFP4':<9} {'BF16 test':<11} {'NVFP4 test':<11}"
    ]
    for name, entry in family().items():
        scores = entry.get("scores", {})

        def tested(kind, scores=scores):
            if kind not in scores:
                return "-"
            return "complete" if complete(scores[kind]) else "partial"

        lines.append(
            f"{name:<20} {'made' if 'bf16' in entry else '-':<9} "
            f"{'made' if 'nvfp4' in entry else '-':<9} "
            f"{tested('bf16'):<11} {tested('nvfp4'):<11}"
        )
    return "\n".join(lines)


def _inputs(name: str, entry: dict) -> dict:
    """Reuse the verified differences already computed for conversion."""
    job._require("nonce" in entry, f"{name}: nothing to rebuild; use full")
    run = job.RUNS / entry["nonce"]
    delta, source = run / "delta", run / "bundle/source.json"
    job._require(
        delta.is_dir() and not delta.is_symlink() and source.is_file(),
        f"{name}: no saved differences; its evaluation runs inside full",
    )
    manifest = job.OUTPUT / entry["bf16"] / "artifact.sha256"
    job._require(
        job._digest(manifest, time.time() + 30) == entry["manifest_sha256"],
        f"{name}: BF16 changed since conversion",
    )
    return dict(
        delta=delta,
        source=source,
        manifest=manifest,
        nvfp4=job.OUTPUT / entry["nvfp4"] / "nvfp4.sha256"
        if "nvfp4" in entry
        else None,
    )


def available() -> list[str]:
    names = []
    for name, entry in family().items():
        try:
            _inputs(name, entry)
        except (job.BrevError, OSError, KeyError):
            continue
        names.append(name)
    return names


def finished(name: str, entry: dict) -> list[str]:
    """Versions of this exact checkpoint that need no further testing."""
    return [
        f"{name}-{kind}"
        for kind, row in entry.get("scores", {}).items()
        if complete(row) and "tool" in row and "coherence" in row
    ]


def test_options(name: str) -> dict:
    if load_preset(name).bf16_resident_gb < 50:
        return {}
    return {f"{name}-{kind}": evaluate.SHORT_OPTIONS for kind in ("bf16", "base")} | {
        # The same questions for all three; the small NVFP4 can run more at once.
        f"{name}-nvfp4": {"limits": evaluate.SHORT}
    }


def prepare(directory: Path, request: dict, end: float) -> None:
    if request.get("check"):
        from kleinpanic import brev_check

        return brev_check.prepare(directory, request, end)
    entries = family()
    bundle = directory / "bundle"
    files = [Path("family.json")]
    request["evaluated"] = {}
    for name in request["models"]:
        inputs = _inputs(name, entries[name])
        home = bundle / "family" / name
        home.mkdir(parents=True)
        for source, target in (
            (inputs["source"], "source.json"),
            (inputs["manifest"], "artifact.sha256"),
            (inputs["nvfp4"], "nvfp4.expected"),
        ):
            if source is None:
                job._require(request.get("requantize"), f"{name}: use requantize")
                continue
            shutil.copyfile(source, home / target)
            files.append((home / target).relative_to(bundle))
        staged = directory / "upload" / name / "family" / name
        staged.mkdir(parents=True)
        # Hard links: same filesystem, no second copy of the differences.
        shutil.copytree(inputs["delta"], staged / "delta", copy_function=os.link)
        request["evaluated"][name] = {
            k: entries[name].get(k)
            for k in ("bf16", "nvfp4", "manifest_sha256", "nonce")
        }
    (bundle / "family.json").write_text(json.dumps(request["models"]))
    evaluate.kit(bundle / "evaluate")
    files += [p.relative_to(bundle) for p in (bundle / "evaluate").iterdir()]
    job._bundle_code(directory, files, end)


def fetch_requantized(
    directory: Path, workspace: str, name: str, entry: dict, end: float, where="nvfp4"
) -> str:
    """Download and accept one NVFP4 made by the current recipe."""
    from kleinpanic.brev_control import _verify_quantized

    identity = f"{workspace}-{load_preset(name).family_variant.lower()}"
    final, stage = job.OUTPUT / identity, job.OUTPUT / f".partial-{identity}"
    if final.is_dir():
        return identity
    (stage / "nvfp4").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage) as temp:
        job._transfer(directory, end, Path(temp), f"{where}/{name}.sha256")
        (Path(temp) / f"{name}.sha256").replace(stage / "nvfp4.sha256")
    job._fetch(directory, end, stage / "nvfp4", f"{where}/{name}/")
    _verify_quantized(stage, name, end)
    (stage / "checkpoint.json").write_text(
        json.dumps(
            {
                "preset": name,
                "checkpoint": entry["bf16"],
                # The run holding the saved differences, so it can be rebuilt.
                "nonce": entry["nonce"],
                "manifest_sha256": entry["manifest_sha256"],
                "workspace": workspace,
                "action": "requantize",
            }
        )
    )
    stage.rename(final)
    print(f"Accepted new NVFP4 for {name}: {final}", flush=True)
    return identity


def recover(directory: Path, data: dict, *, launch: bool) -> Path:
    work, end = data["work_end"], data["delete_at"]
    job._wait_for_ssh(directory, work if launch else end)
    data = job._load(directory)
    if data.get("check"):
        from kleinpanic import brev_check

        return brev_check.recover(directory, data, launch=launch)
    final = job.OUTPUT / data["id"]
    final.mkdir(mode=0o700, exist_ok=True)
    (final / "evaluated.json").write_text(json.dumps(data["evaluated"], indent=1))
    if launch:
        job._ssh(directory, work, "umask 077 && mkdir ~/lab")
        job._transfer(directory, work, directory / "bundle")
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            (Path(temp) / "evaluate").mkdir()
            (Path(temp) / "evaluate/plan.json").write_text(
                json.dumps(
                    {
                        "models": data["models"],
                        "deadline": work - 120,
                        "requantize": bool(data.get("requantize")),
                        "skip": data.get("skip", []),
                        "options": data.get("options", {}),
                    }
                )
            )
            job._transfer(directory, work, Path(temp))
        job._ssh(
            directory,
            work,
            "cd ~/lab && { nohup bash scripts/brev_bf16_remote.sh </dev/null >bootstrap.log 2>&1 & }",
        )
        for name in data["models"]:
            print(f"Uploading {name} differences while the worker runs", flush=True)
            job._transfer(directory, work, directory / "upload" / name)
            job._ssh(directory, work, f"touch ~/lab/family/{name}/uploaded")
    finished, result = "", ""
    while time.time() < work and not result:
        job._wait(work, 20)
        reply = job._poll(
            directory,
            work,
            "cd ~/lab && echo $(ls evaluation/*/complete 2>/dev/null | wc -l) "
            "$(cat result 2>/dev/null)",
        ).split()
        count, result = reply[0], " ".join(reply[1:])
        if count != finished:
            finished = count
            report = evaluate.pull(directory, final, end)
            print(
                f"{count} targets finished; scored so far: {sorted(report)}",
                flush=True,
            )
        if data.get("requantize"):
            _collect_requantized(directory, data, final, work)
    job._metadata(directory, end, final, "run.log")
    report = evaluate.pull(directory, final, end)
    from kleinpanic import brev_check

    brev_check.save(final, {n: e["nvfp4"] for n, e in data["evaluated"].items()})
    print(json.dumps(report, indent=1), flush=True)
    job._require(result == "complete", f"Evaluation incomplete; see {final}/run.log")
    return final


def _collect_requantized(directory, data, final, work) -> None:
    ready = job._poll(
        directory, work, "cd ~/lab && cat nvfp4/ready 2>/dev/null || true"
    ).split()
    for name in ready:
        entry = data["evaluated"][name]
        if "replaced" in entry:
            continue
        new = fetch_requantized(directory, data["id"], name, entry, work)
        data["evaluated"][name] = {**entry, "nvfp4": new, "replaced": entry["nvfp4"]}
        (final / "evaluated.json").write_text(json.dumps(data["evaluated"], indent=1))


def check(read, output, dry_run) -> int:
    """Thinking-on and image checks of the published NVFP4 models."""
    from kleinpanic.brev_control import start
    from kleinpanic.brev_release import published

    names = [n for n, e in family().items() if published(n, e)]
    job._require(names, "Publish a model first")
    nonce = job.secrets.token_hex(10)
    print(
        f"Thinking-on and image checks of {', '.join(names)}, downloaded from "
        f"Hugging Face.\nOne {job.TYPE} for at most 1 hour, up to ${job.MAX_RATE} "
        "compute plus unquoted disk charges. It is deleted when done.",
        file=output,
    )
    if dry_run:
        return 0
    token = f"RENT AND DELETE bf16-{nonce}"
    if read(f"Type {token}> ") != token:
        return 2
    request = dict(
        action="evaluate",
        check=True,
        preset=names[0],
        models=names,
        nonce=nonce,
        accept_unquoted_disk=True,
    )
    start(job.MAX_RATE, request, output)
    return 0


def control(read, output, dry_run, *, requantize=False) -> int:
    names = available()
    job._require(names, "No converted models are ready to evaluate; use full first")
    chosen = read(f"Models to evaluate (blank = {', '.join(names)})> ").strip()
    models = (
        [load_preset(s.strip()).name for s in chosen.split(",")] if chosen else names
    )
    job._require(
        len(set(models)) == len(models) and set(models) <= set(names),
        "Select each available model once",
    )
    hours = int(read("Maximum hours (2–5)> "))
    job._require(2 <= hours <= 5, "Invalid hours")
    nonce = job.secrets.token_hex(10)
    entries = family()
    skip = [t for name in models for t in finished(name, entries[name])]
    if requantize:
        skip = [t for t in skip if not t.endswith("-nvfp4")]
    else:
        job._require(
            all("nvfp4" in entries[name] for name in models),
            "A model has no NVFP4 for its current BF16; use requantize",
        )
    job._require(len(skip) < 3 * len(models), "Everything selected is already tested")
    if skip:
        print("Already tested, skipping: " + ", ".join(skip), file=output)
    print(
        f"BF16, NVFP4 and the original of each: {', '.join(models)}\n"
        + ("NVFP4 is rebuilt with the current recipe first.\n" if requantize else "")
        + f"One {job.TYPE}, up to ${job.MAX_RATE * hours} compute plus unquoted disk "
        "charges. The VM and disk are deleted on completion or failure.",
        file=output,
    )
    if dry_run:
        return 0
    token = f"RENT AND DELETE bf16-{nonce}"
    if read(f"Type {token}> ") != token:
        return 2
    from kleinpanic.brev_control import start

    start(
        job.MAX_RATE * hours,
        dict(
            action="evaluate",
            preset=models[0],
            models=models,
            requantize=requantize,
            skip=skip,
            options={k: v for name in models for k, v in test_options(name).items()},
            nonce=nonce,
            accept_unquoted_disk=True,
        ),
        output,
    )
    return 0
