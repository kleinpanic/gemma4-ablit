"""Offline by default. One paid Brev workspace per private, resumable journal."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal, localcontext
from pathlib import Path

from kleinpanic.brev import BUDGET, MONTH_HOURS, BrevClient, BrevError

TYPE = "massedcompute_A100_sxm4_80G"
CALIBRATION_SHA256 = "b4011ba91f98fec0fe2b977622260220bcd0d9757e908b0c590ff9a98ea28e5d"
MAX_RATE = Decimal("1.716")
OUTPUT = Path("output/brev")
RUNS = OUTPUT / ".runs"
PYTHON = Path(".venv/bin/python")
CONSENT = ["--execute", "--accept-cost-and-cleanup"]
HOUR = 3600
RECOVERY = 90 * 60
DELETION = 15 * 60
TOOLS = ("brev", "rsync", "ssh", "loginctl", "systemd-run", "systemctl")
_PROVISION = threading.Lock()


class CommandFailed(BrevError):
    """Failure at the sole subprocess boundary; never echo remote output."""


def _run(argv: list[str], timeout: float, *, cwd: Path | None = None) -> str:
    from kleinpanic.preflight import preflight_subprocess_command

    preflight_subprocess_command(argv, boundary_id="BND-024")
    if not math.isfinite(timeout) or timeout <= 0:
        raise BrevError("Phase deadline reached")
    try:
        return subprocess.run(
            argv,
            cwd=cwd,
            shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        ).stdout
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise CommandFailed(f"{Path(argv[0]).name} failed or timed out") from None


def _call(end, *args, limit=30):
    return _run(list(args), min(limit, end - time.time()))


def _wait(end, seconds=10):
    remaining = end - time.time()
    if remaining <= 0:
        raise BrevError("Phase deadline reached")
    time.sleep(min(seconds, remaining))


def _require(condition, message):
    if not condition:
        raise BrevError(message)


def _json(text):
    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "Duplicate JSON key")
        return obj

    def invalid(_):
        raise BrevError("Invalid JSON number")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def _org(end):
    table = re.sub(r"\x1b\[[0-9;]*m", "", _call(end, "brev", "org", "ls"))
    active = [
        line.split() for line in table.splitlines() if line.lstrip().startswith("*")
    ]
    _require(
        len(active) == 1
        and len(active[0]) >= 3
        and active[0][0] == "*"
        and re.fullmatch(r"[\w-]+", active[0][-1]),
        "Cannot identify active Brev org",
    )
    return active[0][-1]


def _list(org, end):
    _require(_org(end) == org, "Brev org changed")
    payload = _json(_call(end, "brev", "ls", "--json"))
    _require(
        isinstance(payload, dict) and "workspaces" in payload, "Invalid Brev listing"
    )
    rows = payload["workspaces"]
    if rows is None:
        return {}
    _require(isinstance(rows, list), "Invalid workspaces")
    result = {}
    for row in rows:
        _require(
            isinstance(row, dict)
            and all(
                isinstance(row.get(k), str) and row[k].strip()
                for k in ("id", "name", "status", "instance_type")
            )
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", row["id"])
            and row["id"] not in result
            and row.get("organizationId", org) == org,
            "Invalid workspace",
        )
        result[row["id"]] = (row["name"], row["instance_type"], row["status"])
    return result


def _price(end, quote, *, accept_unquoted_disk=False):
    raw = _call(end, "brev", "search", "gpu", "--json")
    offers = [o for o in BrevClient(lambda: raw).search_gpu() if o.type == TYPE]
    _require(len(offers) == 1, "Expected exactly one matching offer")
    row = next(r for r in _json(raw) if r["type"] == TYPE)
    o = offers[0]
    _require(
        row.get("available", True) is True
        and "A100" in o.gpu_name.upper()
        and o.gpu_count == 1
        and o.vram_per_gpu_gb >= 80
        and (o.ram_gb or 0) >= 100
        and o.disk_min_gb == o.disk_max_gb == 625,
        "Unavailable or mismatched A100",
    )
    with localcontext(prec=100, rounding=ROUND_CEILING):
        minimum = o.price_per_hour
        if o.disk_price_per_gb_mo:
            minimum += 625 * o.disk_price_per_gb_mo / MONTH_HOURS
        else:
            _require(
                quote is not None or accept_unquoted_disk,
                "Disk billing unknown; supply --confirmed-all-in USD_PER_HOUR",
            )
        rate = minimum if quote is None else quote
        _require(minimum <= rate <= MAX_RATE, "Live rate exceeds quote or $1.716/h")
    return o, rate


def _digest(path, end):
    _require(
        not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1,
        "Expected unlinked regular file",
    )
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 << 20):
            _require(time.time() < end, "Hash deadline reached")
            digest.update(block)
    return digest.hexdigest()


def _manifest(root, paths, end):
    return "".join(f"{_digest(root / p, end)}  {p}\n" for p in sorted(paths))


def _bundle(directory, end):
    calibration = directory / "materialized"
    _call(
        end,
        str(PYTHON.absolute()),
        "scripts/materialize_phase02_calibration.py",
        "--output-dir",
        str(calibration),
        limit=900,
    )
    bundle = directory / "bundle"
    (bundle / "calibration").mkdir(parents=True)
    files = [
        Path("calibration/calibration.jsonl"),
        Path("calibration/calibration-summary.json"),
    ]
    for rel in files:
        src = calibration / rel.name
        _require(src.is_file() and not src.is_symlink(), "Missing calibration")
        shutil.copyfile(src, bundle / rel)
    _require(
        _json((bundle / files[1]).read_text())["deduplicated_row_count"] == 27745,
        "Unexpected calibration summary",
    )
    with (bundle / files[0]).open() as rows:
        count = 0
        for row in rows:
            prompt = _json(row)["prompt"]
            _require(
                isinstance(prompt, str) and prompt.strip(), "Invalid calibration prompt"
            )
            count += 1
    _require(count == 27745, "Unexpected calibration size")
    _require(
        _digest(bundle / files[0], end) == CALIBRATION_SHA256,
        "Calibration contents differ from the reference run",
    )
    (bundle / "calibration.sha256").write_text(_manifest(bundle, files, end))
    files.append(Path("calibration.sha256"))
    _bundle_code(directory, files, end)


def _bundle_code(directory, files, end):
    bundle = directory / "bundle"
    sources = [
        p
        for p in Path("kleinpanic").rglob("*.py")
        if all(
            part.isidentifier() and part != "__pycache__"
            for part in p.with_suffix("").parts
        )
    ]
    _require(Path("kleinpanic/abliterate.py") in sources, "Missing package sources")
    for p in [
        *sources,
        Path("kleinpanic/stage0_base_provenance.json"),
        Path("scripts/verify_gemma4_bf16_snapshot.py"),
        Path("scripts/brev_bf16_remote.sh"),
        Path("scripts/verify_phase02_artifact.py"),
        Path("requirements.txt"),
    ]:
        _require(
            p.absolute() == p.resolve()
            and p.is_file()
            and p.stat().st_nlink == 1
            and (p.name == "__init__.py" or p.stat().st_size),
            "Unsafe or missing bundle file",
        )
        (bundle / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, bundle / p)
        files.append(p)
    (directory / "bundle.sha256").write_text(_manifest(bundle, files, end))


def _save(directory, data):
    temp = directory / "journal.tmp"
    with temp.open("w") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(directory / "journal.json")
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _locked(directory, name):
    with (directory / name).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BrevError(f"{name} already active; retry using journal") from None
        yield


def _load(directory):
    data = _json((directory / "journal.json").read_text())
    _require(
        data["name"] == "bf16-" + directory.name and data["nonce"] == directory.name,
        "Journal identity mismatch",
    )
    return data


def _owner(directory, data, end, *, deleting=False):
    """Caller holds lifecycle lock. A lost create response is never retried."""
    rows = _list(data["org"], end)
    ids = [key for key, row in rows.items() if row[0] == data["name"]]
    wid = data.get("id")
    if not ids and wid not in rows:
        if wid:
            _require(deleting, "Bound ID disappeared")
            return None
        return "pending"
    _require(
        len(ids) == 1
        and ids[0] not in data["baseline"]
        and wid in (None, ids[0])
        and rows[ids[0]][1] == TYPE
        and all(row[0] != ids[0] for row in rows.values()),
        "Ambiguous or changed workspace identity",
    )
    if not wid:
        data.update(id=ids[0], bound_at=time.time())
        _save(directory, data)
        print("Bound workspace:", data["name"], data["id"], flush=True)
    return rows[ids[0]][2].upper()


def _ready(directory, end):
    while True:
        with _locked(directory, "lifecycle.lock"):
            data = _load(directory)
            _require(
                "create_at" in data and not data.get("closing"), "Not an active run"
            )
            status = _owner(directory, data, end)
            if status == "RUNNING":
                return data
            _require(
                status not in ("FAILED", "ERROR", "STOPPED", "DELETING"),
                "Workspace not runnable",
            )
        _wait(end)


def _cleanup(directory):
    with _locked(directory, "lifecycle.lock"):
        data = _load(directory)
        if data.get("disarmed"):
            return
        end = (
            min(time.time() + 180, data["deadline"])
            if time.time() < data["deadline"] - 30
            else time.time() + 180
        )
        data["closing"] = True
        _save(directory, data)
        requested = False
        while "create_at" in data:
            status = _owner(directory, data, end, deleting=True)
            if status is None:
                break
            if status not in ("pending", "DELETING") and not requested:
                print("Deleting owned workspace", data["name"], data["id"], flush=True)
                try:
                    _call(end, "brev", "delete", data["id"])
                except CommandFailed:
                    pass  # A timeout can mean the deletion was accepted.
                requested = True
            _wait(end)
        data["absent_at"] = time.time()
        elapsed = max(0, time.time() - data["start"])
        hours = (Decimal(str(elapsed)) / HOUR).to_integral_value(rounding=ROUND_CEILING)
        data["estimated_usd"] = str(
            hours * Decimal(data["rate"]) if "create_at" in data else 0
        )
        _save(directory, data)
        _call(end, "systemctl", "--user", "stop", data["name"] + ".timer")
        data["disarmed"] = True
        _save(directory, data)


def _arm(data):
    end = data["work_end"]
    name = data["name"]
    _require(
        _call(
            end, "loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value"
        ).strip()
        == "yes",
        "systemd user lingering required",
    )
    _call(
        end,
        "systemd-run",
        "--user",
        "--unit=" + name,
        "--on-calendar=@" + str(int(data["delete_at"])),
        "--on-unit-inactive=120s",
        "--timer-property=AccuracySec=1s",
        "--working-directory=" + str(Path.cwd()),
        "--setenv=PATH=" + os.environ["PATH"],
        str(PYTHON.absolute()),
        "-m",
        "kleinpanic.brev_bf16",
        "cleanup",
        data["nonce"],
        *CONSENT,
    )
    _require(
        _call(end, "systemctl", "--user", "is-active", name + ".timer").strip()
        == "active",
        "Cleanup timer not active",
    )


def _transport(directory, end):
    data = _ready(directory, end)
    return _ssh_alias(directory, data["name"])


def _ssh_alias(directory, alias):
    config = Path.home() / ".brev/ssh_config"
    _require(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", alias)
        and config.is_file()
        and len(re.findall(rf"(?im)^Host[ \t]+{alias}[ \t]*$", config.read_text()))
        == 1,
        "Missing or ambiguous refreshed Brev SSH alias",
    )
    ssh = [
        "ssh",
        "-F",
        str(config),
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=20",
        "-oServerAliveInterval=30",
        "-oServerAliveCountMax=4",
        "-oControlPath=none",
        "-oForwardAgent=no",
        "-oStrictHostKeyChecking=accept-new",
        "-oUserKnownHostsFile=" + str(directory.absolute() / "known_hosts"),
    ]
    return ssh, alias


def _ssh(directory, end, command):
    ssh, alias = _transport(directory, end)
    return _call(end, *ssh, alias, command, limit=60)


def _poll(directory, end, command):
    """Read-only probe. A brief outage must not destroy hours of paid work."""
    for attempt in range(1, 7):
        try:
            return _ssh(directory, end, command).strip()
        except BrevError as exc:
            # Another reader, such as a monitor, can briefly hold the lock.
            busy = "already active" in str(exc)
            if not busy and not isinstance(exc, CommandFailed):
                raise
            if attempt == 6 or time.time() >= end - 60:
                raise
            print(f"Worker probe failed ({attempt}/6); retrying", flush=True)
            _wait(end, 20)
    raise BrevError("Worker unreachable")


def _wait_for_ssh(directory, end):
    """RUNNING can precede SSH readiness. Never replay a mutating command."""
    _ready(directory, end)
    deadline = min(end, time.time() + 240)
    for attempt in range(1, 13):
        try:
            with _PROVISION:
                _call(deadline, "brev", "refresh")
            _ssh(directory, deadline, "true")
            return
        except CommandFailed as exc:
            if attempt == 12 or time.time() >= deadline:
                raise CommandFailed(
                    f"SSH readiness failed after {attempt} probes: {exc}"
                ) from exc
            print(f"Workspace not reachable yet ({attempt}/12): {exc}", flush=True)
            _wait(deadline)


def _transfer(directory, end, local, *remote):
    for attempt in range(3):
        ssh, alias = _transport(directory, end)
        paths = (
            [alias + ":lab/" + name for name in remote] + [str(local) + "/"]
            if remote
            else [str(local) + "/", alias + ":lab/"]
        )
        try:
            _call(
                end,
                "rsync",
                "-rt",
                "--partial",
                "--append-verify",
                "--timeout=180",
                "-e",
                shlex.join(ssh),
                *paths,
                limit=end - time.time(),
            )
            return
        except CommandFailed:
            if attempt == 2:
                raise
            _wait(end)


STREAMS, CHUNK = 6, 64 << 20


def _fetch(directory, end, local, remote):
    """Resume through dropped networks; give up after five tries with no progress."""
    had, stuck = -1, 0
    while True:
        try:
            return _fetch_once(directory, end, local, remote)
        except BrevError as exc:
            have = sum(p.stat().st_size for p in local.iterdir() if p.is_file())
            stuck = 0 if have > had else stuck + 1
            had = have
            if stuck == 5 or time.time() >= end - 120:
                raise
            print(f"Download interrupted, resuming: {exc}", flush=True)
            _wait(end, 20)


def _fetch_once(directory, end, local, remote):
    """Download a checkpoint folder, pulling large files over several streams.

    One SSH stream is far slower than most links, and the rental bills by the
    minute. Chunks are appended in order, so a partial file is always a valid
    prefix that this or rsync can resume. SHA-256 is checked by the caller.
    """
    ssh, alias = _transport(directory, end)
    folder = "~/lab/" + remote

    def chunk(name, start, size):
        command = f"tail -c +{start + 1} {folder}{shlex.quote(name)} | head -c {size}"
        for attempt in range(4):
            try:
                data = subprocess.run(
                    [*ssh, alias, command],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=max(1, min(600, end - time.time())),
                ).stdout
                if len(data) == size:
                    return data
            except subprocess.TimeoutExpired:
                pass
            _wait(end, 3 * (attempt + 1))
        raise CommandFailed(f"Could not download {name}")

    listing = _poll(
        directory,
        end,
        f"find {folder} -maxdepth 1 -name '*.safetensors' -size +{CHUNK}c "
        "-printf '%f %s\\n'",
    )
    with ThreadPoolExecutor(STREAMS) as pool:
        for line in sorted(listing.splitlines()):
            name, size = line.rsplit(" ", 1)
            target = local / name
            if Path(name).name != name or target.is_symlink():
                raise ValueError("unsafe remote file name")
            with target.open("ab") as output:
                offsets = iter(range(output.tell(), int(size), CHUNK))
                waiting = deque()
                while True:
                    while (
                        len(waiting) < STREAMS
                        and (at := next(offsets, None)) is not None
                    ):
                        waiting.append(
                            pool.submit(chunk, name, at, min(CHUNK, int(size) - at))
                        )
                    if not waiting:
                        break
                    try:
                        output.write(waiting.popleft().result())
                    except BrevError:
                        for queued in waiting:
                            queued.cancel()
                        raise
    _transfer(directory, end, local, remote)


def _metadata(directory, end, stage, *names):
    # --append-verify skips equal-sized or longer local files. Never let a
    # previous interrupted attempt supply a stale completion marker or manifest.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        fresh = Path(tmp)
        try:
            _transfer(directory, end, fresh, *names)
            _require(
                all(
                    (fresh / n).is_file() and not (fresh / n).is_symlink()
                    for n in names
                ),
                "Missing remote evidence",
            )
        finally:
            for name in names:
                p = fresh / name
                if p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1:
                    p.replace(stage / name)


def _verify(stage, end, request=None):
    root = stage / "artifact"
    _require(root.is_dir() and not root.is_symlink(), "Invalid artifact root")
    files = {}
    for line in (stage / "artifact.sha256").read_text().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([\w.-]+(?:/[\w.-]+)*)", line, re.ASCII)
        if not match:
            raise BrevError("Malformed artifact manifest")
        digest, name = match.groups()
        _require(
            not {".", ".."} & set(name.split("/")) and name not in files,
            "Unsafe artifact manifest",
        )
        files[name] = digest
    seen = set()
    for p in root.rglob("*"):
        _require(not p.is_symlink(), "Artifact link")
        _require(p.is_file(), "Expected flat regular artifact files")
        name = p.relative_to(root).as_posix()
        _require(
            name in files and p.stat().st_size and _digest(p, end) == files[name],
            "Artifact checksum mismatch",
        )
        seen.add(name)
    _require(seen == set(files), "Incomplete artifact")
    request = request or {}
    source = request.get("source_hashes")
    if source:
        expected = set(source) | {"provenance.json", ".kleinpanic-abliteration-output"}
        _require(
            all(
                files.get(name) == digest
                for name, digest in source.items()
                if not name.endswith(".safetensors")
            ),
            "Source metadata mismatch",
        )
    else:
        expected = {
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
            "model.safetensors.index.json",
            "provenance.json",
            ".kleinpanic-abliteration-output",
        }
    _require(seen == expected, "Unexpected artifact file set")
    provenance = _json((root / "provenance.json").read_text())
    if source:
        _require(
            provenance.get("preset", {}).get("name") == request["preset"],
            "Wrong recovered preset",
        )
        if request.get("revision"):
            _require(
                provenance.get("source_revision") == request["revision"]
                and provenance.get("source_lfs_sha256")
                == {
                    key: digest
                    for key, digest in source.items()
                    if key.endswith(".safetensors")
                },
                "Wrong recovered source identity",
            )
    shards = {name for name in seen if name.endswith(".safetensors")}
    index = root / "model.safetensors.index.json"
    weights = (
        _json(index.read_text())["weight_map"]
        if index.is_file()
        else {"single": "model.safetensors"}
    )
    _require(
        isinstance(provenance, dict)
        and provenance
        and isinstance(weights, dict)
        and shards
        and shards == set(weights.values()),
        "Invalid provenance or shard index",
    )
    (stage / "verified.log").write_text(
        "".join(f"{name}: OK\n" for name in sorted(seen))
    )
    (stage / "verified-at").write_text(datetime.now(UTC).isoformat() + "\n")


def directions_file(preset):
    """Finished calibration, kept so a later failure never repeats it."""
    return OUTPUT / ".directions" / f"{preset}.safetensors"


def _keep_directions(directory, end, data):
    if not data.get("preset"):
        return
    target = directions_file(data["preset"])
    target.parent.mkdir(mode=0o700, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            _transfer(directory, end, Path(temp), "directions.safetensors")
            (Path(temp) / "directions.safetensors").replace(target)
        print("Calibration saved:", target, flush=True)
    except (BrevError, OSError):
        print("No calibration to save yet", flush=True)


def _recover(directory, *, launch=False):
    data = _load(directory)
    if data.get("action") == "smoke":
        from kleinpanic.brev_control import recover_smoke

        return recover_smoke(directory, data, launch=launch)
    if data.get("action") == "evaluate":
        from kleinpanic.brev_family import recover

        return recover(directory, data, launch=launch)
    end, work = data["delete_at"], data["work_end"]
    phase = work if launch else end
    _wait_for_ssh(directory, phase)
    data = _load(directory)
    if launch:
        print("Uploading bundle to fresh ~/lab and launching remote job", flush=True)
        _ssh(directory, work, "umask 077 && mkdir ~/lab")
        _transfer(directory, work, directory / "bundle")
        _ssh(
            directory,
            work,
            "cd ~/lab && { nohup bash scripts/brev_bf16_remote.sh </dev/null >bootstrap.log 2>&1 & }",
        )
    final = OUTPUT / data["id"]
    stage = OUTPUT / (".partial-" + data["id"])
    _require(
        not os.path.lexists(final) and not stage.is_symlink(),
        "Unsafe output or already published",
    )
    stage.mkdir(mode=0o700, exist_ok=True)
    early = not data.get("quantize")
    while time.time() < work:
        if _poll(directory, work, "cd ~/lab && if test -f result; then cat result; fi"):
            break
        if not early and _poll(
            directory, work, "cd ~/lab && if test -f bf16-ready; then echo ready; fi"
        ):
            early = True
            print("Downloading BF16 while the GPU converts NVFP4", flush=True)
            (stage / "artifact").mkdir(exist_ok=True)
            try:
                _fetch(directory, work, stage / "artifact", "artifact/")
            except BrevError:
                # Includes reaching work_end: recovery still has its own reserve.
                print("Early BF16 download interrupted; will resume", flush=True)
            continue
        _wait(work, 30)
    print("Recovering remote evidence to", stage, flush=True)
    _require(
        all(
            not p.is_symlink()
            and (p.is_dir() or (p.is_file() and p.stat().st_nlink == 1))
            for p in stage.rglob("*")
        ),
        "Unsafe partial tree",
    )
    _metadata(
        directory, end, stage, "result", "run.log", "download.log", "weights.sha256"
    )
    _keep_directions(directory, min(end, time.time() + 120), data)
    if (stage / "result").read_text().strip() == "failed":
        # Earlier bootstrap failures may have no journal yet. Preserve whatever
        # was emitted without spending the recovery reserve retrying absent files.
        try:
            _metadata(
                directory,
                min(end, time.time() + 30),
                stage,
                "kernel.log",
                "earlyoom.log",
                "run.json",
                "oom.json",
            )
        except BrevError:
            print("Incomplete failure evidence:", stage, file=sys.stderr)
    _require(
        (stage / "result").read_bytes() in (b"complete", b"complete\n")
        and (stage / "run.log").read_bytes().splitlines()[-1:] == [b"exit_status=0"],
        "Remote job did not complete",
    )
    _metadata(
        directory,
        end,
        stage,
        "artifact.sha256",
        "smoke.json",
        "oom.json",
        "kernel.log",
        "earlyoom.log",
        "run.json",
        "snapshot.json",
        "calibration-summary.json",
    )
    _require(
        _json((stage / "smoke.json").read_text()).get("generation_checks_passed") == 2
        and _json((stage / "oom.json").read_text()).get("ok") is True,
        "Missing or failed smoke/OOM evidence",
    )
    converted = bool(data.get("quantize")) and not _poll(
        directory, end, "cd ~/lab && if test -f nvfp4.failed; then echo failed; fi"
    )
    evaluating = False
    if converted and data.get("evaluate"):
        from kleinpanic import brev_evaluate

        # The GPU evaluates both formats while the checkpoints download.
        evaluating = brev_evaluate.launch(directory, end)
    if converted:
        # Smaller and needed for release; finish it before the BF16 remainder.
        _metadata(directory, end, stage, "nvfp4.sha256")
        (stage / "nvfp4").mkdir(exist_ok=True)
        _fetch(directory, end, stage / "nvfp4", "nvfp4/")
    (stage / "artifact").mkdir(exist_ok=True)
    _fetch(directory, end, stage / "artifact", "artifact/")
    print("Checking artifact manifest and shard index", flush=True)
    if data.get("revision"):
        _require(
            _json((stage / "snapshot.json").read_text()).get("revision")
            == data["revision"],
            "Wrong source revision",
        )
    _verify(stage, end, data)
    if converted:
        from kleinpanic.brev_control import accept_conversion

        accept_conversion(stage, data, end)
    _require(
        time.time() < end and not os.path.lexists(final),
        "Publication deadline or destination conflict",
    )
    stage.rename(final)
    print("Transfer verified:", final)
    if evaluating:
        brev_evaluate.collect(directory, final, end)
    return final


def _verify_evidence(final: Path) -> None:
    """The CPU-only scan is intentionally outside the rental window."""
    report = final / "verification.json"
    try:
        _run(
            [
                str(PYTHON.absolute()),
                str(Path("scripts/verify_phase02_artifact.py").absolute()),
                "--output-dir",
                "artifact",
                "--snapshot-manifest",
                "snapshot.json",
                "--calibration-summary",
                "calibration-summary.json",
                "--run-manifest",
                "run.json",
                "--oom-verification",
                "oom.json",
                "--write-report",
                report.name,
            ],
            3600,
            cwd=final,
        )
    except CommandFailed:
        raise BrevError(
            f"Local acceptance check failed; artifact retained at {final}"
        ) from None
    _require(_json(report.read_text())["ok"] is True, "Acceptance report failed")
    print("BF16 verification:", report)


def _start(quote, cap, *, request=None):
    for tool in TOOLS:
        _require(shutil.which(tool), f"Missing {tool}")
    _require(shutil.disk_usage(".").free >= 75 * 10**9, "Need 75 GB free")
    _require(RUNS.absolute() == RUNS.resolve(), "Run directory cannot use symlinks")
    nonce = request["nonce"] if request else secrets.token_hex(10)
    _require(re.fullmatch("[a-f0-9]{20}", nonce), "Invalid run ID")
    directory = RUNS / nonce
    directory.mkdir(mode=0o700, parents=True)
    end = time.time() + 1200
    accept_disk = bool(request and request["accept_unquoted_disk"])
    offer, rate = _price(end, quote, accept_unquoted_disk=accept_disk)
    org = _org(end)
    smoke = request and request["action"] == "smoke"
    evaluation = request and request["action"] == "evaluate"
    if request and evaluation:
        from kleinpanic.brev_family import prepare

        prepare(directory, request, end)
    elif smoke:
        from kleinpanic.brev_control import prepare_smoke

        prepare_smoke(directory, request, end)
    else:
        _bundle(directory, end)
        if request:
            from kleinpanic.brev_source import prepare_source

            bundle = directory / "bundle"
            source = prepare_source(request["preset"], bundle)
            request["revision"] = source["revision"]
            request["source_hashes"] = source["hashes"]
            with (directory / "bundle.sha256").open("a") as manifest:
                manifest.write(_manifest(bundle, [Path("source.json")], end))
            if request.get("quantize"):
                (bundle / "quantize-request").touch()
            # The worker checks that its inputs match before reusing this.
            if directions_file(request["preset"]).is_file():
                shutil.copyfile(
                    directions_file(request["preset"]),
                    bundle / "directions.safetensors",
                )
    # Each batch worker must take its baseline after the previous create.
    with _locked(directory, "worker.lock"):
        try:
            with _PROVISION:
                _provision(directory, org, end, cap, quote, offer, rate, request)
            final = _recover(directory, launch=True)
        finally:
            if (directory / "journal.json").is_file():
                _cleanup(directory)
        if not smoke and not evaluation:
            _verify_evidence(final)
            if request and request.get("quantize"):
                _require(
                    (final / "nvfp4").is_dir(),
                    f"NVFP4 conversion failed; BF16 retained at {final}",
                )


def _provision(directory, org, end, cap, quote, offer, rate, request):
    nonce = directory.name
    smoke = request and request["action"] == "smoke"
    accept_disk = bool(request and request["accept_unquoted_disk"])
    rows = _list(org, end)
    name = "bf16-" + nonce
    _require(not any(r[0] == name for r in rows.values()), "Name collision")
    hours = int(cap // MAX_RATE)
    start = time.time()
    deadline = start + hours * HOUR
    light = request and request["action"] == "evaluate"
    reserve = 300 if light or (smoke and not request.get("quantize")) else RECOVERY
    work = deadline - DELETION - reserve
    _require(work > start + 600, "Insufficient budget for reserves")
    data = dict(
        nonce=nonce,
        name=name,
        org=org,
        baseline=list(rows),
        start=start,
        work_end=work,
        delete_at=deadline - DELETION,
        deadline=deadline,
        cap=str(cap),
        rate=str(rate),
    )
    if request:
        data.update(request)
    _save(directory, data)
    print(
        f"Run {nonce}: {directory}/journal.json; {name} ${rate}/h × {hours} billed hours "
        f"= ${rate * hours} estimated; {reserve // 60} min recovery, 15 min destructive cleanup reserve",
        flush=True,
    )
    with _locked(directory, "lifecycle.lock"):
        _arm(data)
        _require(
            _price(work, quote, accept_unquoted_disk=accept_disk) == (offer, rate),
            "Catalog changed before create",
        )
        latest = _list(org, work)
        _require(
            {k: v[:2] for k, v in latest.items()}
            == {k: v[:2] for k, v in rows.items()},
            "Workspace baseline changed",
        )
        data["create_at"] = time.time()
        _save(directory, data)
    _call(work, "brev", "create", name, "--type", TYPE, "--detached", limit=120)


def _interrupt(signum, frame):
    raise BrevError("Interrupted")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "action", nargs="?", default="run", choices=("run", "recover", "cleanup")
    )
    parser.add_argument("run_id", nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--accept-cost-and-cleanup", action="store_true")
    parser.add_argument("--confirmed-all-in")
    parser.add_argument("--cap", default="10")
    args = parser.parse_args(argv)
    try:
        _require(
            re.fullmatch(r"\d+(?:\.\d{1,8})?", args.cap)
            and 0 < Decimal(args.cap) <= BUDGET,
            "Invalid cap",
        )
        if args.confirmed_all_in is not None:
            _require(
                re.fullmatch(r"\d+(?:\.\d{1,8})?", args.confirmed_all_in)
                and 0 < Decimal(args.confirmed_all_in) <= MAX_RATE,
                "Invalid all-in quote",
            )
        _require(
            (args.action == "run" and args.run_id is None)
            or (
                args.action != "run" and re.fullmatch("[a-f0-9]{20}", args.run_id or "")
            ),
            "Invalid run ID",
        )
        if not args.execute:
            print(
                f"Offline {args.action}: {TYPE}, 80 GB GPU, 100 GB RAM, 625 GB disk; "
                f"cap ${args.cap}, ≤$1.716/h rounded up to whole hours including provisioning. "
                "Validate org, catalog, calibration and bundle; arm timer, create, bind ID, "
                "upload ~/lab, launch, check BF16 weights, generation and OOM evidence, "
                "reserve 90 min for rsync and SHA256 verification "
                "to output/brev/.partial-ID → output/brev/ID; delete even on failure "
                "(15 min reserve), confirm absence, disarm. Journal: output/brev/.runs/RUN_ID/journal.json"
            )
            return 0
        _require(args.accept_cost_and_cleanup, "Must supply --accept-cost-and-cleanup")
        if args.action == "run":
            _start(
                Decimal(args.confirmed_all_in) if args.confirmed_all_in else None,
                Decimal(args.cap),
            )
        else:
            _require(
                RUNS.absolute() == RUNS.resolve(), "Run directory cannot use symlinks"
            )
            if not isinstance(args.run_id, str):
                raise BrevError("Missing run ID")
            directory = RUNS / args.run_id
            _require(
                not directory.is_symlink()
                and directory.stat().st_uid == os.getuid()
                and directory.stat().st_mode & 0o077 == 0,
                "Unsafe journal directory",
            )
            if args.action == "cleanup":
                _cleanup(directory)
            else:
                with _locked(directory, "worker.lock"):
                    try:
                        final = _recover(directory)
                    finally:
                        _cleanup(directory)
                    if _load(directory).get("action") not in ("smoke", "evaluate"):
                        _verify_evidence(final)
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RecursionError,
        KeyboardInterrupt,
    ) as exc:
        print(
            str(exc) if isinstance(exc, BrevError) else "Invalid input or I/O failure",
            "— check output/brev/.runs/RUN_ID/journal.json; retry cleanup RUN_ID --execute --accept-cost-and-cleanup if unresolved.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, _interrupt)
    sys.exit(main())
