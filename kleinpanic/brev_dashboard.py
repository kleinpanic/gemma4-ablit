"""Read-only family view. Never take the launcher lock or refresh SSH config."""

import http.client
import json
import math
import re
import select
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from kleinpanic import brev_bf16 as job


def billing_line():
    """Read Brev's organization billing profile in cents, without following redirects."""
    unavailable = "Brev credit unavailable · check active organization and login"
    try:
        home = Path.home() / ".brev"
        org = job._json((home / "active_org.json").read_text())["id"]
        auth = job._json((home / "credentials.json").read_text())
        if (
            not re.fullmatch(r"org-[A-Za-z0-9_-]+", org)
            or auth.get("api_key_org_id") != org
        ):
            return unavailable
        key = auth.get("api_key")
        if not isinstance(key, str) or not key:
            return unavailable
        client = http.client.HTTPSConnection(
            "brevapi.us-west-2-prod.control-plane.brev.dev", timeout=6
        )
        try:
            client.request(
                "GET",
                f"/api/organizations/{org}/billingprofile",
                headers={
                    "Authorization": "Bearer " + key,
                    "Content-Type": "application/json",
                },
            )
            response = client.getresponse()
            if response.status not in (200, 202):
                return unavailable
            cents = json.loads(response.read(1 << 18))["credit_details"][
                "remaining_credits"
            ]
            if type(cents) is not int:
                return unavailable
            return f"Brev credit · active organization ${Decimal(cents) / 100:.2f} · pending usage may lag"
        finally:
            client.close()
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        http.client.HTTPException,
    ):
        return unavailable


def _remote(directory, data, rows):
    wid = data.get("id")
    if rows is None:
        return "provider unavailable"
    if wid not in rows:
        return "not listed"
    name, kind, status = rows[wid]
    if (
        name != data["name"]
        or kind != job.TYPE
        or wid in data["baseline"]
        or sum(row[0] == name for row in rows.values()) != 1
    ):
        return "identity mismatch"
    if status != "RUNNING" or not (directory / "known_hosts").is_file():
        return status
    try:
        ssh, alias = job._ssh_alias(directory, name)
        ssh = [
            flag.replace(
                "StrictHostKeyChecking=accept-new", "StrictHostKeyChecking=yes"
            )
            for flag in ssh
        ]
        line = job._call(
            time.time() + 6,
            *ssh,
            alias,
            "tail -1 ~/lab/run.log | tail -c 512",
        )
    except (ValueError, OSError):
        return "RUNNING · log unavailable"
    match = re.search(r"batch (\d{1,9})/([1-9]\d{0,8})", line)
    if match:
        done, total = map(int, match.groups())
        return f"calibration {done}/{total} ({done / total:.1%})"
    for token, label in (
        ("exit_status=0", "worker done"),
        ("exit_status=", "worker failed"),
        ("rewrite_safetensors", "writing weights"),
        ("compute_refusal_directions", "computing directions"),
        ("Compressing model", "compressing"),
    ):
        if token in line:
            return label
    return status


def _local(data):
    wid = data.get("id")
    if not wid:
        return "provisioning"
    job._require(re.fullmatch(r"[\w-]+", wid), "invalid workspace")
    final = job.OUTPUT / wid
    partial = job.OUTPUT / (".partial-" + wid)
    if final.is_dir() and not final.is_symlink():
        if data.get("quantize"):
            return (
                "NVFP4 recovered"
                if (final / "nvfp4-check.json").is_file()
                else "check pending"
            )
        report = final / "verification.json"
        if report.is_file() and not report.is_symlink():
            return (
                "BF16 accepted"
                if job._json(report.read_text()).get("ok") is True
                else "BF16 rejected"
            )
        return "recovered"
    if partial.is_dir() and not partial.is_symlink():
        size = sum(
            p.stat().st_size
            for p in partial.rglob("*.safetensors")
            if not p.is_symlink()
        )
        return (
            f"partial {size / 1024**3:.2f} GiB"
            if data.get("absent_at")
            else f"transfer {size / 1024**3:.2f} GiB"
        )
    return ""


def snapshot(now, *, live, history, budget=None, since=None):
    lines = []
    listings = {}
    rate = Decimal(0)
    cost = Decimal(0)
    closed_cost = Decimal(0)
    for path in sorted(job.RUNS.glob("*/journal.json")):
        directory = path.parent
        if (
            path.is_symlink()
            or directory.is_symlink()
            or not re.fullmatch("[a-f0-9]{20}", directory.name)
        ):
            continue
        try:
            data = job._load(directory)
            closed = bool(data.get("absent_at"))
            if closed and since is not None and data["absent_at"] >= since:
                closed_cost += Decimal(data["estimated_usd"])
            if closed and not history:
                continue
            hourly = Decimal(data["rate"])
            if closed:
                state = "closed"
                estimate = Decimal(data["estimated_usd"])
            else:
                rate += hourly
                estimate = max(1, math.ceil((now - data["start"]) / 3600)) * hourly
                cost += estimate
                state = "journal open"
                if live:
                    org = data["org"]
                    if org not in listings:
                        try:
                            listings[org] = job._list(org, time.time() + 8)
                        except (OSError, ValueError):
                            listings[org] = None
                    state = _remote(directory, data, listings[org])
            local = _local(data)
            deadline = datetime.fromtimestamp(data["delete_at"], UTC).strftime("%H:%M")
            kind = "NVFP4" if data.get("quantize") else data.get("action", "bf16")
            lines.append(
                f"{data['preset']:<19} {kind:<6} {data.get('id', 'unbound'):<12} {state}  {local}\n"
                f"  {directory.name}   ${estimate:.3f} est / ${data['cap']} cap   cleanup {deadline} UTC"
            )
        except (ValueError, KeyError, TypeError, OSError, ArithmeticError):
            lines.append(
                f"{directory.name}: incomplete journal or receipt · totals may be incomplete"
            )
    head = f"Open journals: ${rate:.3f}/h · ${cost:.3f} rounded since start · excludes disk"
    if budget is not None:
        total = cost + closed_cost
        head += f"\nOpen + closed since monitor start: ${total:.3f} / ${budget:.2f} advisory · {'AT LIMIT' if total >= budget else 'below limit'} · not account balance"
    return "\n".join([head, *lines] if lines else [head, "No matching journals"])


def monitor(read, output, dry_run):
    interval, history, live, budget = 30, False, False, None
    billing = False
    terminal = read is input and sys.stdin.isatty() and output.isatty()
    if terminal and not dry_run:
        from kleinpanic.brev_screen import watch

        return watch()
    error = ""
    since = time.time()
    while True:
        now = time.time()
        view = snapshot(now, live=live, history=history, budget=budget, since=since)
        stamp = datetime.fromtimestamp(now, UTC).strftime("%H:%M:%S UTC")
        if terminal:
            print("\033[2J\033[H", end="", file=output)
        print(
            f"Gemma 4 · Brev family   {stamp}   {interval}s   {'live' if live else 'local'}   history {'on' if history else 'off'}",
            file=output,
        )
        if billing:
            print(billing_line(), file=output)
        print(view, file=output)
        if dry_run:
            return 0
        print(
            "\nEnter: refresh | live | credit | history | interval 10–600 | budget USD | q: exit",
            file=output,
        )
        if error:
            print(error, file=output)
        print("monitor> ", end="", file=output, flush=True)
        if terminal and not select.select([sys.stdin], [], [], interval)[0]:
            continue
        try:
            command = read("").strip().lower()
        except EOFError:
            return 0
        error = ""
        if command == "q":
            return 0
        if command == "live":
            live = not live
        elif command == "credit":
            billing = not billing
        elif command == "history":
            history = not history
        elif (
            re.fullmatch(r"interval [0-9]{2,3}", command)
            and 10 <= int(command[9:]) <= 600
        ):
            interval = int(command[9:])
        elif (
            re.fullmatch(r"budget [0-9]{1,7}(?:\.[0-9]{1,2})?", command)
            and Decimal(command[7:]) > 0
        ):
            budget = Decimal(command[7:])
        elif command:
            error = "Invalid command or value"
