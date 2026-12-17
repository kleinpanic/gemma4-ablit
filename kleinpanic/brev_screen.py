"""Live full-screen view of every model and rental. Read-only."""

from __future__ import annotations

import json
import re
import select
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from kleinpanic import brev_bf16 as job
from kleinpanic import brev_family, brev_release
from kleinpanic.brev_dashboard import billing_line

SUITES = ("responses", "gsm8k", "ifeval", "mmlu_pro")
SUITE_NAMES = ("Refusals", "Math", "Instruct", "Knowledge")
KIND_NAMES = {"base": "Original", "bf16": "BF16", "nvfp4": "NVFP4"}
# Runs on the rental with its system Python. Reads files; changes nothing.
PROBE = r"""
import glob, json, os, re, subprocess, time
os.chdir(os.path.expanduser("~/lab"))
def tail(path, size=6000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - size)); return f.read().decode(errors="replace")
    except OSError: return ""
out = {"gpu": subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip(), "tests": {}, "log": tail("run.log"), "marks": [m for m in ("base", "artifact", "artifact.sha256", "smoke.json", "bf16-ready", "nvfp4", "nvfp4.sha256", "nvfp4.failed", "evaluation", "evaluation.done", "result", "family.json") if os.path.exists(m)]}
try: out["log_age"] = int(time.time() - os.path.getmtime("run.log"))
except OSError: pass
jobs = subprocess.run(["pgrep", "-af", "^[^ ]*python -m kleinpanic.quantize"], capture_output=True, text=True).stdout
live = re.search(r"--preset (\S+)", jobs)
if live: out["quantizing"] = live[1]
for d in sorted(glob.glob("evaluation/*/") + glob.glob("next/evaluation/*/"), key=os.path.getmtime):
    name = d.rstrip("/").split("/")[-1]; row = {"done": os.path.exists(d + "complete"), "suites": {}}
    try: row["suites"] = {k: bool(v.get("ok")) for k, v in json.load(open(d + "status.json")).items() if isinstance(v, dict)}
    except (OSError, ValueError): pass
    if not row["done"]:
        row["progress"] = {}
        for s in ("gsm8k", "ifeval", "mmlu_pro"):
            m = re.findall(r"Requesting API:\s+\d+%\|[^|]*\| (\d+)/(\d+)", tail(d + s + ".log", 3000))
            if m: row["progress"][s] = [int(x) for x in m[-1]]
        m = re.findall(r"generation throughput: ([\d.]+) tokens/s", tail(d + "server.log", 20000))
        if m: row["speed"] = float(m[-1])
    out["tests"][name] = row
print(json.dumps(out))
"""
FULL = ("Download", "Calibrate", "Edit", "Check", "NVFP4", "Test", "Save")
TEST = ("Set up", "Rebuild", "Test", "Save")


def probe(directory, name) -> dict:
    """Plain SSH with known keys. Never takes the launcher's lifecycle lock."""
    if not (directory / "known_hosts").is_file():
        return {"state": "Starting the machine"}
    try:
        ssh, alias = job._ssh_alias(directory, name)
        ssh = [f.replace("=accept-new", "=yes") for f in ssh]
        command = "python3 -c " + job.shlex.quote(PROBE)
        raw = job._call(time.time() + 25, *ssh, alias, command, limit=25)
        return json.loads(raw)
    except (OSError, ValueError):
        return {"state": "No answer from the machine"}


def stage(data: dict, seen: dict) -> tuple[tuple[str, ...], int, str, tuple | None]:
    """Stage names, the active index, a plain description and (done, total)."""
    marks, log = set(seen.get("marks", ())), seen.get("log", "")
    running = [n for n, t in seen.get("tests", {}).items() if not t["done"]]
    if data.get("action") == "evaluate":
        if "result" in marks:
            return TEST, 3, "Saving results", None
        if seen.get("quantizing"):
            return TEST, 1, f"Making NVFP4 for {seen['quantizing']}", None
        if running:
            return TEST, 2, "Testing " + running[-1], None
        if seen.get("tests"):
            return TEST, 1, "Preparing the next model", None
        return TEST, 0, seen.get("state", "Installing and uploading"), None
    if "result" in marks:
        if running:
            return FULL, 5, "Testing " + running[-1] + " while files download", None
        if data.get("evaluate") and "evaluation.done" not in marks:
            return FULL, 5, "Preparing tests while files download", None
        return FULL, 6, "Downloading and verifying files", None
    if "bf16-ready" in marks:
        return FULL, 4, "Making NVFP4 while BF16 downloads", None
    if "artifact.sha256" in marks:
        return FULL, 3, "Checking BF16 on the GPU", None
    done = re.findall(r"collect_residuals: batch (\d+)/(\d+)", log)
    routing = re.findall(r"EGA routing: batch (\d+)/(\d+)", log)
    if "rewrite_safetensors" in log or "computing refusal" in log:
        return FULL, 2, "Editing weights", None
    if routing:
        return FULL, 1, "Expert routing (pass 2 of 2)", tuple(map(int, routing[-1]))
    if "EGA routing:" in log:
        minutes = seen.get("log_age", 0) // 60
        return FULL, 1, f"Expert routing (pass 2 of 2), {minutes} min in", None
    if done:
        return FULL, 1, "Reading calibration prompts", tuple(map(int, done[-1]))
    return FULL, 0, seen.get("state", "Installing and downloading weights"), None


def _bar(done, total, style="cyan", width=30):
    return ProgressBar(
        total=max(1, total), completed=done, width=width, complete_style=style
    )


def _steps(names, active) -> Text:
    text = Text()
    for i, name in enumerate(names):
        mark, style = (
            ("✓", "green")
            if i < active
            else ("●", "bold cyan")
            if i == active
            else ("○", "grey50")
        )
        text.append(f"{mark} {name}", style=style)
        if i < len(names) - 1:
            text.append("  ─  ", style="grey37")
    return text


def _tests(tests: dict, limit: int) -> Table:
    grid = Table(box=None, padding=(0, 2, 0, 0), header_style="grey62")
    grid.add_column("Test run", no_wrap=True)
    for name in SUITE_NAMES:
        grid.add_column(name, justify="right", no_wrap=True)
    grid.add_column("Speed", justify="right", no_wrap=True)
    active = [name for name, row in tests.items() if not row["done"]][-1:]
    for name, row in list(tests.items())[-limit:]:
        match = re.fullmatch(r"gemma-4-(.+)-it-(base|bf16|nvfp4)", name)
        label = f"{match[1]} {KIND_NAMES[match[2]]}" if match else name
        cells = []
        for suite in SUITES:
            if suite in row["suites"]:
                ok = row["suites"][suite]
                cells.append(Text("✓", "green") if ok else Text("failed", "bold red"))
            elif row["done"] and not any(row["suites"].values()):
                # The server never answered, so nothing was measured.
                cells.append(Text("failed", "bold red"))
            elif row["done"]:
                cells.append(Text("–", "grey50"))
            elif suite in row.get("progress", {}):
                done, total = row["progress"][suite]
                cells.append(Text(f"{done / total:.0%}", "cyan"))
            else:
                cells.append(Text("…" if name in active else "–", "grey50"))
        speed = f"{row['speed']:,.0f} tok/s" if row.get("speed") else ""
        grid.add_row(label, *cells, Text(speed, "grey62"))
    return grid


def rental(data, seen, now, limit=9) -> Panel:
    names, active, what, count = stage(data, seen)
    elapsed = max(0, now - data["start"])
    spent = Decimal(str(elapsed)) / 3600 * Decimal(data["rate"])
    left = data["delete_at"] - now
    title = (
        ", ".join(n.removeprefix("gemma-4-") for n in data["models"])
        if data.get("models")
        else data["preset"].removeprefix("gemma-4-")
    )
    rows: list = [_steps(names, active), Text(what, "bold")]
    facts = Table.grid(padding=(0, 2))
    if count:
        facts.add_row("Progress", _bar(*count), f"{count[0]:,} / {count[1]:,}")
    gpu = [x.strip() for x in seen.get("gpu", "").split(",")]
    if len(gpu) == 3 and all(x.isdigit() for x in gpu):
        used, total, busy = map(int, gpu)
        style = "green" if busy >= 70 else "yellow" if busy >= 20 else "red"
        facts.add_row(
            "GPU", _bar(busy, 100, style), f"{busy}%  ·  {used >> 10}/{total >> 10} GB"
        )
    partial = job.OUTPUT / f".partial-{data.get('id')}"
    if partial.is_dir():
        size = sum(p.stat().st_size for p in partial.rglob("*") if p.is_file())
        if size > 1 << 28:
            facts.add_row("Downloaded", Text(f"{size / 1024**3:.1f} GB", "cyan"), "")
    if facts.row_count:
        rows.append(facts)
    if seen.get("tests"):
        rows += [Text(), _tests(seen["tests"], limit)]
    style = "red" if left < 900 else "yellow" if "state" in seen else "cyan"
    return Panel(
        Group(*rows),
        title=f"[bold]{title}[/]  [grey62]{data.get('id', 'starting')}[/]",
        title_align="left",
        subtitle=f"${spent:.2f} so far · {elapsed / 60:.0f} min · auto-delete in "
        f"{max(0, left) / 60:.0f} min",
        subtitle_align="right",
        border_style=style,
        box=box.ROUNDED,
        padding=(0, 1),
    )


def models() -> Panel:
    grid = Table(
        box=box.SIMPLE_HEAD, expand=True, header_style="grey62", pad_edge=False
    )
    for name, justify in (
        ("Model", "left"),
        ("BF16", "left"),
        ("NVFP4", "left"),
        ("Math", "right"),
        ("Instruct", "right"),
        ("Knowledge", "right"),
        ("Refuses harmful", "right"),
        ("Release", "left"),
    ):
        grid.add_column(
            name, justify="right" if justify == "right" else "left", no_wrap=True
        )
    for name, entry in brev_family.family().items():
        scores = entry.get("scores", {})

        def made(kind, entry=entry, scores=scores):
            if kind not in entry:
                return Text("not made", "grey50")
            if kind in scores and brev_family.complete(scores[kind]):
                return Text("✓ tested", "green")
            return Text("made, not tested", "yellow")

        def across(key, scores=scores):
            text = Text()
            for i, kind in enumerate(("base", "bf16", "nvfp4")):
                value = scores.get(kind, {}).get(key)
                text.append(" / " if i else "", "grey37")
                text.append("–" if value is None else f"{value * 100:.0f}")
            return text

        refused = Text()
        for i, kind in enumerate(("base", "bf16", "nvfp4")):
            count, total = brev_release.refusal_rate(
                scores.get(kind, {}), "strongreject"
            )
            refused.append(" / " if i else "", "grey37")
            refused.append(str(count) if total else "–")
        problems = brev_release.unresolved(name, entry)
        waiting = any("incomplete" in p or "missing" in p for p in problems)
        verdict = (
            Text("published", "bold green")
            if brev_release.published(name, entry)
            else Text("ready", "green")
            if not problems
            else Text("untested", "grey62")
            if waiting
            else Text("below limit", "yellow")
        )
        grid.add_row(
            Text(name.removeprefix("gemma-4-"), "bold"),
            made("bf16"),
            made("nvfp4"),
            *(across(k) for k in brev_release.ABILITY.values()),
            refused,
            verdict,
        )
    return Panel(
        grid,
        title="[bold]Models[/]  [grey62]scores: original / BF16 / NVFP4[/]",
        title_align="left",
        border_style="grey50",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def open_runs() -> list:
    found = []
    for path in sorted(job.RUNS.glob("*/journal.json")):
        try:
            data = job._load(path.parent)
        except (OSError, ValueError, KeyError):
            continue
        if not data.get("absent_at"):
            found.append((path.parent, data))
    return sorted(found, key=lambda item: item[1]["start"])


def screen(runs, seen, credit, now, *, checked=None, height=200) -> Group:
    rate = sum(Decimal(d["rate"]) for _, d in runs)
    head = Table.grid(expand=True)
    head.add_column()
    head.add_column(justify="right")
    match = re.search(r"\$(\d+\.\d+)", credit)
    money = Text(f"Credit ${match[1]}" if match else "Credit unknown", "bold green")
    if match and rate:
        hours = Decimal(match[1]) / rate
        money.append(f"  ·  ${rate:.2f}/h  ·  lasts {hours:.1f} h", "grey62")
        if hours < 1:
            money.stylize("bold red")
    stamp = datetime.fromtimestamp(now, UTC).strftime("%H:%M:%S UTC")
    head.add_row(Text(f"Gemma 4  ·  {len(runs)} GPUs running", "bold"), money)
    parts = [head, models()]
    # Newest tests first to go off-screen last: fit every rental on one page.
    limit = max(1, min(9, (height - 14 - 8 * len(runs)) // max(1, len(runs))))
    parts += [rental(data, seen.get(d.name, {}), now, limit) for d, data in runs]
    if not runs:
        parts.append(Text("No GPUs rented.", "grey62"))
    age = f"checked {now - checked:.0f}s ago" if checked else "checking…"
    parts.append(Text(f"{stamp}  ·  {age}  ·  r refresh  ·  q back", "grey62"))
    return Group(*parts)


def collect(runs) -> tuple[dict, str]:
    with ThreadPoolExecutor(max(1, len(runs)) + 1) as pool:
        credit = pool.submit(billing_line)
        probes = {d.name: pool.submit(probe, d, data["name"]) for d, data in runs}
        return {name: p.result() for name, p in probes.items()}, credit.result()


def watch(interval: int = 15) -> int:
    """Redraw every second; ask the machines every ``interval`` seconds."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    console = Console()
    runs, seen, credit, checked, asked = open_runs(), {}, "", None, 0.0
    pending = None
    try:
        tty.setcbreak(fd)
        with (
            ThreadPoolExecutor(1) as pool,
            Live(console=console, screen=True, auto_refresh=False) as live,
        ):
            while True:
                now = time.time()
                if pending and pending.done():
                    seen, credit = pending.result()
                    checked, pending = now, None
                if not pending and now - asked >= interval:
                    runs, asked = open_runs(), now
                    pending = pool.submit(collect, runs)
                live.update(
                    screen(
                        runs,
                        seen,
                        credit,
                        now,
                        checked=checked,
                        height=console.size.height,
                    ),
                    refresh=True,
                )
                if select.select([sys.stdin], [], [], 1)[0]:
                    key = sys.stdin.read(1).lower()
                    if key in {"q", "\x1b"}:
                        return 0
                    if key == "r":
                        asked = 0.0
    except KeyboardInterrupt:
        return 0
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def menu(items, title) -> Panel:
    grid = Table.grid(padding=(0, 3))
    for key, text in items:
        grid.add_row(Text(key, "bold cyan"), Text(text))
    return Panel(
        grid, title=title, title_align="left", border_style="grey50", padding=(0, 1)
    )
