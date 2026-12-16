"""Standalone terminal app for the one-rental Gemma 4 workflow."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from kleinpanic import brev_family
from kleinpanic.brev_bf16 import _interrupt
from kleinpanic.brev_control import run_control, run_job
from kleinpanic.presets import list_presets


def choose(read, output, dry_run=False) -> str | None:
    names = [n for n in brev_family.ORDER if n in list_presets()]
    if output.isatty():
        from rich.console import Console

        from kleinpanic import brev_screen

        console = Console(file=output)
        console.clear()
        console.print(brev_screen.models())
        choices = [(str(i), name) for i, name in enumerate(names, 1)]
        running = len(brev_screen.open_runs())
        choices += [("m", f"Live monitor ({running} running)"), ("q", "Quit")]
        console.print(brev_screen.menu(choices, "[bold]Gemma 4[/]"))
    else:
        print(f"\nGemma 4 family\n\n{brev_family.table()}\n", file=output)
        for number, name in enumerate(names, 1):
            print(f"  {number}. {name}", file=output)
    answer = read("Choose> ").strip()
    if answer.lower() in {"q", "quit"}:
        return None
    if answer.lower() in {"m", "monitor"}:
        from kleinpanic.brev_dashboard import monitor

        monitor(read, output, dry_run)
        return ""
    if answer.isdigit() and 1 <= int(answer) <= len(names):
        return names[int(answer) - 1]
    if answer in names:
        return answer
    print("Choose a listed model.", file=output)
    return ""


def main(argv=None, *, read=input, output=None) -> int:
    output = output or sys.stdout
    parser = argparse.ArgumentParser(prog="gemma4-ablit", description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="preview every choice without renting"
    )
    parser.add_argument(
        "--status", action="store_true", help="print the table and exit"
    )
    parser.add_argument("--monitor", action="store_true", help="open the live view")
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not Path("scripts/brev_bf16_remote.sh").is_file():
        parser.error("run this from the repository root")
    if args.job:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, _interrupt)
        try:
            run_job(args.job)
        except Exception as exc:
            print(f"Job stopped: {type(exc).__name__}: {exc}", file=output)
        read("Job finished. Press Enter to close this window> ")
        return 0
    if args.monitor:
        from kleinpanic.brev_dashboard import monitor

        return monitor(read, output, args.dry_run)
    if args.status:
        print(brev_family.table(), file=output)
        return 0
    while True:
        try:
            name = choose(read, output, args.dry_run)
            if name is None:
                return 0
            if name:
                run_control(name, input_func=read, output=output, dry_run=args.dry_run)
                if output.isatty():
                    read("Press Enter to continue> ")
        except (EOFError, KeyboardInterrupt):
            print(file=output)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
