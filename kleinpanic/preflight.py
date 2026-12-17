"""Defensive preflight gates for the abliteration pipeline.

No torch/transformers dependency — all functions are importable without any ML
runtime and testable on the host without GPU access.
"""

from __future__ import annotations


import json


import math


import os


import re


import threading


from dataclasses import dataclass


from datetime import UTC, datetime


from pathlib import Path


from typing import Any, Callable, Sequence


from kleinpanic.stage_ledger import PipelineAbort  # noqa: F401  (re-exported below)


@dataclass
class OffloadResult:
    ok: bool
    offloaded: list[str]
    gpu_param_count: int
    cpu_param_count: int
    meta_param_count: int
    disk_param_count: int


def _is_gpu_device(value: object) -> bool:
    if isinstance(value, int):
        return True
    if not isinstance(value, str):
        return False
    # Accept "cuda", "cuda:0", "cuda:1", integer strings like "0"
    v = value.strip()
    if v.isdigit():
        return True
    if v == "cuda" or re.match(r"^cuda:\d+$", v):
        return True
    return False


def verify_no_cpu_offload(hf_device_map: dict[str, object]) -> OffloadResult:
    """Check that every parameter in hf_device_map landed on GPU.

    A value is considered offloaded if it is 'cpu', 'meta', 'disk', or any
    non-integer-coercible string that doesn't match a cuda device pattern.
    Integer values or 'cuda:N' strings are considered GPU.
    """
    offloaded: list[str] = []
    gpu_count = 0
    cpu_count = 0
    meta_count = 0
    disk_count = 0

    for name, device in hf_device_map.items():
        if _is_gpu_device(device):
            gpu_count += 1
        elif device == "cpu":
            offloaded.append(name)
            cpu_count += 1
        elif device == "meta":
            offloaded.append(name)
            meta_count += 1
        elif device == "disk":
            offloaded.append(name)
            disk_count += 1
        else:
            # Unknown non-GPU string — treat as offloaded
            offloaded.append(name)
            cpu_count += 1

    return OffloadResult(
        ok=len(offloaded) == 0,
        offloaded=offloaded,
        gpu_param_count=gpu_count,
        cpu_param_count=cpu_count,
        meta_param_count=meta_count,
        disk_param_count=disk_count,
    )


def _parse_meminfo(meminfo_text: str) -> dict[str, int]:
    total_kb: int | None = None
    available_kb: int | None = None
    for line in meminfo_text.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        key = key.strip()
        tokens = raw.strip().split()
        if not tokens or not tokens[0].isdecimal():
            continue
        value = int(tokens[0])
        if key == "MemTotal":
            total_kb = value
        elif key == "MemAvailable":
            available_kb = value
    if total_kb is None or available_kb is None:
        raise ValueError("missing MemTotal or MemAvailable in meminfo")
    return {"total_kb": total_kb, "available_kb": available_kb}


class UmaMonitor:
    """Background UMA pressure sampler.

    Samples /proc/meminfo on an interval. Emits warnings below 20 GB available
    and sets abort flag below 5 GB available.
    """

    WARN_AVAILABLE_GB = 20.0
    ABORT_AVAILABLE_GB = 5.0

    def __init__(
        self,
        *,
        interval_seconds: float = 30.0,
        meminfo_path: str = "/proc/meminfo",
        trace_path: Path | None = None,
        on_abort: "Callable[[dict[str, Any]], None] | None" = None,
    ) -> None:
        self._interval = interval_seconds
        self._meminfo_path = meminfo_path
        self._trace_path = trace_path
        self._on_abort = on_abort
        self._samples: list[dict[str, Any]] = []
        self._abort = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def sample(self) -> dict[str, Any]:
        """Take a single UMA sample and append it to internal log. Returns sample dict."""
        timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            text = Path(self._meminfo_path).read_text(encoding="utf-8")
            stats = _parse_meminfo(text)
        except (OSError, ValueError) as exc:
            # CR-03: fail closed. An unreadable /proc/meminfo cannot prove the
            # UMA is safe, and reads fail (EINTR/ENOMEM) exactly under the
            # pressure this monitor exists to catch. Unknown is recorded as
            # None — never a fabricated 0 that looks critical yet enforces
            # nothing — and the abort path fires as if critical.
            entry: dict[str, Any] = {
                "timestamp": timestamp,
                "error": str(exc),
                "total_kb": None,
                "available_kb": None,
                "used_kb": None,
                "available_pct": None,
                "warning": "meminfo_unreadable",
            }
            with self._lock:
                self._abort = True
                self._samples.append(entry)
            self._fire_abort(entry)
            return entry

        total_kb = stats["total_kb"]
        available_kb = stats["available_kb"]
        used_kb = total_kb - available_kb
        available_pct = (available_kb / total_kb * 100.0) if total_kb > 0 else 0.0
        available_gb = available_kb / (1024 * 1024)

        warning: str | None = None
        critical = available_gb < self.ABORT_AVAILABLE_GB
        if critical:
            warning = "critical_uma_low"
            with self._lock:
                self._abort = True
        elif available_gb < self.WARN_AVAILABLE_GB:
            warning = "low_uma_available"

        entry = {
            "timestamp": timestamp,
            "total_kb": total_kb,
            "available_kb": available_kb,
            "used_kb": used_kb,
            "available_pct": available_pct,
            "warning": warning,
        }
        with self._lock:
            self._samples.append(entry)
        if critical:
            self._fire_abort(entry)
        return entry

    def _fire_abort(self, entry: dict[str, Any]) -> None:
        # Fire the abort hook outside the lock so the monitor thread can kill
        # a runaway container even if it has stopped emitting stdout (a stuck
        # OOMing process never advances run_streaming's read loop, so
        # enforcement must come from here, not the consumer).
        #
        # CR-02: re-fire on EVERY critical/blind sample. `docker kill` is
        # best-effort (check=False), so a single failed — or silently failed —
        # kill must not permanently disarm host protection. Re-killing an
        # already-dead container is a harmless no-op; a survivor gets retried
        # until UMA recovers or it is gone.
        if self._on_abort is None:
            return
        try:
            self._on_abort(entry)
        except Exception as exc:
            # Surface the failure on the recorded sample (never silent) while
            # keeping the sampler thread alive so the next sample retries.
            entry["abort_hook_error"] = f"{type(exc).__name__}: {exc}"

    def summary(self) -> dict[str, int]:
        """Roll up the recorded samples into {peak, sample_count, mean} used-kb.

        Pure accessor over the existing ``_samples`` list — never reads
        /proc/meminfo. Blind samples (used_kb is None, recorded fail-closed when
        a read failed) are excluded from the peak/mean so a single unreadable
        probe cannot fabricate a 0 or crash the rollup. An empty (or all-blind)
        set returns zeros, not None, and never divides by zero.
        """
        with self._lock:
            used = [
                s["used_kb"] for s in self._samples if isinstance(s.get("used_kb"), int)
            ]
        if not used:
            return {"peak_uma_used_kb": 0, "sample_count": 0, "mean_uma_used_kb": 0}
        return {
            "peak_uma_used_kb": max(used),
            "sample_count": len(used),
            "mean_uma_used_kb": sum(used) // len(used),
        }

    def peak(self) -> int:
        """Peak recorded used-kb across samples (0 when none). See summary()."""
        return self.summary()["peak_uma_used_kb"]

    def should_abort(self) -> bool:
        with self._lock:
            return self._abort

    def flush_trace(self) -> None:
        """Write accumulated samples to trace_path as JSONL."""
        if self._trace_path is None:
            return
        with self._lock:
            samples = list(self._samples)
        self._trace_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(s) for s in samples]
        self._trace_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )

    def start(self) -> None:
        """Start background sampling thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop background sampling thread and flush trace."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval + 5.0)
        self.flush_trace()

    def _loop(self) -> None:
        while not self._stop_event.wait(timeout=self._interval):
            self.sample()


@dataclass(frozen=True)
class QuantizeDriverUmaGate:
    command: tuple[str, ...]
    trace_path: Path
    interval_seconds: float


@dataclass(frozen=True)
class SubprocessCommandGate:
    command: tuple[str, ...] | str
    shell: bool


def _normalize_subprocess_argv(
    command: Sequence[str | os.PathLike[str]],
    *,
    boundary_id: str,
) -> tuple[str, ...]:
    if not command:
        raise PipelineAbort(f"BOUNDARY/subprocess: argv is empty. See {boundary_id}.")
    normalized: list[str] = []
    for part in command:
        if isinstance(part, bytes):
            raise PipelineAbort(
                f"BOUNDARY/subprocess: argv segment must not be bytes. See {boundary_id}."
            )
        if isinstance(part, os.PathLike):
            value = os.fspath(part)
        elif isinstance(part, str):
            value = part
        else:
            raise PipelineAbort(
                "BOUNDARY/subprocess: argv segments must be str or PathLike, "
                f"not {type(part).__name__}. See {boundary_id}."
            )
        if "\x00" in value:
            raise PipelineAbort(
                f"BOUNDARY/subprocess: argv segment contains NUL. See {boundary_id}."
            )
        if not value:
            raise PipelineAbort(
                f"BOUNDARY/subprocess: argv contains an empty segment. See {boundary_id}."
            )
        normalized.append(value)
    return tuple(normalized)


def preflight_subprocess_command(
    command: Sequence[str | os.PathLike[str]] | str,
    *,
    shell: bool = False,
    boundary_id: str = "BND-009",
) -> SubprocessCommandGate:
    """Validate command shape before the shared subprocess runner boundary.

    BND-009: non-shell subprocesses must receive explicit list-form argv; the
    only shell path is the user-confirmed custom command route, where the shell
    command must be a non-empty string. This catches wrong command shape before
    ``subprocess.Popen``/``subprocess.run`` can interpret it differently.
    """
    if not isinstance(shell, bool):
        raise PipelineAbort(
            f"BOUNDARY/subprocess: shell must be bool. See {boundary_id}."
        )
    if shell:
        if not isinstance(command, str):
            raise PipelineAbort(
                f"BOUNDARY/subprocess: shell=True requires a command string. See {boundary_id}."
            )
        if "\x00" in command:
            raise PipelineAbort(
                f"BOUNDARY/subprocess: shell command contains NUL. See {boundary_id}."
            )
        if not command.strip():
            raise PipelineAbort(
                f"BOUNDARY/subprocess: shell command is empty. See {boundary_id}."
            )
        return SubprocessCommandGate(command=command, shell=True)
    if isinstance(command, str | bytes):
        raise PipelineAbort(
            f"BOUNDARY/subprocess: shell=False requires list-form argv, not a shell string. See {boundary_id}."
        )
    if not isinstance(command, Sequence):
        raise PipelineAbort(
            f"BOUNDARY/subprocess: command must be a sequence. See {boundary_id}."
        )
    return SubprocessCommandGate(
        command=_normalize_subprocess_argv(command, boundary_id=boundary_id),
        shell=False,
    )


def preflight_quantize_driver_uma_monitor(
    command: Sequence[str],
    *,
    trace_path: Path,
    interval_seconds: float,
) -> QuantizeDriverUmaGate:
    """Fail closed before launching the long Stage-4 quantize driver.

    BND-014: the llm-compressor driver must run under an UMA monitor with a
    real trace file and a positive finite cadence; the caller wires the
    returned values directly into ``UmaMonitor`` and ``subprocess.Popen``.
    """
    if isinstance(command, str | bytes):
        raise PipelineAbort(
            "BOUNDARY/quantize-driver: command must be argv, not a shell string. See BND-014."
        )
    if not isinstance(command, Sequence):
        raise PipelineAbort(
            "BOUNDARY/quantize-driver: command must be a sequence. See BND-014."
        )
    normalized = tuple(str(part) for part in command)
    if not normalized:
        raise PipelineAbort(
            "BOUNDARY/quantize-driver: command argv is empty. See BND-014."
        )
    for part in normalized:
        if not part:
            raise PipelineAbort(
                "BOUNDARY/quantize-driver: command argv contains an empty segment. See BND-014."
            )
    try:
        interval = float(interval_seconds)
    except (TypeError, ValueError) as exc:
        raise PipelineAbort(
            "BOUNDARY/quantize-driver: UMA interval must be numeric. See BND-014."
        ) from exc
    if not math.isfinite(interval):
        raise PipelineAbort(
            "BOUNDARY/quantize-driver: UMA interval must be finite. See BND-014."
        )
    if interval <= 0:
        raise PipelineAbort(
            "BOUNDARY/quantize-driver: UMA interval must be positive. See BND-014."
        )
    trace = Path(trace_path)
    if trace.name != "uma-trace.jsonl":
        raise PipelineAbort(
            "BOUNDARY/quantize-driver: UMA trace path must end in uma-trace.jsonl. See BND-014."
        )
    if not trace.parent.is_dir():
        raise PipelineAbort(
            f"BOUNDARY/quantize-driver: UMA trace parent does not exist: {trace.parent}. See BND-014."
        )
    return QuantizeDriverUmaGate(
        command=normalized,
        trace_path=trace,
        interval_seconds=interval,
    )
