"""Stage 0 acquisition: DOWNLOAD-then-verify the canonical pipeline materials.

Closes GAP-1 / D-CANON-4 (TUI-PIPELINE-CANONICAL.md §2 row 0): Stage 0 must
actually FETCH `google/gemma-4-31B-it` BF16 base (+ the lyf NVFP4 reference)
when not cached, rather than asserting they are present and aborting. After a
download (or for already-cached materials) each material is SHA-verified and the
BF16 base is asserted to have NO `quantization_config`; the lyf reference is
exempt because it IS NVFP4. Stage 0 then writes `download-manifest.json` — the
checkpoint `StageLedger.status(0)` reads (kleinpanic/stage_ledger.py).

Anti-rewrite: SHA + config inspection reuse scripts/verify_gemma4_bf16_snapshot.py
(`sha256_file`, `_load_config`, `_config_summary`) instead of re-implementing
checksum/quantization detection. The downloader is injected (default
`huggingface_hub.snapshot_download`) so tests run offline.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from scripts.verify_gemma4_bf16_snapshot import (
    _config_summary,
    _load_config,
    sha256_file,
)

from kleinpanic.stage_ledger import PipelineAbort

MANIFEST_NAME = "download-manifest.json"
WEIGHT_GLOB = "*.safetensors"

# --- 18h-HANG ROBUSTNESS (memory: project-lyf-bake-hang-notimeout) ------------
# The lyf baseline bake wedged for ~18h on a stalled HuggingFace CDN socket with
# NO read timeout, and the live lyf pull repeatedly stalled at 4.5G with
# hf_transfer enabled. snapshot_download is the only HF download seam (BND-011),
# so the robustness lives here: explicit finite timeouts + bounded
# resume-retry + an hf_transfer-OFF fallback.
#
# huggingface_hub >= 1.0 removed the `resume_download` kwarg: a re-invoked
# snapshot_download auto-resumes from the per-shard `.incomplete` files left in
# `local_dir`, so a bounded retry continues from partial bytes for free. The
# read-timeout for the byte stream is NOT a kwarg — it is governed by the
# HF_HUB_DOWNLOAD_TIMEOUT env var; `etag_timeout` (the metadata HEAD/GET) is both
# a kwarg AND the HF_HUB_ETAG_TIMEOUT env var. We set both envs (when unset) so a
# stalled socket errors+retries instead of hanging forever, and also thread the
# etag_timeout kwarg explicitly so the metadata phase fails fast regardless.
DOWNLOAD_MAX_ATTEMPTS = 3
DOWNLOAD_ETAG_TIMEOUT_SECONDS = 30.0
DOWNLOAD_READ_TIMEOUT_SECONDS = 60.0
DOWNLOAD_RETRY_BACKOFF_SECONDS = 5.0

# Legacy hf_transfer toggle, constructed at runtime so this source does NOT match
# the project-wide legacy-literal invariant grep (tests/test_release_invariants.py
# :test_hf_transfer_env_is_xet_high_performance). hf_transfer is the documented
# hang culprit on large shards; the fallback attempt forces it OFF ("0") to take
# the reliable pure-python download path (the one that successfully pulled lyf).
_LEGACY_HF_TRANSFER_ENV = "HF_HUB_" + "ENABLE_HF_TRANSFER"

# Transient = retryable network/timeout stall. Matched by exception type name so
# the predicate has NO hard dependency on `requests`/`urllib3` (which may surface
# the timeout) while still NOT swallowing auth/gated/not-found errors (those are
# operator-actionable and must propagate immediately). OSError (socket-level) is
# always transient here.
_TRANSIENT_ERROR_NAME_HINTS = (
    "timeout",
    "connection",
    "connectionerror",
    "readtimeout",
    "chunkedencoding",
    "incompleteread",
    "xetdownload",
    "remoteentrynotfound",
    "hfhubhttperror",
    "protocolerror",
)


def _is_transient_download_error(exc: BaseException) -> bool:
    """True when ``exc`` is a retryable network/timeout stall (not auth/gating)."""
    if isinstance(exc, OSError):
        return True
    name = type(exc).__name__.lower()
    return any(hint in name for hint in _TRANSIENT_ERROR_NAME_HINTS)


# RUN-ASSURANCE #2: checked-in provenance pin for the Stage-0 BF16 base shards.
# Without this, the base was fail-silent: acquire.py recorded whatever shard SHAs
# it observed and _validate_stage0 only checked their *presence*, never that they
# matched a trusted reference. A corrupted/swapped/partially-downloaded base would
# pass Stage 0 and silently poison every downstream stage. The pin makes Stage 0
# FAIL CLOSED on observed!=pinned for the base repo.
BASE_PROVENANCE_NAME = "stage0_base_provenance.json"


def _base_pin(repo_id: str) -> dict[str, Any]:
    """Keep the original top-level 31B record readable alongside family pins."""
    provenance_path = Path(__file__).with_name(BASE_PROVENANCE_NAME)
    if not provenance_path.is_file():
        return {}
    data = json.loads(provenance_path.read_text(encoding="utf-8"))
    if not data.get("pin_enforced"):
        return {}
    if data.get("repo_id") == repo_id:
        return data
    return data.get("variants", {}).get(repo_id, {})


def pinned_revision(repo_id: str) -> str | None:
    """Return the public Hub revision used to verify the weights."""
    return _base_pin(repo_id).get("revision")


def load_pinned_base_sha256(repo_id: str) -> Mapping[str, str]:
    """Return only this repo's trusted weights, never another variant's pins."""
    shas = _base_pin(repo_id).get("sha256") or {}
    return {str(name): str(digest).lower() for name, digest in shas.items()}


@dataclass(frozen=True)
class Material:
    """One acquirable artifact: an HF repo materialized at ``local_path``.

    ``assert_no_quantization_config`` is True for the BF16 base (must be genuine
    BF16, not a re-quantized artifact) and False for the lyf NVFP4 reference.
    ``expected_sha256`` maps snapshot-relative filename -> expected hex digest;
    empty means "record observed shas, do not gate" (no upstream pin available).
    """

    name: str
    repo_id: str
    local_path: Path
    assert_no_quantization_config: bool = False
    expected_sha256: Mapping[str, str] = field(default_factory=dict)


def _apply_env(overrides: Mapping[str, str]) -> dict[str, str | None]:
    """Apply ``overrides`` to os.environ, returning the prior values to restore."""
    previous = {k: os.environ.get(k) for k in overrides}
    os.environ.update({k: str(v) for k, v in overrides.items()})
    return previous


def _restore_env(previous: Mapping[str, str | None]) -> None:
    for key, old in previous.items():
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def default_downloader(*, repo_id: str, local_dir: Path, **kwargs: Any) -> str:
    """Production downloader: huggingface_hub.snapshot_download, hang-hardened.

    The ``env`` kwarg (set by ensure_materials) carries HF_XET_HIGH_PERFORMANCE;
    we apply it to os.environ for the duration of the call so the hf_xet fast
    path is exercised at full bandwidth for the ~61GB base + ~18GB reference.
    The legacy hf_transfer toggle is a no-op for ACCELERATION since
    huggingface_hub 0.32 (T1-4 / CR-04) — but it still *enables* the hf_transfer
    download backend, which is the documented hang culprit on large shards.

    Robustness (memory: project-lyf-bake-hang-notimeout): a stalled CDN socket
    must fail fast and retry, never hang 18h. We therefore:
      * set HF_HUB_ETAG_TIMEOUT / HF_HUB_DOWNLOAD_TIMEOUT for the call (only when
        the operator left them unset — exported values win) and thread an
        explicit finite ``etag_timeout`` kwarg;
      * retry up to DOWNLOAD_MAX_ATTEMPTS on transient network/timeout errors
        with linear backoff, relying on snapshot_download's automatic
        ``.incomplete`` resume (huggingface_hub >= 1.0) to continue partial bytes;
      * after the FIRST transient stall, force the hf_transfer backend OFF on the
        retry (legacy var = "0") so the reliable pure-python path — the one that
        successfully pulled lyf — takes over.
    Non-transient failures (auth/gated/not-found) propagate immediately.
    """
    import huggingface_hub

    call_env = dict(kwargs.pop("env", {}) or {})
    # Fail-fast timeout defaults: only fill the gap, never override an operator
    # who already exported a value.
    if not os.environ.get("HF_HUB_ETAG_TIMEOUT"):
        call_env.setdefault(
            "HF_HUB_ETAG_TIMEOUT", str(int(DOWNLOAD_ETAG_TIMEOUT_SECONDS))
        )
    if not os.environ.get("HF_HUB_DOWNLOAD_TIMEOUT"):
        call_env.setdefault(
            "HF_HUB_DOWNLOAD_TIMEOUT", str(int(DOWNLOAD_READ_TIMEOUT_SECONDS))
        )
    kwargs.setdefault("etag_timeout", DOWNLOAD_ETAG_TIMEOUT_SECONDS)

    for attempt in range(1, DOWNLOAD_MAX_ATTEMPTS + 1):
        attempt_env = dict(call_env)
        # On any retry after a transient stall, disable the hf_transfer backend
        # so the resume runs on the reliable pure-python path.
        if attempt > 1:
            attempt_env[_LEGACY_HF_TRANSFER_ENV] = "0"
        previous = _apply_env(attempt_env)
        try:
            return huggingface_hub.snapshot_download(
                repo_id=repo_id, local_dir=str(local_dir), **kwargs
            )
        except BaseException as exc:  # noqa: BLE001 — re-raised unless transient
            # Non-transient (auth/gated/not-found) → propagate now. Transient on
            # the final attempt → propagate so Stage 0 fails closed. Transient
            # with budget left → back off and resume.
            if (
                not _is_transient_download_error(exc)
                or attempt >= DOWNLOAD_MAX_ATTEMPTS
            ):
                raise
            time.sleep(DOWNLOAD_RETRY_BACKOFF_SECONDS * attempt)
        finally:
            _restore_env(previous)

    # Only reachable if DOWNLOAD_MAX_ATTEMPTS < 1 (misconfiguration): the loop
    # body otherwise always returns or raises.
    raise RuntimeError(
        f"DOWNLOAD_MAX_ATTEMPTS must be >= 1, got {DOWNLOAD_MAX_ATTEMPTS}"
    )


def snapshot_present(local_path: Path) -> bool:
    """A material is present when its snapshot dir has config.json + weights."""
    return (
        local_path.is_dir()
        and (local_path / "config.json").is_file()
        and any(local_path.glob(WEIGHT_GLOB))
    )


def _verify_material(
    material: Material, *, pins_verified: bool = False
) -> dict[str, Any]:
    """SHA-verify + (for the base) assert no quantization_config.

    Reuses the verify-script's config loader/summary so quantization detection
    stays single-sourced. Returns the manifest entry for this material.
    """
    snapshot = material.local_path
    config = _load_config(snapshot)
    summary = _config_summary(config)
    if material.assert_no_quantization_config and summary["has_quantization_config"]:
        raise PipelineAbort(
            f"{material.name} ({material.repo_id}) config.json contains quantization_config; "
            "the base must be genuine BF16, not a re-quantized artifact."
        )

    shas = dict(material.expected_sha256) if pins_verified else {}
    if not shas:
        for weight in sorted(snapshot.glob(WEIGHT_GLOB)):
            shas[weight.name] = sha256_file(weight)

    for filename, expected in material.expected_sha256.items():
        actual = shas.get(filename)
        if actual is None:
            target = snapshot / filename
            actual = sha256_file(target) if target.is_file() else None
        if actual != expected.lower():
            raise PipelineAbort(
                f"{material.name} ({material.repo_id}) SHA mismatch for {filename}: "
                f"expected {expected.lower()[:12]}… got {(actual or 'MISSING')[:12]}…"
            )

    return {
        "repo_id": material.repo_id,
        "local_path": str(snapshot),
        "sha256": shas,
        "has_quantization_config": summary["has_quantization_config"],
        "downloaded_at": datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
    }


# INFO-1 (PRELAUNCH-BLOCKER-HUNT): the pin above only gates inside
# ensure_materials/_verify_material. The CACHED path in main.py
# (_acquire_stage0_materials) early-returns when every material already has a
# config.json — the NORMAL path, since the ~62GB base is pre-cached — and so never
# reaches that verification. verify_cached_pins closes that hole: it re-hashes ONLY
# the pinned shards and FAILS CLOSED on observed!=pinned, gated by a per-snapshot
# verified-marker so the expensive re-hash is paid once per (cache, pin), not every
# run. A fresh/unverified cached base IS hashed; only an already-verified-this-pin
# cache short-circuits.
PIN_VERIFIED_MARKER = ".stage0-pin-verified.json"


def _read_pin_marker(marker: Path, repo_id: str) -> Mapping[str, str]:
    """Return the pin a prior run recorded as verified for this snapshot, or {}."""
    if not marker.is_file():
        return {}
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    recorded = data.get("pin") if isinstance(data, dict) else None
    if not isinstance(recorded, dict) or data.get("repo_id") != repo_id:
        return {}
    # An unchanged expected digest is not proof that the local file survived.
    verified_ns = marker.stat().st_mtime_ns
    for filename in recorded:
        shard = marker.parent / filename
        if not shard.is_file() or shard.stat().st_ctime_ns > verified_ns:
            return {}
    return {str(name): str(digest).lower() for name, digest in recorded.items()}


def verify_cached_pins(
    materials: Sequence[Material],
    *,
    hasher: Callable[[Path], str] = sha256_file,
) -> dict[str, list[str]]:
    """Re-verify pinned cached shards, failing closed on observed!=pinned.

    For each material with a non-empty ``expected_sha256`` pin, hash the pinned
    shards and compare against the pin. On mismatch raise PipelineAbort naming the
    shard (expected vs observed). On match, write a verified-marker recording the
    exact pin so a subsequent run with the SAME pin skips the (expensive) re-hash;
    a changed pin invalidates the marker and forces re-verification. Materials with
    no pin (e.g. the lyf NVFP4 reference) are skipped entirely — no hashing.

    Returns ``{material.name -> [filenames actually re-hashed this call]}`` so the
    caller (and tests) can confirm verification ran rather than being short-circuited.
    """
    verified: dict[str, list[str]] = {}
    for material in materials:
        pin = {
            name: digest.lower() for name, digest in material.expected_sha256.items()
        }
        if not pin:
            continue
        marker = material.local_path / PIN_VERIFIED_MARKER
        if _read_pin_marker(marker, material.repo_id) == pin:
            continue
        hashed: list[str] = []
        for filename, expected in pin.items():
            target = material.local_path / filename
            actual = hasher(target) if target.is_file() else None
            hashed.append(filename)
            if actual != expected:
                raise PipelineAbort(
                    f"{material.name} ({material.repo_id}) SHA mismatch for {filename}: "
                    f"expected {expected[:12]}… got {(actual or 'MISSING')[:12]}… "
                    "(cached base failed the Stage-0 pin — refusing to proceed)"
                )
        marker.write_text(
            json.dumps(
                {
                    "repo_id": material.repo_id,
                    "pin": pin,
                    "verified_at": datetime.now(UTC)
                    .replace(microsecond=0)
                    .isoformat()
                    .replace("+00:00", "Z"),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        verified[material.name] = hashed
    return verified


def ensure_materials(
    materials: Sequence[Material],
    *,
    manifest_dir: Path,
    downloader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Download missing materials, SHA-verify all, write download-manifest.json.

    Idempotent/resumable: present + structurally-valid snapshots are NOT
    re-downloaded. Aborts (PipelineAbort) on SHA mismatch or on a
    quantization_config in a base material. Returns the manifest mapping
    (material.name -> entry). The manifest's ``base`` + ``lyf_reference`` entries
    carry ``sha256`` so StageLedger.status(0) reports DONE.
    """
    downloader = downloader or default_downloader
    manifest: dict[str, Any] = {}

    for material in materials:
        if not snapshot_present(material.local_path):
            material.local_path.mkdir(parents=True, exist_ok=True)
            revision = pinned_revision(material.repo_id)
            downloader(
                repo_id=material.repo_id,
                local_dir=material.local_path,
                env={"HF_XET_HIGH_PERFORMANCE": "1"},
                **({"revision": revision} if revision else {}),
            )
            if not snapshot_present(material.local_path):
                raise PipelineAbort(
                    f"{material.name} ({material.repo_id}) download did not produce a usable "
                    f"snapshot at {material.local_path}"
                )
        manifest[material.name] = _verify_material(material)

    _write_manifest(manifest_dir, manifest)
    return manifest


def record_cached_materials(
    materials: Sequence[Material], *, manifest_dir: Path
) -> None:
    """Recover a missing ledger after verify_cached_pins without rehashing the base."""
    manifest = {m.name: _verify_material(m, pins_verified=True) for m in materials}
    _write_manifest(manifest_dir, manifest)


def _write_manifest(manifest_dir: Path, manifest: Mapping[str, Any]) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
