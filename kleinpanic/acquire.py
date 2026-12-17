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


from pathlib import Path


from typing import Any, Mapping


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
