"""Rebuild an accepted BF16 locally with its preset's gentler edit settings.

Excluded tensors return to Google's exact bytes and the rest are softened. No
edit depends on another, so calibration does not have to be repeated.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import shutil
import time
import zlib
from pathlib import Path

import numpy as np

from kleinpanic import brev_bf16 as job
from kleinpanic import brev_delta as delta
from kleinpanic import brev_family
from kleinpanic.abliterate import is_unedited_tensor, soften_edit
from kleinpanic.presets import load_preset


def _restore_tensor(data: np.ndarray, patch: Path) -> None:
    """Undo one saved difference in place: original = edited - difference."""
    with patch.open("rb") as changes:
        for start in range(0, data.size, delta.BLOCK // 2):
            block = data[start : start + delta.BLOCK // 2]
            size = int.from_bytes(delta._read(changes, 4), "little")
            raw = zlib.decompress(delta._read(changes, size))
            diff = np.frombuffer(raw, "u1").reshape(2, -1).T.copy().view("<u2")
            block[:] = block - diff.reshape(-1)
        job._require(not changes.read(1), "Unexpected extra difference data")


def _soften_tensor(data: np.memmap, shape, patch: Path, strength: float) -> None:
    """Replace the full edit with the softer one and write its new difference."""
    import torch

    def tensor(values):
        return torch.from_numpy(values.view("<i2")).view(torch.bfloat16).reshape(shape)

    edited = np.array(data)
    original = edited.copy()
    _restore_tensor(original, patch)
    soft = soften_edit(tensor(original), tensor(edited), strength)
    data[:] = soft.contiguous().view(torch.int16).numpy().view("<u2").reshape(-1)
    difference = data - original
    fresh = patch.with_name(patch.name + ".new")
    with fresh.open("xb") as output:
        for start in range(0, difference.size, delta.BLOCK // 2):
            block = difference[start : start + delta.BLOCK // 2]
            blob = zlib.compress(block.view("u1").reshape(-1, 2).T.tobytes(), 2)
            output.write(len(blob).to_bytes(4, "little") + blob)
    fresh.replace(patch)


def _zero_patch(size: int, path: Path) -> None:
    with path.open("xb") as output:
        for start in range(0, size, delta.BLOCK):
            blob = zlib.compress(bytes(min(delta.BLOCK, size - start)), 2)
            output.write(len(blob).to_bytes(4, "little") + blob)


def _first_edit(name: str, entry: dict) -> dict:
    """The full edit behind an earlier refinement; refinements never stack."""
    first = job._json((job.OUTPUT / entry["bf16"] / "refined.json").read_text())
    # Retired conversions keep their receipt after their weights are deleted.
    receipts = [
        *job.OUTPUT.glob("*/checkpoint.json"),
        *job.OUTPUT.glob(".retired/*/checkpoint.json"),
    ]
    for path in sorted(receipts):
        receipt = job._json(path.read_text())
        if (receipt.get("preset"), receipt.get("checkpoint")) == (
            name,
            first["refined_from"],
        ) and (job.OUTPUT / receipt["checkpoint"]).is_dir():
            return {
                "bf16": receipt["checkpoint"],
                **{k: receipt[k] for k in ("nonce", "manifest_sha256")},
            }
    raise job.BrevError(f"{name}: the original edit is no longer available")


def _span(provenance: dict) -> str:
    return provenance.get("edited_layers") or provenance.get("layers", "0-999")


def _outside(key: str, layers: tuple[int, int]) -> bool:
    return not layers[0] <= int(key.split(".layers.")[1].split(".")[0]) <= layers[1]


def refine(name: str) -> str:
    """Create a new accepted checkpoint and the differences to rebuild it."""
    preset = load_preset(name)
    unedited, strength = preset.unedited_tensors, preset.edit_strength
    first, last = preset.abliteration_layer_range
    layers = (first, last)
    job._require(unedited or strength < 1, f"{name} uses the full edit")
    entry = brev_family.family()[name]
    source = job.OUTPUT / entry["bf16"]
    run = job.RUNS / entry["nonce"]
    provenance = job._json((source / "artifact/provenance.json").read_text())
    nonce = secrets.token_hex(10)
    final = job.OUTPUT / f"{entry['bf16']}-refined"
    keep = False
    if provenance.get("refined_from"):
        span = "%d-%d" % layers
        job._require(
            (
                provenance["edit_strength"],
                len(provenance["unedited_tensors"]),
                _span(provenance),
            )
            != (strength, len(unedited), span),
            f"{name} is already refined with these settings",
        )
        # Same strength with more left alone: the kept edits are already right.
        keep = provenance["edit_strength"] == strength and all(
            is_unedited_tensor(key, unedited) or _outside(key, layers)
            for key in provenance["unedited_tensors"]
        )
    if keep:
        final = job.OUTPUT / f"{entry['bf16']}-{span}"
    elif provenance.get("refined_from"):
        entry = _first_edit(name, entry)
        source = job.OUTPUT / entry["bf16"]
        run = job.RUNS / entry["nonce"]
        provenance = job._json((source / "artifact/provenance.json").read_text())
        final = job.OUTPUT / f"{entry['bf16']}-refined{round(strength * 100)}"
    # A model made with the gentler edit must not be softened a second time.
    job._require(
        keep
        or not provenance.get("unedited_tensors")
        and provenance.get("edit_strength", 1) == 1,
        f"{name} was already made with the gentler edit; use full to change it",
    )
    job._require(not final.exists(), f"{final} already exists")
    stage = job.OUTPUT / f".partial-{nonce}"
    artifact, home = stage / "artifact", job.RUNS / nonce
    artifact.mkdir(mode=0o700, parents=True)
    (home / "delta").mkdir(mode=0o700, parents=True)
    (home / "bundle").mkdir()
    origin = job._json((run / "bundle/source.json").read_text())
    if "layers" in origin:
        origin["layers"] = "%d-%d" % layers
    (home / "bundle/source.json").write_text(json.dumps(origin))
    restored, count = set(), 0
    start, stop = map(int, _span(provenance).split("-"))
    before = (start, stop)
    untouched = set(provenance.get("unedited_tensors") or ())
    for path in sorted((source / "artifact").iterdir()):
        target = artifact / path.name
        shutil.copyfile(path, target)
        if path.suffix != ".safetensors":
            continue
        with target.open("rb") as stream:
            header, index = delta._header(stream)
        shutil.copyfile(
            run / "delta" / (path.name + ".header"),
            home / "delta" / (path.name + ".header"),
        )
        for key, info in index.items():
            if not delta.EDIT.fullmatch(key):
                continue
            patch = home / "delta" / key
            listed = is_unedited_tensor(key, unedited)
            skip = listed or _outside(key, layers)
            count += not (skip or _outside(key, before) or key in untouched)
            if not skip and (keep or strength == 1):
                patch.hardlink_to(run / "delta" / key)
                continue
            start, stop = info["data_offsets"]
            data = np.memmap(
                target,
                "<u2",
                "r+",
                offset=len(header) + start,
                shape=(stop - start) // 2,
            )
            if not skip:
                shutil.copyfile(run / "delta" / key, patch)
                _soften_tensor(data, info["shape"], patch, strength)
                data.flush()
                continue
            _restore_tensor(data, run / "delta" / key)
            data.flush()
            _zero_patch(stop - start, patch)
            if listed:
                restored.add(key)
    job._require(len(restored) == len(unedited), "An excluded edit was not found")
    provenance |= {
        # "layers" stays as calibrated; this is the part that is still edited.
        "edited_layers": "%d-%d" % layers,
        "unedited_tensors": sorted(restored),
        "edit_strength": strength,
        "modified_tensor_count": count,
        "refined_from": entry["manifest_sha256"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
    }
    provenance["ega"]["dense_modified_tensor_count"] = count
    (artifact / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    names = [
        Path(re.split("  ", line, maxsplit=1)[1])
        for line in (source / "artifact.sha256").read_text().splitlines()
    ]
    manifest = job._manifest(artifact, names, float("inf"))
    (stage / "artifact.sha256").write_text(manifest)
    for path in artifact.iterdir():
        if path.suffix != ".safetensors":
            shutil.copyfile(path, home / "delta" / path.name)
    for evidence in (
        "snapshot.json",
        "calibration-summary.json",
        "run.json",
        "oom.json",
    ):
        shutil.copyfile(source / evidence, stage / evidence)
    (stage / "refined.json").write_text(
        json.dumps(
            {
                "preset": name,
                "nonce": nonce,
                "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
                "refined_from": entry["bf16"],
            }
        )
    )
    stage.rename(final)
    job._verify_evidence(final)
    return final.name
