"""Lossless transfer of dense BF16 edits against a pinned worker snapshot."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import re
import shutil
import tempfile
import zlib
from pathlib import Path
from urllib.request import Request

import numpy as np

BLOCK = 4 << 20
EDIT = re.compile(
    r"model\.language_model\.layers\.\d+\.(?:mlp\.down_proj|self_attn\.o_proj)\.weight"
)


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated delta input")
    return data


def _header(stream):
    prefix = _read(stream, 8)
    size = int.from_bytes(prefix, "little")
    if not 0 < size <= 100_000_000:
        raise ValueError("invalid header size")
    raw = _read(stream, size)
    index = json.loads(raw)
    index.pop("__metadata__", None)
    return prefix + raw, index


def _range(url, start, stop):
    from kleinpanic.brev_source import _open

    resp = _open(Request(url, headers={"Range": f"bytes={start}-{stop - 1}"}))
    if resp.status != 206 or not resp.headers.get("Content-Range", "").startswith(
        f"bytes {start}-{stop - 1}/"
    ):
        resp.close()
        raise ValueError("reference server did not honor byte range")
    return resp


def prepare_shard(shard: Path, url: str, patch: Path):
    with _range(url, 0, 8) as prefix:
        size = int.from_bytes(_read(prefix, 8), "little")
    if not 0 < size <= 100_000_000:
        raise ValueError("invalid reference header")
    with _range(url, 0, size + 8) as src, shard.open("rb") as local:
        header, index = _header(src)
        if index != _header(local)[1]:
            raise ValueError("different reference tensor layout")
    with tempfile.TemporaryDirectory(dir=patch.parent) as temp:

        def fetch(key):
            start, stop = index[key]["data_offsets"]
            with _range(url, len(header) + start, len(header) + stop) as raw:
                with (Path(temp) / key).open("xb") as dest:
                    shutil.copyfileobj(raw, dest, BLOCK)
                    if dest.tell() != stop - start:
                        raise ValueError("truncated reference range")

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, filter(EDIT.fullmatch, index)))
        encode(shard, Path(temp), patch)


def encode(shard: Path, ranges: Path, patch: Path, *, keys: set[str] | None = None):
    """Read only the original tensor ranges needed for this dense checkpoint."""
    with shard.open("rb") as src:
        header, index = _header(src)
        (patch / (shard.name + ".header")).write_bytes(header)
        for key, info in index.items():
            if not EDIT.fullmatch(key) or (keys is not None and key not in keys):
                continue
            start, stop = info["data_offsets"]
            src.seek(len(header) + start)
            with (ranges / key).open("rb") as base, (patch / key).open("xb") as dest:
                for pos in range(start, stop, BLOCK):
                    size = min(BLOCK, stop - pos)
                    target = np.frombuffer(_read(src, size), "<u2")
                    original = np.frombuffer(_read(base, size), "<u2")
                    delta = (target - original).view("u1").reshape(-1, 2)
                    blob = zlib.compress(delta.T.tobytes(), 2)
                    dest.write(len(blob).to_bytes(4, "little"))
                    dest.write(blob)


def restore(base: Path, patch: Path, output: Path, expected: str):
    """Recreate exact shard bytes, including tensor order and header padding."""
    digest = hashlib.sha256()
    with (
        base.open("rb") as src,
        (patch / (base.name + ".header")).open("rb") as meta,
        output.open("xb") as dest,
    ):
        original, old = _header(src)
        header, index = _header(meta)
        dest.write(header)
        digest.update(header)
        if old.keys() != index.keys():
            raise ValueError("wrong reference shard")
        for key in sorted(index, key=lambda k: index[k]["data_offsets"][0]):
            a, b = old[key]["data_offsets"]
            start, stop = index[key]["data_offsets"]
            if dest.tell() != len(header) + start or b - a != stop - start:
                raise ValueError("inconsistent tensor offsets")
            src.seek(len(original) + a)
            edited = EDIT.fullmatch(key)
            with (patch / key).open("rb") if edited else nullcontext() as changes:
                for pos in range(start, stop, BLOCK):
                    data = _read(src, min(BLOCK, stop - pos))
                    if changes is not None:
                        n = int.from_bytes(_read(changes, 4), "little")
                        if n > 2 * BLOCK:
                            raise ValueError("oversized block")
                        dec = zlib.decompressobj()
                        raw = dec.decompress(_read(changes, n), len(data) + 1)
                        if len(raw) != len(data) or not dec.eof:
                            raise ValueError("invalid delta block")
                        diff = np.frombuffer(raw, "u1").reshape(2, -1).T.tobytes()
                        data = (
                            np.frombuffer(data, "<u2") + np.frombuffer(diff, "<u2")
                        ).tobytes()
                    digest.update(data)
                    dest.write(data)
    if digest.hexdigest() != expected:
        raise ValueError("reconstructed shard checksum mismatch")


def restore_checkpoint(root: Path, baseline: Path, destination: Path):
    """Only expose a completed checkpoint to the generation worker."""
    patch = root / "delta"
    destination.mkdir(mode=0o700)
    for line in (root / "artifact.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or name in (".", ".."):
            raise ValueError("invalid checkpoint filename")
        if name.endswith(".safetensors"):
            restore(baseline / name, patch, destination / name, expected)
        else:
            shutil.copyfile(patch / name, destination / name)
    marker = ".kleinpanic-abliteration-output"
    if not (destination / marker).exists():
        shutil.copyfile(patch / marker, destination / marker)


if __name__ == "__main__":
    restore_checkpoint(Path("."), Path("base"), Path("artifact"))
