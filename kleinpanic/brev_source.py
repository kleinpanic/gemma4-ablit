"""Pin public Gemma sources before renting; stream verified files on the worker."""

import hashlib
import json
import re
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener

from kleinpanic.abliterate import ARTIFACT_METADATA_FILENAMES
from kleinpanic.brev import BrevError
from kleinpanic.presets import load_preset

_HUB = "https://huggingface.co"
_INDEX = "model.safetensors.index.json"
_SHARD = re.compile(r"model(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors")
# Byte-for-byte evidence from the measured 31B worker, independent of the Hub.
_REFERENCE_METADATA = {
    "config.json": "e967dd38bc5cfd38bd09a995a7bf4a754075df2b46aba68f7fbb5a791e6d8dd1",
    "generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
    "processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "chat_template.jinja": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
    _INDEX: "d4aff3b976d69c123a29d1c085d7ba4de1ac3f4ca1726a7f81e1b11462a64ea2",
}


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise BrevError("Refusing insecure source redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url):
    return build_opener(_HTTPSRedirect()).open(url, timeout=60)


def _read(url):
    with _open(url) as response:
        limit = 128 * 1024**2
        data = response.read(limit + 1)
        if not data or len(data) > limit:
            raise BrevError("Empty or oversized source metadata")
        return data


def _validate(source):
    preset = load_preset(source["preset"])
    if (
        source["repo_id"] != preset.hf_id
        or not re.fullmatch("[a-f0-9]{40}", source["revision"])
        or source["layers"] != "%d-%d" % preset.abliteration_layer_range
    ):
        raise BrevError("Source identity does not match preset")
    hashes = source["hashes"]
    weights = {k: v for k, v in hashes.items() if _SHARD.fullmatch(k)}
    metadata = {k: v for k, v in hashes.items() if k not in weights}
    if (
        not weights
        or not {"config.json", "tokenizer.json", "tokenizer_config.json"}
        <= metadata.keys()
        or not metadata.keys() <= set(ARTIFACT_METADATA_FILENAMES)
        or (len(weights) > 1 and _INDEX not in metadata)
        or any(not re.fullmatch("[a-f0-9]{64}", v) for v in hashes.values())
    ):
        raise BrevError("Invalid source filenames or hashes")
    if preset.family_variant == "31B" and metadata != _REFERENCE_METADATA:
        raise BrevError("Metadata differs from the proven 31B source")
    return weights


def prepare_source(preset_name: str, bundle: Path) -> dict:
    """Resolve only metadata and LFS digests locally, never weight bytes."""
    from kleinpanic import acquire

    preset = load_preset(preset_name)
    repo = preset.hf_id
    pinned = acquire._base_pin(repo).get("revision")
    if pinned and not re.fullmatch("[a-f0-9]{40}", pinned):
        raise BrevError(f"Invalid pinned revision for {repo}")
    suffix = f"/revision/{pinned}" if pinned else ""
    info = json.loads(_read(f"{_HUB}/api/models/{repo}{suffix}?blobs=true"))
    revision = info["sha"]
    if (
        info["id"] != repo
        or not re.fullmatch("[a-f0-9]{40}", revision)
        or (pinned and revision != pinned)
    ):
        raise BrevError(f"Unexpected Hub identity or revision for {repo}")
    siblings = {item["rfilename"]: item for item in info["siblings"]}
    if len(siblings) != len(info["siblings"]):
        raise BrevError("Duplicate Hub filenames")
    weights = {
        name: (item.get("lfs") or {}).get("sha256", "")
        for name, item in siblings.items()
        if name.endswith(".safetensors") and "/" not in name
    }
    pins = acquire.load_pinned_base_sha256(repo)
    if (pins or pinned or preset.family_variant == "31B") and weights != pins:
        raise BrevError(f"Hub weights differ from trusted pins for {repo}")
    hashes = {}
    for name in ARTIFACT_METADATA_FILENAMES:
        if name not in siblings:
            continue
        data = _read(f"{_HUB}/{repo}/resolve/{revision}/{name}")
        hashes[name] = hashlib.sha256(data).hexdigest()
        lfs = siblings[name].get("lfs")
        if lfs and lfs.get("sha256") != hashes[name]:
            raise BrevError(f"Hub metadata checksum mismatch: {name}")
        if name == "config.json":
            config = json.loads(data)
            text = config.get("text_config") or {}
            if (
                config.get("model_type") not in ("gemma4", "gemma4_unified")
                or text.get("num_hidden_layers") != preset.num_hidden_layers
                or text.get("hidden_size") != preset.hidden_size
                or (preset.is_moe and text.get("num_experts") != preset.num_experts)
            ):
                raise BrevError(f"Unexpected architecture for {repo}")
        elif (
            name == _INDEX
            and set(json.loads(data)["weight_map"].values()) != weights.keys()
        ):
            raise BrevError("Shard index differs from Hub weights")
    source = {
        "preset": preset.name,
        "repo_id": repo,
        "revision": revision,
        "hashes": hashes | weights,
        "layers": "%d-%d" % preset.abliteration_layer_range,
    }
    _validate(source)
    bundle.mkdir(parents=True, exist_ok=True)
    with (bundle / "source.json").open("x") as stream:
        json.dump(source, stream, sort_keys=True)
    return source


def download_source(root: Path) -> None:
    """Consume the launcher's verified bundle in a fresh worker directory."""
    source = json.loads((root / "source.json").read_text())
    weights = _validate(source)
    base = root / "base"
    base.mkdir()
    prefix = f"{_HUB}/{source['repo_id']}/resolve/{source['revision']}"
    for name, expected in source["hashes"].items():
        digest = hashlib.sha256()
        with _open(f"{prefix}/{name}") as response, (base / name).open("xb") as output:
            while chunk := response.read(4 * 1024**2):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != expected:
            raise BrevError(f"Source checksum mismatch: {name}")
    with (root / "weights.sha256").open("x") as stream:
        for name, sha in sorted(weights.items()):
            stream.write(f"{sha}  {name}\n")


if __name__ == "__main__":
    download_source(Path("."))
