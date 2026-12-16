#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_config(snapshot_dir: Path) -> dict[str, Any]:
    path = snapshot_dir / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing config.json: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid config.json: {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"config.json must contain a JSON object: {path}")
    return config


def _config_summary(config: dict[str, Any]) -> dict[str, Any]:
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    return {
        "architectures": config.get("architectures"),
        "dtype": config.get("dtype", config.get("torch_dtype")),
        "has_quantization_config": "quantization_config" in config,
        "model_type": config.get("model_type"),
        "text_config": {
            "num_hidden_layers": text_config.get("num_hidden_layers"),
        },
    }


def _parse_expected_sha256(values: Sequence[str]) -> dict[str, str]:
    expected: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"expected sha256 entry must be FILE=SHA256: {value}")
        filename, digest = value.split("=", 1)
        filename = filename.strip()
        digest = digest.strip().lower()
        if not filename:
            raise ValueError(f"expected sha256 entry is missing filename: {value}")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(
                f"expected sha256 for {filename} must be 64 lowercase hex chars"
            )
        expected[filename] = digest
    return expected


def _verify_expected_files(
    snapshot_dir: Path,
    expected_sha256: dict[str, str],
) -> tuple[dict[str, str], list[dict[str, str]]]:
    source_lfs_sha256: dict[str, str] = {}
    checksum_manifest: list[dict[str, str]] = []
    missing: list[str] = []
    mismatches: list[str] = []

    for filename, expected_digest in sorted(expected_sha256.items()):
        file_path = snapshot_dir / filename
        if not file_path.is_file():
            missing.append(filename)
            continue
        actual_digest = sha256_file(file_path)
        expected_normalized = expected_digest.lower()
        if actual_digest != expected_normalized:
            mismatches.append(
                f"sha256 mismatch for {filename}: expected {expected_normalized} got {actual_digest}"
            )
            continue
        source_lfs_sha256[filename] = actual_digest
        checksum_manifest.append(
            {
                "file": filename,
                "sha256": actual_digest,
                "status": "ok",
            }
        )

    if missing:
        raise FileNotFoundError(
            "expected checksum file is missing: " + ", ".join(missing)
        )
    if mismatches:
        raise ValueError("; ".join(mismatches))
    return source_lfs_sha256, checksum_manifest


def verify_snapshot(
    *,
    snapshot_dir: str | Path,
    model_id: str,
    revision: str,
    expected_sha256: dict[str, str] | None = None,
    require_no_quantization_config: bool = False,
) -> dict[str, Any]:
    snapshot_path = Path(snapshot_dir)
    if not snapshot_path.is_dir():
        raise NotADirectoryError(f"snapshot directory not found: {snapshot_path}")

    config = _load_config(snapshot_path)
    summary = _config_summary(config)
    if require_no_quantization_config and summary["has_quantization_config"]:
        raise ValueError("config.json contains quantization_config")

    expected = expected_sha256 or {}
    source_lfs_sha256, checksum_manifest = _verify_expected_files(
        snapshot_path, expected
    )

    return {
        "checksum_manifest": checksum_manifest,
        "config": summary,
        "generated_at": datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "model_id": model_id,
        "revision": revision,
        "snapshot_dir": str(snapshot_path),
        "source_lfs_sha256": source_lfs_sha256,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify a local google/gemma-4-31B-it BF16 snapshot before abliteration.",
    )
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--expected-sha256",
        action="append",
        default=[],
        metavar="FILE=SHA256",
        help="Expected SHA256 digest for a snapshot file; may be repeated.",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--checksum-output", type=Path, default=None)
    parser.add_argument("--require-no-quantization-config", action="store_true")
    return parser


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_checksum_output(path: Path, source_lfs_sha256: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{digest}  {filename}"
        for filename, digest in sorted(source_lfs_sha256.items())
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        expected_sha256 = _parse_expected_sha256(args.expected_sha256)
        manifest = verify_snapshot(
            snapshot_dir=args.snapshot_dir,
            model_id=args.model_id,
            revision=args.revision,
            expected_sha256=expected_sha256,
            require_no_quantization_config=args.require_no_quantization_config,
        )
        _write_json(args.output_json, manifest)
        if args.checksum_output is not None:
            _write_checksum_output(args.checksum_output, manifest["source_lfs_sha256"])
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
