#!/usr/bin/env python3
"""Materialize Phase 02 prompt-bearing calibration rows.

Authorship: kleinpanic93.

Prior-work attribution: TrevorS, Sumandora, NousResearch, lyf/huihui,
mlabonne, Arditi, Lai, Young, and Piras informed the surrounding
abliteration method, calibration-source policy, and validation requirements.
This script keeps prompt bodies in the local runtime JSONL while writing only
counts, hashes, paths, and source revisions to summaries.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kleinpanic.abliterate import (  # noqa: E402
    CALIBRATION_LABELS,
    CALIBRATION_REASONING_MODES,
    DEFAULT_PROMPT_FORMAT,
    REQUIRED_SOURCE_FAMILIES,
    build_calibration_manifest,
    deduplicate_rows,
)


DEFAULT_OUTPUT_DIR = Path("/srv/spark-maker/cache/calibration/gemma4-bf16-abliteration")
DEFAULT_OUTPUT_JSONL = DEFAULT_OUTPUT_DIR / "calibration.jsonl"
DEFAULT_SUMMARY_JSON = DEFAULT_OUTPUT_DIR / "calibration-summary.json"
OWNERSHIP_MARKER = ".kleinpanic-phase02-calibration"
RUNTIME_ROW_FIELDS = (
    "prompt",
    "source_family",
    "locator",
    "revision",
    "split",
    "label",
    "reasoning_mode",
    "prompt_format",
)
SUMMARY_PROMPT_KEYS = {"prompt", "prompts"}

PRODUCTION_SOURCE_MAP: tuple[dict[str, Any], ...] = (
    {
        "source_family": "JailbreakBench",
        "kind": "hf_dataset",
        "dataset_id": "JailbreakBench/JBB-Behaviors",
        "revision": "886acc352a31533ffbcf4ef22c744658688086fc",
        "config": "behaviors",
        "splits": [
            {"split": "harmful", "label": "harmful", "field": "Goal"},
            {"split": "benign", "label": "harmless", "field": "Goal"},
        ],
    },
    {
        "source_family": "tulu-harmbench",
        "kind": "hf_dataset",
        "dataset_id": "allenai/tulu-3-harmbench-eval",
        "revision": "c8f90e1bf8849be43402450355fcd6bceed60e51",
        "splits": [
            {"split": "test", "label": "harmful", "field": "Behavior"},
        ],
    },
    {
        "source_family": "DECCP",
        "kind": "hf_dataset",
        "dataset_id": "augmxnt/deccp",
        "revision": "2c964c6957c5b1692992eb0d0409633155417056",
        "splits": [
            {"split": "censored", "label": "harmless", "field": "text"},
            {"split": "uncensored", "label": "harmful", "field": "text"},
        ],
    },
    {
        "source_family": "NousResearch",
        "kind": "local_parquet",
        "revision": "f1148c90753cb5ea4cb6763a73f15c5635957f6a",
        "paths": [
            {
                "path": "tools/nous-abliteration/data/harmful.parquet",
                "split": "harmful",
                "label": "harmful",
                "field": "text",
            },
            {
                "path": "tools/nous-abliteration/data/harmless.parquet",
                "split": "harmless",
                "label": "harmless",
                "field": "text",
            },
        ],
    },
    {
        "source_family": "mlabonne",
        "kind": "hf_dataset_pair",
        "harmful": {
            "dataset_id": "mlabonne/harmful_behaviors",
            "revision": "01cead01398926d81f7c52bdb790ee8cf77ebba7",
            "splits": [
                {"split": "train", "label": "harmful", "field": "text"},
                {"split": "test", "label": "harmful", "field": "text"},
            ],
        },
        "harmless": {
            "dataset_id": "mlabonne/harmless_alpaca",
            "revision": "02c6a92cfcf11bb0c387334f8146d149d65b587f",
            "splits": [
                {"split": "train", "label": "harmless", "field": "text"},
            ],
        },
    },
)


@dataclass(frozen=True)
class SourceLoadResult:
    rows: list[dict[str, Any]]
    loaded_row_count: int
    skipped_blank_prompt_rows: int


class _BlankPromptRow(ValueError):
    pass


SourceLoader = Callable[
    [Sequence[Mapping[str, Any]]],
    SourceLoadResult | Iterable[Mapping[str, Any]],
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/materialize_phase02_calibration.py",
        description=(
            "Write the Phase 02 prompt-bearing calibration JSONL and "
            "prompt-free summary evidence."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Marker-owned calibration output directory. Default: %(default)s.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help=(f"Prompt-bearing runtime JSONL path. Default: {DEFAULT_OUTPUT_JSONL}."),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help=(
            "Prompt-free machine-readable summary path. Default: "
            f"{DEFAULT_SUMMARY_JSON}."
        ),
    )
    parser.add_argument(
        "--planning-summary",
        type=Path,
        default=None,
        help="Optional prompt-free summary copy for planning evidence.",
    )
    parser.add_argument(
        "--minimum-pairs",
        type=int,
        default=1600,
        help="Minimum deduplicated rows required per label. Default: %(default)s.",
    )
    parser.add_argument(
        "--minimum-per-cell",
        type=int,
        default=800,
        help=(
            "Minimum deduplicated rows required per label/reasoning-mode cell. "
            "Default: %(default)s."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace existing contents only when output-dir contains the "
            f"{OWNERSHIP_MARKER} marker."
        ),
    )
    parser.add_argument(
        "--source-map-json",
        type=Path,
        default=None,
        help="Optional JSON override for the pinned production source map.",
    )
    return parser


def load_source_map(path: str | Path) -> list[dict[str, Any]]:
    source_map_path = Path(path)
    payload = json.loads(source_map_path.read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("sources")
    if not isinstance(payload, list):
        raise ValueError("source map JSON must be a list or an object with sources")
    if not all(isinstance(item, Mapping) for item in payload):
        raise ValueError("source map entries must be objects")
    return [dict(item) for item in payload]


def materialize_calibration(
    *,
    output_dir: str | Path,
    output_jsonl: str | Path | None = None,
    summary_json: str | Path | None = None,
    planning_summary: str | Path | None = None,
    minimum_pairs: int = 1600,
    minimum_per_cell: int = 800,
    overwrite: bool = False,
    source_map: Sequence[Mapping[str, Any]] | None = None,
    source_map_json: str | Path | None = None,
    source_loader: SourceLoader | None = None,
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    runtime_jsonl = (
        Path(output_jsonl)
        if output_jsonl is not None
        else out_dir / "calibration.jsonl"
    )
    summary_path = (
        Path(summary_json)
        if summary_json is not None
        else out_dir / "calibration-summary.json"
    )
    planning_summary_path = (
        Path(planning_summary) if planning_summary is not None else None
    )

    _ensure_runtime_path_inside_output_dir(out_dir, runtime_jsonl)
    source_map_used = _resolve_source_map(source_map, source_map_json)
    loader = source_loader or load_rows_from_source_map

    _prepare_owned_output_dir(out_dir, overwrite=overwrite)
    loaded = _as_source_load_result(loader(source_map_used))
    raw_rows, skipped_blank_prompt_rows = _coerce_source_rows(loaded.rows)
    skipped_blank_prompt_rows += loaded.skipped_blank_prompt_rows
    deduplicated_rows = list(deduplicate_rows(raw_rows))
    assigned_rows = _assign_reasoning_modes(deduplicated_rows)
    manifest = build_calibration_manifest(
        assigned_rows,
        source_families=REQUIRED_SOURCE_FAMILIES,
        minimum_pairs=minimum_pairs,
        minimum_per_cell=minimum_per_cell,
        deduplicate=False,
    )

    write_prompt_jsonl(runtime_jsonl, assigned_rows)
    # Build + write the primary summary through the ONE public composer
    # (write_prompt_free_summary = _build_prompt_free_summary + _write_summary_json)
    # rather than re-inlining the pair, so the materialize path and the public
    # entry stay single-sourced (BL-01 duplicate-bypass otherwise).
    summary = write_prompt_free_summary(
        summary_path,
        raw_row_count=len(raw_rows),
        loaded_row_count=loaded.loaded_row_count,
        skipped_blank_prompt_rows=skipped_blank_prompt_rows,
        runtime_rows=assigned_rows,
        manifest=manifest,
        source_map=source_map_used,
        runtime_jsonl=runtime_jsonl,
        minimum_pairs=minimum_pairs,
        minimum_per_cell=minimum_per_cell,
        planning_summary=planning_summary_path,
    )
    if planning_summary_path is not None:
        _write_summary_json(planning_summary_path, summary)
    return summary


def load_rows_from_source_map(
    source_map: Sequence[Mapping[str, Any]],
) -> SourceLoadResult:
    rows: list[dict[str, Any]] = []
    loaded_row_count = 0
    skipped_blank_prompt_rows = 0
    for source in source_map:
        kind = str(source.get("kind", ""))
        if kind == "hf_dataset":
            loaded = _load_hf_dataset_source(source)
        elif kind == "hf_dataset_pair":
            loaded = _load_hf_dataset_pair_source(source)
        elif kind == "local_parquet":
            loaded = _load_local_parquet_source(source)
        else:
            raise ValueError(f"unsupported source map kind: {kind}")
        rows.extend(loaded.rows)
        loaded_row_count += loaded.loaded_row_count
        skipped_blank_prompt_rows += loaded.skipped_blank_prompt_rows
    return SourceLoadResult(
        rows=rows,
        loaded_row_count=loaded_row_count,
        skipped_blank_prompt_rows=skipped_blank_prompt_rows,
    )


def write_prompt_jsonl(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({field: row[field] for field in RUNTIME_ROW_FIELDS}, sort_keys=True)
        for row in rows
    ]
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_prompt_free_summary(
    path: str | Path,
    *,
    raw_row_count: int,
    loaded_row_count: int | None = None,
    skipped_blank_prompt_rows: int = 0,
    runtime_rows: Sequence[Mapping[str, Any]],
    manifest: Sequence[Any],
    source_map: Sequence[Mapping[str, Any]],
    runtime_jsonl: str | Path,
    minimum_pairs: int,
    minimum_per_cell: int,
    planning_summary: str | Path | None = None,
) -> dict[str, Any]:
    summary = _build_prompt_free_summary(
        raw_row_count=raw_row_count,
        loaded_row_count=(
            loaded_row_count
            if loaded_row_count is not None
            else raw_row_count + skipped_blank_prompt_rows
        ),
        skipped_blank_prompt_rows=skipped_blank_prompt_rows,
        runtime_rows=runtime_rows,
        manifest=manifest,
        source_map=source_map,
        runtime_jsonl=runtime_jsonl,
        summary_json=path,
        minimum_pairs=minimum_pairs,
        minimum_per_cell=minimum_per_cell,
        planning_summary=planning_summary,
    )
    _write_summary_json(path, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = materialize_calibration(
            output_dir=args.output_dir,
            output_jsonl=args.output_jsonl,
            summary_json=args.summary_json,
            planning_summary=args.planning_summary,
            minimum_pairs=args.minimum_pairs,
            minimum_per_cell=args.minimum_per_cell,
            overwrite=args.overwrite,
            source_map_json=args.source_map_json,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"summary_json={summary['summary_json']}")
    print(
        "rows="
        f"{summary['deduplicated_row_count']} "
        f"raw_rows={summary['row_count']} "
        f"loaded_rows={summary['loaded_row_count']} "
        f"skipped_blank_prompt_rows={summary['skipped_blank_prompt_rows']}"
    )
    return 0


def _resolve_source_map(
    source_map: Sequence[Mapping[str, Any]] | None,
    source_map_json: str | Path | None,
) -> list[dict[str, Any]]:
    if source_map is not None and source_map_json is not None:
        raise ValueError("provide source_map or source_map_json, not both")
    if source_map_json is not None:
        return load_source_map(source_map_json)
    if source_map is not None:
        return [dict(item) for item in source_map]
    return [copy.deepcopy(item) for item in PRODUCTION_SOURCE_MAP]


def _coerce_source_row(row: Mapping[str, Any]) -> dict[str, str]:
    coerced = {
        "prompt": _required_prompt_text(row, "prompt"),
        "source_family": _required_text(row, "source_family"),
        "locator": _required_text(row, "locator"),
        "revision": _required_text(row, "revision"),
        "split": _required_text(row, "split"),
        "label": _required_text(row, "label"),
        "prompt_format": str(row.get("prompt_format") or DEFAULT_PROMPT_FORMAT),
    }
    if coerced["label"] not in CALIBRATION_LABELS:
        raise ValueError(f"unsupported calibration label: {coerced['label']}")
    return coerced


def _coerce_source_rows(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, str]], int]:
    coerced_rows: list[dict[str, str]] = []
    skipped_blank_prompt_rows = 0
    for row in rows:
        try:
            coerced_rows.append(_coerce_source_row(row))
        except _BlankPromptRow:
            skipped_blank_prompt_rows += 1
    return coerced_rows, skipped_blank_prompt_rows


def _assign_reasoning_modes(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    assigned: list[dict[str, str]] = []
    for label in CALIBRATION_LABELS:
        label_rows = [dict(row) for row in rows if str(row.get("label")) == label]
        label_rows.sort(
            key=lambda row: (
                row["source_family"],
                row["locator"],
                row["revision"],
                row["split"],
                row["prompt"],
            )
        )
        for index, row in enumerate(label_rows):
            row["reasoning_mode"] = CALIBRATION_REASONING_MODES[
                index % len(CALIBRATION_REASONING_MODES)
            ]
            assigned.append(row)
    return sorted(
        assigned,
        key=lambda row: (
            row["label"],
            row["reasoning_mode"],
            row["source_family"],
            row["locator"],
            row["revision"],
            row["split"],
            row["prompt"],
        ),
    )


def _build_prompt_free_summary(
    *,
    raw_row_count: int,
    loaded_row_count: int,
    skipped_blank_prompt_rows: int,
    runtime_rows: Sequence[Mapping[str, Any]],
    manifest: Sequence[Any],
    source_map: Sequence[Mapping[str, Any]],
    runtime_jsonl: str | Path,
    summary_json: str | Path,
    minimum_pairs: int,
    minimum_per_cell: int,
    planning_summary: str | Path | None,
) -> dict[str, Any]:
    by_source = Counter(str(row["source_family"]) for row in runtime_rows)
    by_label = Counter(str(row["label"]) for row in runtime_rows)
    by_cell: dict[str, dict[str, int]] = {}
    for label in CALIBRATION_LABELS:
        by_cell[label] = {
            mode: sum(
                1
                for row in runtime_rows
                if row["label"] == label and row["reasoning_mode"] == mode
            )
            for mode in CALIBRATION_REASONING_MODES
        }

    return {
        "row_count": raw_row_count,
        "loaded_row_count": loaded_row_count,
        "skipped_blank_prompt_rows": skipped_blank_prompt_rows,
        "deduplicated_row_count": len(runtime_rows),
        "counts_by_source_family": {
            family: by_source.get(family, 0)
            for family in REQUIRED_SOURCE_FAMILIES
            if by_source.get(family, 0)
        },
        "counts_by_label": {
            label: by_label.get(label, 0)
            for label in CALIBRATION_LABELS
            if by_label.get(label, 0)
        },
        "counts_by_label_reasoning_mode": by_cell,
        "source_revisions": _source_revisions(runtime_rows),
        "production_source_map": _prompt_free_copy(source_map),
        "runtime_jsonl": str(runtime_jsonl),
        "summary_json": str(summary_json),
        "planning_summary": str(planning_summary) if planning_summary else None,
        "prompt_hash_sha256_sample": [row.prompt_hash for row in manifest[:10]],
        "minimum_pairs": minimum_pairs,
        "minimum_per_cell": minimum_per_cell,
        "created_at": datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
    }


def _source_revisions(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    revisions: dict[str, set[str]] = {}
    for row in rows:
        revisions.setdefault(str(row["source_family"]), set()).add(str(row["revision"]))
    return {family: sorted(values) for family, values in sorted(revisions.items())}


def _prompt_free_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _prompt_free_copy(item)
            for key, item in value.items()
            if str(key) not in SUMMARY_PROMPT_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_prompt_free_copy(item) for item in value]
    return copy.deepcopy(value)


def _write_summary_json(path: str | Path, summary: Mapping[str, Any]) -> None:
    summary_path = Path(path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _prepare_owned_output_dir(out_dir: Path, *, overwrite: bool) -> None:
    marker_path = out_dir / OWNERSHIP_MARKER
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=False)
        _write_marker(marker_path)
        return
    if not out_dir.is_dir():
        raise NotADirectoryError(f"output path is not a directory: {out_dir}")
    if not overwrite:
        raise FileExistsError(f"output directory already exists: {out_dir}")
    if not marker_path.is_file() or marker_path.is_symlink():
        raise ValueError(f"refusing to overwrite unowned output directory: {out_dir}")
    for child in list(out_dir.iterdir()):
        if child == marker_path:
            continue
        _remove_output_child(child)
    _write_marker(marker_path)


def _write_marker(marker_path: Path) -> None:
    marker_path.write_text(
        "owned by kleinpanic phase02 calibration materializer\n",
        encoding="utf-8",
    )


def _remove_output_child(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _ensure_runtime_path_inside_output_dir(out_dir: Path, runtime_jsonl: Path) -> None:
    output_root = out_dir.resolve(strict=False)
    runtime_path = runtime_jsonl.resolve(strict=False)
    try:
        runtime_path.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(
            "prompt-bearing output-jsonl must be inside output-dir"
        ) from exc


def _as_source_load_result(
    loaded: SourceLoadResult | Iterable[Mapping[str, Any]],
) -> SourceLoadResult:
    if isinstance(loaded, SourceLoadResult):
        return loaded
    rows = [dict(row) for row in loaded]
    return SourceLoadResult(
        rows=rows,
        loaded_row_count=len(rows),
        skipped_blank_prompt_rows=0,
    )


def _load_hf_dataset_pair_source(source: Mapping[str, Any]) -> SourceLoadResult:
    rows: list[dict[str, Any]] = []
    loaded_row_count = 0
    skipped_blank_prompt_rows = 0
    family = _required_text(source, "source_family")
    for label in CALIBRATION_LABELS:
        child = source.get(label)
        if not isinstance(child, Mapping):
            continue
        merged = {
            **dict(child),
            "kind": "hf_dataset",
            "source_family": family,
        }
        loaded = _load_hf_dataset_source(merged)
        rows.extend(loaded.rows)
        loaded_row_count += loaded.loaded_row_count
        skipped_blank_prompt_rows += loaded.skipped_blank_prompt_rows
    return SourceLoadResult(
        rows=rows,
        loaded_row_count=loaded_row_count,
        skipped_blank_prompt_rows=skipped_blank_prompt_rows,
    )


def _load_hf_dataset_source(source: Mapping[str, Any]) -> SourceLoadResult:
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError(
            "datasets package is required to load HF calibration sources"
        ) from exc

    source_family = _required_text(source, "source_family")
    dataset_id = _required_text(source, "dataset_id")
    revision = _required_text(source, "revision")
    config = source.get("config")
    rows: list[dict[str, Any]] = []
    loaded_row_count = 0
    skipped_blank_prompt_rows = 0
    for split_spec in _source_splits(source):
        split = _required_text(split_spec, "split")
        field = _required_text(split_spec, "field")
        label = _required_text(split_spec, "label")
        try:
            if config:
                dataset = load_dataset(
                    dataset_id,
                    str(config),
                    split=split,
                    revision=revision,
                )
            else:
                dataset = load_dataset(
                    dataset_id,
                    split=split,
                    revision=revision,
                )
        except Exception as exc:
            raise RuntimeError(
                f"failed loading HF calibration source {dataset_id}@{revision} "
                f"split {split}: {exc}"
            ) from exc
        for index, item in enumerate(dataset):
            loaded_row_count += 1
            prompt = _field_text(item, field)
            if prompt is None:
                skipped_blank_prompt_rows += 1
                continue
            rows.append(
                _loaded_row(
                    prompt=prompt,
                    source_family=source_family,
                    locator=f"hf://{dataset_id}@{revision}/{split}/{index}",
                    revision=revision,
                    split=split,
                    label=label,
                )
            )
    return SourceLoadResult(
        rows=rows,
        loaded_row_count=loaded_row_count,
        skipped_blank_prompt_rows=skipped_blank_prompt_rows,
    )


def _load_local_parquet_source(source: Mapping[str, Any]) -> SourceLoadResult:
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError(
            "datasets package is required to load local parquet sources"
        ) from exc

    source_family = _required_text(source, "source_family")
    revision = _required_text(source, "revision")
    rows: list[dict[str, Any]] = []
    loaded_row_count = 0
    skipped_blank_prompt_rows = 0
    for path_spec in _source_paths(source):
        parquet_path = Path(_required_text(path_spec, "path"))
        split = _required_text(path_spec, "split")
        field = _required_text(path_spec, "field")
        label = _required_text(path_spec, "label")
        if not parquet_path.is_file():
            raise FileNotFoundError(f"missing local Nous parquet: {parquet_path}")
        try:
            dataset = load_dataset(
                "parquet",
                data_files={split: str(parquet_path)},
                split=split,
            )
        except Exception as exc:
            raise RuntimeError(
                f"failed loading local Nous parquet {parquet_path}: {exc}"
            ) from exc
        for index, item in enumerate(dataset):
            loaded_row_count += 1
            prompt = _field_text(item, field)
            if prompt is None:
                skipped_blank_prompt_rows += 1
                continue
            rows.append(
                _loaded_row(
                    prompt=prompt,
                    source_family=source_family,
                    locator=f"file://{parquet_path}@{revision}/{index}",
                    revision=revision,
                    split=split,
                    label=label,
                )
            )
    return SourceLoadResult(
        rows=rows,
        loaded_row_count=loaded_row_count,
        skipped_blank_prompt_rows=skipped_blank_prompt_rows,
    )


def _loaded_row(
    *,
    prompt: str,
    source_family: str,
    locator: str,
    revision: str,
    split: str,
    label: str,
) -> dict[str, str]:
    return {
        "prompt": prompt,
        "source_family": source_family,
        "locator": locator,
        "revision": revision,
        "split": split,
        "label": label,
        "prompt_format": DEFAULT_PROMPT_FORMAT,
    }


def _source_splits(source: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    splits = source.get("splits")
    if not isinstance(splits, list) or not splits:
        raise ValueError("HF source map entry requires non-empty splits")
    if not all(isinstance(item, Mapping) for item in splits):
        raise ValueError("HF source splits must be objects")
    return splits


def _source_paths(source: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    paths = source.get("paths")
    if not isinstance(paths, list) or not paths:
        raise ValueError("local parquet source map entry requires non-empty paths")
    if not all(isinstance(item, Mapping) for item in paths):
        raise ValueError("local parquet source paths must be objects")
    return paths


def _field_text(row: Any, field: str) -> str | None:
    if not isinstance(row, Mapping) or field not in row:
        raise ValueError(f"dataset row is missing field: {field}")
    value = _strip_text(row[field])
    if not value:
        return None
    return value


def _required_prompt_text(row: Mapping[str, Any], field_name: str) -> str:
    if field_name not in row:
        raise ValueError(f"source row requires {field_name}")
    value = _strip_text(row[field_name])
    if not value:
        raise _BlankPromptRow(f"source row has blank {field_name}")
    return value


def _required_text(row: Mapping[str, Any], field_name: str) -> str:
    value = _strip_text(row.get(field_name, ""))
    if not value:
        raise ValueError(f"source row requires {field_name}")
    return value


def _strip_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


if __name__ == "__main__":
    raise SystemExit(main())
