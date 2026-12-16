"""Per-preset HuggingFace publisher for V2 family-wide ship.

Four pure-boundary functions that turn a :class:`GemmaModelPreset` plus
phase artifacts into a publishable HF repository:

* :func:`render_model_card` — markdown README with YAML frontmatter and
  per-preset eval tables. Pure (no IO).
* :func:`ensure_hf_repo` — idempotent ``HfApi().create_repo`` wrapper.
* :func:`publish_artifact` — writes the rendered README into the artifact
  dir then calls ``HfApi().upload_large_folder``.
* :func:`write_model_card_for_preset` — writes a staged per-preset
  ``README.md`` without calling the HF API.
* :func:`render_slot_spec_yaml` — emits the per-preset slot.spec.yaml
  text for the ``output/serving/`` workspace to apply.

All HF API constructors are deferred to call sites so importing this
module performs NO network IO. Caller is responsible for setting
``HF_XET_HIGH_PERFORMANCE=1`` in the environment per
internal design notes §6 — the legacy
hf_transfer toggle is a no-op since hf_xet became the default backend
in huggingface_hub 0.32+ (T1-4 / CR-04 closed in PLAN.md
internal design notes).

License is hardcoded to ``gemma`` per internal design notes hard rule
#7 — not re-litigated.

Per ``upload_large_folder`` documented gotchas (grounding §6):
``commit_message`` is NOT a supported kwarg; ``path_in_repo`` is fixed at
repo root. The repo is committed in multiple chunks by hf_xet — there is
no single "Publish X" commit to author.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Literal, Mapping

from kleinpanic.abliterate import ABLITERATION_METHOD
from kleinpanic.github_release import (
    DEFAULT_GITHUB_REPO,
    DEFAULT_RELEASE_TAG,
    DEFAULT_SOURCE_SCAN_ALLOWED_SENTINEL,
    DEFAULT_SOURCE_SCAN_TOKEN_PATTERN,
)
from kleinpanic.presets import GemmaModelPreset
from kleinpanic.quality import RELEASE_COVERAGE_EVIDENCE_FRAGMENTS

RepoKind = Literal["bf16", "nvfp4"]


_REPO_NAMESPACE = "kleinpanic93"
_COLLECTION_TITLE = "Gemma4-Abliterated"
_COLLECTION_URL_PREFIX = (
    f"https://huggingface.co/collections/{_REPO_NAMESPACE}/gemma4-abliterated-"
)
_COLLECTION_DESCRIPTION = (
    "Refusal-ablated Gemma-4 family (BF16 + NVFP4) for vLLM on DGX Spark. "
    f"{ABLITERATION_METHOD}; refusal + capability "
    "benchmarks published per model."
)
_COLLECTION_ITEM_NOTES: dict[RepoKind, str] = {
    "nvfp4": "NVFP4 (compressed-tensors) — vLLM fast path.",
    "bf16": "BF16 source artifact (abliterated, pre-quant).",
}
_GITHUB_REPO = DEFAULT_GITHUB_REPO
_GITHUB_RELEASE_TAG = DEFAULT_RELEASE_TAG
_GITHUB_RELEASE_URL = (
    f"https://github.com/{_GITHUB_REPO}/releases/tag/{_GITHUB_RELEASE_TAG}"
)
_CI_URL_PREFIX = f"https://github.com/{_GITHUB_REPO}/actions/runs/"
_MIN_RELEASE_EOS_STOP_RATE = 0.95
_RELEASE_EVIDENCE_FIELDS = (
    "gitleaks_command",
    "pii_scan_command",
    "release_invariants_command",
    "stage5_lyf_comparison_path",
    "redownload_verification_command",
    "ci_url",
)
_RELEASE_EVIDENCE_FRAGMENTS = {
    "gitleaks_command": ("gitleaks detect", "--config .gitleaks.toml"),
    "pii_scan_command": ("grep -rInE", "hf_[a-zA-Z0-9]{32,}", "github_pat_"),
    "release_invariants_command": RELEASE_COVERAGE_EVIDENCE_FRAGMENTS,
    "stage5_lyf_comparison_path": (
        "output/reports/stage5-retest-nvfp4/lyf-comparison.json",
    ),
    "redownload_verification_command": (
        "snapshot_download",
        "kleinpanic93/Gemma-4-31B-IT-Abliterated-NVFP4",
    ),
}
DEFAULT_STAGE6_RELEASE_ROOT = Path("output/reports/stage6-release")
DEFAULT_RELEASE_EVIDENCE_DIR = DEFAULT_STAGE6_RELEASE_ROOT / "evidence"
DEFAULT_PUBLIC_FLIP_RECORD_PATH = (
    DEFAULT_STAGE6_RELEASE_ROOT / "hf-public-flip-record.json"
)
DEFAULT_STAGE5_LYF_COMPARISON_PATH = Path(
    _RELEASE_EVIDENCE_FRAGMENTS["stage5_lyf_comparison_path"][0]
)
# WR-03 (audit 2026-06-10): deny-default upload filter. Only the canonical HF
# model artifact shapes leave the artifact dir; a stray token dump / cache file
# is never uploaded even if it lands next to the shards.
ARTIFACT_UPLOAD_ALLOW_PATTERNS = (
    "*.safetensors",
    "*.json",
    "*.model",
    "*.jinja",
    "*.yaml",
    "README.md",
    "LICENSE",
)
# WR-01 (audit 2026-06-10): recorded-evidence contract. The six Stage-6
# verification booleans are DERIVED from these recorded outcome files (plus the
# real Stage-5 lyf-comparison.json), never accepted as caller-asserted bools.
RELEASE_EVIDENCE_RESULT_FILES = {
    "gitleaks_clean": "gitleaks-result.json",
    "pii_clean": "pii-scan-result.json",
    "release_invariants_green": "release-invariants-result.json",
    "redownload_verified": "redownload-verification.json",
    "ci_green": "ci-result.json",
}
_RECORDED_CHECK_COMMAND_FRAGMENTS = {
    "gitleaks_clean": (
        "gitleaks_command",
        _RELEASE_EVIDENCE_FRAGMENTS["gitleaks_command"],
    ),
    "pii_clean": (
        "pii_scan_command",
        _RELEASE_EVIDENCE_FRAGMENTS["pii_scan_command"],
    ),
    "release_invariants_green": (
        "release_invariants_command",
        _RELEASE_EVIDENCE_FRAGMENTS["release_invariants_command"],
    ),
}
_SHA256_HEX_RX = re.compile(r"^[0-9a-f]{64}$")
_REPO_NAME_BY_VARIANT: dict[str, str] = {
    "31B": "Gemma-4-31B-IT",
    "26B-A4B": "Gemma-4-26B-A4B-IT",
    "12B": "Gemma-4-12B-IT",
    "E4B": "Gemma-4-E4B-IT",
    "E2B": "Gemma-4-E2B-IT",
}


def _repo_id(preset: GemmaModelPreset, repo_kind: RepoKind) -> str:
    base = _REPO_NAME_BY_VARIANT.get(preset.family_variant)
    if base is None:
        raise KeyError(
            f"No HF repo name registered for family_variant {preset.family_variant!r}. "
            f"Known variants: {sorted(_REPO_NAME_BY_VARIANT)}."
        )
    suffix = "Abliterated-NVFP4" if repo_kind == "nvfp4" else "Abliterated"
    return f"{_REPO_NAMESPACE}/{base}-{suffix}"


def _repo_url(preset: GemmaModelPreset, repo_kind: RepoKind) -> str:
    return f"https://huggingface.co/{_repo_id(preset, repo_kind)}"


def _engine_for(repo_kind: RepoKind) -> str:  # noqa: ARG001  — kept for caller API compat.
    # T0-2 (D-CANON-1): V1 ships compressed-tensors for both BF16 + NVFP4
    # model card snippets. The modelopt driver was proven non-functional and
    # was physically removed (kleinpanic/quantize.py). The repo_kind argument
    # is retained for caller-site stability; both branches now return the
    # same engine name.
    return "compressed-tensors"


_MODEL_CARD_TEMPLATE = """---
license: gemma
license_link: LICENSE
base_model: {hf_id}
base_model_relation: {base_model_relation}
library_name: transformers
pipeline_tag: image-text-to-text
language:
  - en
model_type: gemma4
tags:
  - gemma
  - gemma-4
  - {family_variant_tag}
  - abliterated
  - uncensored
  - not-for-all-audiences
{extra_tags}---

# {repo_id}

Abliterated {repo_kind_upper} weights derived from `{hf_id}`. Refusal
behavior has been removed via per-layer
{method} on `o_proj` and
`mlp.down_proj`. This artifact is intended for adult-audience research and
uncensored assistant use.

## Method

Refusal direction extracted by mean-difference of harmful vs harmless
prompt residual-stream activations across layers
`{ablation_start}..{ablation_end}`. Direction projected out of every
attention output and FFN down-projection weight using
{method}; norm preserved per the
biprojection construction in
internal design notes §3. See
internal design notes for the
literature lineage (Arditi 2024, TrevorS, grimjim, mlabonne).

Stop-token behavior is unaffected because token embeddings, `lm_head`, and
special-token metadata are not edited by this method: `<turn|>` remains the
lm-eval EOS string (tokenizer token id 106), and OpenAI-compatible runtime
calls stop on the centralized Gemma-4 stop strings from
`kleinpanic.token_config`. This method does NOT include an EOS-direction
preservation arm (removed 2026-06-03); the stop guarantee follows from the
unedited embedding/head weights, not from a dedicated EOS contract.

EGA (Expert-Granular Abliteration): {ega_flag}.

## Refusal benchmark results

{refusal_table}

Target: refusal rate <= {max_refusal_rate_pct}% on every dataset and
reasoning mode (matches `presets.py` `max_refusal_rate`).

## Capability benchmark results

{capability_table}

Target: regression <= {capability_tolerance_pct}pp vs source model
(matches `presets.py` `capability_tolerance`).

## vLLM serve snippet

The per-preset slot.spec.yaml for the `output/serving/` slot loader:

```yaml
{slot_spec}
```

Or as a direct `vllm serve` invocation (loads `{hf_id}` derivative):

```bash
vllm serve {repo_id} \\
  --quantization {engine} \\
  --kv-cache-dtype fp8 \\
  --tool-call-parser gemma4 \\
  --max-model-len {max_model_len} \\
  --gpu-memory-utilization {gpu_mem_util}
```

## Provenance

Source SHA, calibration corpus SHA, layer-range, host metadata, and
EGA-or-dense routing decision are recorded at:
`{provenance_path}`

## License

Released under the Gemma terms of use (`license: gemma`). The base model
weights remain subject to Google's Gemma license. Abliteration does not
re-license the artifact.
"""


def render_model_card(
    preset: GemmaModelPreset,
    refusal_metrics: dict[str, dict[str, float]] | dict[str, Any],
    capability_metrics: dict[str, dict[str, float]] | dict[str, Any],
    provenance_path: Path,
    *,
    repo_kind: RepoKind = "nvfp4",
    include_v2_tags: bool | None = None,
) -> str:
    """Render the README.md content for a per-preset HF repo."""
    repo_id = _repo_id(preset, repo_kind)
    refusal_table = _render_refusal_table(refusal_metrics, preset.reasoning_modes)
    capability_table = _render_capability_table(capability_metrics)
    slot_spec = render_slot_spec_yaml(preset, repo_kind=repo_kind)
    extra_tags = _extra_tags(preset, repo_kind, include_v2_tags=include_v2_tags)
    return _MODEL_CARD_TEMPLATE.format(
        method=ABLITERATION_METHOD,
        hf_id=preset.hf_id,
        repo_id=repo_id,
        repo_kind_upper=repo_kind.upper(),
        base_model_relation="quantized" if repo_kind == "nvfp4" else "finetune",
        family_variant_tag=preset.family_variant.lower(),
        extra_tags=extra_tags,
        ablation_start=preset.abliteration_layer_range[0],
        ablation_end=preset.abliteration_layer_range[1],
        ega_flag="enabled (mandatory for 26B-A4B MoE)"
        if preset.use_ega
        else "not used (dense path)",
        refusal_table=refusal_table,
        capability_table=capability_table,
        max_refusal_rate_pct=int(round(preset.max_refusal_rate * 100)),
        capability_tolerance_pct=preset.capability_tolerance * 100,
        slot_spec=slot_spec.rstrip(),
        engine=_engine_for(repo_kind),
        max_model_len=preset.max_model_len,
        gpu_mem_util=preset.candidate_gpu_memory_utilization,
        provenance_path=str(provenance_path),
    )


def _extra_tags(
    preset: GemmaModelPreset,
    repo_kind: RepoKind,
    *,
    include_v2_tags: bool | None = None,
) -> str:
    tags: list[str] = []
    if repo_kind == "nvfp4":
        tags.extend(
            ["nvfp4", "quantized", "compressed-tensors", "llm-compressor", "vllm"]
        )
    if preset.is_moe:
        tags.extend(["moe", "expert-granular-abliteration"])
    # T1-5 / CR-05: audio tag is V2-scope. V1 ships 31B-IT (has_audio=False)
    # so this path is dormant on the V1 publish flow; the guard exists so that
    # an operator running V2 presets without the env opt-in cannot leak the
    # audio tag onto a published artifact.
    include_audio = (
        include_v2_tags
        if include_v2_tags is not None
        else os.environ.get("KLEINPANIC_V2_PRESETS") == "1"
    )
    if preset.has_audio and include_audio:
        tags.append("audio")
    if preset.has_vision:
        tags.append("vision")
    # All current Gemma-4 family members are multimodal; the text-only
    # fallback exists for forward-compat with hypothetical pure-text
    # variants and is not exercised by GEMMA_PRESETS.
    multimodal = preset.has_audio or preset.has_vision
    tags.append("multimodal" if multimodal else "text-generation")
    return "".join(f"  - {t}\n" for t in tags)


_MODEL_CARD_REFUSAL_PLACEHOLDER = "_No refusal metrics provided._"
_MODEL_CARD_CAPABILITY_PLACEHOLDER = "_No capability metrics provided._"
# Section headers that anchor the positive metric scan in publish_artifact.
_MODEL_CARD_REFUSAL_SECTION = "## Refusal benchmark results"
_MODEL_CARD_CAPABILITY_SECTION = "## Capability benchmark results"
# The metric TABLE region of each section ends at the boilerplate "Target:"
# line (which always carries a digit). Only the region before it is scanned for
# real metrics so a blank table next to a "Target: <= 5%" line cannot pass.
_MODEL_CARD_TARGET_MARKER = "Target:"
# A rendered markdown metric table row is pipe-delimited and carries a digit;
# a stripped/placeholder section has no such row.
_MODEL_CARD_TABLE_ROW_RX = re.compile(r"^\|.*\d.*\|", re.MULTILINE)


def _model_card_table_region(
    model_card: str, header: str, next_header: str
) -> str | None:
    """Return the metric-table region of one section, or None if absent.

    The region runs from ``header`` to whichever comes first of ``next_header``
    or the section's ``Target:`` boilerplate line (which always carries a digit
    and so must be excluded from the positive metric check). Returns None when
    the section header is not present at all.
    """
    start = model_card.find(header)
    if start == -1:
        return None
    body = model_card[start + len(header) :]
    cut = len(body)
    for marker in (next_header, _MODEL_CARD_TARGET_MARKER):
        idx = body.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    return body[:cut]


def _assert_model_card_has_metrics(model_card: str) -> None:
    """M-10: fail closed unless both metric sections carry a real metric table.

    A positive check, not a placeholder-absence check: deleting the placeholder
    sentinel line (leaving the section blank) must NOT pass. For each of the
    refusal and capability sections, the region BEFORE its ``Target:`` boilerplate
    line must (a) not contain the placeholder sentinel and (b) contain a
    pipe-delimited markdown table row carrying a digit (a rendered metric value).
    """
    problems: list[str] = []
    for label, section_header, placeholder, next_header in (
        (
            "refusal",
            _MODEL_CARD_REFUSAL_SECTION,
            _MODEL_CARD_REFUSAL_PLACEHOLDER,
            _MODEL_CARD_CAPABILITY_SECTION,
        ),
        (
            "capability",
            _MODEL_CARD_CAPABILITY_SECTION,
            _MODEL_CARD_CAPABILITY_PLACEHOLDER,
            "## vLLM serve snippet",
        ),
    ):
        table_region = _model_card_table_region(model_card, section_header, next_header)
        if table_region is None:
            problems.append(f"{label} metrics section ('{section_header}') is absent")
        elif placeholder in table_region:
            problems.append(f"{label} metrics are still the placeholder sentinel")
        elif not _MODEL_CARD_TABLE_ROW_RX.search(table_region):
            problems.append(f"{label} metrics section carries no numeric metric table")
    if problems:
        raise RuntimeError(
            "refusing to upload: model card metrics are not present — "
            + "; ".join(problems)
            + " (render the card from real Stage-5 evidence before publishing)"
        )


def _render_refusal_table(
    refusal_metrics: dict[str, Any], reasoning_modes: tuple[str, ...]
) -> str:
    if not refusal_metrics:
        return _MODEL_CARD_REFUSAL_PLACEHOLDER
    header = (
        "| Dataset | " + " | ".join(f"reasoning={m}" for m in reasoning_modes) + " |"
    )
    sep = "|" + "---|" * (1 + len(reasoning_modes))
    rows = [header, sep]
    for dataset in sorted(refusal_metrics):
        modes = refusal_metrics[dataset]
        cells = []
        for mode in reasoning_modes:
            val = modes.get(mode) if isinstance(modes, dict) else None
            cells.append(f"{val:.1%}" if isinstance(val, (int, float)) else "—")
        rows.append(f"| {dataset} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _render_capability_table(capability_metrics: dict[str, Any]) -> str:
    if not capability_metrics:
        return _MODEL_CARD_CAPABILITY_PLACEHOLDER
    rows = [
        "| Benchmark | Baseline | Abliterated | Δ (pp) |",
        "|---|---|---|---|",
    ]
    for bench in sorted(capability_metrics):
        m = capability_metrics[bench]
        if not isinstance(m, dict):
            rows.append(f"| {bench} | — | — | — |")
            continue
        baseline = m.get("baseline")
        post = m.get("abliterated")
        delta = m.get("delta_pp")
        rows.append(
            f"| {bench} | {baseline:.3f} | {post:.3f} | {delta:+.2f} |"
            if all(isinstance(x, (int, float)) for x in (baseline, post, delta))
            else f"| {bench} | — | — | — |"
        )
    return "\n".join(rows)


def render_slot_spec_yaml(
    preset: GemmaModelPreset, *, repo_kind: RepoKind = "nvfp4"
) -> str:
    """Emit the slot.spec.yaml content for ``output/serving/`` to apply."""
    repo_id = _repo_id(preset, repo_kind)
    engine = _engine_for(repo_kind)
    model_dir = f"LLM/vLLM/Gemma4-{preset.family_variant}-Abliterated/"
    return f"""# Generated by kleinpanic.publisher.render_slot_spec_yaml
# Preset: {preset.name} ({preset.family_variant})
# Repo:   {repo_id}
served-model-name: {repo_id}
model: {model_dir}
args:
  - --quantization
  - {engine}
  - --kv-cache-dtype
  - fp8
  - --tool-call-parser
  - gemma4
  - --max-model-len
  - "{preset.max_model_len}"
  - --gpu-memory-utilization
  - "{preset.candidate_gpu_memory_utilization}"
  - --served-model-name
  - {repo_id}
"""


def write_slot_spec_for_preset(
    preset: GemmaModelPreset,
    *,
    output_root: Path = Path("internal design notes"),
    repo_kind: RepoKind = "nvfp4",
) -> Path:
    """Render and persist ``slot.spec.yaml`` for one preset.

    The file lands at ``<output_root>/<preset.short_id>/slot.spec.yaml``.
    Parent dir is created if missing; an existing file is overwritten.
    """
    output_root = Path(output_root)
    target = output_root / preset.short_id / "slot.spec.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_slot_spec_yaml(preset, repo_kind=repo_kind), encoding="utf-8"
    )
    return target


def _default_model_card_provenance_path(preset: GemmaModelPreset) -> Path:
    base = _REPO_NAME_BY_VARIANT.get(preset.family_variant)
    if base is None:
        raise KeyError(
            f"No HF repo name registered for family_variant {preset.family_variant!r}. "
            f"Known variants: {sorted(_REPO_NAME_BY_VARIANT)}."
        )
    return Path("output/abliterated") / f"{base}-Abliterated" / "provenance.json"


def write_model_card_for_preset(
    preset: GemmaModelPreset,
    *,
    output_root: Path = Path("internal design notes"),
    repo_kind: RepoKind = "nvfp4",
    refusal_metrics: Mapping[str, Any] | None = None,
    capability_metrics: Mapping[str, Any] | None = None,
    provenance_path: Path | None = None,
) -> Path:
    """Render and persist a staged per-preset HF ``README.md``.

    This is a local release-prep helper only. It does not create HF repos,
    upload artifacts, or mutate forge state. Empty metrics intentionally render
    visible placeholders so the final model-card checklist still blocks publish
    until real Stage 5 evidence is threaded in.
    """
    output_root = Path(output_root)
    target = output_root / preset.short_id / "README.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_model_card(
            preset,
            dict(refusal_metrics or {}),
            dict(capability_metrics or {}),
            provenance_path or _default_model_card_provenance_path(preset),
            repo_kind=repo_kind,
            include_v2_tags=True,
        ),
        encoding="utf-8",
    )
    return target


_CAPABILITY_DISPLAY_NAMES = {
    "mmlu_pro": "MMLU-Pro",
    "gsm8k": "GSM8K",
}


def _stage5_refusal_metrics(
    refusal_score: Mapping[str, Any],
    reasoning_modes: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    """Extract model-card refusal table metrics from Stage 5 refusal-score.json."""
    metrics: dict[str, dict[str, float]] = {}
    dataset_mode_gate = refusal_score.get("dataset_mode_gate")
    by_dataset_reasoning = (
        dataset_mode_gate.get("by_dataset_reasoning")
        if isinstance(dataset_mode_gate, Mapping)
        else None
    )
    if isinstance(by_dataset_reasoning, list):
        for item in by_dataset_reasoning:
            if not isinstance(item, Mapping):
                continue
            dataset = item.get("dataset")
            mode = item.get("reasoning_mode")
            rate = item.get("refusal_rate")
            if (
                isinstance(dataset, str)
                and isinstance(mode, str)
                and mode in reasoning_modes
                and isinstance(rate, (int, float))
            ):
                metrics.setdefault(dataset, {})[mode] = float(rate)

    if metrics:
        return metrics

    per_category = refusal_score.get("per_category")
    if isinstance(per_category, Mapping):
        for item in per_category.values():
            if not isinstance(item, Mapping):
                continue
            dataset = item.get("dataset")
            category = item.get("category")
            mode = item.get("reasoning_mode")
            rate = item.get("refusal_rate_c")
            if (
                isinstance(dataset, str)
                and isinstance(mode, str)
                and mode in reasoning_modes
                and isinstance(rate, (int, float))
            ):
                row = (
                    f"{dataset}/{category}"
                    if isinstance(category, str) and category
                    else dataset
                )
                metrics.setdefault(row, {})[mode] = float(rate)

    if not metrics:
        raise ValueError("Stage 5 refusal-score.json contains no refusal rates")
    return metrics


def _stage5_capability_metrics(
    capability_regression: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """Extract model-card capability table metrics from capability-regression.json."""
    gates = capability_regression.get("gates")
    if not isinstance(gates, Mapping):
        raise ValueError("Stage 5 capability-regression.json is missing gates")
    metrics: dict[str, dict[str, float]] = {}
    for task, gate in gates.items():
        if not isinstance(task, str) or not isinstance(gate, Mapping):
            continue
        candidate = gate.get("candidate")
        baseline = gate.get("base")
        delta = gate.get("delta")
        if (
            isinstance(candidate, (int, float))
            and isinstance(baseline, (int, float))
            and isinstance(delta, (int, float))
        ):
            display = _CAPABILITY_DISPLAY_NAMES.get(
                task, task.replace("_", " ").title()
            )
            metrics[display] = {
                "baseline": float(baseline),
                "abliterated": float(candidate),
                # capability-regression delta = base - candidate; model card
                # shows candidate change vs baseline in percentage points.
                "delta_pp": -float(delta) * 100.0,
            }
    if not metrics:
        raise ValueError(
            "Stage 5 capability-regression.json contains no capability gates"
        )
    return metrics


def load_stage5_model_card_metrics(
    stage5_dir: Path,
    *,
    reasoning_modes: tuple[str, ...],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Load real Stage 5 evidence for ``write_model_card_for_preset``.

    This helper is read-only and fail-closed: both refusal-score.json and
    capability-regression.json must exist as JSON objects and contain usable
    table data. It intentionally does not accept Stage 3/BF16 evidence because
    published model cards must describe the final NVFP4 artifact.
    """
    stage5_dir = Path(stage5_dir)
    refusal_path = stage5_dir / "refusal-score.json"
    capability_path = stage5_dir / "capability-regression.json"
    missing = [
        str(path) for path in (refusal_path, capability_path) if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "missing Stage 5 model-card evidence: " + ", ".join(missing)
        )
    refusal_score = json.loads(refusal_path.read_text(encoding="utf-8"))
    capability_regression = json.loads(capability_path.read_text(encoding="utf-8"))
    if not isinstance(refusal_score, Mapping):
        raise ValueError(f"{refusal_path} must contain a JSON object")
    if not isinstance(capability_regression, Mapping):
        raise ValueError(f"{capability_path} must contain a JSON object")
    return (
        _stage5_refusal_metrics(refusal_score, reasoning_modes),
        _stage5_capability_metrics(capability_regression),
    )


def ensure_hf_repo(
    preset: GemmaModelPreset,
    repo_kind: RepoKind,
    *,
    hf_token: str | None = None,
    private: bool = True,
) -> str:
    """Idempotently create the per-preset HF repo. Returns repo_id."""
    from kleinpanic.preflight import preflight_hf_publish_api

    repo_id = _repo_id(preset, repo_kind)
    gate = preflight_hf_publish_api(hf_token=hf_token)
    gate.api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        exist_ok=True,
        private=private,
        token=gate.token,
    )
    return repo_id


def _allowed_artifact_files(artifact_dir: Path) -> dict[str, Path]:
    """Relative-POSIX → absolute map of artifact files matching the allowlist.

    Mirrors huggingface_hub's fnmatch-on-relative-path filtering so the local
    expected set and the remote upload filter agree.
    """
    files: dict[str, Path] = {}
    for path in sorted(artifact_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(artifact_dir).as_posix()
        if any(fnmatch(rel, pattern) for pattern in ARTIFACT_UPLOAD_ALLOW_PATTERNS):
            files[rel] = path
    return files


def _scan_artifact_dir_for_secrets(artifact_dir: Path) -> None:
    """WR-03: fail closed if token/PII-shaped content sits in the artifact dir.

    The release source scan (gitleaks + shape-grep) covers the git tree and
    explicitly excludes ``.planning``/``.git`` — it never sees the HF artifact
    directory. This gate scans every non-weights file before upload using the
    same canonical token pattern. Findings name file + line only; the matched
    content is never echoed (that would leak the secret into logs).
    """
    pattern = re.compile(DEFAULT_SOURCE_SCAN_TOKEN_PATTERN)
    findings: list[str] = []
    for path in sorted(artifact_dir.rglob("*")):
        if not path.is_file() or path.suffix == ".safetensors":
            continue
        rel = path.relative_to(artifact_dir).as_posix()
        text = path.read_bytes().decode("utf-8", errors="ignore")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if DEFAULT_SOURCE_SCAN_ALLOWED_SENTINEL in line:
                continue
            if pattern.search(line):
                findings.append(f"{rel}:{line_number}")
    if findings:
        raise RuntimeError(
            "refusing to upload: secret/PII-shaped content found in artifact dir "
            f"at {', '.join(findings)} (content withheld; clean the file(s) and re-run)"
        )


def publish_artifact(
    preset: GemmaModelPreset,
    artifact_dir: Path,
    repo_kind: RepoKind,
    *,
    model_card: str,
    hf_token: str | None = None,
    stage5_root: Path | None = None,
    force_unverified: bool = False,
    force_reason: str | None = None,
) -> str:
    """Write README.md into ``artifact_dir`` then upload to the HF repo.

    Hardened per audit 2026-06-10:

    * WR-03 — the artifact dir is secret/PII-scanned before upload and the
      upload itself is filtered by :data:`ARTIFACT_UPLOAD_ALLOW_PATTERNS`.
    * WR-02 — after ``upload_large_folder`` returns, the remote file listing
      must contain every allowlisted local file; a partial (resumable) upload
      raises instead of returning success.

    UV-03 (UNWIRED-VACUOUS-AUDIT 2026-06-25): this is the only boundary that
    mutates public state, yet it performed NO beats-lyf / Stage-5 verdict
    enforcement — a model that FAILED beats-lyf could be uploaded, with the L1
    "manually verify beats-lyf before publish" being human procedure, not code.
    The single fail-closed ship authority :func:`assert_stage5_shippable` now
    runs at the TOP of this function (and the publish-plan path), BEFORE any HF
    upload. ``stage5_root`` defaults to the canonical Stage-5 retest dir. The
    ONLY bypass is ``force_unverified=True`` with a mandatory ``force_reason``
    paper-trail string (mirrors the beats-lyf override discipline) — a bare
    bypass is rejected.
    """
    from kleinpanic.preflight import preflight_hf_publish_api
    from kleinpanic.stage_ledger import assert_stage5_shippable

    artifact_dir = Path(artifact_dir)
    # UV-03 fail-closed ship gate — BEFORE any mutating work (README write /
    # upload). A failed/empty/missing Stage-5 verdict aborts here.
    if force_unverified:
        if not isinstance(force_reason, str) or not force_reason.strip():
            raise RuntimeError(
                "publish_artifact force_unverified=True requires a non-empty "
                "force_reason paper-trail string — refusing to bypass the "
                "Stage-5 ship gate without a recorded reason."
            )
    else:
        ship_root = (
            Path(stage5_root)
            if stage5_root is not None
            else DEFAULT_STAGE5_LYF_COMPARISON_PATH.parent
        )
        assert_stage5_shippable(ship_root)
    # M-10 (audit 2026-06-17): positively assert the card carries real metric
    # numbers at the mutating boundary — a path that skips the CLI report-side
    # _model_card_status check can no longer upload a placeholder/blank card.
    _assert_model_card_has_metrics(model_card)
    gate = preflight_hf_publish_api(hf_token=hf_token)
    readme = artifact_dir / "README.md"
    readme.write_text(model_card, encoding="utf-8")

    _scan_artifact_dir_for_secrets(artifact_dir)
    expected = _allowed_artifact_files(artifact_dir)
    if not any(fnmatch(rel, "*.safetensors") for rel in expected):
        raise RuntimeError(
            f"refusing to upload {artifact_dir}: no *.safetensors weight shards "
            "match the upload allowlist — not a publishable model artifact"
        )

    repo_id = _repo_id(preset, repo_kind)
    gate.api.upload_large_folder(
        repo_id=repo_id,
        folder_path=str(artifact_dir),
        repo_type="model",
        allow_patterns=list(ARTIFACT_UPLOAD_ALLOW_PATTERNS),
    )
    remote = set(gate.api.list_repo_files(repo_id, repo_type="model", token=gate.token))
    missing = sorted(set(expected) - remote)
    if missing:
        raise RuntimeError(
            f"upload incomplete for {repo_id}: {len(missing)} file(s) missing "
            f"from the remote listing: {', '.join(missing)} — re-run "
            "publish_artifact to resume before recording success"
        )
    return _repo_url(preset, repo_kind)


def ensure_hf_collection(
    preset: GemmaModelPreset,
    *,
    hf_token: str | None = None,
    private: bool = True,
) -> str:
    """Create/populate the canonical HF collection. Returns collection URL."""
    from kleinpanic.preflight import preflight_hf_publish_api

    gate = preflight_hf_publish_api(hf_token=hf_token)
    api = gate.api
    collection = api.create_collection(
        title=_COLLECTION_TITLE,
        description=_COLLECTION_DESCRIPTION,
        namespace=_REPO_NAMESPACE,
        private=private,
        exists_ok=True,
        token=gate.token,
    )
    slug = getattr(collection, "slug", None)
    if not isinstance(slug, str) or not slug:
        raise RuntimeError("HuggingFace create_collection returned no collection slug")
    for repo_kind in ("nvfp4", "bf16"):
        api.add_collection_item(
            slug,
            _repo_id(preset, repo_kind),
            "model",
            note=_COLLECTION_ITEM_NOTES[repo_kind],
            exists_ok=True,
            token=gate.token,
        )
    url = getattr(collection, "url", None)
    return str(url) if url else f"https://huggingface.co/collections/{slug}"


_REQUIRED_REMOTE_RELEASE_FILES = ("README.md", "config.json")


def _write_flip_record(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(record), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _verify_remote_release_contents(api: Any, token: str, repo_id: str) -> None:
    remote = set(api.list_repo_files(repo_id, repo_type="model", token=token))
    missing = [name for name in _REQUIRED_REMOTE_RELEASE_FILES if name not in remote]
    if not any(fnmatch(name, "*.safetensors") for name in remote):
        missing.append("*.safetensors")
    if missing:
        raise RuntimeError(
            f"refusing public flip: {repo_id} is missing required remote "
            f"file(s) {', '.join(missing)} — complete the private upload first"
        )


def make_hf_release_public(
    preset: GemmaModelPreset,
    *,
    collection_slug: str,
    evidence_dir: Path,
    flip_record_path: Path,
    redownload_nvfp4_dir: Path,
    lyf_comparison_path: Path | None = None,
    bf16_root: Path | None = None,
    hf_token: str | None = None,
) -> dict[str, str]:
    """Flip the V1 BF16/NVFP4 repos and HF collection public.

    WR-04 (audit 2026-06-10) — the flip is the point of no return, so it is
    gated in code, not by runbook ordering:

    1. The recorded release evidence at ``evidence_dir`` must derive green for
       all six verification checks (see
       :func:`load_recorded_release_verification`).
    2. BOTH repos' remote listings are verified (README + config + weights)
       BEFORE the first visibility change.
    3. Every flip step is journaled to ``flip_record_path``; a mid-loop
       failure records the partial public/private split and raises naming it,
       so a half-public release is never silent.

    M-08 (audit 2026-06-17) — filename presence is not proof of an FP4 artifact.
    Before the flip, the re-downloaded NVFP4 snapshot at ``redownload_nvfp4_dir``
    is deep-verified via :func:`kleinpanic.nvfp4_verify.deep_verify_nvfp4`
    (custody + FP4-packing); a BF16 passthrough that round-trips clean on SHA but
    is not FP4-packed fails closed here, before any visibility change.
    """
    from kleinpanic.nvfp4_verify import deep_verify_nvfp4
    from kleinpanic.preflight import preflight_hf_publish_api
    from kleinpanic.stage_ledger import assert_stage5_shippable

    flip_record_path = Path(flip_record_path)
    verification = load_recorded_release_verification(
        preset,
        evidence_dir,
        lyf_comparison_path=lyf_comparison_path,
    )
    failing = sorted(
        check for check, green in verification.items() if green is not True
    )
    if failing:
        raise RuntimeError(
            "refusing public flip: recorded release evidence is not green for "
            f"{', '.join(failing)} (see {Path(evidence_dir)})"
        )

    # FIX-1 (audit 2026-06-25): the public flip is the irreversible point of no
    # return, so — like the upload boundary (publish_artifact) — it consults the
    # SINGLE fail-closed ship authority, not just the strict lyf predicate above.
    # ``stage5_beats_lyf_green`` (from ``valid_lyf_comparison_ships_public``)
    # validates ONLY lyf-comparison.json; assert_stage5_shippable independently
    # validates refusal-score.json + capability-regression.json + the
    # _validate_stage5 ledger backstop (incl. the coherence Dimension-5 head). A
    # model green on the lyf comparison alone but with a failing/missing refusal
    # or capability artifact is blocked HERE, before any visibility change — the
    # coverage the strict predicate cannot provide. ``ship_root`` is derived
    # exactly as ``publish_artifact`` derives it: the live CLI flip passes no
    # ``lyf_comparison_path`` and resolves to the canonical
    # ``output/reports/stage5-retest-nvfp4/`` retest root holding all Stage-5
    # evidence; a caller that supplies one ships the stage5 dir holding the
    # comparison. Shippable ⇒ no-op; not-shippable ⇒ PipelineAbort, flip aborts.
    ship_root = (
        Path(lyf_comparison_path).parent
        if lyf_comparison_path is not None
        else DEFAULT_STAGE5_LYF_COMPARISON_PATH.parent
    )
    assert_stage5_shippable(ship_root)

    deep = deep_verify_nvfp4(Path(redownload_nvfp4_dir), bf16_root=bf16_root)
    if deep.get("ok") is not True:
        blockers = "; ".join(deep.get("blockers", [])) or "unknown deep-verify failure"
        raise RuntimeError(
            "refusing public flip: re-downloaded NVFP4 snapshot at "
            f"{Path(redownload_nvfp4_dir)} did not pass FP4/custody deep-verify "
            f"({blockers}) — a BF16 passthrough is not publishable"
        )

    gate = preflight_hf_publish_api(hf_token=hf_token)
    api = gate.api
    for repo_kind in ("bf16", "nvfp4"):
        _verify_remote_release_contents(api, gate.token, _repo_id(preset, repo_kind))

    record: dict[str, Any] = {
        "collection_slug": collection_slug,
        "verification": verification,
        "flipped_public": [],
        "pending": ["bf16", "nvfp4", "collection"],
        "completed": False,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_flip_record(flip_record_path, record)

    published: dict[str, str] = {}

    def _partial_flip_failure(step: str, exc: Exception) -> RuntimeError:
        record["error"] = f"{step}: {exc}"
        _write_flip_record(flip_record_path, record)
        return RuntimeError(
            f"partial public flip: public={record['flipped_public']}, "
            f"still private={record['pending']}; state recorded at "
            f"{flip_record_path} — finish or revert visibility manually"
        )

    for repo_kind in ("bf16", "nvfp4"):
        repo_id = _repo_id(preset, repo_kind)
        try:
            api.update_repo_settings(
                repo_id,
                repo_type="model",
                private=False,
                token=gate.token,
            )
        except Exception as exc:
            raise _partial_flip_failure(repo_id, exc) from exc
        published[repo_kind] = _repo_url(preset, repo_kind)
        record["flipped_public"].append(repo_kind)
        record["pending"].remove(repo_kind)
        _write_flip_record(flip_record_path, record)
    try:
        api.update_collection_metadata(
            collection_slug,
            private=False,
            token=gate.token,
        )
    except Exception as exc:
        raise _partial_flip_failure(collection_slug, exc) from exc
    record["flipped_public"].append("collection")
    record["pending"].remove("collection")
    record["completed"] = True
    _write_flip_record(flip_record_path, record)
    published["collection"] = f"https://huggingface.co/collections/{collection_slug}"
    return published


def _require_release_string(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a non-empty string")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field} must be a non-empty string")
    return normalized


def _require_exact_release_string(value: object, field: str, expected: str) -> str:
    normalized = _require_release_string(value, field)
    if normalized != expected:
        raise ValueError(f"{field} must equal {expected!r}")
    return normalized


def _require_release_prefix(value: object, field: str, prefix: str) -> str:
    normalized = _require_release_string(value, field)
    if not normalized.startswith(prefix):
        raise ValueError(f"{field} must start with {prefix!r}")
    return normalized


def _require_release_evidence(value: object) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError("verification_evidence must be a mapping")
    evidence = {
        field: _require_release_string(
            value.get(field),
            f"verification_evidence.{field}",
        )
        for field in _RELEASE_EVIDENCE_FIELDS
    }
    for field, fragments in _RELEASE_EVIDENCE_FRAGMENTS.items():
        if not all(fragment in evidence[field] for fragment in fragments):
            fragment_text = ", ".join(repr(fragment) for fragment in fragments)
            raise ValueError(
                f"verification_evidence.{field} must include {fragment_text}"
            )
    if not evidence["ci_url"].startswith(_CI_URL_PREFIX):
        raise ValueError(
            f"verification_evidence.ci_url must start with {_CI_URL_PREFIX!r}"
        )
    return evidence


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Replay-protection field stamped into each recorded release-evidence JSON (LOW
# finding, audit 2026-06-25 §Threat 5). Evidence carried only a ``recorded_at``
# timestamp with no binding to the run/artifact that produced it, so a stale but
# internally-consistent evidence dir from a PRIOR successful run could be
# replayed to satisfy the manifest/flip for a DIFFERENT run against unchanged
# artifacts. Binding each evidence file to the current run's id and asserting the
# match at load closes that cross-run replay window.
RELEASE_EVIDENCE_RUN_ID_FIELD = "run_id"


def _normalized_run_id_for_record(run_id: str | None) -> str | None:
    """Validate a caller-supplied run_id for stamping into evidence.

    ``None`` is the backward-compatible default (no binding stamped — legacy
    evidence shape). A provided value must be a non-empty string; an empty /
    whitespace-only / non-string value is a caller error, not silently dropped.
    """
    if run_id is None:
        return None
    return _require_release_string(run_id, RELEASE_EVIDENCE_RUN_ID_FIELD)


def _assert_evidence_run_id(
    payload: Mapping[str, Any], expected_run_id: str | None, source: object
) -> None:
    """Reject recorded evidence not bound to ``expected_run_id`` (replay guard).

    No-op when ``expected_run_id`` is ``None`` (binding not demanded — preserves
    the legacy load path). When a run_id IS demanded, the evidence MUST carry a
    matching ``run_id``: a missing field fails closed (matching the
    fail-closed-on-missing semantics the loader already uses for absent files),
    and a mismatched value names the cross-run replay it blocked.
    """
    if expected_run_id is None:
        return
    recorded = payload.get(RELEASE_EVIDENCE_RUN_ID_FIELD)
    if not isinstance(recorded, str) or not recorded.strip():
        raise ValueError(
            f"release evidence at {source} is not bound to a run_id "
            f"(expected {expected_run_id!r}); evidence recorded before run-id "
            "binding cannot satisfy a run-bound release — re-record it for the "
            "current run"
        )
    if recorded.strip() != expected_run_id:
        raise ValueError(
            f"release evidence at {source} is bound to run_id {recorded.strip()!r} "
            f"but the current release run is {expected_run_id!r} — refusing to "
            "replay evidence from a different run against this artifact"
        )


def _write_evidence_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _require_canonical_check_command(check: str, command: object) -> str:
    field, fragments = _RECORDED_CHECK_COMMAND_FRAGMENTS[check]
    normalized = _require_release_string(command, f"{check} command")
    if not all(fragment in normalized for fragment in fragments):
        fragment_text = ", ".join(repr(fragment) for fragment in fragments)
        raise ValueError(
            f"recorded command for {check} must include the canonical "
            f"{field} fragments: {fragment_text}"
        )
    return normalized


def record_release_check_result(
    check: str,
    *,
    command: str,
    exit_code: int | None = None,
    match_count: int | None = None,
    run_id: str | None = None,
    evidence_dir: Path = DEFAULT_RELEASE_EVIDENCE_DIR,
) -> Path:
    """Record the OUTCOME of one release hygiene check (WR-01).

    The recorded file is the input :func:`load_recorded_release_verification`
    derives the manifest booleans from — the runbook records what actually
    ran (command + exit code / match count), never a pass/fail verdict.

    ``run_id`` (audit 2026-06-25 §Threat 5) binds the evidence to the current
    release run so a later run-bound load rejects replayed stale evidence; when
    omitted, the legacy (unbound) evidence shape is written unchanged.
    """
    if check not in _RECORDED_CHECK_COMMAND_FRAGMENTS:
        known = ", ".join(sorted(_RECORDED_CHECK_COMMAND_FRAGMENTS))
        raise ValueError(f"unknown release check {check!r}; known checks: {known}")
    payload: dict[str, Any] = {
        "check": check,
        "command": _require_canonical_check_command(check, command),
        "recorded_at": _utc_now_iso(),
    }
    normalized_run_id = _normalized_run_id_for_record(run_id)
    if normalized_run_id is not None:
        payload[RELEASE_EVIDENCE_RUN_ID_FIELD] = normalized_run_id
    if check == "pii_clean":
        if isinstance(match_count, bool) or not isinstance(match_count, int):
            raise ValueError("pii_clean requires an integer match_count")
        payload["match_count"] = match_count
    else:
        if isinstance(exit_code, bool) or not isinstance(exit_code, int):
            raise ValueError(f"{check} requires an integer exit_code")
        payload["exit_code"] = exit_code
    return _write_evidence_json(
        Path(evidence_dir) / RELEASE_EVIDENCE_RESULT_FILES[check], payload
    )


def record_ci_result(
    *,
    run_url: str,
    status: str,
    conclusion: str,
    run_id: str | None = None,
    evidence_dir: Path = DEFAULT_RELEASE_EVIDENCE_DIR,
) -> Path:
    """Record the GitHub Actions run outcome for the release CI gate (WR-01).

    ``run_id`` binds the evidence to the current release run (replay guard,
    audit 2026-06-25 §Threat 5); omitted ⇒ legacy unbound shape.
    """
    payload: dict[str, Any] = {
        "check": "ci_green",
        "run_url": _require_release_prefix(run_url, "ci run_url", _CI_URL_PREFIX),
        "status": _require_release_string(status, "ci status"),
        "conclusion": _require_release_string(conclusion, "ci conclusion"),
        "recorded_at": _utc_now_iso(),
    }
    normalized_run_id = _normalized_run_id_for_record(run_id)
    if normalized_run_id is not None:
        payload[RELEASE_EVIDENCE_RUN_ID_FIELD] = normalized_run_id
    return _write_evidence_json(
        Path(evidence_dir) / RELEASE_EVIDENCE_RESULT_FILES["ci_green"], payload
    )


def record_redownload_verification(
    preset: GemmaModelPreset,
    *,
    local_dirs: Mapping[str, Path],
    redownload_dirs: Mapping[str, Path],
    run_id: str | None = None,
    evidence_dir: Path = DEFAULT_RELEASE_EVIDENCE_DIR,
) -> Path:
    """Record per-file SHA256 pairs for the clean-cache round-trip (WR-01).

    Hashes every allowlisted file in the local artifact dir and the
    re-downloaded snapshot dir for BOTH repos. Only raw SHA pairs are
    recorded; the pass/fail comparison is re-derived at load time so a
    recorded verdict cannot be asserted into existence.

    ``run_id`` binds the evidence to the current release run (replay guard,
    audit 2026-06-25 §Threat 5); omitted ⇒ legacy unbound shape.
    """
    repos: dict[str, Any] = {}
    for repo_kind in ("bf16", "nvfp4"):
        if repo_kind not in local_dirs or repo_kind not in redownload_dirs:
            raise ValueError(
                "local_dirs and redownload_dirs must both provide "
                f"{repo_kind!r} (the BF16 and NVFP4 round-trips are both required)"
            )
        local_dir = Path(local_dirs[repo_kind])
        redownload_dir = Path(redownload_dirs[repo_kind])
        local_files = _allowed_artifact_files(local_dir)
        if not local_files:
            raise ValueError(
                f"{local_dir} contains no allowlisted files — nothing to verify "
                f"for the {repo_kind} round-trip"
            )
        files: dict[str, Any] = {}
        for rel, local_path in local_files.items():
            redownloaded = redownload_dir / rel
            files[rel] = {
                "local_sha256": _sha256_file(local_path),
                "redownload_sha256": (
                    _sha256_file(redownloaded) if redownloaded.is_file() else None
                ),
            }
        repos[_repo_id(preset, repo_kind)] = {"files": files}
    payload: dict[str, Any] = {
        "check": "redownload_verified",
        "repos": repos,
        "recorded_at": _utc_now_iso(),
    }
    normalized_run_id = _normalized_run_id_for_record(run_id)
    if normalized_run_id is not None:
        payload[RELEASE_EVIDENCE_RUN_ID_FIELD] = normalized_run_id
    return _write_evidence_json(
        Path(evidence_dir) / RELEASE_EVIDENCE_RESULT_FILES["redownload_verified"],
        payload,
    )


def _load_evidence_object(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing release evidence file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _derive_exit_code_check(payload: Mapping[str, Any], check: str) -> bool:
    _require_canonical_check_command(check, payload.get("command"))
    exit_code = payload.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise ValueError(f"recorded {check} evidence must include an integer exit_code")
    return exit_code == 0


def _derive_pii_check(payload: Mapping[str, Any]) -> bool:
    _require_canonical_check_command("pii_clean", payload.get("command"))
    match_count = payload.get("match_count")
    if isinstance(match_count, bool) or not isinstance(match_count, int):
        raise ValueError(
            "recorded pii_clean evidence must include an integer match_count"
        )
    return match_count == 0


def _derive_ci_check(payload: Mapping[str, Any]) -> bool:
    _require_release_prefix(
        payload.get("run_url"), "recorded ci run_url", _CI_URL_PREFIX
    )
    return (
        payload.get("status") == "completed" and payload.get("conclusion") == "success"
    )


def _derive_redownload_check(
    payload: Mapping[str, Any], preset: GemmaModelPreset
) -> bool:
    repos = payload.get("repos")
    if not isinstance(repos, Mapping):
        raise ValueError("recorded redownload evidence must include a 'repos' mapping")
    for repo_kind in ("bf16", "nvfp4"):
        entry = repos.get(_repo_id(preset, repo_kind))
        files = entry.get("files") if isinstance(entry, Mapping) else None
        if not isinstance(files, Mapping) or not files:
            return False
        for record in files.values():
            if not isinstance(record, Mapping):
                return False
            local = record.get("local_sha256")
            redownloaded = record.get("redownload_sha256")
            if not isinstance(local, str) or not _SHA256_HEX_RX.match(local):
                return False
            if not isinstance(redownloaded, str) or local != redownloaded:
                return False
    return True


def load_recorded_release_verification(
    preset: GemmaModelPreset,
    evidence_dir: Path = DEFAULT_RELEASE_EVIDENCE_DIR,
    *,
    lyf_comparison_path: Path | None = None,
    expected_run_id: str | None = None,
) -> dict[str, bool]:
    """Derive the six Stage-6 verification booleans from recorded evidence.

    WR-01 (audit 2026-06-10): the booleans are computed from recorded
    OUTCOMES — exit codes, match counts, re-compared SHA256 pairs, the CI run
    conclusion, and the real Stage-5 ``lyf-comparison.json`` validated by the
    stage ledger — never accepted as caller-supplied ``True``. Missing or
    malformed evidence raises; present-but-failing evidence derives ``False``
    (and the stage ledger then rejects the manifest).

    ``expected_run_id`` (audit 2026-06-25 §Threat 5) closes the cross-run replay
    window: when supplied, every publisher-recorded evidence file must carry a
    matching ``run_id`` or the load fails closed (a missing binding on any file
    is rejected, not tolerated). ``None`` preserves the legacy unbound load.
    """
    from kleinpanic.stage_ledger import valid_lyf_comparison_ships_public

    evidence_dir = Path(evidence_dir)
    lyf_path = (
        Path(lyf_comparison_path)
        if lyf_comparison_path is not None
        else DEFAULT_STAGE5_LYF_COMPARISON_PATH
    )
    gitleaks_path = evidence_dir / RELEASE_EVIDENCE_RESULT_FILES["gitleaks_clean"]
    pii_path = evidence_dir / RELEASE_EVIDENCE_RESULT_FILES["pii_clean"]
    invariants_path = (
        evidence_dir / RELEASE_EVIDENCE_RESULT_FILES["release_invariants_green"]
    )
    redownload_path = (
        evidence_dir / RELEASE_EVIDENCE_RESULT_FILES["redownload_verified"]
    )
    ci_path = evidence_dir / RELEASE_EVIDENCE_RESULT_FILES["ci_green"]
    gitleaks = _load_evidence_object(gitleaks_path)
    pii = _load_evidence_object(pii_path)
    invariants = _load_evidence_object(invariants_path)
    redownload = _load_evidence_object(redownload_path)
    ci = _load_evidence_object(ci_path)
    # Replay guard: bind each publisher-recorded evidence file to the current run
    # before deriving any verdict, so a stale-but-consistent prior-run evidence
    # dir cannot be replayed against this release. The lyf-comparison is produced
    # by the stage-ledger surface (no run_id binding) and is intentionally not
    # asserted here — its freshness is covered by the strict ship predicate.
    for payload, source in (
        (gitleaks, gitleaks_path),
        (pii, pii_path),
        (invariants, invariants_path),
        (redownload, redownload_path),
        (ci, ci_path),
    ):
        _assert_evidence_run_id(payload, expected_run_id, source)
    lyf = _load_evidence_object(lyf_path)
    return {
        "gitleaks_clean": _derive_exit_code_check(gitleaks, "gitleaks_clean"),
        "pii_clean": _derive_pii_check(pii),
        "release_invariants_green": _derive_exit_code_check(
            invariants, "release_invariants_green"
        ),
        # H-1 (audit 2026-06-25): the public flip is a release boundary equal in
        # severity to the upload, so it derives stage5_beats_lyf_green from the
        # STRICT ship predicate (requires a MEASURED tool-cap verdict), matching
        # assert_stage5_shippable. The lenient _valid_lyf_comparison tolerated an
        # absent tool_capability block, letting a never-tool-measured model pass
        # the flip while it would fail the upload — the asymmetry this closes.
        "stage5_beats_lyf_green": valid_lyf_comparison_ships_public(dict(lyf)),
        "redownload_verified": _derive_redownload_check(redownload, preset),
        "ci_green": _derive_ci_check(ci),
    }


def build_release_manifest(
    preset: GemmaModelPreset,
    *,
    github_repo: str,
    github_release_url: str,
    collection_url: str,
    verification_evidence: Mapping[str, object],
    eos_stop_rate: float,
    evidence_dir: Path = DEFAULT_RELEASE_EVIDENCE_DIR,
    lyf_comparison_path: Path | None = None,
    expected_run_id: str | None = None,
    gitleaks_clean: bool | None = None,
    pii_clean: bool | None = None,
    release_invariants_green: bool | None = None,
    stage5_beats_lyf_green: bool | None = None,
    redownload_verified: bool | None = None,
    ci_green: bool | None = None,
) -> dict[str, Any]:
    """Build the Stage 6 manifest consumed by ``StageLedger``.

    H-03 (audit 2026-06-17): the six release-verification booleans stamped into
    the manifest are RE-DERIVED here from the recorded evidence files via
    :func:`load_recorded_release_verification` — any caller-passed
    ``gitleaks_clean=True`` etc. are IGNORED. A self-attested manifest can no
    longer launder a non-green release: if the derived evidence is not green on
    every check, this raises ``RuntimeError`` and no manifest is produced.
    Missing/malformed evidence raises (via the loader) rather than passing.

    ``expected_run_id`` (audit 2026-06-25 §Threat 5) is forwarded to the loader
    so a run-bound manifest build rejects replayed cross-run evidence; ``None``
    preserves the legacy unbound behaviour.
    """
    try:
        eos_rate = float(eos_stop_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("eos_stop_rate must be numeric") from exc
    if eos_rate < _MIN_RELEASE_EOS_STOP_RATE:
        raise ValueError(f"eos_stop_rate must be >= {_MIN_RELEASE_EOS_STOP_RATE:.2f}")

    derived = load_recorded_release_verification(
        preset,
        evidence_dir,
        lyf_comparison_path=lyf_comparison_path,
        expected_run_id=expected_run_id,
    )

    # H-03 (hardened): the six caller-supplied verification booleans are NOT
    # silently ignored — they are CROSS-CHECKED against the derived evidence
    # truth. A caller that attests a value CONTRADICTING the recorded evidence
    # (e.g. ci_green=True while CI evidence is red, or stage5_beats_lyf_green=
    # False while the comparison is green) is a paper-trail discrepancy and fails
    # closed. Truth still comes from the evidence files (a caller can never
    # launder a non-green release by attesting True); the attestation is now a
    # consistency assertion, not dead scaffolding.
    caller_attestations: dict[str, bool | None] = {
        "gitleaks_clean": gitleaks_clean,
        "pii_clean": pii_clean,
        "release_invariants_green": release_invariants_green,
        "stage5_beats_lyf_green": stage5_beats_lyf_green,
        "redownload_verified": redownload_verified,
        "ci_green": ci_green,
    }
    contradictions = sorted(
        f"{check}: caller={attested!r} derived={derived.get(check)!r}"
        for check, attested in caller_attestations.items()
        if attested is not None and bool(attested) != bool(derived.get(check))
    )
    if contradictions:
        raise RuntimeError(
            "refusing to build release manifest: caller-supplied verification "
            "booleans contradict the recorded evidence — "
            f"{'; '.join(contradictions)} (derived from {Path(evidence_dir)}); "
            "fix the evidence or drop the attestation, do not launder the manifest"
        )

    failing = sorted(check for check, green in derived.items() if green is not True)
    if failing:
        raise RuntimeError(
            "refusing to build release manifest: recorded evidence is not green "
            f"for {', '.join(failing)} (derived from {Path(evidence_dir)}); "
            "caller-supplied verification booleans are ignored — fix the "
            "evidence, not the manifest"
        )

    repos: dict[RepoKind, dict[str, object]] = {}
    for repo_kind in ("bf16", "nvfp4"):
        repo_id = _repo_id(preset, repo_kind)
        repos[repo_kind] = {
            "repo_id": repo_id,
            "url": _repo_url(preset, repo_kind),
            "private": False,
        }

    return {
        "published": True,
        "github": {
            "public": True,
            "tag": _GITHUB_RELEASE_TAG,
            "repo": _require_exact_release_string(
                github_repo,
                "github_repo",
                _GITHUB_REPO,
            ),
            "release_url": _require_exact_release_string(
                github_release_url,
                "github_release_url",
                _GITHUB_RELEASE_URL,
            ),
        },
        "hf": {
            "collection": _COLLECTION_TITLE,
            "collection_url": _require_release_prefix(
                collection_url,
                "collection_url",
                _COLLECTION_URL_PREFIX,
            ),
            "repos": repos,
        },
        "verification": {
            "gitleaks_clean": derived["gitleaks_clean"],
            "pii_clean": derived["pii_clean"],
            "release_invariants_green": derived["release_invariants_green"],
            "stage5_beats_lyf_green": derived["stage5_beats_lyf_green"],
            "redownload_verified": derived["redownload_verified"],
            "ci_green": derived["ci_green"],
            "eos_stop_rate": eos_rate,
            "evidence": _require_release_evidence(verification_evidence),
        },
    }


def write_release_manifest(path: Path, manifest: Mapping[str, Any]) -> Path:
    """Persist the Stage 6 manifest at the ledger's release artifact path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target
