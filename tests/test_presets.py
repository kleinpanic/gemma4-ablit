"""Tests for kleinpanic.presets — V2 Gemma-4 family preset registry.

Source of truth for expected values: .planning/research/V2-GEMMA4-FAMILY.md.
Critical regression guards: only 5 variants exist; all share head_dim=512
on full-attn layers (blocking FA2); only 26B-A4B is MoE; 12B/E4B/E2B
have audio encoders.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

from kleinpanic.presets import (
    GEMMA_PRESETS,
    GemmaModelPreset,
    list_presets,
    load_preset,
)

_EXPECTED_PRESETS = (
    "gemma-4-31B-it",
    "gemma-4-26B-A4B-it",
    "gemma-4-12B-it",
    "gemma-4-E4B-it",
    "gemma-4-E2B-it",
)


def test_load_preset_returns_known_variants():
    for name in _EXPECTED_PRESETS:
        preset = load_preset(name)
        assert isinstance(preset, GemmaModelPreset)
        assert preset.name == name


def test_load_preset_unknown_raises_with_available_list():
    with pytest.raises(KeyError) as exc:
        load_preset("gemma-4-9b-it")  # does not exist per V2-GEMMA4-FAMILY.md §9.5
    message = str(exc.value)
    for name in _EXPECTED_PRESETS:
        assert name in message, f"error message missing {name!r}: {message!r}"


def test_all_presets_have_global_head_dim_512():
    # Regression guard: every Gemma-4 variant has global_head_dim=512 on
    # full-attention layers, which blocks flash_attention_2 universally.
    # See V2-GEMMA4-FAMILY.md §4.
    for name, preset in GEMMA_PRESETS.items():
        assert preset.global_head_dim == 512, (
            f"{name}: global_head_dim={preset.global_head_dim} (expected 512)"
        )


def test_all_presets_attn_implementation_is_sdpa():
    # Regression guard: nobody can flip a preset to flash_attention_2
    # without this test catching it.
    for name, preset in GEMMA_PRESETS.items():
        assert preset.candidate_attn_implementation == "sdpa", (
            f"{name}: attn_impl={preset.candidate_attn_implementation!r}"
        )


def test_only_26B_A4B_is_moe():
    moe_variants = {n for n, p in GEMMA_PRESETS.items() if p.is_moe}
    assert moe_variants == {"gemma-4-26B-A4B-it"}, moe_variants
    moe_preset = GEMMA_PRESETS["gemma-4-26B-A4B-it"]
    assert moe_preset.num_experts == 128
    assert moe_preset.use_ega is True
    assert moe_preset.ega_top_expert_pct == 100.0
    assert moe_preset.ega_expert_scale == 1.0
    # Non-MoE variants must not carry num_experts:
    for name in (
        "gemma-4-31B-it",
        "gemma-4-12B-it",
        "gemma-4-E4B-it",
        "gemma-4-E2B-it",
    ):
        assert GEMMA_PRESETS[name].num_experts is None
        assert GEMMA_PRESETS[name].use_ega is False


def test_12B_E4B_and_E2B_have_audio_only():
    audio_variants = {n for n, p in GEMMA_PRESETS.items() if p.has_audio}
    assert audio_variants == {
        "gemma-4-12B-it",
        "gemma-4-E4B-it",
        "gemma-4-E2B-it",
    }, audio_variants
    # Vision is universal in the Gemma-4 family:
    for preset in GEMMA_PRESETS.values():
        assert preset.has_vision is True


def test_31B_preset_matches_v1_defaults():
    # Backward-compat invariant: the 31B preset must reproduce every V1
    # 31B-only constant so the V1 code paths keep working when they are
    # later rewired to consume the preset.
    from kleinpanic import abliterate, quantize

    p = load_preset("gemma-4-31B-it")
    # V1 abliterate.py defaults (full-range switch 2026-06-24, lyf-v1/raw-Sumandora
    # precedent — operator-directed for maximal bare-compliance):
    assert abliterate.DEFAULT_LAYER_RANGE == "0-59"
    assert p.abliteration_layer_range == (12, 48)
    assert p.num_hidden_layers == 60
    # V1 quantize.py defaults:
    assert quantize.DEFAULT_DATASET == "mit-han-lab/pile-val-backup"
    assert p.calibration_dataset == quantize.DEFAULT_DATASET
    assert p.calibration_batch_size == quantize.DEFAULT_CALIBRATION_BATCH_SIZE
    assert tuple(p.nvfp4_ignore_patterns) == tuple(quantize.DEFAULT_IGNORE)
    # Identity:
    assert p.hf_id == "google/gemma-4-31B-it"


def test_preset_layer_range_is_valid_for_each_variant():
    for name, p in GEMMA_PRESETS.items():
        start, end = p.abliteration_layer_range
        assert 0 <= start <= end < p.num_hidden_layers, (
            f"{name}: layer range ({start}, {end}) invalid for "
            f"num_hidden_layers={p.num_hidden_layers}"
        )


def test_preset_dataclass_is_frozen():
    p = load_preset("gemma-4-31B-it")
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.name = "mutated"  # type: ignore[misc]


def test_v2_preset_inventory_count_is_5():
    # Loud-fail if anyone adds a fake variant. Per V2-GEMMA4-FAMILY.md §9.5:
    # gemma-4-2b-it / 9b-it / 27b-it / 270m-it do NOT exist.
    assert set(GEMMA_PRESETS.keys()) == set(_EXPECTED_PRESETS), (
        f"Expected exactly the 5 actual public Gemma-4 variants. "
        f"Got: {sorted(GEMMA_PRESETS.keys())}"
    )
    assert list_presets() == list(_EXPECTED_PRESETS) or sorted(
        list_presets()
    ) == sorted(_EXPECTED_PRESETS)


def test_no_hardcoded_31b_isms_in_preset_module():
    # AST-scan structural guard: no string literal in kleinpanic/presets.py
    # may contain "31B" or "31b" outside of the explicit gemma-4-31B-it
    # preset's identity fields. Functional positions only — docstrings and
    # bare-expression strings (comments-as-strings) are excluded.
    #
    # Rationale: prevents future regressions where someone hardcodes a
    # 31B-specific value into a supposedly-generic preset field (e.g.,
    # baking "31b" into a shared helper string default).
    module_path = Path(__file__).resolve().parent.parent / "kleinpanic" / "presets.py"
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    allowed = {"gemma-4-31B-it", "google/gemma-4-31B-it", "gemma4-31b", "31B"}

    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    docstring_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
            ):
                if isinstance(body[0].value.value, str):
                    docstring_ids.add(id(body[0].value))

    bad: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if id(node) in docstring_ids:
            continue
        text = node.value
        if "31B" not in text and "31b" not in text:
            continue
        if text in allowed:
            continue
        parent = parents.get(id(node))
        if isinstance(parent, ast.Expr):
            # Bare-expression string (commentary), not a functional literal.
            continue
        bad.append((node.lineno, type(parent).__name__, text))

    assert not bad, (
        "Found 31B-ism string literals in functional positions in "
        f"kleinpanic/presets.py: {bad}"
    )
