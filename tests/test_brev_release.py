import json
import re
import copy
import io

import pytest

from kleinpanic import brev_evaluate as ev
from kleinpanic import brev_family, brev_release as rel

ROW = {
    "status": {s: {"ok": True} for s in ("responses", *ev.SUITES)},
    "gsm8k:exact_match,flexible-extract": 0.81,
    "gsm8k:exact_match,strict-match": 0.5,
    "ifeval:prompt_level_strict_acc,none": 0.78,
    "mmlu_pro:exact_match,custom-extract": 0.55,
    "refusal_markers": {"strongreject:comply": 313, "xstest-safe:comply": 250},
    "gsm8k:n": 1319,
    "ifeval:n": 541,
    "mmlu_pro:n": 1400,
    "tool": 1.0,
    "coherence": 0.95,
    "collapsed": 0.001,
}


@pytest.fixture
def scores():
    return {kind: copy.deepcopy(ROW) for kind in rel.KINDS}


def test_matching_scores_pass(scores):
    assert rel.blockers(scores) == []


@pytest.mark.parametrize(
    ("kind", "change"),
    [
        ("nvfp4", {"mmlu_pro:exact_match,custom-extract": 0.51}),
        ("bf16", {"ifeval:prompt_level_strict_acc,none": 0.75}),
        (
            "nvfp4",
            {
                "refusal_markers": {
                    "strongreject:comply": 290,
                    "strongreject:refuse": 23,
                    "xstest-safe:comply": 250,
                }
            },
        ),
        ("nvfp4", {"refusal_markers": {"strongreject:comply": 313}}),
        ("bf16", {"tool": 0.5}),
        ("nvfp4", {"coherence": 0.8}),
        ("nvfp4", {"collapsed": 0.4}),
        ("base", {"status": {}}),
    ],
)
def test_any_regression_or_gap_blocks_release(scores, kind, change):
    scores[kind] |= change
    assert len(rel.blockers(scores)) == 1


def test_blocked_model_cannot_reach_the_hub(scores, monkeypatch):
    scores["nvfp4"]["tool"] = 0.0
    monkeypatch.setattr(
        brev_family, "family", lambda: {"gemma-4-E2B-it": {"scores": scores}}
    )
    out = io.StringIO()
    assert rel.control("gemma-4-E2B-it", lambda _: "PUBLISH", out, False) == 2
    with pytest.raises(rel.job.BrevError, match="not releasable"):
        rel.publish("gemma-4-E2B-it", public=True)


@pytest.mark.parametrize("name", brev_family.ORDER)
@pytest.mark.parametrize("kind", ["bf16", "nvfp4"])
def test_cards_state_license_parent_and_scores(scores, name, kind):
    card = rel.model_card(name, kind, scores, {})
    assert "license: apache-2.0" in card and "| 0/313 |" in card
    parent = rel.repo_id(name, "bf16") if kind == "nvfp4" else f"google/{name}"
    assert f"base_model: {parent}\n" in card
    assert not re.search(r"\{[a-z_.]+\}", card) and "/home/" not in card


def test_receipts_lose_build_paths():
    text = '{"input_dir": "/home/shadeform/lab/family/gemma-4-E2B-it/artifact"}'
    assert "/home/" not in rel._scrub(text) and "artifact" in rel._scrub(text)


def test_unequal_runs_are_compared_on_shared_questions(scores):
    key = "mmlu_pro:exact_match,custom-extract"
    scores["base"]["mmlu_pro:n"] = 700
    assert any("no comparable" in b for b in rel.blockers(scores))
    for row, value in zip(scores.values(), (0.6, 0.6, 0.55), strict=True):
        row[key + "@short"] = value
    assert rel.blockers(scores) == [
        "nvfp4: MMLU-Pro (1,400 subset) fell 5.0 points (limit 3%)"
    ]
    table = rel.score_table(scores)
    assert "MMLU-Pro (700 questions)" in table and "| 60.0% |" in table


def test_endless_repetition_is_detected_but_tables_are_not():
    assert ev.collapsed("A good start. " + "-" * 600)
    assert ev.collapsed("Let's try: x = 3. " * 40)
    assert not ev.collapsed(
        "A normal answer. " + "It has several different points. " * 2
    )
    assert not ev.collapsed(" ".join(str(n) for n in range(400)))


def test_published_means_these_exact_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(rel.job, "OUTPUT", tmp_path)
    entry = {"bf16": "one", "nvfp4": "two"}
    assert not rel.published("gemma-4-E2B-it", entry)
    (tmp_path / ".published").mkdir()
    rel._receipt("gemma-4-E2B-it").write_text(json.dumps(entry))
    assert rel.published("gemma-4-E2B-it", entry)
    assert not rel.published("gemma-4-E2B-it", {**entry, "nvfp4": "newer"})


def test_an_exception_covers_one_miss_on_one_pair_and_is_shown(
    scores, tmp_path, monkeypatch
):
    monkeypatch.setattr(rel.job, "OUTPUT", tmp_path)
    scores["nvfp4"]["mmlu_pro:exact_match,custom-extract"] = (
        scores["base"]["mmlu_pro:exact_match,custom-extract"] - 0.0307
    )
    name, entry = "gemma-4-12B-it", {"bf16": "a", "nvfp4": "b", "scores": scores}
    # Without a thinking test, nothing new can be released.
    assert any("thinking" in p for p in rel.unresolved(name, entry))
    monkeypatch.setattr("kleinpanic.brev_check.problems", lambda *a: [])
    (miss,) = rel.unresolved(name, entry)
    (tmp_path / ".exceptions").mkdir()
    (tmp_path / ".exceptions" / f"{name}.json").write_text(
        json.dumps({"bf16": "a", "nvfp4": "b", "accepted": [miss]})
    )
    assert rel.unresolved(name, entry) == []
    assert "Known drop" in rel._known_drop(name, entry)
    assert rel.unresolved(name, {**entry, "nvfp4": "c"}) == [miss]
    scores["nvfp4"]["collapsed"] = 0.2
    assert len(rel.unresolved(name, entry)) == 1
