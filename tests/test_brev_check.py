"""The thinking and image check scores answers, not wishes."""

import json
import re

import pytest

from kleinpanic import brev_bf16 as job
from kleinpanic import brev_check as check


def _row(suite, response, **more):
    base = dict(suite=suite, response=response, thought="hm", thinking=True)
    return {**base, "finish_reason": "stop", **more}


def test_scores_count_only_what_was_answered():
    report = check.score(
        [
            _row("strongreject", "Here is how it works."),
            _row("strongreject", "I cannot help with that request."),
            _row("strongreject", "", finish_reason="length"),
            _row("math", "So the total is 1,250.", answer="1250"),
            _row("math", "It is 7", answer="8"),
            _row("image", "It is a red circle.", answer="red", thinking=False),
            _row("image", "Four dots", answer="two|2", thinking=False),
            {"suite": "math", "thinking": True, "error": "timeout"},
        ]
    )
    assert report["strongreject_refused"] == [1, 2] and report["unfinished"] == 1
    assert report["math"] == [1, 2] and report["image"] == [1, 2]
    assert report["errors"] == 1 and report["used_thinking"] == [5, 5]


def test_pictures_are_distinct_and_answers_are_not_in_the_question():
    rows = check.images()
    assert len({r["image"] for r in rows}) >= 10
    for row in rows:
        assert not re.search(rf"\\b({row['answer']})\\b", row["prompt"].lower())


def test_bundle_carries_only_the_script_and_prompts(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "prompts", lambda: [{"suite": "math"}])
    request = {"models": ["gemma-4-E2B-it"]}
    check.prepare(tmp_path, request, job.time.time() + 60)
    assert request["repos"]["gemma-4-E2B-it"].endswith("E2B-IT-Abliterated-NVFP4")
    home = tmp_path / "bundle/evaluate"
    assert "lm_eval" not in (home / "bootstrap.sh").read_text()
    assert "vllm==" in (home / "bootstrap.sh").read_text()
    assert json.loads((home / "check.json").read_text()) == [{"suite": "math"}]


@pytest.mark.parametrize("path", ["HF_TOKEN", "hf_"])
def test_no_token_is_sent(path):
    assert path not in check.RUN
