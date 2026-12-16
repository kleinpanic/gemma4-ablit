import io

from kleinpanic import app
from kleinpanic import brev_bf16 as job


def test_menu_previews_and_quits_without_renting(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "OUTPUT", tmp_path)
    monkeypatch.setattr(job, "_start", lambda *a, **k: 1 / 0)
    answers = iter(["9", "1", "full", "m", "q"])
    out = io.StringIO()
    assert app.main(["--dry-run"], read=lambda _: next(answers), output=out) == 0
    text = out.getvalue()
    assert "Choose a listed model." in text
    assert "Preview: full · gemma-4-E2B-it · no rental" in text
