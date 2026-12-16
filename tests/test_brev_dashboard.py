import io
import json

import pytest

from kleinpanic import brev_control as control


@pytest.fixture
def rental(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nonce = "a" * 20
    d = control.job.RUNS / nonce
    d.mkdir(parents=True)
    data = dict(
        nonce=nonce,
        name="bf16-" + nonce,
        preset="gemma-4-12B-it",
        action="bf16",
        id="worker1",
        org="org",
        baseline=[],
        start=100,
        delete_at=9000,
        rate="1.716",
        cap="6.864",
    )
    (d / "journal.json").write_text(json.dumps(data))
    return d


def test_family_snapshot_tracks_transfer_and_cost(rental, monkeypatch):
    from kleinpanic import brev_dashboard as dash

    root = control.job.OUTPUT / ".partial-worker1" / "artifact"
    root.mkdir(parents=True)
    with (root / "a.safetensors").open("wb") as f:
        f.truncate(1024**3)
    monkeypatch.setattr(control.job, "_list", lambda *_: pytest.fail("provider call"))
    view = dash.snapshot(3701, live=False, history=False)
    for label in ("12B", "worker1", "1.00 GiB", "$1.716/h", "$3.432", "transfer"):
        assert label in view
    data = json.loads((rental / "journal.json").read_text())
    data.update(absent_at=3700, disarmed=True, estimated_usd="1.716")
    (rental / "journal.json").write_text(json.dumps(data))
    assert "worker1" not in dash.snapshot(3701, live=False, history=False)
    assert "closed" in dash.snapshot(3701, live=False, history=True)
    assert "AT LIMIT" in dash.snapshot(
        3701, live=False, history=False, budget=1, since=200
    )
    assert "below limit" in dash.snapshot(
        3701, live=False, history=False, budget=1, since=3701
    )


def test_monitor_never_contacts_mismatched_worker(rental, monkeypatch):
    from kleinpanic import brev_dashboard as dash

    (rental / "known_hosts").touch()
    monkeypatch.setattr(
        control.job,
        "_list",
        lambda *_: {"worker1": ("other", control.job.TYPE, "RUNNING")},
    )
    monkeypatch.setattr(control.job, "_ssh_alias", lambda *_: pytest.fail("SSH"))
    assert "mismatch" in dash.snapshot(3701, live=True, history=False)


def test_monitor_controls_in_tui(rental, monkeypatch):
    monkeypatch.setattr(control.job, "_list", lambda *_: pytest.fail("provider call"))
    answers = iter(["monitor", "interval 0", "interval 15", "history", "budget 9", "q"])
    out = io.StringIO()
    assert (
        control.run_control(
            "gemma-4-E2B-it",
            input_func=lambda _: next(answers),
            output=out,
            dry_run=False,
        )
        == 0
    )
    text = out.getvalue()
    for value in ("worker1", "Invalid", "15s", "$9.00", "history on"):
        assert value in text


def test_billing_uses_active_org_and_integer_cents(tmp_path, monkeypatch):
    from kleinpanic import brev_dashboard as dash
    import http.client

    home = tmp_path / ".brev"
    home.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    (home / "active_org.json").write_text('{"id":"org-test"}')
    (home / "credentials.json").write_text(
        '{"api_key_org_id":"org-test","api_key":"dummy"}'
    )
    calls = []
    closed = []

    class Connection:
        status = 202
        cents = 742

        def __init__(self, host, timeout):
            assert host == "brevapi.us-west-2-prod.control-plane.brev.dev"
            assert 0 < timeout <= 10

        def request(self, method, path, headers):
            assert headers["Authorization"] == "Bearer dummy"
            calls.append((method, path))

        def getresponse(self):
            return self

        def read(self, limit):
            assert 0 < limit <= 262144
            return json.dumps(
                {"credit_details": {"remaining_credits": self.cents}}
            ).encode()

        def close(self):
            closed.append(self.status)

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)
    assert "$7.42" in dash.billing_line()
    assert calls == [("GET", "/api/organizations/org-test/billingprofile")]
    Connection.cents = True
    assert "unavailable" in dash.billing_line()
    Connection.status = 401
    assert "unavailable" in dash.billing_line()
    (home / "active_org.json").write_text('{"id":"org-other"}')
    assert "unavailable" in dash.billing_line()
    assert len(calls) == 3
    assert closed == [202, 202, 401]
