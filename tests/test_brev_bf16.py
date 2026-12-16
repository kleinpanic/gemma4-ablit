"""Offline PATH-level replay. No actual Brev, SSH or service manager."""

import hashlib
import json
import shutil
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

from kleinpanic import brev_bf16 as job

CONSENT = ["--execute", "--accept-cost-and-cleanup"]
RUN = ["run", *CONSENT, "--confirmed-all-in", "1.716"]
TYPE = "massedcompute_A100_sxm4_80G"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        job,
        "CALIBRATION_SHA256",
        hashlib.sha256(b'{"prompt":"x"}\n' * 27745).hexdigest(),
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    Path(".brev").mkdir()
    for directory in ("bin", "remote/artifact", "scripts", "kleinpanic", ".venv/bin"):
        Path(directory).mkdir(parents=True)
    Path(".venv/bin/python").symlink_to(sys.executable)
    Path("scripts/materialize_phase02_calibration.py").write_text(
        """import pathlib,sys
d=pathlib.Path(sys.argv[-1])
d.mkdir(parents=True)
(d/'calibration.jsonl').write_text('{"prompt":"x"}\\n'*27745)
(d/'calibration-summary.json').write_text('{"deduplicated_row_count":27745}')
"""
    )
    for name in (
        "kleinpanic/abliterate.py",
        "scripts/brev_bf16_remote.sh",
        "scripts/verify_phase02_artifact.py",
        "scripts/verify_gemma4_bf16_snapshot.py",
        "kleinpanic/stage0_base_provenance.json",
        "requirements.txt",
    ):
        Path(name).write_text("dirty")
    Path("scripts/verify_phase02_artifact.py").write_text(
        """import pathlib,sys
assert not pathlib.Path("../../../owned").exists()
args = sys.argv
report = pathlib.Path(args[args.index("--write-report")+1])
report.write_text('{"ok":true}')
sys.exit(int(pathlib.Path("../../../invalid-evidence").exists()))
"""
    )
    Path("kleinpanic/.env").write_text("secret")
    Path("catalog").write_text(
        json.dumps(
            [
                dict(
                    type=TYPE,
                    provider="massedcompute",
                    gpu_name="A100",
                    gpu_count=1,
                    vram_per_gpu_gb=80,
                    total_vram_gb=80,
                    ram_gb=100,
                    disk_min_gb=625,
                    disk_max_gb=625,
                    price_per_hour=1.716,
                )
            ]
        )
    )
    for name in ("run.log", "download.log", "weights.sha256", "result"):
        Path("remote", name).write_text("complete\n")
    Path("remote/run.log").write_text("exit_status=0\n")
    Path("remote/kernel.log").write_text("journal evidence\n")
    Path("remote/earlyoom.log").touch()
    for filename in (
        "run.json",
        "snapshot.json",
        "calibration-summary.json",
        "oom.json",
    ):
        Path("remote", filename).write_text('{"ok":true}')
    Path("remote/smoke.json").write_text('{"generation_checks_passed":2}')
    artifact = Path("remote/artifact")
    shards = {str(n): f"model-{n:05}-of-00002.safetensors" for n in (1, 2)}
    for name in shards.values():
        (artifact / name).write_bytes(b"weights")
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    ):
        (artifact / name).write_text("{}")
    (artifact / "provenance.json").write_text('{"version":1}')
    (artifact / ".kleinpanic-abliteration-output").write_text(
        "owned by kleinpanic abliteration output\n"
    )
    (artifact / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": shards})
    )
    Path("remote/artifact.sha256").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in artifact.iterdir()
        )
    )
    fake = r"""#!/bin/bash
set -eu
cmd=${0##*/}
echo "$cmd $*" >> calls
case "$cmd $1" in
 "brev org") echo ' * Example org o1';;
 "brev search") if [[ -f drift && -f armed ]]; then /bin/sed 's/1.716/1.717/g' catalog; else /bin/cat catalog; fi;;
 "brev create") echo "$2" > name; touch owned; if [[ -f timeout ]]; then exit 124; fi;;
 "brev ls")
   if [[ -f bad ]]; then echo '{}'
   elif [[ -f owned && -f delay ]]; then /bin/rm delay; echo '{"workspaces":null}'
   elif [[ -f owned ]]; then
     id=w1; if [[ -f stale && -f launched ]]; then id=w2; fi
     printf '{"workspaces":[{"id":"%s","name":"%s","status":"RUNNING","instance_type":"massedcompute_A100_sxm4_80G"}]}\n' "$id" "$(/bin/cat name)"
   else echo '{"workspaces":null}'; fi;;
 "brev delete") [[ $2 = w1 && ! -f stuck ]]; /bin/rm owned;;
 "brev refresh") echo "Host $(/bin/cat name)" > .brev/ssh_config;;
 "systemd-run "*) touch armed;;
 "loginctl "*) echo yes;;
 "systemctl "*) [[ ! -f timerfail ]]; echo active;;
 "ssh "*)
   if [[ -f sshdelay ]]; then /bin/rm sshdelay; exit 255; fi
   if [[ -f sshdown ]]; then exit 255; fi
   if [[ ${!#} = find* ]]; then exit 0; fi
   if [[ ${!#} = *nohup* ]]; then touch launched; fi; echo complete;;
 "rsync "*)
   dest=${!#}
   if [[ $dest = *:lab/artifact/ || $dest = *:lab/delta/ ]]; then /bin/cp uploaded/artifact.sha256 remote/; exit; fi
   if [[ $dest = *:lab/ ]]; then /bin/cp -r "${@: -2:1}" uploaded; exit; fi
   for arg; do
     if [[ $arg = *:lab/* ]]; then
       src=${arg#*:lab/}
       if [[ $src = artifact/ ]]; then
         [[ ! -f exhaust ]]; /bin/cp -r remote/artifact/. "$dest"
       else /bin/cp "remote/$src" "$dest"; fi
     fi
   done;;
 *) exit 99;;
esac
"""
    for tool in ("brev", "loginctl", "systemd-run", "systemctl", "ssh", "rsync"):
        script = Path("bin", tool)
        script.write_text(fake)
        script.chmod(0o700)
    Path("bin/touch").symlink_to("/bin/touch")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(10**12, 0, 10**12)
    )
    clock = [1800000000.0]
    # Leave subprocess.wait's real backoff alone; its sleeps are not billed time.
    from kleinpanic import brev_control

    fake_time = SimpleNamespace(
        time=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    monkeypatch.setattr(job, "time", fake_time)
    monkeypatch.setattr(brev_control, "time", fake_time)
    return clock


def calls():
    return Path("calls").read_text()


@pytest.mark.parametrize("available", [True, False])
def test_ssh_readiness_before_mutation(lab, available):
    Path("sshdelay" if available else "sshdown").touch()
    assert (job.main(RUN) == 0) == available
    log = calls()
    assert (
        2
        <= sum(
            line.startswith("ssh ") and line.endswith(" true")
            for line in log.splitlines()
        )
        <= 12
    )
    assert log.count("mkdir ~/lab") == int(available)
    assert log.count("nohup bash") == int(available)
    assert log.count("brev delete w1") == 1


def test_preview(lab):
    assert job.main([]) == job.main(["--dry-run"]) == 0
    assert not Path("calls").exists()


def test_same_count_calibration_drift_before_spend(lab):
    materializer = Path("scripts/materialize_phase02_calibration.py")
    materializer.write_text(materializer.read_text().replace('"x"', '"y"'))
    assert job.main(RUN) != 0
    assert "brev create" not in calls()


def test_lifecycle(lab):
    assert job.main(RUN) == 0
    log = calls()
    offsets = [
        log.index(x)
        for x in (
            "systemd-run ",
            "is-active",
            "brev create",
            "nohup",
            ":lab/result",
            ":lab/artifact/",
            "brev delete w1",
            " stop ",
        )
    ]
    assert offsets == sorted(offsets)
    assert "brev ls" in log[offsets[-2] : offsets[-1]]
    assert Path("output/brev/w1/verified-at").exists()
    assert Path("output/brev/w1/verification.json").exists()
    assert Path("output/brev/w1/kernel.log").read_text() == "journal evidence\n"
    assert Path("output/brev/w1/earlyoom.log").is_file()
    assert not Path("uploaded/kleinpanic/.env").exists()
    assert Path("uploaded/scripts/verify_gemma4_bf16_snapshot.py").is_file()
    assert Path("uploaded/kleinpanic/stage0_base_provenance.json").is_file()
    assert len(Path("uploaded/calibration.sha256").read_text().splitlines()) == 2


def test_evidence_failure_retains_recovered_files_after_cleanup(lab):
    Path("invalid-evidence").touch()
    assert job.main(RUN) != 0
    assert not Path("owned").exists()
    assert Path("output/brev/w1/verified-at").exists()


def test_single_shard_recovery_requires_matching_preset(lab):
    root = Path("remote/artifact")
    for path in root.glob("model*"):
        path.unlink()
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "provenance.json").write_text('{"preset":{"name":"gemma-4-E2B-it"}}')
    Path("remote/artifact.sha256").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in root.iterdir()
        )
    )
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.iterdir()
        if p.name not in {"provenance.json", ".kleinpanic-abliteration-output"}
    }
    request = dict(preset="gemma-4-E4B-it", source_hashes=hashes)
    with pytest.raises(job.BrevError):
        job._verify(Path("remote"), lab[0] + 90, request)
    request["preset"] = "gemma-4-E2B-it"
    job._verify(Path("remote"), lab[0] + 90, request)
    request["revision"] = "c" * 40
    with pytest.raises(job.BrevError, match="source identity"):
        job._verify(Path("remote"), lab[0] + 90, request)


@pytest.mark.parametrize("mode", ["smoke", "delta"])
def test_cloud_smoke_transfers_existing_checkpoint_and_recovers_only_receipts(
    lab, monkeypatch, mode
):
    from kleinpanic.brev_control import run_control

    root = Path("output/brev/prior")
    shutil.copytree("remote", root)
    cfg = root / "artifact/config.json"
    cfg.write_text('{"text_config":{"hidden_size":5376,"num_hidden_layers":60}}')
    manifest = root / "artifact.sha256"
    manifest.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in (root / "artifact").iterdir()
        )
    )
    nonce = "12" * 10
    if mode == "delta":
        from kleinpanic import brev_delta, brev_source

        def source(name, bundle):
            assert not Path("owned").exists()
            data = {
                "repo_id": "google/" + name,
                "revision": "c" * 40,
                "hashes": {f.name: "0" * 64 for f in (root / "artifact").iterdir()},
            }
            (bundle / "source.json").write_text(json.dumps(data))
            return data

        def prepare(path, url, patch):
            assert not Path("owned").exists()
            assert url.endswith("c" * 40 + "/" + path.name)
            (patch / (path.name + ".header")).write_bytes(b"header")

        monkeypatch.setattr(brev_source, "prepare_source", source)
        monkeypatch.setattr(brev_delta, "prepare_shard", prepare)
    answers = iter([mode, "prior", nonce, "3", "RENT AND DELETE bf16-" + nonce])
    assert (
        run_control(
            "gemma-4-31B-it",
            input_func=lambda _: next(answers),
            output=sys.stdout,
            dry_run=False,
        )
        == 0
    )
    assert Path("output/brev/w1/smoke.json").exists()
    assert not Path("output/brev/w1/artifact").exists()
    assert not Path("owned").exists()
    assert "brev create bf16-" + nonce in calls()
    assert "brev delete w1" in calls()
    assert root.joinpath("artifact/config.json").is_file()
    if mode == "delta":
        assert ":lab/delta/" in calls() and ":lab/artifact/" not in calls()
        assert Path("uploaded/source.json").is_file()
        assert not list((job.RUNS / nonce / "delta").glob("*.safetensors"))
        assert (
            json.loads(Path("output/brev/w1/checkpoint.json").read_text())["revision"]
            == "c" * 40
        )


@pytest.mark.parametrize("flag", ["bad", "timerfail", "price", "unknown", "drift"])
def test_block_before_create(lab, flag):
    Path(flag).touch()
    if flag == "price":
        Path("catalog").write_text(
            Path("catalog").read_text().replace("1.716", "1.717")
        )
    assert job.main(RUN[:-2] if flag == "unknown" else RUN) != 0
    assert "brev create" not in calls()


@pytest.mark.parametrize(
    "flag",
    [
        "exhaust",
        "corrupt",
        "traversal",
        "stale",
        "timeout",
        "failed",
        "exit",
        "duplicate",
        "unlisted",
        "smoke",
        "oom",
    ],
)
def test_failure(lab, flag):
    Path(flag).touch()
    if flag == "corrupt":
        Path("remote/artifact/provenance.json").write_text("{}")
    if flag == "traversal":
        with Path("remote/artifact.sha256").open("a") as f:
            f.write("a" * 64 + "  ../result\n")
    if flag == "failed":
        Path("remote/result").write_text("failed\n")
    if flag == "exit":
        Path("remote/run.log").write_text("exit_status=1\n")
    if flag == "duplicate":
        p = Path("remote/artifact.sha256")
        p.write_text(p.read_text() * 2)
    if flag == "unlisted":
        Path("remote/artifact/extra").touch()
    if flag in ("smoke", "oom"):
        Path("remote", flag + ".json").write_text('{"ok":false}')
    assert job.main(RUN) != 0
    assert not Path("output/brev/w1").exists()
    if flag == "failed":
        assert Path("output/brev/.partial-w1/kernel.log").is_file()
        assert ":lab/artifact/" not in calls()
    if flag == "stale":
        assert "brev delete" not in calls() and " stop " not in calls()
    else:
        assert "brev delete w1" in calls()
    if flag == "exhaust":
        assert calls().count(":lab/artifact/") == 18


def test_retry_cleanup_and_expired_recovery(lab):
    Path("stuck").touch()
    assert job.main(RUN) != 0
    assert " stop " not in calls()
    nonce = Path("name").read_text().strip().removeprefix("bf16-")
    lab[0] += 86400
    Path("stuck").unlink()
    assert job.main(["recover", nonce, *CONSENT]) != 0
    assert " stop " in calls()
    assert job.main(["cleanup", nonce, *CONSENT]) == 0
    assert calls().count("brev create") == 1


def test_resume_after_crash_before_binding(lab):
    nonce = "ab" * 10
    directory = Path("output/brev/.runs", nonce)
    directory.mkdir(parents=True, mode=0o700)
    start = lab[0] - 60
    (directory / "journal.json").write_text(
        json.dumps(
            dict(
                name="bf16-" + nonce,
                nonce=nonce,
                org="o1",
                baseline=["unrelated"],
                start=start,
                create_at=start + 10,
                rate="1.716",
                deadline=start + 18000,
                delete_at=start + 17100,
                work_end=start + 11700,
            )
        )
    )
    Path("name").write_text("bf16-" + nonce)
    Path("owned").touch()
    Path("delay").touch()
    assert job.main(["recover", nonce, *CONSENT]) == 0
    data = json.loads((directory / "journal.json").read_text())
    assert data["id"] == "w1" and data["deadline"] == start + 18000
    assert data["disarmed"] and data["estimated_usd"] == "1.716"
    assert "brev create" not in calls() and "nohup" not in calls()


def test_never_bind_a_baseline_id(lab):
    Path("owned").touch()
    Path("name").write_text("other")
    assert job.main(RUN) != 0
    assert "brev create" in calls() and "brev delete" not in calls()


def test_missing_consent_blocks_before_cloud(lab):
    assert job.main(["run", "--execute"]) != 0
    assert not Path("calls").exists()


def test_large_files_arrive_over_parallel_streams_and_resume(tmp_path, monkeypatch):
    content = bytes(range(256)) * 41
    (tmp_path / "lab/nvfp4").mkdir(parents=True)
    (tmp_path / "lab/nvfp4/model.safetensors").write_bytes(content)
    remote = tmp_path / "remote-shell"
    # The first request for each chunk is cut short, like a dropped connection.
    remote.write_text(
        f"""#!/bin/bash
export HOME={tmp_path}
key=$HOME/seen-$(echo "$2" | tr -dc 0-9)
if [[ $2 = tail* && ! -e $key ]]; then touch "$key"; eval "$2" | head -c 5; exit; fi
eval "$2"
"""
    )
    remote.chmod(0o700)
    monkeypatch.setattr(job, "CHUNK", 1000)
    monkeypatch.setattr(job, "_transport", lambda *_: ([str(remote)], "alias"))
    monkeypatch.setattr(
        job,
        "_poll",
        lambda _d, _e, command: job._run([str(remote), "alias", command], 10),
    )
    monkeypatch.setattr(job, "_wait", lambda *_: None)
    synced = []
    monkeypatch.setattr(job, "_transfer", lambda *a: synced.append(a[3]))
    local = tmp_path / "local"
    local.mkdir()
    (local / "model.safetensors").write_bytes(content[:1234])
    job._fetch(tmp_path, job.time.time() + 60, local, "nvfp4/")
    assert (local / "model.safetensors").read_bytes() == content
    assert synced == ["nvfp4/"]
