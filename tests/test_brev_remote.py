"""Offline replay of the uploaded job; never use host sudo, network, uv or CUDA."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "scripts/brev_bf16_remote.sh"
SHARDS = [f"model-{i:05}-of-00002.safetensors" for i in (1, 2)]
SOURCE = [
    "eeef8791537bc04f110967c513149e037d2a9ae97d49add7291ebfa62806bbfa",
    "018912220f559f7025d60333e0996183cd538aa77ad6f4988a89ce47be681f10",
]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def lab(tmp_path: Path) -> Path:
    work = tmp_path / "lab"
    (work / "scripts").mkdir(parents=True)
    (work / "kleinpanic").mkdir()
    (work / "kleinpanic/abliterate.py").write_text("# fixture\n")
    shutil.copy(ROOT / "requirements.txt", work)
    shutil.copy(ROOT / "scripts/verify_phase02_artifact.py", work / "scripts")
    script = JOB.read_text()
    script = script.replace(
        "c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83",
        digest(b"archive"),
    )
    # Substitute only the expensive source bytes; use real coreutils verification.
    for name, expected in zip(SHARDS, SOURCE, strict=True):
        assert expected in script
        script = script.replace(expected, digest(name.encode()))
    metadata = re.findall(r"'([a-f0-9]{64})  ([\w.]+\.(?:json|jinja))'", script)
    assert len(metadata) == 7
    for expected, name in metadata:
        script = script.replace(expected, digest(name.encode()))
    (work / "scripts" / JOB.name).write_text(script)
    (work / "calibration").mkdir()
    (work / "calibration/calibration.jsonl").write_bytes(b"{}\n" * 27745)
    (work / "calibration/calibration-summary.json").write_bytes(b"{}")
    (work / "calibration.sha256").write_text(
        "".join(
            f"{digest(p.read_bytes())}  {p.relative_to(work)}\n"
            for p in (work / "calibration").iterdir()
        )
    )
    tools = tmp_path / "bin"
    tools.mkdir()
    fake = tools / "fake"
    fake.write_text(
        r"""#!/bin/bash
set -eu
cmd=${0##*/}
echo "$cmd $*" >> calls
case "$cmd" in
  id) echo shadeform ;;
  uname) echo x86_64 ;;
  lsb_release) if [[ $1 == -is ]]; then echo Ubuntu; else echo 22.04; fi ;;
  nvidia-smi) echo "NVIDIA A100-SXM4-80GB, 81920, ${GPU_FREE:-81000}" ;;
  free) printf 'total\nMem: 130000 0 0 0 0 115000\n' ;;
  df) printf 'Avail\n500000000000\n' ;;
  sudo)
    [[ $FAIL != sudo ]] || exit 1
    if [[ $FAIL == oom && $2 == journalctl && $3 == -k ]]; then
        echo 'Out of memory: Killed process 123 (python)'
    fi ;;
  systemctl) [[ $FAIL != earlyoom ]] && echo active ;;
  curl)
    [[ $FAIL != download || $* != *gemma* ]] || exit 9
    while [[ $1 != -o ]]; do shift; done
    name=${2##*/}
    if [[ $name == uv.tar.gz ]]; then name=archive; fi
    if [[ $FAIL == checksum && $name == archive ]]; then name=bad; fi
    if [[ $FAIL == corrupt && $name == model-00002* ]]; then name=bad; fi
    if [[ $FAIL == metadata && $name == config.json ]]; then name=bad; fi
    printf %s "$name" > "$2" ;;
  tar) cp "$HOME/bin/fake" ./uv ;;
  uv)
    if [[ $1 == --no-config ]]; then shift; fi
    case "$1" in
      venv) mkdir -p .venv/bin; cp "$HOME/bin/fake" .venv/bin/python ;;
      pip) [[ $FAIL != install ]] ;;
      --version) echo 'uv 0.13.7' ;;
    esac ;;
  python)
    if [[ $1 == - || $2 == kleinpanic.brev_source ]]; then exec "$TEST_PYTHON" "$@"; fi
    if [[ $1 == scripts/verify_phase02_artifact.py ]]; then
        exec "$TEST_PYTHON" "$@"
    fi
    if [[ $2 == kleinpanic.brev_artifact ]]; then
        [[ $FAIL != smoke ]] || exit 42
        echo '{"generation_checks_passed":2}'
        exit 0
    fi
    if [[ $2 == kleinpanic.quantize ]]; then
        mkdir nvfp4
        echo weights >nvfp4/model.safetensors
        touch nvfp4/.kleinpanic-nvfp4-output
        exit 0
    fi
    [[ $FAIL != model ]] || exit 27
    mkdir artifact
    echo 'owned by kleinpanic abliteration output' >artifact/.kleinpanic-abliteration-output
    cp base/* artifact/
    if [[ $FAIL != incomplete ]]; then echo '{}' > artifact/provenance.json; fi ;;
  *) exit 99 ;;
esac
"""
    )
    fake.chmod(0o700)
    for (
        tool
    ) in "id uname lsb_release nvidia-smi free df sudo systemctl curl tar uv".split():
        (tools / tool).symlink_to(fake)
    return work


def run_job(lab: Path, **values: str) -> int:
    env = {
        "HOME": str(lab.parent),
        "TEST_PYTHON": sys.executable,
        "PATH": f"{lab.parent}/bin:/usr/bin:/bin",
        "FAIL": "",
        **values,
    }
    return subprocess.run(
        ["bash", "scripts/brev_bf16_remote.sh"],
        cwd=lab,
        env=env,
        timeout=10,
        check=False,
    ).returncode


def test_uploaded_checkpoint_never_rebuilds(lab: Path) -> None:
    (lab / "smoke-preset").write_text("gemma-4-E2B-it\n")
    (lab / "artifact").mkdir()
    (lab / "artifact.sha256").touch()
    (lab / "upload-complete").touch()
    assert run_job(lab) == 0, (lab / "run.log").read_text()
    calls = (lab / "calls").read_text()
    assert "kleinpanic.brev_artifact . --gpu-smoke --preset gemma-4-E2B-it" in calls
    assert "kleinpanic.abliterate" not in calls and "huggingface.co" not in calls


def test_quantize_after_smoke(lab: Path) -> None:
    (lab / "smoke-preset").write_text("gemma-4-E2B-it\n")
    (lab / "artifact").mkdir()
    (lab / "upload-complete").touch()
    (lab / "quantize-request").touch()
    assert run_job(lab) == 0, (lab / "run.log").read_text()
    calls = (lab / "calls").read_text()
    assert calls.index("kleinpanic.brev_artifact") < calls.index(
        "kleinpanic.quantize --preset gemma-4-E2B-it"
    )
    assert "model.safetensors" in (lab / "nvfp4.sha256").read_text()


def test_unified_worker_uses_compatible_transformers(lab: Path) -> None:
    (lab / "smoke-preset").write_text("gemma-4-12B-it\n")
    (lab / "artifact").mkdir()
    (lab / "upload-complete").touch()
    assert run_job(lab) == 0
    assert "transformers==5.10.2" in (lab / "calls").read_text()


def test_family_source_single_shard(lab: Path) -> None:
    (lab / "source.json").write_text(
        json.dumps(
            dict(
                preset="gemma-4-E2B-it",
                layers="10-34",
                revision="c" * 40,
                hashes={"model.safetensors": "d" * 64, "config.json": "e" * 64},
            )
        )
    )
    (lab / "kleinpanic/__init__.py").touch()
    (lab / "kleinpanic/brev_source.py").write_text("""
def download_source(root):
    (root/'base').mkdir()
    (root/'base/model.safetensors').write_text('test')
    (root/'base/config.json').write_text('{}')
    (root/'weights.sha256').write_text('d'*64+'  model.safetensors')
from pathlib import Path
download_source(Path("."))
""")
    assert run_job(lab) == 0, (lab / "run.log").read_text()
    calls = (lab / "calls").read_text()
    assert "--layers 10-34" in calls and "--preset gemma-4-E2B-it" in calls
    assert "gemma-4-31B-it" not in calls
    assert json.loads((lab / "snapshot.json").read_text())["revision"] == "c" * 40


def test_complete(lab: Path) -> None:
    assert run_job(lab) == 0, (lab / "run.log").read_text()
    assert (lab / "result").read_text() == "complete\n"
    calls = (lab / "calls").read_text()
    assert "sudo -n systemctl enable --now earlyoom" in calls
    assert calls.index("systemctl is-active earlyoom") < calls.index("python -m")
    assert "--max-memory-cuda 72GiB" in calls
    assert "--projection-margin 0.2" in calls
    assert "kleinpanic.brev_artifact . --gpu-smoke" in calls
    assert (lab / "oom.json").is_file() and (lab / "snapshot.json").is_file()
    assert (lab / "kernel.log").is_file() and (lab / "earlyoom.log").is_file()
    assert (
        calls.count(
            "google/gemma-4-31B-it/resolve/842da3794eaa0b77d5f08bae87a17459d91ff475/"
        )
        == 9
    )
    for folder, manifest, count in (
        ("artifact", "artifact", 11),
        ("base", "weights", 2),
    ):
        lines = (lab / f"{manifest}.sha256").read_text().splitlines()
        assert len(lines) == count
        for line in lines:
            checksum, name = line.split("  ")
            assert Path(name).name == name
            assert digest((lab / folder / name).read_bytes()) == checksum
    assert run_job(lab) != 0
    assert (lab / "result").read_text() == "complete\n"


@pytest.mark.parametrize(
    "failure",
    [
        "sudo",
        "earlyoom",
        "install",
        "download",
        "corrupt",
        "model",
        "incomplete",
        "gpu",
        "checksum",
        "calibration",
        "rows",
        "dependency",
        "metadata",
        "smoke",
        "oom",
    ],
)
def test_failed_never_completes(lab: Path, failure: str) -> None:
    if failure == "calibration":
        (lab / "calibration/calibration-summary.json").write_bytes(b"altered")
    if failure == "rows":
        rows = lab / "calibration/calibration.jsonl"
        manifest = lab / "calibration.sha256"
        manifest.write_text(
            manifest.read_text().replace(digest(rows.read_bytes()), digest(b"{}\n"))
        )
        rows.write_bytes(b"{}\n")
    if failure == "dependency":
        with (lab / "requirements.txt").open("a") as deps:
            deps.write("unknown==1\n")
    assert (
        run_job(
            lab,
            FAIL=failure,
            GPU_FREE="100" if failure == "gpu" else "81000",
        )
        != 0
    )
    assert (lab / "result").read_text() == "failed\n"
    assert (lab / "artifact.sha256").exists() == (failure in {"smoke", "oom"})
    assert (lab / "download.log").exists()
    assert (lab / "run.log").exists()
    assert (lab / "weights.sha256").exists()
    if failure not in {"model", "incomplete", "smoke", "oom"}:
        assert "python -m" not in (lab / "calls").read_text()
