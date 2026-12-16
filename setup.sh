#!/usr/bin/env bash
# Local controller environment. The GPU environment is built on the rental.
set -euo pipefail
cd "$(dirname "$0")"
for tool in uv git rsync ssh; do
    command -v "$tool" >/dev/null || { echo "Missing: $tool" >&2; exit 1; }
done
[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
uv pip install --python .venv/bin/python -r requirements-controller.txt

# Calibration prompts, pinned. Only the two data files are used.
revision=f1148c90753cb5ea4cb6763a73f15c5635957f6a
data=tools/nous-abliteration/data
mkdir -p "$data"
for name in harmful harmless; do
    [[ -s $data/$name.parquet ]] || curl -fsSL --retry 3 -o "$data/$name.parquet" \
        "https://raw.githubusercontent.com/NousResearch/llm-abliteration/$revision/data/$name.parquet"
done
sha256sum -c --quiet calibration-sources.sha256
echo "Ready. Try: ./.venv/bin/python -m kleinpanic.app --dry-run"
