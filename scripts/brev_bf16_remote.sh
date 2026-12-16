#!/usr/bin/env bash
# Single-use Ubuntu worker. Launch from the freshly uploaded ~/lab directory.
set -euo pipefail
umask 077
export LC_ALL=C
[[ $(pwd -P) == "$HOME/lab" && -w . && -O . && ! -L $HOME ]]
[[ ! -e result && ! -L result ]]
mkdir .job-started

finish() {
    local rc=$? state=failed
    trap - EXIT
    if (( rc == 0 )); then state=complete; fi
    printf 'exit_status=%d\n' "$rc" >>run.log
    printf '%s\n' "$state" >.job-started/result
    mv -T .job-started/result result
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
set -C
exec >run.log 2>&1
: >download.log
if [[ ! -f source.json && ! -f smoke-preset ]]; then
printf '%s\n' \
    'eeef8791537bc04f110967c513149e037d2a9ae97d49add7291ebfa62806bbfa  model-00001-of-00002.safetensors' \
    '018912220f559f7025d60333e0996183cd538aa77ad6f4988a89ce47be681f10  model-00002-of-00002.safetensors' \
    >weights.sha256
fi
for tool in id uname lsb_release nvidia-smi df free awk sudo systemctl curl tar sha256sum \
            find sort cmp wc mv; do
    command -v "$tool" >/dev/null
done
user=$(id -un)
printf 'user=%s home=%s\n' "$user" "$HOME"
[[ $user == shadeform && $(uname -m) == x86_64 ]]
[[ $(lsb_release -is) == Ubuntu && $(lsb_release -rs) == 22.04 ]]
[[ -f kleinpanic/abliterate.py && -f requirements.txt ]]
for path in .venv uv base; do
    [[ ! -e $path && ! -L $path ]]
done
[[ -z $(find . -type l -print -quit) ]]

gpu=$(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits)
printf '%s\n' "$gpu"
awk -F ', *' 'NR != 1 || NF != 3 || $1 !~ /A100/ || $2 !~ /^[0-9]+$/ ||
    $3 !~ /^[0-9]+$/ || $2 < 80000 || $3 < 76000 {exit 1}' <<<"$gpu"
[[ -n $gpu ]]
free -m | awk '/^Mem:/ {print; ok=($2 >= 95000 && $7 >= 80000)} END {exit !ok}'
df -B1 --output=avail . | awk 'NR==2 {print; ok=($1 >= 200000000000)} END {exit !ok}'

if [[ ! -f smoke-preset && ! -f family.json ]]; then
[[ ! -e artifact && ! -e artifact.sha256 ]]
# Exactly two named inputs, in either manifest order. Never follow a supplied path.
sha256sum calibration/calibration.jsonl calibration/calibration-summary.json | sort >.job-started/inputs
sort calibration.sha256 | cmp - .job-started/inputs
[[ $(wc -l <calibration/calibration.jsonl) == 27745 && -s calibration/calibration-summary.json ]]
cat .job-started/inputs
fi
echo '825293aacc3707f1511d63314d78a214c4304820b1a6a9a1cbbe73f2a984c274  requirements.txt' | sha256sum -c -

# Digest from the GitHub release asset, verified independently before provisioning.
uv_digest=c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83
fetch() {
    curl -q -fsSL --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 30 \
        -o "$2" "$1"
}
fetch https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz uv.tar.gz
printf '%s  uv.tar.gz\n' "$uv_digest" | sha256sum -c -
tar -xzf uv.tar.gz --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
./uv --version
sudo -n apt-get update
sudo -n apt-get install -y --no-install-recommends earlyoom
sudo -n systemctl enable --now earlyoom
systemctl is-active earlyoom
./uv --no-config venv --python 3.12 .venv
./uv --no-config pip install --python ./.venv/bin/python --only-binary :all: \
    --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
    -r requirements.txt
# The Unified architecture is absent from the original 31B runtime.
if [[ -f smoke-preset && $(<smoke-preset) == gemma-4-12B-it ]] ||
   { [[ -f source.json ]] && grep -Eq '"preset":[[:space:]]*"gemma-4-12B-it"' source.json; }; then
    ./uv --no-config pip install --python ./.venv/bin/python --only-binary :all: transformers==5.10.2
fi
./uv --no-config pip freeze --python ./.venv/bin/python

install_quantizer() {
    local python=$1/bin/python
    ./uv --no-config pip install --python "$python" --only-binary :all: \
        datasets==4.8.4 loguru==0.7.3 nvidia-ml-py==13.590.48 scipy==1.17.1 pydantic==2.12.3
    # Same deliberate Transformers compatibility override as the Docker build.
    SETUPTOOLS_SCM_PRETEND_VERSION=0.10.1.dev107 ./uv --no-config pip install \
        --python "$python" --no-deps compressed-tensors==0.16.0 \
        'https://github.com/vllm-project/llm-compressor/archive/fdaeb6c481a7c20df1803500d044fe601a860868.tar.gz'
}

quantize_artifact() {
    local preset=$1
    install_quantizer .venv
    ./.venv/bin/python -m kleinpanic.quantize --preset "$preset" \
        --input-dir "$PWD/artifact" --output-dir "$PWD/nvfp4"
    (cd nvfp4 && find . -maxdepth 1 -type f -printf '%f\0' | sort -z | xargs -0 sha256sum --) >nvfp4.sha256
}

if [[ -f family.json ]]; then
    install_quantizer .venv
    if grep -q gemma-4-12B-it family.json; then
        ./uv --no-config venv --python 3.12 .venv-unified
        ./uv --no-config pip install --python ./.venv-unified/bin/python --only-binary :all: \
            --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
            -r requirements.txt
        ./uv --no-config pip install --python ./.venv-unified/bin/python \
            --only-binary :all: transformers==5.10.2
        install_quantizer .venv-unified
    fi
    bash evaluate/bootstrap.sh
    ./.venv/bin/python -u evaluate/worker.py family .
    exit 0
fi

if [[ -f smoke-preset ]]; then
    read -r preset <smoke-preset
    if [[ -f source.json ]]; then
        ./.venv/bin/python -m kleinpanic.brev_source >>download.log 2>&1
    fi
    while [[ ! -f upload-complete ]]; do sleep 3; done
    if [[ -f source.json ]]; then
        ./.venv/bin/python -m kleinpanic.brev_delta
    fi
    export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
    ./.venv/bin/python -m kleinpanic.brev_artifact . --gpu-smoke --preset "$preset" >smoke.json
    if [[ -f quantize-request ]]; then
        quantize_artifact "$preset"
    fi
    exit 0
fi

preset_args=()
if [[ -f source.json ]]; then
    ./.venv/bin/python -m kleinpanic.brev_source >>download.log 2>&1
    ./.venv/bin/python - <<'PY' >>download.log 2>&1
import json
from pathlib import Path
source = json.loads(Path("source.json").read_text())
Path(".job-started/source").write_text("\n".join(
    [source["revision"], source["layers"], source["preset"], *source["hashes"]]) + "\n")
PY
    mapfile -t fields <.job-started/source
    revision=${fields[0]}
    layers=${fields[1]}
    preset_args=(--preset "${fields[2]}")
    inputs=("${fields[@]:3}")
else
layers=0-59
revision=842da3794eaa0b77d5f08bae87a17459d91ff475
metadata=(config.json generation_config.json tokenizer.json tokenizer_config.json
          processor_config.json chat_template.jinja model.safetensors.index.json)
shards=(model-00001-of-00002.safetensors model-00002-of-00002.safetensors)
# copy_artifact_metadata preserved these seven files byte-for-byte in the measured run.
printf '%s\n' \
    'e967dd38bc5cfd38bd09a995a7bf4a754075df2b46aba68f7fbb5a791e6d8dd1  config.json' \
    'd4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de  generation_config.json' \
    'cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f  tokenizer.json' \
    '9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633  tokenizer_config.json' \
    '32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c  processor_config.json' \
    'ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4  chat_template.jinja' \
    'd4aff3b976d69c123a29d1c085d7ba4de1ac3f4ca1726a7f81e1b11462a64ea2  model.safetensors.index.json' \
    >.job-started/metadata.sha256
mkdir base
{
    echo "google/gemma-4-31B-it $revision"
    for file in "${metadata[@]}" "${shards[@]}"; do
        echo "$file"
        fetch "https://huggingface.co/google/gemma-4-31B-it/resolve/$revision/$file" "base/$file"
    done
    (cd base && sha256sum -c ../.job-started/metadata.sha256 ../weights.sha256)
} >>download.log 2>&1
inputs=("${metadata[@]}" "${shards[@]}")
fi

systemctl is-active earlyoom
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cp calibration/calibration-summary.json .
job=(./.venv/bin/python -m kleinpanic.abliterate \
    --model-path "$PWD/base" --weights-path "$PWD/base" \
    --calibration-manifest "$PWD/calibration/calibration.jsonl" \
    --output-dir "$PWD/artifact" --layers "$layers" "${preset_args[@]}" --projection-margin 0.2 \
    --device-map auto --torch-dtype bfloat16 --max-memory-cuda 72GiB \
    --directions "$PWD/directions.safetensors" \
    --provenance-extra-json provenance-extra.json)
./.venv/bin/python - "$revision" "${job[@]}" <<'PY'
import json, platform, sys
from pathlib import Path
hashes = {name: digest for digest, name in
          (line.split() for line in Path("weights.sha256").read_text().splitlines())}
snapshot = dict(revision=sys.argv[1], source_lfs_sha256=hashes,
                checksum_manifest_path="weights.sha256")
Path("snapshot.json").write_text(json.dumps(snapshot))
extra = dict(source_revision=sys.argv[1], source_lfs_sha256=hashes,
             source_checksum_manifest="weights.sha256", docker_image_id=None,
             host={"platform": platform.platform(), "runtime": "uv", "python": sys.version},
             command=sys.argv[2:], calibration_summary="calibration-summary.json",
             output_checksums="artifact.sha256")
Path("provenance-extra.json").write_text(json.dumps(extra))
PY
start=$(date -u +%FT%TZ)
"${job[@]}"

files=("${inputs[@]}" provenance.json .kleinpanic-abliteration-output)
(
    [[ -d artifact && ! -L artifact ]]
    cd artifact
    shopt -s dotglob
    entries=(*)
    [[ ${#entries[@]} == "${#files[@]}" ]]
    for file in "${files[@]}"; do
        [[ -f $file && ! -L $file && -s $file ]]
    done
    sha256sum "${files[@]}"
) >.job-started/manifest
mv -T .job-started/manifest artifact.sha256
./.venv/bin/python -m kleinpanic.brev_artifact . --gpu-smoke "${preset_args[@]}" >smoke.json
printf '{"started_at":"%s","completed_at":"%s"}\n' "$start" "$(date -u +%FT%TZ)" >run.json
since=${start/T/ }
read_journal() {
    sudo -n journalctl "$@" --since="${since%Z} UTC" --no-pager -o short-iso
}
read_journal -k >kernel.log
read_journal -u earlyoom >earlyoom.log
./.venv/bin/python scripts/verify_phase02_artifact.py --run-manifest run.json \
    --kernel-oom-log kernel.log --earlyoom-log earlyoom.log \
    --write-oom-verification oom.json
if [[ -f quantize-request ]]; then
    # BF16 is complete: the controller may download it while the GPU converts.
    # A conversion failure must not discard the accepted BF16 checkpoint.
    touch bf16-ready
    set +e
    (set -e; quantize_artifact "${fields[2]}")
    converted=$?
    set -e
    if (( converted != 0 )); then
        printf '%d\n' "$converted" >nvfp4.failed
    fi
fi
