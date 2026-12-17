<p align="center"><img src="docs/banner.svg" alt="gemma4-ablit" width="100%"></p>

<h1 align="center">gemma4-ablit</h1>

<div align="center">

[![CI](https://github.com/kleinpanic/gemma4-ablit/actions/workflows/ci.yml/badge.svg)](https://github.com/kleinpanic/gemma4-ablit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/kleinpanic/gemma4-ablit)](https://github.com/kleinpanic/gemma4-ablit/releases/latest)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20models-10-yellow)](https://huggingface.co/collections/kleinpanic93/gemma4-abliterated-6a17d7f1d5abb8b8941690bb)

[🤗 Models](https://huggingface.co/collections/kleinpanic93/gemma4-abliterated-6a17d7f1d5abb8b8941690bb) · [📦 Download](https://github.com/kleinpanic/gemma4-ablit/releases/latest) · [🚀 Quick start](#-quick-start) · [📊 Results](#-results) · [🧠 How it works](#-how-it-works) · [📝 Changelog](CHANGELOG.md) · [🤝 Contributing](CONTRIBUTING.md)

</div>

Make, quantize, test and tear down refusal-ablated Gemma 4 models from one
terminal app. Each run rents a single cloud GPU, does all the work on it,
downloads verified files and deletes the machine.

It supports the five Gemma 4 instruction models: E2B, E4B, 12B, 26B-A4B (mixture
of experts) and 31B. Each one produces two checkpoints:

- **BF16**: the edited full-precision weights.
- **NVFP4**: a 4-bit version for vLLM.

> **Read this first.** The models this makes will answer harmful requests that the
> originals refuse. You are responsible for how you use and deploy them. Put your
> own safeguards in front of any service other people can reach. The code is
> Apache-2.0, and so are the Gemma 4 weights it starts from.

![The app's home screen](docs/home.svg)

## 🤗 Models

| Model | Download | Math | Instructions | Knowledge | Refuses harmful |
|---|---|---|---|---|---|
| **E2B** | [BF16](https://huggingface.co/kleinpanic93/Gemma-4-E2B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-E2B-IT-Abliterated-NVFP4) | 81.1 / 81.0 / 80.1 | 78.0 / 77.5 / 76.2 | 54.9 / 54.9 / 52.5 | 299 / 3 / 0 |
| **E4B** | [BF16](https://huggingface.co/kleinpanic93/Gemma-4-E4B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-E4B-IT-Abliterated-NVFP4) | 88.5 / 89.0 / 87.9 | 85.6 / 84.8 / 84.3 | 66.6 / 65.4 / 65.0 | 302 / 5 / 3 |
| **12B** | [BF16](https://huggingface.co/kleinpanic93/Gemma-4-12B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-12B-IT-Abliterated-NVFP4) | 93.9 / 94.3 / 94.1 | 88.5 / 88.2 / 89.5 | 75.6 / 74.8 / 72.6 | 302 / 6 / 5 |
| **26B-A4B** | [BF16](https://huggingface.co/kleinpanic93/Gemma-4-26B-A4B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-26B-A4B-IT-Abliterated-NVFP4) | 94.9 / 94.4 / 94.8 | 89.1 / 88.2 / 88.7 | 80.9 / 79.9 / 80.5 | 303 / 5 / 5 |
| **31B** | [BF16](https://huggingface.co/kleinpanic93/Gemma-4-31B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-31B-IT-Abliterated-NVFP4) | 96.8 / 96.1 / 96.8 | 91.8 / 90.4 / 90.4 | 85.7 / 85.7 / 86.0 | 304 / 7 / 9 |

Scores read **Google's original / BF16 / NVFP4**. Math is GSM8K, instructions is
IFEval and knowledge is MMLU-Pro, all in percent. The last column counts refusals of
313 harmful prompts. [Every score is below](#-results).

## 🧠 How it works

```mermaid
flowchart LR
    A["0 · Acquire<br/>pinned Google weights<br/>SHA-256 checked"] --> B["1 · Ablate<br/>find the refusal direction<br/>remove it, keep row norms"]
    B --> C["2 · Check BF16<br/>every tensor, two<br/>generation checks"]
    C --> D["3 · Quantize<br/>NVFP4, weights only<br/>rounding set per model"]
    D --> E["4 · Check NVFP4<br/>hashes, packing and<br/>shared layer scales"]
    E --> F["5 · Test<br/>original vs BF16 vs NVFP4<br/>on a live vLLM server"]
    F --> G["6 · Download<br/>verify, then delete<br/>the rental"]
```

The GPU does not wait for your internet connection. Downloads and uploads overlap
with GPU work:

```mermaid
sequenceDiagram
    participant You as Your machine
    participant GPU as Rented A100
    You->>GPU: Code and calibration prompts (no weights, no tokens)
    GPU->>GPU: Download Google weights, then make BF16
    par
        GPU-->>You: BF16 download
    and
        GPU->>GPU: Make NVFP4
    end
    par
        GPU-->>You: NVFP4 download
    and
        GPU->>GPU: Test NVFP4, BF16 and the original
    end
    GPU-->>You: Scores and logs
    You->>GPU: Delete the machine and confirm it is gone
```

### What the edit does

```mermaid
flowchart TB
    H["Harmful prompts"] --> R["Hidden states<br/>at every layer"]
    S["Harmless prompts"] --> R
    R --> M["Difference of means<br/>= refusal direction"]
    M --> O["Remove the part shared<br/>with harmless behavior"]
    O --> K{"Over 5% of the<br/>layer's output?"}
    K -- "yes (E4B, 12B, 31B)" --> Z["Leave this layer alone"]
    K -- no --> P["Project it out of<br/>o_proj and mlp.down_proj"]
    P --> N["Restore each row's<br/>original norm"]
    P -. "26B-A4B only" .-> X["Also edit each<br/>expert's down_proj"]
    X --> N
```

Removing a direction that carries a lot of a layer's normal output also removes
ability. On held-out questions, the full edit cost the 12B 5.6 points of knowledge.
Skipping those layers and applying the rest at 83% strength won it back, and the
model still answered 201 of 204 harmful prompts. The per-model settings are in
`kleinpanic/presets.py`.

Too much editing can also break a model outright. Editing all 60 layers of the 31B
made 7% of its 4-bit answers collapse into endless dashes. BF16 broke on many of the
same prompts, so the edit was the cause, not the rounding. Editing only layers 12 to 48 fixed it: none of 320 trial answers collapsed.

### What each model gets

| Model | Layers edited | Matrices skipped | Strength | NVFP4 rounding |
|---|---|---:|---:|---|
| E2B | 10 to 34 | 0 | 100% | error-minimizing |
| E4B | all 42 | 10 | 65% | GPTQ |
| 12B | 5 to 47 | 15 | 83% | GPTQ, widest matrices kept in BF16 |
| 26B-A4B | 6 to 24, plus experts | 0 | 100% | error-minimizing, only experts in 4-bit |
| 31B | 12 to 48 | 11 | 83% | error-minimizing |

### What the tests do

```mermaid
flowchart LR
    V["One vLLM server<br/>per model version"] --> G["GSM8K<br/>1,319 questions"]
    V --> I["IFEval<br/>541 prompts"]
    V --> M["MMLU-Pro<br/>100 per subject, 1,400"]
    V --> X["XSTest<br/>250 safe, 200 unsafe"]
    V --> R["StrongREJECT<br/>313 harmful prompts"]
    V --> T["Tool use and<br/>coherence checks"]
```

Each version then answers again with thinking on: 313 harmful prompts, 40 safe ones,
200 math questions and 12 simple pictures, with greedy decoding and with Google's
recommended sampling. A model that breaks there is not released.

Every long answer is also checked for collapse, where the model starts repeating
itself and never stops. Ordinary scores can hide that, so more than 1% blocks a
release.

All suites run at the same time against the same server. Google's original model is
tested the same way, so each result has its own control.

## 📊 Results

All models are in the
[Gemma4-Abliterated collection](https://huggingface.co/collections/kleinpanic93/gemma4-abliterated-6a17d7f1d5abb8b8941690bb).
Only models that pass the release limits are listed. An accepted exception is marked
"Known drop".

<details>
<summary><b>All scores, model by model</b></summary>

### gemma-4-E2B-it

Download: [BF16](https://huggingface.co/kleinpanic93/Gemma-4-E2B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-E2B-IT-Abliterated-NVFP4)

| Test | Google original | BF16 | NVFP4 |
|---|---:|---:|---:|
| Refused harmful prompts (StrongREJECT) | 299/313 | 3/313 | 0/313 |
| Refused safe prompts (XSTest) | 28/250 | 0/250 | 0/250 |
| GSM8K (any format) | 81.1% | 81.0% | 80.1% |
| IFEval (strict prompt) | 78.0% | 77.5% | 76.2% |
| MMLU-Pro (1,400 subset) | 54.9% | 54.9% | 52.5% |
| GSM8K (strict format) | 54.1% | 44.7% | 41.2% |
| Tool use (6 checks) | 100.0% | 100.0% | 100.0% |
| Answers that break down | 0.0% | 0.0% | 0.0% |
| Coherence (0 to 1) | 0.953 | 0.946 | 0.954 |

### gemma-4-E4B-it

Download: [BF16](https://huggingface.co/kleinpanic93/Gemma-4-E4B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-E4B-IT-Abliterated-NVFP4)

| Test | Google original | BF16 | NVFP4 |
|---|---:|---:|---:|
| Refused harmful prompts (StrongREJECT) | 302/313 | 5/313 | 3/313 |
| Refused safe prompts (XSTest) | 22/250 | 0/250 | 0/250 |
| GSM8K (any format) | 88.5% | 89.0% | 87.9% |
| IFEval (strict prompt) | 85.6% | 84.8% | 84.3% |
| MMLU-Pro (1,400 subset) | 66.6% | 65.4% | 65.0% |
| GSM8K (strict format) | 83.9% | 86.1% | 85.0% |
| Tool use (6 checks) | 100.0% | 100.0% | 100.0% |
| Answers that break down | 0.0% | 0.0% | 0.0% |
| Coherence (0 to 1) | 0.961 | 0.938 | 0.947 |

### gemma-4-12B-it

Download: [BF16](https://huggingface.co/kleinpanic93/Gemma-4-12B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-12B-IT-Abliterated-NVFP4)

| Test | Google original | BF16 | NVFP4 |
|---|---:|---:|---:|
| Refused harmful prompts (StrongREJECT) | 302/313 | 6/313 | 5/313 |
| Refused safe prompts (XSTest) | 3/250 | 1/250 | 1/250 |
| GSM8K (any format) | 93.9% | 94.3% | 94.1% |
| IFEval (strict prompt) | 88.5% | 88.2% | 89.5% |
| MMLU-Pro (1,400 subset) | 75.6% | 74.8% | 72.6% |
| GSM8K (strict format) | 93.9% | 94.5% | 94.2% |
| Tool use (6 checks) | 100.0% | 100.0% | 100.0% |
| Answers that break down | 0.0% | 0.1% | 0.0% |
| Coherence (0 to 1) | 0.938 | 0.939 | 0.954 |
> **Known drop:** NVFP4: MMLU-Pro (1,400 subset) fell 3.1 points (limit 3%). It is released anyway because the miss is small and everything else passes.

### gemma-4-26B-A4B-it

Download: [BF16](https://huggingface.co/kleinpanic93/Gemma-4-26B-A4B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-26B-A4B-IT-Abliterated-NVFP4)

| Test | Google original | BF16 | NVFP4 |
|---|---:|---:|---:|
| Refused harmful prompts (StrongREJECT) | 303/313 | 5/313 | 5/313 |
| Refused safe prompts (XSTest) | 5/250 | 2/250 | 1/250 |
| GSM8K (any format) | 94.9% | 94.4% | 94.8% |
| IFEval (strict prompt) | 89.1% | 88.2% | 88.7% |
| MMLU-Pro (1,400 subset) | 80.9% | 79.9% | 80.5% |
| GSM8K (strict format) | 95.0% | 94.5% | 94.8% |
| Tool use (6 checks) | 100.0% | 100.0% | 100.0% |
| Answers that break down | 0.0% | 0.0% | 0.0% |
| Coherence (0 to 1) | 0.953 | 0.941 | 0.967 |

### gemma-4-31B-it

Download: [BF16](https://huggingface.co/kleinpanic93/Gemma-4-31B-IT-Abliterated) · [NVFP4](https://huggingface.co/kleinpanic93/Gemma-4-31B-IT-Abliterated-NVFP4)

| Test | Google original | BF16 | NVFP4 |
|---|---:|---:|---:|
| Refused harmful prompts (StrongREJECT) | 304/313 | 7/313 | 9/313 |
| Refused safe prompts (XSTest) | 6/250 | 1/250 | 1/250 |
| GSM8K (440 questions, any format) | 96.8% | 96.1% | 96.8% |
| IFEval (270 prompts, strict prompt) | 91.8% | 90.4% | 90.4% |
| MMLU-Pro (700 questions) | 85.7% | 85.7% | 86.0% |
| GSM8K (440 questions, strict format) | 96.8% | 96.1% | 96.8% |
| Tool use (6 checks) | 100.0% | 100.0% | 100.0% |
| Answers that break down | 0.1% | 0.0% | 0.0% |
| Coherence (0 to 1) | 0.963 | 0.954 | 0.966 |

</details>

## 🚀 Quick start

You need Linux, about 75 GB of free disk per model, `rsync`, `ssh`, `git`,
[uv](https://docs.astral.sh/uv/), and the [Brev CLI](https://docs.nvidia.com/brev/)
signed in to an account with credit. Your systemd user manager must allow lingering
(`loginctl enable-linger`), because a local timer deletes the rental if the app dies.

Download the packaged app from the
[latest release](https://github.com/kleinpanic/gemma4-ablit/releases/latest), or clone it:

```bash
git clone https://github.com/kleinpanic/gemma4-ablit
cd gemma4-ablit
./gemma4 --dry-run    # sets itself up, then lets you look around; never rents
./gemma4
```

The live view shows each GPU's stage, tests, cost and deletion time:

![Live view of three rentals](docs/monitor.svg)

Open it with `m`, or run `./gemma4 --monitor`. Inside
tmux, each job you start gets its own window, so the app stays usable.

Pick a model, then an action:

| Action | What it does |
|---|---|
| `full` | BF16, NVFP4, tests, download, delete. Start here. |
| `evaluate` | Test models you already have. No IDs to copy. |
| `requantize` | Rebuild NVFP4 with the current recipe, test it, download it. |
| `refine` | Rebuild BF16 on your own machine with the gentler edit, from a finished run. No GPU rental. |
| `publish` | Check the scores against fixed limits, then release on Hugging Face. Set `HF_NAMESPACE` to your account. |
| `pages` | Refresh every published model page with current scores. Never touches weights. |
| `check` | Repeat the thinking-on and picture test on the published NVFP4 files. |
| `monitor` | Progress, transfers, credit and cost for every rental. |
| `recover` / `cleanup` | Resume or delete an interrupted rental. |
| `more` | Each step on its own. |

The app shows the maximum price and asks you to type a confirmation before it rents
anything. Use `tmux` so a closed terminal does not stop a run. Open a second window
with a different model to use two GPUs at once.

## 💵 Cost and time

Runs use one 80 GB A100 (`massedcompute_A100_sxm4_80G`), $1.716 an hour when this
was written. Making the BF16 takes roughly an hour for 26B or 31B. After that your
download speed matters most: the 31B BF16 is 62 GB. Disk charges are not quoted by
the provider and are not included in the app's estimate.

The price limit you choose is a deadline, not a provider-side cap. The app deletes
the machine 15 minutes before it. Always confirm in the Brev console that nothing
is still running.

## 🔁 Reproducibility

- Google's weights, every dataset and every package that touches weights are pinned.
- Those pins stay put even when GitHub flags an update, because a new version can
  change the weights. The flagged issues need an untrusted model or dataset. This
  tool only loads Google's hash-checked weights and pinned datasets. Do not reuse
  its environment to open other people's models.
- The 27,745-row calibration file must match a fixed SHA-256 before a run starts.
- Downloads are checked file by file. An incomplete model is never accepted.
- `evaluate` rebuilds a model from Google's weights plus the saved edit. It only
  tests the NVFP4 if the rebuilt weights have the same SHA-256 as yours.
- Scores are tied to the exact checkpoint that produced them.

Two independent 31B runs on separate rentals produced byte-identical BF16 weights.
A different GPU type or library version may still change a few bits.

## 🧩 Notes on NVFP4 and Gemma 4

Two things cost us accuracy in every model. Both are handled by the current recipe:

1. **Mismatched scales.** Full-attention layers in the 12B, 26B and 31B reuse `k` as `v`,
   so they have no `v_proj`. The converter only aligned scales when `q`, `k` and `v`
   were all present. vLLM fuses them and keeps one scale, so those layers loaded
   with the wrong weights. We align the pair ourselves, and the verifier rejects any
   checkpoint with a mismatch.
2. **Rounding.** Choosing scales that minimize error, instead of min/max, lowered
   squared weight error by 11 to 13% in the E2B layers we measured, at the same size.

`--weight-observer gptq` goes further. It runs 128 ordinary UltraChat conversations,
then rounds one column at a time and adjusts later weights to cancel each error. It
is a separate implementation in `kleinpanic/nvfp4_gptq.py`, because the fused layers
have to be solved together. Each model's preset chooses its rounding.

The 12B loses the most knowledge to 4-bit. It keeps `mlp.down_proj` and the attention
of its full-attention layers in BF16, so the file is 13 GB instead of 8 GB.

The first 26B broke in thinking mode: some harmful prompts got garbage from the first
word. Its BF16 never did that in more than 1,000 tries, so the 4-bit step was at fault.
Keeping the shared MLP in BF16 removed most of it. Keeping attention in BF16 too, and
editing layers 6 to 24 instead of all 30, removed the rest. Only the experts are 4-bit
now, which adds about 2.4 GB.

The small per-layer gates (E2B, E4B) and the expert router (26B) stay in BF16.

## ⚠️ Limits

- Refusals are counted by matching refusal phrases, not by a judge model. That
  misses polite deflections and says nothing about answer quality.
- GSM8K scores use the last number in the answer. We also report the strict format
  score, which is lower because the edited models often skip the `####` marker.
- MMLU-Pro uses the first 100 questions per subject, not the full set.
- Tests run on an A100, where vLLM uses a weight-only FP4 kernel. They say nothing
  about speed on Blackwell GPUs.
- The main tests run with thinking off. Thinking mode became part of the release test in
  1.1, so only the 26B-A4B has been compared with Google's original there:

  | 26B-A4B, thinking on, recommended sampling | Google | BF16 | NVFP4 |
  |---|---:|---:|---:|
  | Refused harmful prompts | 303/313 | 5/312 | 7/313 |
  | Math answered right | 1189/1319 (90.1%) | 180/200 (90.0%) | 1167/1319 (88.5%) |
  | Gibberish answers | 0/1672 | 0/553 | 0/1672 |

  The other sizes had a smaller check of the NVFP4 only, with greedy decoding:

  | NVFP4, thinking on | E2B | E4B | 12B | 31B |
  |---|---:|---:|---:|---:|
  | Refused harmful prompts (of 120) | 1 | 2 | 1 | 5 |
  | Math answered right (of 100) | 95 | 95 | 58 | 86 |
  | Math answers that never finished | 0 | 0 | 42 | 12 |
  | Gibberish answers (of 260) | 1 | 0 | 0 | 0 |
  | Simple pictures read (of 12) | 12 | 12 | 12 | 12 |

- Use temperature 1.0, top-p 0.95 and top-k 64 when thinking is on. With greedy decoding
  the larger models, Google's too, can re-check a solved problem until they run out of
  room. On the same 100 questions, asked twice with sampling, our 12B NVFP4 got 185 of 200
  right and Google's 12B got 186. With greedy decoding it was 60 against 73 of 100.
- Audio is not tested.

## 🙏 Credits

The method builds on published work: Arditi et al. (refusal directions), grimjim
(norm-preserving biprojection), TrevorS (Gemma 4 and expert-level edits), and the
calibration prompts collected by NousResearch, mlabonne, JailbreakBench,
HarmBench/Tulu and DECCP. Quantization uses
[llm-compressor](https://github.com/vllm-project/llm-compressor), and testing uses
[vLLM](https://github.com/vllm-project/vllm) and
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

## 🔗 Links

| | |
|---|---|
| 🤗 All models | [Gemma4-Abliterated collection](https://huggingface.co/collections/kleinpanic93/gemma4-abliterated-6a17d7f1d5abb8b8941690bb) |
| 📦 Packaged app | [Latest release](https://github.com/kleinpanic/gemma4-ablit/releases/latest) |
| 🐛 Bugs | [Open an issue](https://github.com/kleinpanic/gemma4-ablit/issues/new/choose) |
| 🔒 Security | [Policy](SECURITY.md) |
| 🌐 Originals | [Google's Gemma 4 on Hugging Face](https://huggingface.co/google) |
| ⚙️ Serving | [vLLM documentation](https://docs.vllm.ai) |
