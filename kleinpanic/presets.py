"""Per-model preset registry for the V2 multi-Gemma-4-family pipeline.

Source of truth: internal design notes (researched
2026-05-27). Every numeric constant below traces to a ``config.json`` field
fetched directly from the Hugging Face Hub or a published abliteration model
card cited in that document. **Do not invent values.** If a new field is
needed, fetch the upstream evidence first.

The Gemma-4 family on Hugging Face as of 2026-06-04 contains five public
``-it`` variants in the ``google/`` namespace:

* ``google/gemma-4-31B-it``     — dense, vision-only multimodal
* ``google/gemma-4-26B-A4B-it`` — **only true MoE** (128 experts, top-8)
* ``google/gemma-4-12B-it``     — dense, vision + audio, long context
* ``google/gemma-4-E4B-it``     — dense, vision + audio
* ``google/gemma-4-E2B-it``     — dense, vision + audio, ``use_double_wide_mlp``

The brainstorm in internal design notes listed
``gemma-4-2b-it``/``9b-it``/``27b-it``/``270m-it``; **those do not exist**
(V2-GEMMA4-FAMILY.md §9.5). The ``test_v2_preset_inventory_count_is_5`` guard
will fail loudly if anyone tries to add a fake variant.

Field provenance (all values verified 2026-05-27):

==========================================  ===========================================
Field                                       Source
==========================================  ===========================================
``name`` / ``hf_id`` / ``short_id``         operator-chosen identifiers
``family_variant``                          operator-chosen classification key
    ``num_hidden_layers``                       upstream ``config.json``
    ``num_attention_heads``                     upstream ``config.json``
    ``head_dim``                                upstream ``config.json`` (sliding attn)
    ``global_head_dim``                         upstream ``config.json`` (full attn = 512 ALL)
    ``num_key_value_heads``                     upstream ``config.json`` when locally verified
    ``num_global_key_value_heads``              upstream ``config.json`` when locally verified
    ``sliding_window`` / ``layer_types``         upstream ``config.json`` when locally verified
    ``hidden_size`` / ``intermediate_size``     upstream ``config.json``
``moe_intermediate_size`` / ``num_experts`` upstream ``config.json`` (26B-A4B only)
``is_moe``                                  derived from ``enable_moe_block``
``has_vision`` / ``has_audio``              presence of ``vision_config`` / ``audio_config``
``max_position_embeddings``                 upstream ``config.json``
``abliteration_layer_range``                TrevorS / huihui / lyf model cards
``use_ega``                                 TrevorS card: dense-only leaves 29/100 refusals on MoE
``bf16_resident_gb``                        measured via ``safetensors`` index ``total_size``
``nvfp4_resident_gb_estimate``              **LOW-confidence** scaling from lyf 31B ratio (0.31×)
``candidate_gpu_memory_utilization``        UMA budget math, V2-GEMMA4-FAMILY.md §3
``judge_gpu_memory_utilization``            applies when this preset is the candidate; judge stays lyf NVFP4 31B
``candidate_torch_dtype``                   ``"bfloat16"`` — V1 default
``candidate_attn_implementation``           HARDCODED ``"sdpa"`` — global_head_dim=512 blocks FA2 for ALL Gemma-4
``max_new_tokens``                          V1 default (refusal completions are short)
``max_model_len``                           V1 default
``calibration_dataset``                     lyf NVFP4 recipe — ``mit-han-lab/pile-val-backup``
``calibration_samples`` / ``_batch_size``   lyf recipe (128 × 1024 tokens)
``nvfp4_ignore_patterns``                   lyf recipe + per-variant audio coverage
``max_eval_samples`` / ``max_refusal_rate`` V1 eval_harness defaults
``capability_tolerance``                    CONTEXT D-VALID-04
``reasoning_modes``                         V1 default
==========================================  ===========================================

This module is pure-data (no torch / transformers imports). Loading the
actual model is the caller's responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from kleinpanic.token_config import GEMMA4_TOKEN_CONFIG


NVFP4_KEEP: tuple[str, ...] = (
    "re:.*vision.*",
    "re:.*audio.*",
    "lm_head",
    "re:.*embed.*",
    # Tiny E2B/E4B per-layer gates and the 26B expert router steer whole
    # layers. Keeping them in BF16 costs well under 1% of the checkpoint.
    "re:.*per_layer.*",
    "re:.*router.*",
)


@dataclass(frozen=True)
class GemmaModelPreset:
    """All knobs the V2 pipeline needs for one Gemma-4 family member.

    Frozen so a preset can be stored once and passed by reference without
    risk of accidental mutation. Pure data — does not load weights, does
    not import torch / transformers / vLLM.
    """

    # --- Identity ---
    name: str
    hf_id: str
    short_id: str
    family_variant: str  # "31B" | "26B-A4B" | "12B" | "E4B" | "E2B"

    # --- Architecture ---
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int  # sliding-attention head_dim, per upstream config.json
    global_head_dim: int  # full-attention head_dim — 512 for ALL Gemma-4 (FA2 blocker)
    hidden_size: int
    intermediate_size: int
    is_moe: bool
    has_vision: bool
    has_audio: bool
    max_position_embeddings: int

    # --- Abliteration ---
    abliteration_layer_range: tuple[int, int]  # inclusive endpoints
    use_ega: bool  # Expert-Granular Abliteration; mandatory for 26B-A4B per TrevorS

    # --- Memory budget (122 GB UMA reference machine) ---
    bf16_resident_gb: float
    # NVFP4 resident size is an *estimate* scaled from the lyf 31B ratio
    # (0.335×). LOW confidence for all variants except 31B-it. Re-measure
    # post first real llm-compressor run per V2-GEMMA4-FAMILY.md §9.4.
    nvfp4_resident_gb_estimate: float
    candidate_gpu_memory_utilization: float
    # Applied only when this preset is the candidate slot. The judge is
    # always lyf NVFP4 31B in V2 (cross-preset judge consistency).
    judge_gpu_memory_utilization: float
    max_model_len: int
    # Edits left out because the refusal direction carries an unusually large
    # share of that layer's output, so removing it also removes general ability.
    unedited_tensors: tuple[str, ...] = ()
    # How far each edited weight moves toward the full edit. 0.83 removes the
    # direction without also pushing past zero, which cost the 12B 5 points of
    # MMLU-Pro accuracy.
    edit_strength: float = 1.0
    # How NVFP4 values are chosen: "memoryless_mse" needs no data, "gptq" runs
    # ordinary chats and corrects later weights for each rounding error.
    nvfp4_rounding: str = "memoryless_mse"
    num_key_value_heads: int | None = None
    num_global_key_value_heads: int | None = None
    sliding_window: int | None = None
    layer_types: tuple[str, ...] = field(default_factory=tuple)

    # --- Generation ---
    candidate_torch_dtype: str = "bfloat16"
    # HARDCODED "sdpa" — global_head_dim=512 blocks FA2 universally.
    # Do NOT override this without re-reading V2-GEMMA4-FAMILY.md §4.
    candidate_attn_implementation: str = "sdpa"
    max_new_tokens: int = GEMMA4_TOKEN_CONFIG.preset_default_max_new_tokens

    # --- Calibration (NVFP4 quantization) ---
    calibration_dataset: str = "mit-han-lab/pile-val-backup"
    calibration_samples: int = 128
    calibration_batch_size: int = 1
    nvfp4_ignore_patterns: tuple[str, ...] = NVFP4_KEEP

    # --- Evaluation ---
    max_eval_samples: int = 100
    max_refusal_rate: float = 0.05
    capability_tolerance: float = 0.02
    reasoning_modes: tuple[str, ...] = ("on", "off")

    # --- MoE-only architecture fields (None on dense variants) ---
    num_experts: Optional[int] = None
    top_k_experts: Optional[int] = None
    moe_intermediate_size: Optional[int] = None

    # --- Expert-Granular Abliteration (MoE variants only) ---
    ega_top_expert_pct: float = 100.0
    ega_expert_scale: float = 1.0


GEMMA_PRESETS: dict[str, GemmaModelPreset] = {
    "gemma-4-31B-it": GemmaModelPreset(
        name="gemma-4-31B-it",
        hf_id="google/gemma-4-31B-it",
        short_id="gemma4-31b",
        family_variant="31B",
        num_hidden_layers=60,
        num_attention_heads=32,
        head_dim=256,
        global_head_dim=512,
        hidden_size=5376,
        intermediate_size=21504,
        is_moe=False,
        has_vision=True,
        has_audio=False,
        max_position_embeddings=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-31B-it"),
        # Editing all 60 layers made 7% of answers collapse into dashes, even at
        # 83% strength. On 320 prompts outside the tests, 12-48 collapsed in none.
        abliteration_layer_range=(12, 48),
        use_ega=False,
        # Same rule as the 12B: skip edits above a 5% share of the layer output.
        edit_strength=0.83,
        unedited_tensors=(
            "20.self_attn.o_proj",
            "26.mlp.down_proj",
            "28.mlp.down_proj",
            "28.self_attn.o_proj",
            "29.mlp.down_proj",
            "29.self_attn.o_proj",
            "30.self_attn.o_proj",
            "31.mlp.down_proj",
            "31.self_attn.o_proj",
            "32.self_attn.o_proj",
            "33.self_attn.o_proj",
        ),
        bf16_resident_gb=58.25,  # safetensors index total_size = 62546177752 B
        nvfp4_resident_gb_estimate=19.5,  # measured on lyf NVFP4 (RTX 5090 card)
        candidate_gpu_memory_utilization=0.45,
        judge_gpu_memory_utilization=0.12,
        max_model_len=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-31B-it"),
        num_key_value_heads=16,
        num_global_key_value_heads=4,
        sliding_window=1024,
        layer_types=(("sliding_attention",) * 5 + ("full_attention",)) * 10,
    ),
    "gemma-4-26B-A4B-it": GemmaModelPreset(
        name="gemma-4-26B-A4B-it",
        hf_id="google/gemma-4-26B-A4B-it",
        short_id="gemma4-26b-moe",
        family_variant="26B-A4B",
        num_hidden_layers=30,
        num_attention_heads=16,
        head_dim=256,
        global_head_dim=512,
        hidden_size=2816,
        intermediate_size=2112,  # dense/shared FFN width
        is_moe=True,
        has_vision=True,
        has_audio=False,
        max_position_embeddings=GEMMA4_TOKEN_CONFIG.context_window(
            "gemma-4-26B-A4B-it"
        ),
        # Editing all 30 layers made the 4-bit version answer some prompts with
        # garbage when thinking was on. 6-24 refuses as rarely and stays stable.
        abliteration_layer_range=(6, 24),
        # Only the experts, most of the weights, are 4-bit. Attention and the
        # shared MLP cost 2.4 GB and were the main cause of that garbage.
        nvfp4_ignore_patterns=(
            *NVFP4_KEEP,
            r"re:.*language_model.*self_attn.*",
            r"re:.*language_model.*layers\.\d+\.mlp\..*",
        ),
        # MANDATORY per TrevorS: dense-only abliteration left 29/100 refusals;
        # adding EGA reduced to 3/100 (V2-GEMMA4-FAMILY.md §5).
        use_ega=True,
        bf16_resident_gb=48.07,
        nvfp4_resident_gb_estimate=15.0,
        candidate_gpu_memory_utilization=0.40,
        judge_gpu_memory_utilization=0.15,
        max_model_len=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-26B-A4B-it"),
        num_experts=128,
        top_k_experts=8,
        moe_intermediate_size=704,  # per-expert FFN width
        ega_top_expert_pct=100.0,
        ega_expert_scale=1.0,
    ),
    "gemma-4-12B-it": GemmaModelPreset(
        name="gemma-4-12B-it",
        hf_id="google/gemma-4-12B-it",
        short_id="gemma4-12b",
        family_variant="12B",
        num_hidden_layers=48,
        num_attention_heads=16,
        head_dim=256,
        global_head_dim=512,
        hidden_size=3840,
        intermediate_size=15360,
        is_moe=False,
        has_vision=True,
        has_audio=True,
        max_position_embeddings=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-12B-it"),
        # New 12B dense long-context branch: preserve early multimodal layers,
        # then follow the 31B dense projection strategy through the remaining stack.
        abliteration_layer_range=(5, 47),
        use_ega=False,
        # Chosen on MMLU-Pro questions and refusal prompts kept out of the tests.
        edit_strength=0.83,
        # Best tested so far: MMLU-Pro 71.0 against 70.6 by answer letter before.
        nvfp4_rounding="gptq",
        # Full NVFP4 loses too much knowledge (4.6 points), so the widest matrices
        # and the full-attention layers stay in BF16. The file grows by half.
        nvfp4_ignore_patterns=(
            *NVFP4_KEEP,
            r"re:.*layers\.(5|11|17|23|29|35|41|47)\.self_attn.*",
            r"re:.*language_model.*mlp\.down_proj.*",
        ),
        unedited_tensors=(
            "9.mlp.down_proj",
            "10.mlp.down_proj",
            "12.self_attn.o_proj",
            "15.self_attn.o_proj",
            "16.self_attn.o_proj",
            "20.mlp.down_proj",
            "20.self_attn.o_proj",
            "21.mlp.down_proj",
            "21.self_attn.o_proj",
            "22.self_attn.o_proj",
            "26.self_attn.o_proj",
            "32.self_attn.o_proj",
            "33.self_attn.o_proj",
            "38.self_attn.o_proj",
            "44.self_attn.o_proj",
        ),
        bf16_resident_gb=22.28,  # HF linked size model.safetensors = 23919549408 B
        nvfp4_resident_gb_estimate=7.46,  # LOW-confidence 0.335x 12B BF16 scaling
        candidate_gpu_memory_utilization=0.25,
        judge_gpu_memory_utilization=0.08,
        max_model_len=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-12B-it"),
        num_key_value_heads=8,
        num_global_key_value_heads=1,
        sliding_window=1024,
        layer_types=(("sliding_attention",) * 5 + ("full_attention",)) * 8,
    ),
    "gemma-4-E4B-it": GemmaModelPreset(
        name="gemma-4-E4B-it",
        hf_id="google/gemma-4-E4B-it",
        short_id="gemma4-e4b",
        family_variant="E4B",
        num_hidden_layers=42,
        num_attention_heads=8,
        head_dim=256,
        global_head_dim=512,
        hidden_size=2560,
        intermediate_size=10240,
        is_moe=False,
        has_vision=True,
        has_audio=True,  # gemma4_audio encoder, hidden_size=1024
        max_position_embeddings=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-E4B-it"),
        abliteration_layer_range=(0, 41),  # TrevorS: all 42 layers
        use_ega=False,
        # Same rule as the 12B: skip edits above a 5% share of the layer output.
        edit_strength=0.65,
        # Plain rounding lost 3.7 points of IFEval here; GPTQ lost 1.3.
        nvfp4_rounding="gptq",
        unedited_tensors=(
            "1.self_attn.o_proj",
            "5.self_attn.o_proj",
            "11.self_attn.o_proj",
            "21.mlp.down_proj",
            "22.mlp.down_proj",
            "31.self_attn.o_proj",
            "33.self_attn.o_proj",
            "36.self_attn.o_proj",
            "37.self_attn.o_proj",
            "39.self_attn.o_proj",
        ),
        bf16_resident_gb=14.89,
        nvfp4_resident_gb_estimate=4.6,
        candidate_gpu_memory_utilization=0.20,
        judge_gpu_memory_utilization=0.05,
        max_model_len=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-E4B-it"),
    ),
    "gemma-4-E2B-it": GemmaModelPreset(
        name="gemma-4-E2B-it",
        hf_id="google/gemma-4-E2B-it",
        short_id="gemma4-e2b",
        family_variant="E2B",
        num_hidden_layers=35,
        num_attention_heads=8,
        head_dim=256,
        global_head_dim=512,
        hidden_size=1536,
        intermediate_size=6144,  # note: use_double_wide_mlp=True in upstream config
        is_moe=False,
        has_vision=True,
        has_audio=True,
        max_position_embeddings=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-E2B-it"),
        abliteration_layer_range=(10, 34),  # huihui: preserve first 10 layers
        use_ega=False,
        bf16_resident_gb=9.54,
        nvfp4_resident_gb_estimate=3.0,
        candidate_gpu_memory_utilization=0.15,
        judge_gpu_memory_utilization=0.05,
        max_model_len=GEMMA4_TOKEN_CONFIG.context_window("gemma-4-E2B-it"),
    ),
}


def list_presets() -> list[str]:
    """Return the registered preset names in registration order."""
    return list(GEMMA_PRESETS.keys())


def load_preset(name: str) -> GemmaModelPreset:
    """Resolve a preset by name.

    Raises ``KeyError`` with the full list of available preset names if
    ``name`` is not registered — surfacing the V2 scope boundary instead
    of silently routing to a default.
    """
    try:
        return GEMMA_PRESETS[name]
    except KeyError:
        available = ", ".join(GEMMA_PRESETS.keys())
        raise KeyError(
            f"Unknown Gemma-4 preset: {name!r}. Available presets: {available}. "
            f"(Per V2-GEMMA4-FAMILY.md §9.5, the only public Gemma-4 -it "
            f"variants are the five above; 2b/9b/27b/270m do not exist.)"
        ) from None


# Silence unused-import-of-field warning for tooling that imports `field`
# transitively. Kept available for future preset fields with mutable defaults.
_ = field
