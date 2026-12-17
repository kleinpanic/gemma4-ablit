"""Single-source HF model-loader + tokenizer-compat helpers (DUP-LOADER / DUP-TOKENIZER).

Consolidation 2026-06-24 (DEAD-DUPLICATE-AUDIT §2a/§2b, no-duplicate-kernel guard).

These helpers were copy-pasted into BOTH ``kleinpanic/abliterate.py`` and
``kleinpanic/eval_harness.py``. Drift between the copies is the exact divergence
class that broke prior Stage-5 runs: the abliteration path and the eval path could
silently pick a DIFFERENT model loader for the same model (diverging vision-tower
handling) or apply the tokenizer ``extra_special_tokens`` config in one round-trip
but not the other — corrupting the abliteration<->eval comparison.

This module is the ONE canonical home. ``abliterate`` and ``eval_harness`` import
these names, so ``abliterate.X`` and ``eval_harness.X`` both resolve to the single
definition here (no behavior lost, no second copy to drift).

The arch-detection (``config_requires_image_text``) deliberately stays in
``abliterate`` — it is public, tested, and reused by ``quantize`` — and is imported
lazily here to avoid an import cycle (``abliterate`` imports this module at load
time; a top-level import back would cycle).
"""

from __future__ import annotations


import json


from pathlib import Path


from typing import Any, Mapping, Sequence


def _select_hf_model_loader(transformers_module: Any, config: Any) -> Any:
    """Pick the HF ``from_pretrained`` callable for ``config``.

    Returns ``AutoModelForImageTextToText.from_pretrained`` for image-text /
    conditional-generation architectures (Gemma-4 multimodal round-trip per
    CLAUDE.md), else ``AutoModelForCausalLM.from_pretrained``. Arch detection is
    the shared ``abliterate.config_requires_image_text`` so abliteration, eval, and
    the quantizer's model-class resolver never disagree.
    """

    from kleinpanic.abliterate import config_requires_image_text

    if config_requires_image_text(config):
        image_text_loader = getattr(
            transformers_module,
            "AutoModelForImageTextToText",
            None,
        )
        if image_text_loader is not None:
            return image_text_loader.from_pretrained
    return transformers_module.AutoModelForCausalLM.from_pretrained


def _tokenizer_extra_special_tokens_kwargs(model_path: str | Path) -> dict[str, Any]:
    config_path = Path(model_path) / "tokenizer_config.json"
    if not config_path.is_file():
        return {}
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, Mapping):
        return {}
    extra_special_tokens = payload.get("extra_special_tokens")
    if not isinstance(extra_special_tokens, list):
        return {}
    return {
        "extra_special_tokens": _coerce_extra_special_tokens_mapping(
            extra_special_tokens
        )
    }


def _coerce_extra_special_tokens_mapping(tokens: Sequence[object]) -> dict[str, str]:
    mapped: dict[str, str] = {}
    for index, token in enumerate(tokens, start=1):
        if not isinstance(token, str) or not token:
            continue
        key = _extra_special_token_key(token, index=index)
        if key in mapped:
            key = f"{key.removesuffix('_token')}_{index}_token"
        mapped[key] = token
    return mapped


def _extra_special_token_key(token: str, *, index: int) -> str:
    token_name = token.strip().strip("<>|")
    normalized = "".join(
        character.lower() if character.isalnum() else "_" for character in token_name
    )
    collapsed = "_".join(part for part in normalized.split("_") if part)
    if not collapsed:
        collapsed = f"extra_{index}"
    if not collapsed.endswith("_token"):
        collapsed = f"{collapsed}_token"
    return collapsed


def _tokenizer_has_chat_template(tokenizer: Any) -> bool:
    chat_template = getattr(tokenizer, "chat_template", None)
    if isinstance(chat_template, Mapping):
        return bool(chat_template)
    return bool(str(chat_template or "").strip())


def _move_tokenized_to_model_device(tokenized: Any, model: Any) -> Any:
    device = None
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            # parameters() is duck-typed (object); the except guards a
            # non-iterator return. type: ignore narrows for next().
            device = next(parameters()).device  # type: ignore[arg-type]
        except (StopIteration, TypeError):
            device = None
    if device is not None and hasattr(tokenized, "to"):
        return tokenized.to(device)
    return tokenized
