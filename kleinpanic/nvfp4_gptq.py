"""GPTQ rounding for NVFP4 weights.

Plain NVFP4 rounds every weight to its nearest 4-bit value. GPTQ rounds one
column at a time and corrects the columns that follow, so the layer's output on
real text changes less. The file format and size stay the same.

Method: https://arxiv.org/abs/2210.17323. Layers that vLLM fuses (q/k/v and
gate/up) share their input and one global scale, so they are solved together.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

import torch

GROUP, BLOCK = 16, 128
LARGEST, SCALE_MAX = 6.0, 448.0  # biggest NVFP4 value and biggest E4M3 scale
SMALLEST_SCALE = 2.0**-6


def round_fp4(x: torch.Tensor) -> torch.Tensor:
    """Nearest of 0, 0.5, 1, 1.5, 2, 3, 4 and 6, with sign."""
    size = x.abs()
    small = (size * 2).round() / 2
    middle = size.round()
    large = ((size / 2).round() * 2).clamp_max(LARGEST)
    return torch.where(size < 2, small, torch.where(size < 4, middle, large)) * x.sign()


def _scales(group: torch.Tensor, weight: torch.Tensor, shared: float) -> torch.Tensor:
    """Per-row scale with the least weighted error, among values E4M3 can hold."""
    shrink = torch.linspace(1, 0.6, 21, device=group.device)
    raw = group.abs().amax(1, keepdim=True) / LARGEST * shared * shrink
    # Corrections can push a value past the shared maximum; E4M3 would make it NaN.
    held = raw.clamp(SMALLEST_SCALE, SCALE_MAX).to(torch.float8_e4m3fn).float()
    step = (held / shared).unsqueeze(-1)
    values = group.unsqueeze(1)
    error = ((round_fp4(values / step) * step - values).square() * weight).sum(-1)
    return held.gather(1, error.argmin(1, keepdim=True)).squeeze(1)


def solve(
    weight: torch.Tensor, gram: torch.Tensor, damp: float = 0.01
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return rounded weights, their E4M3 scales and the shared global scale.

    ``gram`` is the sum of x·xᵀ over the layer's inputs; it is overwritten.
    """
    work = weight.float().clone()
    rows, columns = work.shape
    if columns % GROUP:
        raise ValueError("NVFP4 needs a multiple of 16 inputs")
    shared = SCALE_MAX * LARGEST / float(work.abs().max().clamp_min(1e-12))
    diagonal = gram.diagonal()
    unused = diagonal == 0
    diagonal[unused] = 1
    # Inputs that never fire tell us nothing; they still round to nearest.
    mean = float(diagonal.mean())
    for attempt in range(4):
        trial = gram.clone()
        trial.diagonal().add_(damp * 10**attempt * mean)
        lower, failed = torch.linalg.cholesky_ex(trial)
        del trial
        if not failed:
            inverse = torch.cholesky_inverse(lower)
            upper, failed = torch.linalg.cholesky_ex(inverse, upper=True)
            del inverse, lower
            if not failed:
                break
    else:
        raise ValueError("the input statistics cannot be inverted")
    importance = upper.diagonal().square().reciprocal()
    rounded = torch.empty_like(work)
    scales = torch.empty(rows, columns // GROUP, device=work.device)
    for start in range(0, columns, BLOCK):
        stop = min(start + BLOCK, columns)
        block, factor = work[:, start:stop], upper[start:stop, start:stop]
        errors = torch.zeros_like(block)
        for first in range(0, stop - start, GROUP):
            last = first + GROUP
            held = _scales(
                block[:, first:last], importance[start + first : start + last], shared
            )
            scales[:, (start + first) // GROUP] = held
            step = held / shared
            for i in range(first, last):
                column = block[:, i]
                value = round_fp4(column / step) * step
                rounded[:, start + i] = value
                error = (column - value) / factor[i, i]
                errors[:, i] = error
                if i + 1 < last:
                    block[:, i + 1 : last] -= torch.outer(
                        error, factor[i, i + 1 : last]
                    )
            block[:, last:] -= errors[:, first:last] @ factor[first:last, last:]
        work[:, stop:] -= errors @ upper[start:stop, stop:]
    return rounded, scales, shared


def fused(names: Iterable[str]) -> list[list[str]]:
    """Group layers that see the same input and load into one vLLM matrix."""
    groups: dict[str, list[str]] = {}
    for name in names:
        key = re.sub(r"\.[qkv]_proj$", ".qkv", name)
        key = re.sub(r"\.(gate|up)_proj$", ".gate_up", key)
        groups.setdefault(key, []).append(name)
    return list(groups.values())


def apply(model: Any, layers: Mapping[str, Any], batches: list, memory: float) -> None:
    """Round ``layers`` in place, in passes that each fit ``memory`` bytes.

    Each pass measures inputs with all earlier layers already rounded. The chosen
    scales are left on every layer as ``_nvfp4_scales`` for the converter.
    """
    waiting = fused(layers)
    while waiting:
        batch, used = [], 0.0
        while waiting:
            size = 4.0 * layers[waiting[0][0]].in_features ** 2
            if batch and used + size > memory:
                break
            batch.append(waiting.pop(0))
            used += size
        grams: dict[str, torch.Tensor] = {}

        def watch(name, grams=grams):
            def hook(_, args):
                x = args[0].detach().flatten(0, -2).float()
                if name not in grams:
                    width = x.shape[1]
                    grams[name] = torch.zeros(width, width, device=x.device)
                grams[name].addmm_(x.T, x)

            return hook

        hooks = [layers[g[0]].register_forward_pre_hook(watch(g[0])) for g in batch]
        with torch.no_grad():
            for ids in batches:
                model(input_ids=ids, use_cache=False, logits_to_keep=1)
        for hook in hooks:
            hook.remove()
        for group in batch:
            members = [layers[name] for name in group]
            if group[0] not in grams:
                raise ValueError(f"{group[0]} was never used")
            with torch.no_grad():
                joined = torch.cat([m.weight.data for m in members])
                rounded, scales, shared = solve(joined, grams.pop(group[0]))
                at = 0
                for member in members:
                    rows = member.weight.shape[0]
                    part = slice(at, at + rows)
                    member.weight.data.copy_(rounded[part])
                    member._nvfp4_scales = (scales[part].clone(), shared)
                    at += rows
        print(f"GPTQ: {len(waiting)} groups left", flush=True)
