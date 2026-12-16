"""GPTQ must land on NVFP4's grid and beat plain rounding on real inputs."""

import pytest
import torch

from kleinpanic import nvfp4_gptq as gptq


def _inputs(width, count=600):
    mix = torch.randn(width, width) / width**0.5
    return torch.randn(count, width) @ (mix + 0.3 * torch.eye(width))


def test_levels_match_the_format():
    x = torch.tensor([0.2, 0.3, 1.74, 1.76, 2.4, 3.6, 4.9, 5.1, 9.0, -0.8])
    want = torch.tensor([0, 0.5, 1.5, 2, 2, 4, 4, 6, 6, -1])
    assert torch.equal(gptq.round_fp4(x), want)


@pytest.mark.parametrize("width", [64, 272])
def test_output_error_is_lower_than_nearest_rounding(width):
    torch.manual_seed(1)
    weight, x = torch.randn(40, width) * 0.02, _inputs(width)
    rounded, scales, shared = gptq.solve(weight, x.T @ x)
    step = (scales / shared).repeat_interleave(16, 1)
    levels = rounded / step
    assert torch.allclose(levels, gptq.round_fp4(levels), atol=1e-4)
    # Scales must survive being stored as E4M3 and BF16 weights must not drift.
    assert torch.equal(scales.to(torch.float8_e4m3fn).float(), scales)
    stored = rounded.to(torch.bfloat16).float() / step
    assert torch.equal(gptq.round_fp4(stored), gptq.round_fp4(levels))
    plain = gptq.round_fp4(weight / step) * step
    error = ((rounded - weight) @ x.T).square().sum()
    assert error < 0.7 * ((plain - weight) @ x.T).square().sum()


def test_unused_inputs_do_not_break_it():
    torch.manual_seed(2)
    x = _inputs(32)
    x[:, 5] = 0
    rounded, _, _ = gptq.solve(torch.randn(8, 32), x.T @ x)
    assert torch.isfinite(rounded).all()


def test_fused_layers_share_one_scale_and_passes_respect_memory():
    torch.manual_seed(3)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(32, 16, bias=False)
            self.k_proj = torch.nn.Linear(32, 8, bias=False)
            self.o_proj = torch.nn.Linear(16, 32, bias=False)

        def forward(self, x):
            return x + self.o_proj(self.q_proj(x)) + self.k_proj(x).sum()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(Block() for _ in range(2))

        def forward(self, input_ids, use_cache, logits_to_keep):
            for layer in self.layers:
                input_ids = layer(input_ids)

    model = Model()
    layers = {n: m for n, m in model.named_modules() if hasattr(m, "in_features")}
    assert gptq.fused(layers)[0] == ["layers.0.q_proj", "layers.0.k_proj"]
    gptq.apply(model, layers, [_inputs(32)[None]], memory=4.0 * 32**2)
    for block in model.layers:
        q, k = block.q_proj._nvfp4_scales, block.k_proj._nvfp4_scales
        assert q[1] == k[1] and q[0].shape == (16, 2) and k[0].shape == (8, 2)
