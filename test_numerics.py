"""Independent forward and gradient checks for contiguous channel groups."""
import pytest
import torch

from megatron.model.norms import RMSNorm


@pytest.mark.parametrize("groups", [1, 3, 12])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_norm_and_gradients(groups, dtype):
    torch.manual_seed(41)
    x = torch.randn(3, 2, 24).to(dtype)[..., ::2]
    x[0, 0] = 0
    x[1] *= 4
    x.requires_grad_()
    scale = torch.linspace(0.25, 2.0, 12)
    norm = RMSNorm(12, eps=1e-4, num_groups=groups)
    with torch.no_grad():
        norm.scale.copy_(scale)
    output = norm(x)
    upstream = torch.randn_like(output)
    dx, dw = torch.autograd.grad(output, (x, norm.scale), upstream)

    # Sum each slice separately in FP64, including an all-zero token.
    reference_x = x.detach().double().requires_grad_()
    reference_scale = scale.double().requires_grad_()
    blocks = []
    for block in reference_x.chunk(groups, dim=-1):
        denominator = (block.square().sum(-1, keepdim=True) / block.size(-1) + 1e-4).sqrt()
        blocks.append(block / denominator)
    reference = torch.cat(blocks, dim=-1) * reference_scale
    gx, gw = torch.autograd.grad(reference, (reference_x, reference_scale), upstream.double())
    torch.testing.assert_close(output, reference.to(dtype), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx.float(), gx.to(dtype).float(), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(dw.double(), gw, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("shape", [(0, 3, 12), (2, 0, 12)])
@pytest.mark.parametrize("groups", [1, 3])
def test_empty_batch_or_sequence(shape, groups):
    norm = RMSNorm(12, num_groups=groups)
    x = torch.empty(shape, requires_grad=True)
    y = norm(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad.shape == x.shape
    assert torch.count_nonzero(norm.scale.grad) == 0
