import pytest
import torch

from aiter.ops.triton.softmax import softmax
from aiter.ops.triton.utils.types import str_to_torch_dtype


# pytest
@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "M, N",
    [
        (1823, 781),
        (1, 1),
        (128, 1),
        (1, 128),
        (8192, 8192),
        (4096, 8192),
        (359, 1),
        (1, 359),
        (1, 131072),
        (1, 89999),
    ],
)
def test_softmax(M, N, dtype):
    dtype = str_to_torch_dtype[dtype]
    torch.manual_seed(0)
    x = torch.randn(M, N, dtype=dtype, device="cuda")
    y_triton = softmax(x)
    y_torch = torch.softmax(x, axis=1)

    if dtype in (torch.float16, torch.bfloat16):
        atol, rtol = 1e-2, 1e-2
    else:
        # float32 typically can be tighter
        atol, rtol = 1e-5, 1e-5

    torch.testing.assert_close(y_triton, y_torch, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
def test_softmax_masked_first_blocks(dtype):
    """Rows whose first blocks are all -inf must not give NaN (ROCm/aiter#8142)."""
    dtype = str_to_torch_dtype[dtype]
    torch.manual_seed(0)
    block = 65536 // torch.tensor([], dtype=dtype).element_size()
    M, N = 4, 2 * block + 1
    x = torch.randn(M, N, dtype=dtype, device="cuda")
    x[:, : 2 * block] = float("-inf")
    x[1, block + 7] = 1.0
    y_triton = softmax(x)
    y_torch = torch.softmax(x.float(), axis=1).to(dtype)

    assert not torch.isnan(y_triton).any(), "softmax output has NaN"
    torch.testing.assert_close(y_triton, y_torch, atol=1e-2, rtol=1e-2)
