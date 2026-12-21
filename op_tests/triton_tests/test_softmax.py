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


def test_softmax_row_offset_past_int32():
    """Row offsets reaching 2**31 elements do not overflow int32 (upstream issue 9716)."""
    stride = 1 << 30
    n_cols = 16
    buf_elems = (1 << 32) + n_cols
    buf_bytes = buf_elems * torch.finfo(torch.float16).bits // 8
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        if free < buf_bytes + (256 << 20):
            pytest.skip(f"needs {(buf_bytes + (256 << 20)) / 2**30:.1f} GiB free")

    buf = torch.empty(buf_elems, dtype=torch.float16, device="cuda")
    # Sentinel at -2**31 elements from x (the wrapped int32 offset for row 2).
    buf[:n_cols] = 0.0
    buf[0] = 10.0

    x = buf.as_strided((3, n_cols), (stride, 1), storage_offset=1 << 31)
    x[0].zero_()
    x[0, 1] = 10.0
    x[1].zero_()
    x[1, 2] = 10.0
    x[2].zero_()
    x[2, -1] = 10.0

    y_triton = softmax(x)
    y_torch = torch.softmax(x, axis=1)
    torch.testing.assert_close(y_triton, y_torch, atol=1e-2, rtol=1e-2)
