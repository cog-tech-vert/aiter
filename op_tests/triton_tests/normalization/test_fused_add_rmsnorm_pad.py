import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.normalization.fused_add_rmsnorm_pad import fused_add_rmsnorm_pad
from aiter.ops.triton.normalization.rmsnorm import rmsnorm2d_fwd_with_add
from aiter.ops.triton.utils._triton.arch_info import get_arch


def generate_inputs(M, N, has_res, dtype):
    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=dtype, device="cuda")
    weight = torch.randn((N,), dtype=dtype, device="cuda")
    res = torch.randn((M, N), dtype=dtype, device="cuda") if has_res else None
    return x, weight, res


def run_torch(x, weight, eps=1e-6, res=None, pad_to_multiple=0):
    dtype = x.dtype
    x = x.to(torch.float32)
    if res is not None:
        res = (x + res.to(torch.float32)).to(dtype)
        x = res.to(torch.float32)
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * weight * torch.rsqrt(variance + eps)
    N = x.shape[-1]
    if pad_to_multiple > 0:
        pad = (N + pad_to_multiple - 1) // pad_to_multiple * pad_to_multiple - N
        if pad > 0:
            x = F.pad(x, (0, pad, 0, 0), "constant", 0.0)
    x = x.to(dtype)
    if res is not None:
        return x, res
    return x


@pytest.mark.parametrize("M", [1, 4, 8, 16, 32, 256, 8192])
@pytest.mark.parametrize("N", [4, 16, 320, 640, 2880])
@pytest.mark.parametrize("has_res", [False, True])
@pytest.mark.parametrize("pad_to_multiple", [0, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("backend", [None, "gluon", "triton"])
def test_mul_add(
    M: int,
    N: int,
    has_res: bool,
    pad_to_multiple: int,
    dtype,
    backend: str | None,
):

    if backend == "gluon" and get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Gluon kernel is only supported on gfx1250")

    x, weight, res = generate_inputs(M, N, has_res, dtype)

    if has_res:
        x_torch, res_torch = run_torch(x, weight, 1e-6, res, pad_to_multiple)
        x_triton, res_triton = fused_add_rmsnorm_pad(
            x, weight, 1e-6, res, pad_to_multiple, backend
        )
    else:
        x_torch = run_torch(x, weight, 1e-6, res, pad_to_multiple)
        x_triton = fused_add_rmsnorm_pad(x, weight, 1e-6, res, pad_to_multiple, backend)

    torch.testing.assert_close(x_torch.to(dtype), x_triton)
    if has_res:
        torch.testing.assert_close(res_torch.to(dtype), res_triton)


@pytest.mark.parametrize("M, N, pad_to_multiple", [(8, 96, 128), (16, 320, 256)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("backend", [None, "gluon", "triton"])
def test_fused_add_rmsnorm_pad_matches_unfused(
    M: int,
    N: int,
    pad_to_multiple: int,
    dtype,
    backend: str | None,
):
    if backend == "gluon" and get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Gluon kernel is only supported on gfx1250")

    x, weight, res = generate_inputs(M, N, True, dtype)
    eps = 1e-6

    out_fused, res_fused = fused_add_rmsnorm_pad(
        x, weight, eps, res=res, x_pad_to_multiple=pad_to_multiple, backend=backend
    )

    out_unfused = torch.empty((M, N), dtype=dtype, device="cuda")
    res_unfused = torch.empty((M, N), dtype=dtype, device="cuda")
    rmsnorm2d_fwd_with_add(out_unfused, x, res, res_unfused, weight, eps)
    pad = (N + pad_to_multiple - 1) // pad_to_multiple * pad_to_multiple - N
    if pad > 0:
        out_unfused = F.pad(out_unfused, (0, pad, 0, 0), "constant", 0.0)

    is_gluon = backend == "gluon" or (
        backend is None and get_arch() in ("gfx1250", "gfx1250-strict")
    )
    tol = 1e-4 if is_gluon else 0
    torch.testing.assert_close(out_fused, out_unfused, atol=tol, rtol=tol)
    torch.testing.assert_close(res_fused, res_unfused, atol=0, rtol=0)
