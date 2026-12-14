import pytest
import torch

from aiter.ops.triton.fusions.activation import fused_silu_mul
from op_tests.triton_tests.utils.activation_ref import silu_exp2_ref

# GLM-4.7-FP8 MoE (e.g. zai-org/GLM-4.7-FP8): moe_intermediate_size=1536, top_k=8.
# Column-parallel TP4: local d = 1536 // 4 = 384, fused silu-mul input last dim = 768.
_GLM47_TP4_LAST = 768
_GLM47_TOP_K = 8

# Kimi-K2.5 MoE (moonshotai/Kimi-K2.5 text_config): moe_intermediate_size=2048, top_k=8.
# TP4: local d = 2048 // 4 = 512, last dim = 1024.
_KIMI_K25_TP4_LAST = 1024
_KIMI_K25_TOP_K = 8


def torch_silu_mul_last_dim_ref(x: torch.Tensor) -> torch.Tensor:
    d = x.size(-1) // 2
    a, b = x[..., :d], x[..., d:]
    return (silu_exp2_ref(a) * b).to(x.dtype)


@pytest.mark.parametrize(
    "shape",
    [
        (4, 64),
        (128, 256),
        (31, 500),
        (2, 16, 128),
        (1, 3, 7, 32),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("use_explicit_out", [False, True])
def test_fused_silu_mul(shape, dtype, use_explicit_out):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype, device="cuda")
    ref = torch_silu_mul_last_dim_ref(x)
    if use_explicit_out:
        out = torch.empty_like(ref)
        fused_silu_mul(x, out)
    else:
        out = fused_silu_mul(x)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "n_rows,last_dim",
    [
        # Decode M=4 → rows M * top_k
        pytest.param(4 * _GLM47_TOP_K, _GLM47_TP4_LAST, id="glm47_tp4_decode4"),
        pytest.param(
            4 * _KIMI_K25_TOP_K, _KIMI_K25_TP4_LAST, id="kimi_k25_tp4_decode4"
        ),
        # Medium prefill / batched decode
        pytest.param(256 * _GLM47_TOP_K, _GLM47_TP4_LAST, id="glm47_tp4_rows256x8"),
        pytest.param(
            256 * _KIMI_K25_TOP_K, _KIMI_K25_TP4_LAST, id="kimi_k25_tp4_rows256x8"
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_silu_mul_tp4_moe_shapes(n_rows, last_dim, dtype):
    """MoE fused silu×mul tensor as (tokens * top_k, 2 * local_d) under TP4."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    shape = (n_rows, last_dim)
    x = torch.randn(shape, dtype=dtype, device="cuda")
    ref = torch_silu_mul_last_dim_ref(x)
    out = fused_silu_mul(x)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "n_rows,last_dim",
    [
        pytest.param(
            (8190 + 3) * _GLM47_TOP_K,
            _GLM47_TP4_LAST,
            id="glm47_tp4_pref8190_dec3",
        ),
        pytest.param(
            (7235 + 3) * _GLM47_TOP_K,
            _GLM47_TP4_LAST,
            id="glm47_tp4_pref7235_dec3",
        ),
        pytest.param(
            (8190 + 3) * _KIMI_K25_TOP_K,
            _KIMI_K25_TP4_LAST,
            id="kimi_k25_tp4_pref8190_dec3",
        ),
        pytest.param(
            (7235 + 3) * _KIMI_K25_TOP_K,
            _KIMI_K25_TP4_LAST,
            id="kimi_k25_tp4_pref7235_dec3",
        ),
    ],
)
def test_fused_silu_mul_tp4_prefill_bf16(n_rows, last_dim):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    dtype = torch.bfloat16
    shape = (n_rows, last_dim)
    x = torch.randn(shape, dtype=dtype, device="cuda")
    ref = torch_silu_mul_last_dim_ref(x)
    out = fused_silu_mul(x)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


def test_fused_silu_mul_row_offset_past_int32():
    """Input row offsets reach 2**31 elements on the last row (upstream issue 9713)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n_rows, d = 262_145, 4096
    assert (n_rows - 1) * 2 * d >= 2**31
    x_bytes = n_rows * 3 * d * torch.finfo(torch.float16).bits // 8
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < 2 * x_bytes:
        pytest.skip(f"needs {2 * x_bytes / 2**30:.1f} GiB free")

    torch.manual_seed(0)
    x = torch.randn((n_rows, 2 * d), dtype=torch.float16, device="cuda")
    out = fused_silu_mul(x)
    chunk = 32_768
    for start in range(0, n_rows, chunk):
        torch.testing.assert_close(
            out[start : start + chunk],
            torch_silu_mul_last_dim_ref(x[start : start + chunk]),
            rtol=1e-2,
            atol=1e-2,
        )
