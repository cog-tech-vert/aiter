# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.gated_delta_net.gated_delta_rule import (
    fused_recurrent_gated_delta_rule,
)


def _recurrent_gated_delta_rule_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    if HV > H:
        q = q.repeat_interleave(HV // H, dim=2)
        k = k.repeat_interleave(HV // H, dim=2)
    if scale is None:
        scale = K**-0.5

    q_f = q.to(torch.float32) * scale
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    beta_f = beta.to(torch.float32)
    headwise_beta = beta.ndim != v.ndim

    h = (
        initial_state.to(torch.float32).clone()
        if initial_state is not None
        else torch.zeros((B, HV, K, V), dtype=torch.float32, device=v.device)
    )
    o = torch.empty((B, T, HV, V), dtype=torch.float32, device=v.device)

    for t in range(T):
        b_q = q_f[:, t]
        b_k = k_f[:, t]
        b_v = v_f[:, t]
        b_beta = beta_f[:, t].unsqueeze(-1) if headwise_beta else beta_f[:, t]

        if g is not None:
            h = h * g[:, t].to(torch.float32).exp()[..., None, None]
        if gk is not None:
            h = h * gk[:, t].to(torch.float32).exp()[..., None]
        if gv is not None:
            h = h * gv[:, t].to(torch.float32).exp()[..., None, :]

        b_v = b_beta * (b_v - (h * b_k[..., None]).sum(dim=-2))
        h = h + b_k[..., None] * b_v[..., None, :]
        o[:, t] = (h * b_q[..., None]).sum(dim=-2)

    return o.to(v.dtype), (h if output_final_state else None)


@pytest.mark.parametrize("K, V", [(48, 8), (60, 12)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_fused_recurrent_gk_non_pow2_k_no_oob_nan(K: int, V: int, dtype: torch.dtype):
    B, T, H = 1, 2, 2
    q = torch.ones((B, T, H, K), dtype=dtype, device="cuda")
    k = torch.ones((B, T, H, K), dtype=dtype, device="cuda")
    v = torch.ones((B, T, H, V), dtype=dtype, device="cuda")
    beta = torch.ones((B, T, H), dtype=dtype, device="cuda")

    # Head 1 starts with 100.0; an unmasked gk load for head 0 reads into head 1
    # on padded lane K, overflows exp(100.0) -> inf, and poisons head 0 with NaN.
    gk = torch.full((B, T, H, K), -0.5, dtype=torch.float32, device="cuda")
    gk[0, 0, 1, 0] = 100.0

    o, ht = fused_recurrent_gated_delta_rule(
        q, k, v, gk=gk, beta=beta, output_final_state=True
    )

    ref_o, ref_ht = _recurrent_gated_delta_rule_ref(
        q[:, :, :1],
        k[:, :, :1],
        v[:, :, :1],
        beta[:, :, :1],
        gk=gk[:, :, :1],
        output_final_state=True,
    )

    assert torch.isfinite(o[:, :, 0]).all()
    assert torch.isfinite(ht[:, 0]).all()
    atol = 1e-2 if dtype == torch.float16 else 1e-4
    rtol = 1e-2 if dtype == torch.float16 else 1e-4
    torch.testing.assert_close(o[:, :, :1], ref_o, rtol=rtol, atol=atol)
    torch.testing.assert_close(ht[:, :1], ref_ht, rtol=rtol, atol=atol)


@pytest.mark.parametrize("K, V", [(48, 12), (24, 20)])
def test_fused_recurrent_gk_gv_trailing_sentinel(K: int, V: int):
    B, T, H = 1, 2, 2
    torch.manual_seed(0)
    q = torch.randn((B, T, H, K), dtype=torch.float32, device="cuda") * 0.25
    k = torch.randn((B, T, H, K), dtype=torch.float32, device="cuda") * 0.25
    v = torch.randn((B, T, H, V), dtype=torch.float32, device="cuda") * 0.25
    beta = torch.rand((B, T, H), dtype=torch.float32, device="cuda") * 0.5

    # Place NaN sentinels immediately past the end of gk and gv backing buffers.
    gk_buf = torch.full(
        (B * T * H * K + 64,), float("nan"), dtype=torch.float32, device="cuda"
    )
    gk = gk_buf[: B * T * H * K].view(B, T, H, K)
    gk.copy_(-0.5 * torch.rand((B, T, H, K), dtype=torch.float32, device="cuda"))

    gv_buf = torch.full(
        (B * T * H * V + 64,), float("nan"), dtype=torch.float32, device="cuda"
    )
    gv = gv_buf[: B * T * H * V].view(B, T, H, V)
    gv.copy_(-0.5 * torch.rand((B, T, H, V), dtype=torch.float32, device="cuda"))

    o, ht = fused_recurrent_gated_delta_rule(
        q, k, v, gk=gk, gv=gv, beta=beta, output_final_state=True
    )
    ref_o, ref_ht = _recurrent_gated_delta_rule_ref(
        q, k, v, beta, gk=gk, gv=gv, output_final_state=True
    )

    torch.testing.assert_close(o, ref_o, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ht, ref_ht, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "B, T, H, HV, K, V, use_g, use_gk, use_gv",
    [
        (2, 4, 2, 2, 48, 12, False, True, False),
        (2, 4, 2, 2, 48, 12, False, False, True),
        (2, 4, 2, 2, 48, 12, False, True, True),
        (1, 3, 2, 4, 24, 20, True, True, True),
    ],
)
def test_fused_recurrent_gk_gv_matches_ref(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    use_g: bool,
    use_gk: bool,
    use_gv: bool,
):
    torch.manual_seed(42)
    q = torch.randn((B, T, H, K), dtype=torch.float32, device="cuda") * 0.25
    k = torch.randn((B, T, H, K), dtype=torch.float32, device="cuda") * 0.25
    v = torch.randn((B, T, HV, V), dtype=torch.float32, device="cuda") * 0.25
    beta = torch.rand((B, T, HV), dtype=torch.float32, device="cuda") * 0.5
    h0 = torch.randn((B, HV, K, V), dtype=torch.float32, device="cuda") * 0.25
    g = (
        -0.5 * torch.rand((B, T, HV), dtype=torch.float32, device="cuda")
        if use_g
        else None
    )
    gk = (
        -0.5 * torch.rand((B, T, HV, K), dtype=torch.float32, device="cuda")
        if use_gk
        else None
    )
    gv = (
        -0.5 * torch.rand((B, T, HV, V), dtype=torch.float32, device="cuda")
        if use_gv
        else None
    )

    o, ht = fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
    )
    ref_o, ref_ht = _recurrent_gated_delta_rule_ref(
        q,
        k,
        v,
        beta,
        g=g,
        gk=gk,
        gv=gv,
        initial_state=h0,
        output_final_state=True,
    )

    torch.testing.assert_close(o, ref_o, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ht, ref_ht, rtol=1e-4, atol=1e-4)
