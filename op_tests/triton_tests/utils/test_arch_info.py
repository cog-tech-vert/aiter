# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for `aiter.ops.triton.utils._triton.arch_info` on hosts without a GPU.

The tests replace the Triton driver, so they run on the CPU and on the GPU.
"""

import os
import subprocess
import sys
import types

import pytest

from aiter.ops.triton.utils._triton import arch_info

_NO_DRIVER = "0 active drivers ([]). There should only be one."


def _driver(arch=None):
    def get_current_target():
        if arch is None:
            raise RuntimeError(_NO_DRIVER)
        return types.SimpleNamespace(arch=arch)

    active = types.SimpleNamespace(get_current_target=get_current_target)
    runtime = types.SimpleNamespace(driver=types.SimpleNamespace(active=active))
    return types.SimpleNamespace(runtime=runtime)


def _jax(get_arch_details=None):
    gpu_triton = types.ModuleType("jax._src.lib.gpu_triton")
    if get_arch_details is not None:
        gpu_triton.get_arch_details = get_arch_details
    lib = types.ModuleType("jax._src.lib")
    lib.gpu_triton = gpu_triton
    src = types.ModuleType("jax._src")
    src.lib = lib
    jax = types.ModuleType("jax")
    jax._src = src
    return {
        "jax": jax,
        "jax._src": src,
        "jax._src.lib": lib,
        "jax._src.lib.gpu_triton": gpu_triton,
    }


@pytest.fixture
def host(monkeypatch):
    """Set the GPU arch of the host (None: no GPU), AITER_ARCH and JAX."""

    def make(gpu_arch=None, aiter_arch=None, jax=None):
        monkeypatch.setattr(arch_info, "triton", _driver(gpu_arch))
        monkeypatch.setattr(arch_info, "_CACHED_ARCH", None)
        if aiter_arch is None:
            monkeypatch.delenv("AITER_ARCH", raising=False)
        else:
            monkeypatch.setenv("AITER_ARCH", aiter_arch)
        for name in [m for m in sys.modules if m == "jax" or m.startswith("jax.")]:
            monkeypatch.delitem(sys.modules, name)
        for name, module in (jax or {}).items():
            monkeypatch.setitem(sys.modules, name, module)

    return make


def test_no_gpu_error_names_the_cause(host):
    host()
    with pytest.raises(RuntimeError, match="No GPU is visible.*AITER_ARCH"):
        arch_info.get_arch()


def test_no_gpu_error_is_an_import_error(host):
    # Optional imports such as `aiter.ops.triton.quant` catch ImportError.
    host()
    with pytest.raises(ImportError):
        arch_info.get_arch()


def test_aiter_arch_without_gpu(host):
    host(aiter_arch="gfx950")
    assert arch_info.get_arch() == "gfx950"
    assert arch_info.is_fp4_avail()
    assert arch_info.is_cdna4()


def test_aiter_arch_overrides_gpu(host):
    host(gpu_arch="gfx942", aiter_arch="gfx1250")
    assert arch_info.get_arch() == "gfx1250"


def test_gpu_arch_without_aiter_arch(host):
    host(gpu_arch="gfx942")
    assert arch_info.get_arch() == "gfx942"


def test_jax_triton_arch(host):
    host(jax=_jax(lambda device: "gfx942:sramecc+:xnack-"))
    assert arch_info.get_arch() == "gfx942"


def test_cpu_only_jaxlib(host):
    # Without a GPU plugin, jaxlib.gpu_triton has no get_arch_details.
    host(jax=_jax())
    with pytest.raises(RuntimeError, match="No GPU is visible.*AITER_ARCH"):
        arch_info.get_arch()


def test_import_reads_aiter_arch():
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    code = (
        "from aiter.ops.triton.utils._triton import arch_info;"
        "print(arch_info._CACHED_ARCH)"
    )
    env = dict(os.environ, AITER_ARCH="gfx1250", PYTHONPATH=repo)
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "gfx1250"
