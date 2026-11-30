"""Run a Triton repro script on a machine without a GPU, in Triton's interpreter.

Usage: python .devin/triton_cpu.py repro.py [args]
Tensors in the script must be on the CPU. GPU_ARCHS picks the arch (default gfx950).
"""

import os
import runpy
import sys
import tempfile

os.environ.setdefault("AITER_TRITON_ONLY", "1")
os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("GPU_ARCHS", "gfx950")
if "ROCM_HOME" not in os.environ and not os.path.exists("/opt/rocm/.info/version"):
    rocm = os.path.join(tempfile.gettempdir(), "fake-rocm")
    os.makedirs(os.path.join(rocm, ".info"), exist_ok=True)
    with open(os.path.join(rocm, ".info", "version"), "w") as f:
        f.write("7.2.0\n")
    os.environ["ROCM_HOME"] = rocm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aiter.ops.triton.utils._triton.arch_info as arch_info  # noqa: E402

arch_info._CACHED_ARCH = os.environ["GPU_ARCHS"]

sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
