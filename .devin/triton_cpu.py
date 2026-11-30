"""Run a Triton repro script on a machine without a GPU, in Triton's interpreter.

Usage: python .devin/triton_cpu.py repro.py [args]
Tensors in the script must be on the CPU. GPU_ARCHS picks the arch (default
gfx950) and CU_NUM the compute-unit count (default 256, the gfx950 count).
"""

import os
import runpy
import sys

os.environ["AITER_TRITON_ONLY"] = "1"
os.environ["TRITON_INTERPRET"] = "1"
os.environ.setdefault("GPU_ARCHS", "gfx950")
if "ROCM_HOME" not in os.environ and not os.path.exists("/opt/rocm/.info/version"):
    rocm = os.path.join(os.path.expanduser("~"), ".cache", "aiter-fake-rocm")
    os.makedirs(os.path.join(rocm, ".info"), exist_ok=True)
    with open(os.path.join(rocm, ".info", "version"), "w") as f:
        f.write("7.2.0\n")
    os.environ["ROCM_HOME"] = rocm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aiter.ops.triton.utils._triton.arch_info as arch_info  # noqa: E402

import aiter.ops.triton.utils.device_info as device_info  # noqa: E402

arch_info._CACHED_ARCH = os.environ["GPU_ARCHS"]
# The real get_num_sms asks rocminfo, then torch.cuda; neither exists here.
device_info.get_num_sms = lambda: int(os.environ.get("CU_NUM", "256"))

sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")
