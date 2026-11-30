# Agent instructions: cog-tech-vert/aiter (fork of ROCm/aiter)

PRs go to this fork only. Never open PRs, issues or comments on `ROCm/aiter`.
Issue numbers (`#8136`) refer to `ROCm/aiter`; read them with `gh issue view N -R ROCm/aiter`.
In PR titles, PR descriptions, comments and commit messages, write "upstream issue 8136": never `ROCm/aiter#8136`, `#8136` or the issue URL, because GitHub then posts a link to our PR on the ROCm issue.

For anything under `aiter/ops/triton/` or `op_tests/triton_tests/`, read
`aiter/ops/triton/AGENTS.md` and the files it lists before you change code.

## Where to run things

Do the work on a normal cloud machine (no GPU). Use the GPU machine only to confirm.

### CPU: Triton interpreter (default)

Most wrong-result bugs reproduce on CPU. Setup, once:

    python3 -m venv ~/aiter-cpu
    ~/aiter-cpu/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    ~/aiter-cpu/bin/pip install triton numpy pytest

Write the repro as a script with CPU tensors that calls the public wrapper and
compares to a plain PyTorch reference, then run:

    ~/aiter-cpu/bin/python .devin/triton_cpu.py repro.py

The runner sets `AITER_TRITON_ONLY=1` (no CK/HIP build), `TRITON_INTERPRET=1`
and the arch (`GPU_ARCHS`, default `gfx950`). The interpreter is slow: keep
shapes small. Gluon kernels and arch-specific codegen bugs do not run in the
interpreter; those need the GPU.

Most tests in `op_tests/triton_tests/` put tensors on `cuda` and only run on
the GPU. A test that already runs without a GPU can be run with pytest here.

### GPU: outpost `runcrate-amd-mi350x` (confirm only)

One AMD Instinct MI350X (gfx950), ROCm 7.2. Start a child session with
`platform` set to `runcrate-amd-mi350x` and `repos` set to `cog-tech-vert/aiter`.
Give it the branch and the exact test commands; it must not edit code. There:

    cd <repos dir>/aiter && git fetch origin <branch> && git checkout FETCH_HEAD
    AITER_TRITON_ONLY=1 PYTHONPATH=$PWD /root/venv/bin/python -m pytest op_tests/triton_tests/<path> -q

`/root/venv` has PyTorch for ROCm and Triton. Do not install packages there.
aiter's CK/HIP ops are not built on this machine, so a test file that imports
them (for example `from aiter import pertoken_quant`) cannot be collected.
Report such a file as "not runnable on the outpost"; do not build CK there.
Three sessions run at once; more wait in a queue. A session holds its slot
until it is terminated, so terminate the outpost child as soon as it reports. Batch the tests of one PR
into one session. The machine's network is slow, so a session can take a
minute or two to start.

If the outpost does not start a session within 15 minutes, do not block:
finish on CPU, mark the PR "CPU verified, MI350X check pending", and retry later.

## PR checklist

- A test in the matching `op_tests/triton_tests/` folder that fails before the fix and passes after.
- In the PR description: the CPU repro numbers before/after, and the MI350X result or "pending".
- Skip issues that already have an open PR upstream.
