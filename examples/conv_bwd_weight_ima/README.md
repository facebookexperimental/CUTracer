# Example: Root-causing an illegal memory access with CUTracer

This example shows how CUTracer was used to localize a GPU illegal memory
access (IMA) down to a single SASS instruction and trace the bad address back
to its source registers -- pinning the bug on `ptxas` rather than Triton or
LLVM.

Upstream issue: pytorch/pytorch#187081.

## Background

A TorchInductor-generated Triton kernel, `triton_convolution2d_bwd_weight`,
reads ~17 GB out of bounds on Blackwell (sm100, GB200/B200), crashing a conv
backward test. `mini_repro_bwd_weight.py` is the distilled standalone kernel
(torch + triton only) for the single failing autotune config
(`BLOCK_M=256, BLOCK_N=16, BLOCK_K=16, num_warps=4, num_stages=2`).

A subtlety that makes this a good CUTracer example: CUTracer (NVBit) forces
`CUDA_MANAGED_FORCE_DEVICE_ALLOC=1`, so the OOB address lands in a mapped
managed region and the process does **not** hard-crash under CUTracer. The
buggy load still executes, so `mem_addr_trace` and `reg_trace` still capture
the out-of-bounds address and its provenance -- which is exactly how the bug
was localized without needing the crash.

## Environment

The bug is version-specific (it lives in `ptxas`), so the exact toolchain
matters when reproducing or reporting it.

| Component | Version |
|-----------|---------|
| GPU | NVIDIA GB200 (Blackwell, sm100, compute cap 10.0) |
| NVIDIA driver | 580.82.07 |
| `ptxas` (CUDA toolkit) | release 13.0, V13.0.88 |
| `cuobjdump` / `nvdisasm` | CUDA 13.0 |
| PyTorch | 2.13.0.dev20260611+cu130 (nightly) |
| Triton | 3.7.1+git5d6048aa (bundled with the nightly; see [Setup](#setup)) |
| Python | 3.14.4 |
| `compute-sanitizer` | CUDA 13.0 |

## Source kernel

`mini_repro_bwd_weight.py` -- the masked `X` load
`matrix_x = tl.load(x_ptrs, mask=mask_x)` faults at SASS offset `+0x2120`.

| Parameter   | Value |
|-------------|-------|
| BLOCK_M     | 256   |
| BLOCK_N     | 16    |
| BLOCK_K     | 16    |
| num_warps   | 4     |
| num_stages  | 2     |
| Grid        | 1,1,1 |
| Block       | 128,1,1 |

## Root cause

PTX masks the load correctly via the `cp.async` `src-size` operand (`= 0` on
the masked path), which per the PTX ISA must not access the source address.
`ptxas` lowers it to a predicated `LDGSTS` that *does* dereference the address,
and miscomputes the 64-bit address high word, so a should-be-masked lane reads
out of bounds. Confirmed `ptxas`: `DISABLE_PTXAS_OPT=1` on the same PTX gives
0 sanitizer errors and correct numerics. See `example_ptx_vs_sass.txt`.

## How to reproduce

### Setup

The bug only reproduces with the Triton build bundled with the PyTorch nightly
above, `3.7.1+git5d6048aa`. The released Triton 3.7.1 differs only in its LLVM
pin, but that changes the generated PTX enough that `ptxas` no longer
miscompiles it. That nightly has been pruned, so the wheel is mirrored in this
repo's
[`deps/triton-3.7.1-git5d6048aa`](https://github.com/facebookexperimental/CUTracer/releases/tag/deps/triton-3.7.1-git5d6048aa)
release:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install torch==2.13.0 numpy --index-url https://download.pytorch.org/whl/cu130
pip uninstall -y triton
pip install --no-deps https://github.com/facebookexperimental/CUTracer/releases/download/deps%2Ftriton-3.7.1-git5d6048aa/triton-3.7.1+git5d6048aa-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

Triton's bundled `ptxas` (13.1) also miscompiles this PTX, so no CUDA 13.0
toolkit is needed for the crash itself.

### Run

Plain run (no CUTracer) -- hard crash:

```bash
python mini_repro_bwd_weight.py
# torch.AcceleratorError: CUDA error: an illegal memory access was encountered
```

Confirm it is a ptxas optimizer bug (same PTX, optimizer off -> clean):

```bash
DISABLE_PTXAS_OPT=1 compute-sanitizer --tool memcheck python mini_repro_bwd_weight.py
# ERROR SUMMARY: 0 errors
```

The CUTracer runs need the `cutracer` command (`pip install ./python`) and `lib/cutracer.so` (`make`), both from the CUTracer repository root; see the [main README](../../readme.md). Run them from this directory and point `--cutracer-so` at the library.

Capture the per-lane OOB addresses at the faulting load with CUTracer
(`mem_addr_trace`):

```bash
cutracer trace --cutracer-so ../../lib/cutracer.so \
    --instrument mem_addr_trace \
    --kernel-filters triton_convolution2d_bwd_weight \
    --output-dir /tmp/ct_mem \
    -- python mini_repro_bwd_weight.py
```

Trace the bad address back to its source registers (`reg_trace`):

```bash
cutracer trace --cutracer-so ../../lib/cutracer.so \
    --instrument reg_trace \
    --kernel-filters triton_convolution2d_bwd_weight \
    --output-dir /tmp/ct_reg \
    -- python mini_repro_bwd_weight.py
```

## Files

| File | Description |
|------|-------------|
| `Investigation.md` | Blind investigation report with evidence, decision timeline, and post-investigation validation. |
| `mini_repro_bwd_weight.py` | Standalone reproducer (torch + triton only). |
| `example_mem_addr_excerpt.txt` | `mem_addr_trace` excerpt: the 32 lane addresses at `pc=0x2120` for thread (0,0,0), showing the ~17 GB OOB read. |
| `example_reg_trace_excerpt.txt` | `reg_trace` excerpt: register-by-register provenance of the bad address (negative halo index `R35=-16`, corrupted high word `R21=0xfffa`). |
| `example_ptx_vs_sass.txt` | The PTX `cp.async` masking (`src-size=0`) vs the miscompiled SASS `LDGSTS`. |
