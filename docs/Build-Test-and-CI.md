## Build 🔨
- **1. Install Dependencies:** Before the first build, run `./install_third_party.sh` to download NVBit.
- **2. Compile:** `make -j` builds `lib/cutracer.so` for all supported architectures by default.
- For a faster, targeted build, you can specify an architecture, e.g., `make ARCH=sm_90`.
- `inject_funcs.cu` is compiled with special flags; `ptxas` version gates may alter `-maxrregcount`.

Standalone builds require NVBit 1.8.2 or newer and the `patch` utility. `install_third_party.sh` applies the patches in `scripts/patches/` to the downloaded NVBit, and `make` applies them to existing downloads before compiling. `nvbit-channel-8byte-push.patch` makes `ChannelDev::push` store records into the host-mapped channel buffer as 8-byte words and trap on a record whose size is not a multiple of 8. The upstream `std::memcpy` compiles to one-byte stores, one PCIe write per record byte, which took B200 GPUs off the bus when the buffer sat on the NUMA node remote to the GPU; the patch's comment has the details. Already patched dependencies are accepted; an incompatible upstream channel stops the build for review. Run `./install_third_party.sh` when upgrading an existing checkout. `make` tracks NVBit headers and the library, and rebuilds objects and embedded fatbins after changes or dependency reinstallation, including archives that preserve older timestamps.

### Build knobs (Makefile)

These are the variables the top-level `Makefile` recognizes. They can be set
on the command line (`make DEBUG=1 …`) or as environment variables.

| Variable | Effect |
|----------|--------|
| `ARCH` | GPU architecture passed to `nvcc -arch=`. Default `all`. Examples: `sm_80`, `sm_90`, `sm_100` |
| `DEBUG` | `1` enables `-g -O0`; otherwise `-O3 -g`. Default off |
| `STATIC_ZSTD` | Force static linking of `libzstd.a`. Errors out if the static lib cannot be located |
| `DYNAMIC_ZSTD` | Force dynamic linking (`-lzstd`). Useful on Ubuntu/Debian where the system `libzstd.a` is not built with `-fPIC` |
| `CXX` | Host C++ compiler used by `nvcc -ccbin` |

The Makefile auto-detects RHEL-like distros (RHEL/CentOS/Fedora/Rocky/AlmaLinux)
via `/etc/os-release` and defaults to **static** zstd there; everything else
defaults to **dynamic** zstd. Use `STATIC_ZSTD=1` / `DYNAMIC_ZSTD=1` to override.

## Local tests 🧪
- C++ baseline and injected run: `tests/vectoradd`
- Python Triton/Proton example: `tests/proton_tests`
- Hang detection example: `tests/hang_test`

Example commands ▶️:
```bash
# Build tool
cd ~/CUTracer && make -j

# VectorAdd (no CUTracer)
cd ~/CUTracer/tests/vectoradd && make && ./vectoradd

# Triton/Proton histogram collection
cd ~/CUTracer/tests/proton_tests
cutracer trace --analysis=proton_instr_histogram --kernel-filters=add_kernel \
  -- python ./vector-add-instrumented.py

# Clean Chrome trace (no CUTracer)
python ./vector-add-instrumented.py

# Merge for IPC
python ~/CUTracer/scripts/parse_instr_hist_trace.py \
  --chrome-trace ./vector.chrome_trace \
  --cutracer-trace ./kernel_*_add_kernel_hist.csv \
  --cutracer-log ./cutracer_main_*.log \
  --output vectoradd_ipc.csv

# Hang detection (intentional loop kernel)
cd ~/CUTracer/tests/hang_test
cutracer trace --analysis=deadlock_detection -- python ./test_hang.py
```

Key validations in tests:
- CUTracer run creates kernel log and matches CTA/warp EXIT lines
- Histogram CSV header: `warp_id,region_id,instruction,count`
- Generated IPC CSV has more than a minimal number of lines

## CI 🤖

The H100 and B200 CI workflows run on push to `main`/`develop` and on PRs to `main`. The `paths-ignore` list excludes `*.md`, `.gitignore`, and `docs/**`, so documentation-only changes do not trigger a full build/test cycle.

| GPU workflow | Runner label | CUDA toolkit |
|--------------|--------------|--------------|
| [H100](../.github/workflows/test-h100.yml) | `linux-gcp-h100` | 13.4 |
| [B200](../.github/workflows/test-b200.yml) | `nvidia-dgx-b200` | 13.4 |

The `workflow_dispatch` trigger also exposes `test-type` (`all` / `build-only` / `vectoradd`) and `debug` (boolean) inputs for ad-hoc runs.

Both workflows run the same default suite in the runner-provided `meta-triton` and `triton-main` uv environments. The B200 runner label is also used by [facebookexperimental/triton](https://github.com/facebookexperimental/triton/blob/main/.github/workflows/b200.yml).

The Proton integration test is not part of `TEST_TYPE=all` or either GPU workflow. To run it separately from the repository root, use `TEST_TYPE=proton bash .ci/run_tests.sh` in an environment with Triton's Proton instrumentation backend.

Both workflows set `CUDA_VERSION=13.4` and `INSTALL_CUDA_COMPAT=1`. The shared [GPU setup script](../.ci/setup-gpu.sh) installs `cuda-nvcc-13-4`, `cuda-cuobjdump-13-4`, `cuda-nvdisasm-13-4` and `cuda-compat-13-4` instead of the full toolkit. It puts `/usr/local/cuda-13.4/compat` first in `LD_LIBRARY_PATH` so the [forward-compatibility libraries](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html) provide CUDA 13.4 PTX JIT support on R580 host drivers. The runner supplies PyTorch and Triton for each lane. The CUDA version reported by `torch.version.cuda` is the version used to build PyTorch, not necessarily the toolkit used to compile CUTracer.

CI builds `cutracer.so`, `vectoradd`, `vectoradd_smem` and `smem_tail` for the runner GPU only: `ARCH=sm_90` on H100 and `ARCH=sm_100` on B200. Local builds still default to `ARCH=all`. The C++ unit test binaries compile in parallel and run in sequence.

Before building CUTracer, both workflows check the `nvcc` version, CUDA initialization, Driver API version, GPU model and compute capability (H100: `(9, 0)`; B200: `(10, 0)`), and GPU arithmetic. Both upload diagnostic logs and summaries, excluding full `kernel_*.log` traces. B200 also uploads setup and test logs and an environment report with the loaded driver library paths, and retains its artifacts for 30 days.
