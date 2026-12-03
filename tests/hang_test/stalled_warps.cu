/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 * See LICENSE file in the root directory for Meta's license terms.
 */

// A hung kernel whose warps stall in the ways the online deadlock check
// (-a deadlock_detection) has to recognize.
//
// CTA 0, 4 warps:
//   warp 0     spins on an mbarrier phase that never completes (try_wait loop);
//   warps 1-3  wait at named barrier 1 for 128 threads, which only 96 reach.
//   With --spin, warp 1 instead polls the barrier once and then spins on a
//   global flag that nothing sets, with plain loads: under
//   --instr-categories sync it sends no record after the poll.
// CTA 1: every warp polls the same barrier once (test_wait) and exits. Under
//        --instr-categories sync the poll is the last traced instruction
//        before EXIT.
//
// Usage: stalled_warps [--spin]
// The kernel never returns. Exit codes: 2 = CUDA error, 77 = the GPU is older
// than sm_90.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kThreads = 128;
constexpr int kBlocks = 2;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void barrier_init(uint64_t* barrier, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(shared_address(barrier)), "r"(count) : "memory");
}

__device__ __forceinline__ void barrier_test(uint64_t* barrier) {
  asm volatile(
      "{\n"
      ".reg .pred done;\n"
      "mbarrier.test_wait.parity.shared::cta.b64 done, [%0], 0;\n"
      "}\n" ::"r"(shared_address(barrier))
      : "memory");
}

__device__ __forceinline__ void barrier_wait(uint64_t* barrier) {
  asm volatile(
      "{\n"
      ".reg .pred done;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0;\n"
      "@!done bra WAIT;\n"
      "}\n" ::"r"(shared_address(barrier))
      : "memory");
}
#endif

}  // namespace

__global__ void __launch_bounds__(kThreads) stalled_warps_kernel(const volatile int* flag, int spin) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ alignas(8) uint64_t never;
  const auto warp = threadIdx.x / 32;
  if (threadIdx.x == 0) {
    // Nobody arrives, so phase 0 never completes.
    barrier_init(&never, 1);
  }
  __syncthreads();
  if (blockIdx.x != 0) {
    barrier_test(&never);
    return;
  }
  if (warp == 0) {
    barrier_wait(&never);
  } else if (warp == 1 && spin) {
    barrier_test(&never);
    while (*flag == 0) {
    }
  } else {
    asm volatile("bar.sync 1, 128;" ::: "memory");
  }
#endif
}

int main(int argc, char** argv) {
  const bool spin = argc > 1 && strcmp(argv[1], "--spin") == 0;
  cudaDeviceProp properties;
  const cudaError_t query = cudaGetDeviceProperties(&properties, 0);
  if (query != cudaSuccess) {
    fprintf(stderr, "cudaGetDeviceProperties failed: %s\n", cudaGetErrorString(query));
    return 2;
  }
  if (properties.major < 9) {
    printf("stalled_warps needs sm_90 or newer (found sm_%d%d)\n", properties.major, properties.minor);
    return 77;
  }
  int* flag = nullptr;
  if (cudaMalloc(&flag, sizeof(int)) != cudaSuccess || cudaMemset(flag, 0, sizeof(int)) != cudaSuccess) {
    fprintf(stderr, "flag allocation failed\n");
    return 2;
  }
  stalled_warps_kernel<<<kBlocks, kThreads>>>(flag, spin ? 1 : 0);
  const cudaError_t status = cudaDeviceSynchronize();
  fprintf(stderr, "stalled_warps_kernel returned: %s\n", cudaGetErrorString(status));
  return 2;
}
