// Copyright (c) Meta Platforms, Inc. and affiliates.
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace {
constexpr unsigned kPartial = 0xa5298045u;
constexpr int kThreads = 64;
constexpr int kWords = 8;
constexpr int kPlane = kThreads * kWords;

// Each active lane copies one vector and clears disjoint, sentinel-filled
// destinations. Every nonzero word identifies both the lane and its position.
__global__ void vector_values(unsigned* data) {
  unsigned t = threadIdx.x;
  if (t >= 32 && !(kPartial & (1u << (t & 31)))) {
    return;
  }
  unsigned* p = data + t * kWords;
  unsigned a, b, c, d;
#if __CUDA_ARCH__ >= 1000
  unsigned e, f, g, h;
  asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d), "=r"(e), "=r"(f), "=r"(g), "=r"(h)
               : "l"(p)
               : "memory");
  asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(p + kPlane), "r"(a), "r"(b), "r"(c), "r"(d),
               "r"(e), "r"(f), "r"(g), "r"(h)
               : "memory");
  asm volatile("st.global.v8.u32 [%0], {0,0,0,0,0,0,0,0};" ::"l"(p + 2 * kPlane) : "memory");
#else
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p) : "memory");
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p + kPlane), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
#endif
  asm volatile("st.global.v4.u32 [%0], {0,0,0,0};" ::"l"(p + 3 * kPlane) : "memory");
  asm volatile("st.global.v2.u32 [%0], {0,0};" ::"l"(p + 4 * kPlane) : "memory");
}
}  // namespace

#define CHECK_CUDA(call)                                           \
  do {                                                             \
    const auto err = (call);                                       \
    if (err != cudaSuccess) {                                      \
      fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); \
      return 1;                                                    \
    }                                                              \
  } while (0)

int main() {
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  const int width = prop.major >= 10 ? 8 : 4;
  std::vector<unsigned> actual(5 * kPlane, 0xdeadbeefu);
  for (int i = 0; i < kPlane; ++i) {
    actual[i] = 0x81204010u + i;
  }
  auto expected = actual;
  for (int t = 0; t < kThreads; ++t) {
    if (t >= 32 && ((kPartial >> (t - 32)) & 1u) == 0) {
      continue;
    }
    for (int j = 0; j < kWords; ++j) {
      const int i = t * kWords + j;
      if (j < width) {
        expected[kPlane + i] = actual[i];
      }
      if (width == 8) {
        expected[2 * kPlane + i] = 0;
      }
      if (j < 4) {
        expected[3 * kPlane + i] = 0;
      }
      if (j < 2) {
        expected[4 * kPlane + i] = 0;
      }
    }
  }
  unsigned* dev = nullptr;
  const size_t bytes = actual.size() * sizeof(unsigned);
  CHECK_CUDA(cudaMalloc(&dev, bytes));
  CHECK_CUDA(cudaMemcpy(dev, actual.data(), bytes, cudaMemcpyHostToDevice));
  vector_values<<<1, kThreads>>>(dev);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(actual.data(), dev, bytes, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(dev));
  if (actual != expected) {
    fprintf(stderr, "Vector copy or zero store returned unexpected data\n");
    return 1;
  }
  return 0;
}
