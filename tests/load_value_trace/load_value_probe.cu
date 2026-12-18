// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// Probe for load_value_trace: one warp executes every strong-load and
// value-returning-atomic form the mode records, plus a predicated strong
// load, a weak load and a reduction it must not record. Each lane writes what
// every instruction returned to its row of `out`, and the program prints the
// rows as one JSON object, so a test can compare the trace's values with what
// the instructions themselves returned.
//
// Usage: load_value_probe [iterations]
// The kernel runs `iterations` times (default 1) to measure capture overhead.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kLanes = 32;
constexpr int kSlots = 12;
constexpr unsigned kCasMiss = 0xffffffffu;

#define CHECK(call)                                                            \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(err)); \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// Initial contents, chosen so that no two slots can return the same value.
__host__ __device__ unsigned word_init(int slot, int index) {
  return 0x1000u * (slot + 1) + index;
}

__global__ void load_value_probe(unsigned* words, unsigned long long* wide, unsigned* counter, unsigned* exchanged,
                                 unsigned* compared, unsigned* out) {
  __shared__ unsigned shared_counter;
  const unsigned lane = threadIdx.x;
  unsigned* row = out + lane * kSlots;
  unsigned value;
  if (lane == 0) {
    shared_counter = word_init(9, 0);
  }
  __syncwarp();

  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(words + lane % 4) : "memory");
  row[0] = value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(words + 32 + lane % 4) : "memory");
  row[1] = value;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(value) : "l"(words + 64 + lane % 4) : "memory");
  row[2] = value;
  asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(value) : "l"(words + 96 + lane % 4) : "memory");
  row[3] = value;
  unsigned long long pair;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(pair) : "l"(wide + lane % 2) : "memory");
  row[4] = static_cast<unsigned>(pair);
  row[5] = static_cast<unsigned>(pair >> 32);
  asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(value) : "l"(counter) : "memory");
  row[6] = value;
  asm volatile("atom.relaxed.gpu.global.exch.b32 %0, [%1], %2;"
               : "=r"(value)
               : "l"(exchanged + lane), "r"(0x7000u + lane)
               : "memory");
  row[7] = value;
  // Even lanes compare with the word's contents and swap; odd lanes miss.
  const unsigned expected = lane % 2 == 0 ? word_init(8, lane) : kCasMiss;
  asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;"
               : "=r"(value)
               : "l"(compared + lane), "r"(expected), "r"(0x8000u + lane)
               : "memory");
  row[8] = value;
  const unsigned shared_address = static_cast<unsigned>(__cvta_generic_to_shared(&shared_counter));
  asm volatile("atom.shared.add.u32 %0, [%1], 1;" : "=r"(value) : "r"(shared_address) : "memory");
  row[9] = value;
  value = 0;
  if (lane < 16) {
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(words + 128 + lane) : "memory");
  }
  row[10] = value;
  // Not recorded: a weak load and a reduction (no returned value).
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(value) : "l"(words + 160 + lane % 4) : "memory");
  row[11] = value;
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(counter + 1) : "memory");
}

__global__ void graph_load_value_probe(const unsigned* words, unsigned* result) {
  unsigned value;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(words + threadIdx.x) : "memory");
  result[threadIdx.x] = value;
}

int graph_replays() {
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  unsigned *words, *result;
  constexpr size_t bytes = kLanes * sizeof(unsigned);
  CHECK(cudaMalloc(&words, bytes));
  CHECK(cudaMalloc(&result, bytes));
  CHECK(cudaStreamCreate(&stream));
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  graph_load_value_probe<<<1, kLanes, 0, stream>>>(words, result);
  CHECK(cudaGetLastError());
  CHECK(cudaStreamEndCapture(stream, &graph));
  CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (int replay = 0; replay < 2; ++replay) {
    std::vector<unsigned> input(kLanes), observed(kLanes);
    for (int lane = 0; lane < kLanes; ++lane) {
      input[lane] = word_init(replay, lane);
    }
    CHECK(cudaMemcpy(words, input.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(observed.data(), result, bytes, cudaMemcpyDeviceToHost));
    if (observed != input) {
      return 1;
    }
    std::printf("{\"replay\":%d,\"values\":[", replay);
    for (int lane = 0; lane < kLanes; ++lane) {
      std::printf("%s%u", lane ? "," : "", observed[lane]);
    }
    std::printf("]}\n");
  }
  CHECK(cudaGraphExecDestroy(exec));
  CHECK(cudaGraphDestroy(graph));
  CHECK(cudaStreamDestroy(stream));
  CHECK(cudaFree(result));
  CHECK(cudaFree(words));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "graph") == 0) {
    return graph_replays();
  }
  const int iterations = argc > 1 ? std::atoi(argv[1]) : 1;
  std::vector<unsigned> words(192);
  for (int slot = 0; slot < 6; slot++) {
    for (int i = 0; i < 32; i++) {
      // Slots 0-3 read words 0-127, the predicated load 128-159, the weak load 160-191.
      const int source = slot < 4 ? slot : (slot == 4 ? 10 : 11);
      words[slot * 32 + i] = word_init(source, i);
    }
  }
  const unsigned long long wide[2] = {0x00005555'00004444ull, 0x00007777'00006666ull};
  std::vector<unsigned> exchanged(kLanes), compared(kLanes);
  for (int i = 0; i < kLanes; i++) {
    exchanged[i] = word_init(7, i);
    compared[i] = word_init(8, i);
  }
  unsigned *d_words, *d_counter, *d_exchanged, *d_compared, *d_out;
  unsigned long long* d_wide;
  CHECK(cudaMalloc(&d_words, words.size() * sizeof(unsigned)));
  CHECK(cudaMalloc(&d_wide, sizeof(wide)));
  CHECK(cudaMalloc(&d_counter, 2 * sizeof(unsigned)));
  CHECK(cudaMalloc(&d_exchanged, kLanes * sizeof(unsigned)));
  CHECK(cudaMalloc(&d_compared, kLanes * sizeof(unsigned)));
  CHECK(cudaMalloc(&d_out, kLanes * kSlots * sizeof(unsigned)));
  std::vector<unsigned> out(kLanes * kSlots);
  for (int iteration = 0; iteration < iterations; iteration++) {
    const unsigned counter[2] = {word_init(6, 0), 0};
    CHECK(cudaMemcpy(d_words, words.data(), words.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_wide, wide, sizeof(wide), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_counter, counter, sizeof(counter), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_exchanged, exchanged.data(), kLanes * sizeof(unsigned), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_compared, compared.data(), kLanes * sizeof(unsigned), cudaMemcpyHostToDevice));
    load_value_probe<<<1, kLanes>>>(d_words, d_wide, d_counter, d_exchanged, d_compared, d_out);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
  }
  CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
  std::printf("{\"rows\": [");
  for (int lane = 0; lane < kLanes; lane++) {
    std::printf("%s[", lane ? ", " : "");
    for (int slot = 0; slot < kSlots; slot++) {
      std::printf("%s%u", slot ? ", " : "", out[lane * kSlots + slot]);
    }
    std::printf("]");
  }
  std::printf("], \"iterations\": %d}\n", iterations);
  return 0;
}
