/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-FileCopyrightText: Copyright (c) 2019 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: MIT AND BSD-3-Clause
 *
 * This source code contains modifications by Meta Platforms, Inc. licensed under MIT,
 * based on original NVIDIA nvbit sample code licensed under BSD-3-Clause.
 * See LICENSE file in the root directory for Meta's license terms.
 * See LICENSE-BSD file in the root directory for NVIDIA's license terms.
 */

#include <cuda_runtime.h>
#include <stdarg.h>
#include <stdint.h>

#include "utils/utils.h"

/* for channel */
#include "common.h"
#include "exit_quarantine.h"
#include "utils/channel.hpp"

/* Based on NVIDIA NVBit reg_trace example with Meta modifications for
message type, unified register, and kernel launch id support*/
__device__ __forceinline__ bool trace_record_selected(uint64_t kernel_launch_id, uint64_t launch_filter,
                                                      uint32_t warp_mask) {
  if (launch_filter != UINT64_MAX && kernel_launch_id != launch_filter) {
    return false;
  }
  if (warp_mask == 0) {
    return true;
  }
  // CUDA permits at most 1024 threads (32 warps) per CTA, so a uint32_t
  // selector covers every legal CTA-local warp id.
  const uint32_t linear_thread_id = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const uint32_t local_warp_id = linear_thread_id / 32;
  return local_warp_id < 32 && (warp_mask & (1u << local_warp_id)) != 0;
}

extern "C" __device__ __noinline__ void instrument_reg_val(int pred, int opcode_id, uint64_t pchannel_dev,
                                                           uint64_t kernel_launch_id, uint64_t pc,
                                                           uint64_t trace_launch_id, uint32_t trace_warp_mask,
                                                           int32_t num_regs, int32_t num_uregs, ...) {
  if (!pred) {
    return;
  }
  if (!trace_record_selected(kernel_launch_id, trace_launch_id, trace_warp_mask)) {
    return;
  }

  int active_mask = __ballot_sync(__activemask(), 1);
  const int laneid = get_laneid();
  const int first_laneid = __ffs(active_mask) - 1;

  reg_info_t ri;

  ri.header.type = MSG_TYPE_REG_INFO;

  int4 cta = get_ctaid();
  ri.cta_id_x = cta.x;
  ri.cta_id_y = cta.y;
  ri.cta_id_z = cta.z;
  ri.warp_id = get_global_warp_id();
  ri.opcode_id = opcode_id;
  ri.num_regs = num_regs;
  ri.num_uregs = num_uregs;
  ri.kernel_launch_id = kernel_launch_id;
  ri.pc = pc;
  ri.active_mask = static_cast<uint32_t>(active_mask);

  if (num_regs || num_uregs) {
    // Initialize variable argument list
    va_list vl;
    va_start(vl, num_uregs);

    // First batch: collect register values
    for (int i = 0; i < num_regs; i++) {
      uint32_t val = va_arg(vl, uint32_t);

      /* collect register values from other threads */
      for (int tid = 0; tid < 32; tid++) {
        ri.reg_vals[tid][i] = __shfl_sync(active_mask, val, tid);
      }
    }
    // Only the first thread in the warp needs to process unified registers
    if (first_laneid == laneid) {
      for (int i = 0; i < num_uregs; i++) {
        ri.ureg_vals[i] = va_arg(vl, uint32_t);
      }
    }

    va_end(vl);
  }

  if (first_laneid == laneid) {
    ChannelDev* channel_dev = (ChannelDev*)pchannel_dev;
    channel_dev->push(&ri, sizeof(reg_info_t));
  }
}

/* Based on NVIDIA NVBit mem_trace example with Meta modifications for message type */
extern "C" __device__ __noinline__ void instrument_mem(int pred, int opcode_id, uint64_t addr, int static_memory_space,
                                                       uint64_t kernel_launch_id, uint64_t pc, uint64_t pchannel_dev,
                                                       uint64_t trace_launch_id, uint32_t trace_warp_mask) {
  /* if thread is predicated off, return */
  if (!pred) {
    return;
  }
  if (!trace_record_selected(kernel_launch_id, trace_launch_id, trace_warp_mask)) {
    return;
  }

  int active_mask = __ballot_sync(__activemask(), 1);
  const int laneid = get_laneid();
  const int first_laneid = __ffs(active_mask) - 1;

  mem_addr_access_t ma;

  ma.header.type = MSG_TYPE_MEM_ADDR_ACCESS;

  /* collect memory address information from other threads */
  for (int i = 0; i < 32; i++) {
    ma.addrs[i] = __shfl_sync(active_mask, addr, i);
  }
  ma.kernel_launch_id = kernel_launch_id;
  int4 cta = get_ctaid();
  ma.cta_id_x = cta.x;
  ma.cta_id_y = cta.y;
  ma.cta_id_z = cta.z;
  ma.pc = pc;
  ma.warp_id = get_global_warp_id();
  ma.opcode_id = opcode_id;
  ma.static_memory_space = static_memory_space;
  ma.active_mask = static_cast<uint32_t>(active_mask);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const void* ptr = reinterpret_cast<const void*>(addr);
  const bool is_cluster_shared = __isClusterShared(ptr) != 0;
  uint32_t target_cluster_rank = CLUSTER_RANK_INVALID;
  if (is_cluster_shared) {
    const uint32_t cluster_shared_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm("getctarank.shared::cluster.u32 %0, %1;" : "=r"(target_cluster_rank) : "r"(cluster_shared_addr) :);
  }

  ma.cluster_shared_mask = static_cast<uint32_t>(__ballot_sync(active_mask, is_cluster_shared));
  ma.issuer_cluster_rank = CLUSTER_RANK_INVALID;
  if (ma.cluster_shared_mask != 0) {
    const int4 cluster_cta = get_cluster_ctaid();
    const int4 cluster_shape = get_cluster_nctaid();
    ma.issuer_cluster_rank =
        static_cast<uint32_t>(cluster_cta.x + cluster_shape.x * (cluster_cta.y + cluster_shape.y * cluster_cta.z));
  }
  for (int i = 0; i < 32; i++) {
    ma.target_cluster_ranks[i] = (ma.cluster_shared_mask & (1U << i)) != 0
                                     ? __shfl_sync(active_mask, target_cluster_rank, i)
                                     : CLUSTER_RANK_INVALID;
  }
  ma.cluster_attribution = CLUSTER_ATTRIBUTION_SUPPORTED;
#else
  ma.cluster_shared_mask = 0;
  ma.issuer_cluster_rank = CLUSTER_RANK_INVALID;
  for (int i = 0; i < 32; i++) {
    ma.target_cluster_ranks[i] = CLUSTER_RANK_INVALID;
  }
  ma.cluster_attribution = CLUSTER_ATTRIBUTION_UNSUPPORTED_ARCH;
#endif

  /* first active lane pushes information on the channel */
  if (first_laneid == laneid) {
    ChannelDev* channel_dev = (ChannelDev*)pchannel_dev;
    channel_dev->push(&ma, sizeof(mem_addr_access_t));
  }
}

extern "C" __device__ __noinline__ void instrument_opcode(int pred, int opcode_id, uint64_t pchannel_dev,
                                                          uint64_t kernel_launch_id, uint64_t pc) {
  if (!pred) {
    return;
  }

  int active_mask = __ballot_sync(__activemask(), 1);
  const int laneid = get_laneid();
  const int first_laneid = __ffs(active_mask) - 1;

  opcode_only_t oi;
  oi.header.type = MSG_TYPE_OPCODE_ONLY;

  int4 cta = get_ctaid();
  oi.cta_id_x = cta.x;
  oi.cta_id_y = cta.y;
  oi.cta_id_z = cta.z;
  oi.warp_id = get_global_warp_id();
  oi.opcode_id = opcode_id;
  oi.kernel_launch_id = kernel_launch_id;
  oi.pc = pc;
  oi.active_mask = static_cast<uint32_t>(active_mask);

  if (first_laneid == laneid) {
    ChannelDev* channel_dev = (ChannelDev*)pchannel_dev;
    channel_dev->push(&oi, sizeof(opcode_only_t));
  }
}

/**
 * @brief Helper function to read up to 32 bits from shared memory using byte-level access.
 *
 * Uses __cvta_shared_to_generic to convert shared memory segment address
 * to a generic pointer, then reads bytes individually to handle arbitrary alignment.
 * This avoids "misaligned address" errors that occur when reading uint32_t from
 * non-4-byte-aligned addresses.
 *
 * @param smemAddr The shared memory segment address (not a generic pointer)
 * @param nbytes Number of bytes to read (1 to 4). Must not exceed the bytes the instruction accessed, which can
 *               end at the last byte of the CTA's shared memory.
 * @return The value at the given shared memory address (little-endian), zero-extended
 */
__device__ __forceinline__ uint32_t loadSmemValue32(uint64_t smemAddr, int nbytes) {
  const auto ptr = static_cast<unsigned char*>(__cvta_shared_to_generic(static_cast<unsigned>(smemAddr)));
  uint32_t value = 0;
  for (int b = 0; b < nbytes; b++) {
    value |= static_cast<uint32_t>(ptr[b]) << (8 * b);
  }
  return value;
}

/* Memory space constants matching InstrType::MemorySpace declaration order in
 * third-party/nvbit/core/instr_types.h. */
#define MEM_SPACE_NONE 0
#define MEM_SPACE_LOCAL 1
#define MEM_SPACE_GENERIC 2
#define MEM_SPACE_GLOBAL 3
#define MEM_SPACE_SHARED 4

/**
 * @brief Device function to trace memory access with values.
 *
 * This function collects both memory addresses AND values for detailed data flow analysis.
 * It uses IPOINT_AFTER timing to capture values after the memory operation completes.
 *
 * For Global/Local memory: values are read from registers (passed as variadic args)
 * For Shared memory: values are read directly from memory using address space conversion
 *
 * @param pred Guard predicate value
 * @param opcode_id The opcode identifier for this instruction
 * @param addr Memory address accessed by this thread
 * @param access_size Access size in bytes (1, 2, 4, 8, 16, 32)
 * @param mem_space Memory space type (InstrType::MemorySpace as an int)
 * @param is_load 1 for load operations, 0 for store operations
 * @param num_regs Number of register values following (variadic)
 * @param pchannel_dev Pointer to the channel device
 * @param kernel_launch_id Global kernel launch identifier
 * @param pc Program counter (instruction offset)
 * @param ... Variadic register values (num_regs uint32_t values)
 */
extern "C" __device__ __noinline__ void instrument_mem_value(int pred, int opcode_id, uint64_t addr, int access_size,
                                                             int mem_space, int is_load, int num_regs,
                                                             uint64_t pchannel_dev, uint64_t kernel_launch_id,
                                                             uint64_t pc, uint64_t trace_launch_id,
                                                             uint32_t trace_warp_mask, ...) {
  if (!pred) {
    return;
  }
  if (!trace_record_selected(kernel_launch_id, trace_launch_id, trace_warp_mask)) {
    return;
  }

  int active_mask = __ballot_sync(__activemask(), 1);
  const int laneid = get_laneid();
  const int first_laneid = __ffs(active_mask) - 1;

  mem_value_access_t mv;
  mv.header.type = MSG_TYPE_MEM_VALUE_ACCESS;

  // Fill basic fields
  mv.kernel_launch_id = kernel_launch_id;
  int4 cta = get_ctaid();
  mv.cta_id_x = cta.x;
  mv.cta_id_y = cta.y;
  mv.cta_id_z = cta.z;
  mv.pc = pc;
  mv.warp_id = get_global_warp_id();
  mv.opcode_id = opcode_id;
  mv.mem_space = mem_space;
  mv.is_load = is_load;
  mv.access_size = access_size;
  mv.active_mask = static_cast<uint32_t>(active_mask);

  // Collect addresses from all lanes
  for (int i = 0; i < 32; i++) {
    mv.addrs[i] = __shfl_sync(active_mask, addr, i);
  }

  // Initialize every transmitted word, including unused ones in narrow records.
  for (int i = 0; i < 32; i++) {
    for (int j = 0; j < mem_value_access_t::kMaxWords; j++) {
      mv.values[i][j] = 0;
    }
  }

  // Collect values based on memory space type
  if (mem_space == MEM_SPACE_SHARED) {
    // Shared memory: use address space conversion to read values directly
    // Read up to 4 32-bit words based on access_size
    int words_to_read = (access_size + 3) / 4;
    if (words_to_read > 4) words_to_read = 4;

    uint32_t my_values[4] = {0, 0, 0, 0};
    if (addr != 0) {
      for (int w = 0; w < words_to_read; w++) {
        my_values[w] = loadSmemValue32(addr + w * 4, min(access_size - w * 4, 4));
      }
    }

    // Broadcast values from each lane
    for (int i = 0; i < 32; i++) {
      for (int w = 0; w < words_to_read; w++) {
        mv.values[i][w] = __shfl_sync(active_mask, my_values[w], i);
      }
    }
  } else {
    // Global/Local memory: read values from variadic register arguments
    if (num_regs > 0) {
      va_list vl;
      va_start(vl, trace_warp_mask);

      const int regs_to_process = min(num_regs, mem_value_access_t::kMaxWords);

      for (int r = 0; r < regs_to_process; r++) {
        uint32_t val = va_arg(vl, uint32_t);
        // Broadcast this register value from all lanes
        for (int tid = 0; tid < 32; tid++) {
          mv.values[tid][r] = __shfl_sync(active_mask, val, tid);
        }
      }

      va_end(vl);
    }
  }

  // First active lane pushes the data to the channel
  if (first_laneid == laneid) {
    ChannelDev* channel_dev = (ChannelDev*)pchannel_dev;
    channel_dev->push(&mv, sizeof(mem_value_access_t));
  }
}

/**
 * @brief Device function recording what a strong load or a value-returning
 * atomic returned (load_value_trace).
 *
 * Runs after the instruction and reads only its destination registers, never
 * memory: a second read of a flag could see a later value than the
 * instruction did.
 */
extern "C" __device__ __noinline__ void instrument_load_value(int pred, int opcode_id, int num_words,
                                                              uint64_t pchannel_dev, uint64_t kernel_launch_id,
                                                              uint64_t pc, uint64_t trace_launch_id,
                                                              uint32_t trace_warp_mask, ...) {
  if (!pred) {
    return;
  }
  if (!trace_record_selected(kernel_launch_id, trace_launch_id, trace_warp_mask)) {
    return;
  }

  const int active_mask = __ballot_sync(__activemask(), 1);
  const int laneid = get_laneid();
  const int first_laneid = __ffs(active_mask) - 1;
  const int words = num_words < 1 ? 1 : (num_words > 2 ? 2 : num_words);

  load_value_t lv;
  lv.header.type = MSG_TYPE_LOAD_VALUE;
  lv.kernel_launch_id = kernel_launch_id;
  int4 cta = get_ctaid();
  lv.cta_id_x = cta.x;
  lv.cta_id_y = cta.y;
  lv.cta_id_z = cta.z;
  lv.pc = pc;
  lv.warp_id = get_global_warp_id();
  lv.opcode_id = opcode_id;
  lv.active_mask = static_cast<uint32_t>(active_mask);
  lv.num_words = static_cast<uint32_t>(words);
  for (int i = 0; i < 32; i++) {
    lv.values[i][0] = 0;
    lv.values[i][1] = 0;
  }

  va_list vl;
  va_start(vl, trace_warp_mask);
  for (int w = 0; w < words; w++) {
    const uint32_t val = va_arg(vl, uint32_t);
    for (int tid = 0; tid < 32; tid++) {
      // All participating lanes take the same branch. A shuffle from an
      // inactive source is undefined, so leave that slot zero-filled.
      if ((lv.active_mask & (1u << tid)) != 0) {
        lv.values[tid][w] = __shfl_sync(active_mask, val, tid);
      }
    }
  }
  va_end(vl);

  if (first_laneid == laneid) {
    ChannelDev* channel_dev = (ChannelDev*)pchannel_dev;
    channel_dev->push(&lv, sizeof(load_value_t));
  }
}

/**
 * @brief Device function to trace a TMA (Tensor Memory Accelerator) access.
 *
 * Captures the runtime-provided TMA parameter handle for UBLKCP/UBLKPF/UBLKRED/
 * UTMALDG/UTMAPF/UTMAREDG/UTMASTG. The handle bytes are forwarded to the host
 * via the channel; parsing happens on the CPU side using
 * nvbit_parse_tma_transfer_info().
 *
 * NVBit passes the handle pointer as a 64-bit value, so we receive it as
 * `uint64_t` and cast to `uint8_t*` inside the function.
 *
 * @param pred Guard predicate value
 * @param opcode_id The opcode identifier for this instruction
 * @param tma_param_handle TMA parameter handle pointer (uint8_t*)
 * @param tma_param_size Size of the handle buffer in bytes
 * @param pchannel_dev Pointer to the channel device
 * @param kernel_launch_id Global kernel launch identifier
 * @param pc Program counter (instruction offset)
 */
extern "C" __device__ __noinline__ void instrument_tma(int pred, int opcode_id, uint64_t tma_param_handle,
                                                       uint32_t tma_param_size, uint64_t pchannel_dev,
                                                       uint64_t kernel_launch_id, uint64_t pc) {
  if (!pred) {
    return;
  }

  int active_mask = __ballot_sync(__activemask(), 1);
  const int laneid = get_laneid();
  const int first_laneid = __ffs(active_mask) - 1;

  // The TMA handle is uniform across the warp — only the first active lane
  // needs to push the record.
  if (first_laneid != laneid) {
    return;
  }

  tma_access_t ta;
  ta.header.type = MSG_TYPE_TMA_ACCESS;

  int4 cta = get_ctaid();
  ta.cta_id_x = cta.x;
  ta.cta_id_y = cta.y;
  ta.cta_id_z = cta.z;
  ta.warp_id = get_global_warp_id();
  ta.opcode_id = opcode_id;
  ta.kernel_launch_id = kernel_launch_id;
  ta.pc = pc;
  ta.active_mask = static_cast<uint32_t>(active_mask);

  uint32_t copy_size = tma_param_size;
  if (copy_size > TMA_PARAM_HANDLE_MAX_BYTES) {
    copy_size = TMA_PARAM_HANDLE_MAX_BYTES;
  }
  ta.tma_param_size = copy_size;
  memset(ta.tma_param_handle_raw, 0, sizeof(ta.tma_param_handle_raw));
  if (tma_param_handle != 0 && copy_size > 0) {
    memcpy(ta.tma_param_handle_raw, reinterpret_cast<uint8_t*>(tma_param_handle), copy_size);
  }

  // Legacy fields (no longer populated by GPU side; left zeroed for binary
  // compatibility with the old wire format).
  ta.desc_addr = 0;
  for (int i = 0; i < 16; i++) {
    ta.desc_raw[i] = 0;
  }

  ChannelDev* channel_dev = (ChannelDev*)pchannel_dev;
  channel_dev->push(&ta, sizeof(tma_access_t));
}

/**
 * @brief Sleep the calling thread for about @p delay_ns nanoseconds.
 *
 * A single __nanosleep() sleeps at most about 1 ms (the PTX nanosleep limit),
 * so longer delays sleep in 1 ms chunks. Before SM 7.0 there is no nanosleep,
 * so the thread busy-waits on clock64() instead (about 2 cycles per ns).
 */
__device__ __forceinline__ void sleep_for_ns(uint32_t delay_ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  constexpr uint32_t kChunkNs = 1000000u;
  uint32_t remaining = delay_ns;
  while (remaining > kChunkNs) {
    __nanosleep(kChunkNs);
    remaining -= kChunkNs;
  }
  if (remaining > 0u) {
    __nanosleep(remaining);
  }
#else
  const uint64_t delay_cycles = static_cast<uint64_t>(delay_ns) * 2;
  const uint64_t start = clock64();
  while ((clock64() - start) < delay_cycles) {
  }
#endif
}

/**
 * @brief Device function to inject delay before any instrumented instruction.
 *
 * Injects a nanosleep delay before an instruction to expose potential race
 * conditions. The delay value is computed on the host during instrumentation,
 * so each instruction receives a unique, fixed delay value.
 *
 * @param pred Guard predicate value (from nvbit_add_call_arg_guard_pred_val)
 * @param delay_ns Delay in nanoseconds (passed from host, 0 = no delay)
 */
extern "C" __device__ __noinline__ void instrument_delay(int pred, uint32_t delay_ns) {
  if (!pred) {
    return;
  }
  sleep_for_ns(delay_ns);
}

/**
 * @brief Device function to inject a per-thread random delay.
 *
 * Each thread gets a random delay in [0, max_delay_ns] using thread-local
 * entropy from threadIdx, blockIdx, and clock64(). This creates asymmetric
 * timing between threads/warps, which is critical for exposing data races.
 *
 * The key insight: fixed delays preserve relative thread timing (all threads
 * slow down equally), while random per-thread delays create differential
 * timing skew that forces race conditions to manifest.
 *
 * Uses xorshift32 PRNG seeded with thread-specific entropy for fast,
 * lightweight random number generation on the GPU.
 *
 * @param pred Guard predicate value (from nvbit_add_call_arg_guard_pred_val)
 * @param min_delay_ns Minimum delay in nanoseconds (floor)
 * @param max_delay_ns Maximum delay in nanoseconds (ceiling)
 */
extern "C" __device__ __noinline__ void instrument_delay_random(int pred, uint32_t min_delay_ns,
                                                                uint32_t max_delay_ns) {
  if (!pred) {
    return;
  }

  // Generate per-thread entropy using threadIdx, blockIdx, and clock
  uint32_t seed = (uint32_t)clock() ^ (threadIdx.x * 2654435761u) ^ (threadIdx.y * 2246822519u) ^
                  (threadIdx.z * 3266489917u) ^ (blockIdx.x * 668265263u) ^ (blockIdx.y * 374761393u) ^
                  (blockIdx.z * 1103515245u);

  // xorshift32 for fast PRNG
  seed ^= seed << 13;
  seed ^= seed >> 17;
  seed ^= seed << 5;

  // Map to [min_delay_ns, max_delay_ns]
  uint32_t range = max_delay_ns - min_delay_ns;
  uint32_t delay = min_delay_ns + (range > 0 ? seed % (range + 1) : 0);

  sleep_for_ns(delay);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
/**
 * @brief Whether this thread's CTA is the one selected for delay in its cluster.
 *
 * cta_id_override >= 0 selects CTA `cta_id_override % cluster_size` in every
 * cluster; otherwise cluster_seed selects CTA `cluster_seed % cluster_size`.
 * The %cluster_ctaid / %cluster_nctaid registers need sm_90+. A launch without
 * clusters (or with one-CTA clusters) selects no CTA: there is no inter-CTA
 * synchronization to perturb.
 */
__device__ __forceinline__ bool cluster_cta_selected(uint32_t cluster_seed, int32_t cta_id_override) {
  const int4 cluster_nctaid = get_cluster_nctaid();
  const int total_ctas = cluster_nctaid.x * cluster_nctaid.y * cluster_nctaid.z;
  if (total_ctas <= 1) {
    return false;
  }
  const int4 cluster_ctaid = get_cluster_ctaid();
  const int my_cta_linear =
      cluster_ctaid.x + cluster_ctaid.y * cluster_nctaid.x + cluster_ctaid.z * cluster_nctaid.x * cluster_nctaid.y;
  const int target_cta =
      (cta_id_override >= 0) ? (cta_id_override % total_ctas) : (int)(cluster_seed % (uint32_t)total_ctas);
  return my_cta_linear == target_cta;
}
#endif

/**
 * @brief Whether this thread's CTA-local warp is set in warp_mask.
 *
 * The warp id is the logical warp position in the block, computed from
 * threadIdx and blockDim, not NVBit's grid-wide get_global_warp_id() or PTX
 * %warpid (a physical slot). Every lane of a warp gets the same answer, so a
 * branch on it does not diverge. Warps >= 32 are never selected.
 */
__device__ __forceinline__ bool cta_warp_selected(uint32_t warp_mask) {
  const uint32_t tid_linear = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  const uint32_t warp_id = tid_linear >> 5;
  return warp_id < 32u && ((warp_mask >> warp_id) & 1u) != 0u;
}

/**
 * @brief Device function to inject a random delay on exactly one CTA within a cluster.
 *
 * Uses cluster_ctaid/cluster_nctaid PTX registers to determine the CTA's
 * position within its cluster. A host-provided seed selects which CTA index
 * in the cluster receives the delay; all other CTAs skip entirely. This
 * creates timing asymmetry between CTAs in the same cluster, exposing
 * missing inter-CTA synchronization.
 *
 * If the cluster has only one CTA (no clustering), the delay is skipped
 * since there is no inter-CTA synchronization to test.
 *
 * Within the selected CTA, each thread still gets a per-thread random
 * delay (same as instrument_delay_random) for additional timing skew.
 *
 * @param pred Guard predicate value (from nvbit_add_call_arg_guard_pred_val)
 * @param min_delay_ns Minimum delay in nanoseconds (floor)
 * @param max_delay_ns Maximum delay in nanoseconds (ceiling)
 * @param cluster_seed Host-generated seed that determines which CTA in the
 *        cluster gets delayed. Stored in delay config JSON for replay.
 */
extern "C" __device__ __noinline__ void instrument_delay_random_cluster(int pred, uint32_t min_delay_ns,
                                                                        uint32_t max_delay_ns, uint32_t cluster_seed,
                                                                        int32_t cta_id_override,
                                                                        int32_t use_fixed_delay) {
  // The %cluster_ctaid / %cluster_nctaid PTX special registers used by
  // get_cluster_ctaid()/get_cluster_nctaid() require sm_90+. On older arches
  // (e.g. sm_80) ptxas rejects them, so compile this whole body into a no-op
  // there. Cluster mode itself is meaningless on pre-Hopper hardware.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  // cta_id_override (set host-side via --delay-cluster-cta-id) always wins
  // over cluster_seed, including in --delay-load-path replay mode: setting it
  // during replay overrides the recorded cluster_seed of every point, so replay
  // is no longer bit-identical to the recording. Useful for A/B-bisecting "did
  // the bug fire because CTA X was delayed?". cluster_seed (host-generated per
  // point in record mode, loaded from the config in replay mode) is
  // deterministic across runs that share a delay config and set no override.
  if (!pred || !cluster_cta_selected(cluster_seed, cta_id_override)) {
    return;
  }

  // Selected CTA: compute delay either as fixed (= max_delay_ns) or per-thread
  // random in [min_delay_ns, max_delay_ns]. Cluster targeting is orthogonal to
  // distribution: cluster + fixed delays the selected CTA's threads in lockstep,
  // cluster + random adds intra-CTA timing skew on top of inter-CTA targeting.
  uint32_t delay;
  if (use_fixed_delay) {
    delay = max_delay_ns;
  } else {
    uint32_t seed = (uint32_t)clock() ^ (threadIdx.x * 2654435761u) ^ (threadIdx.y * 2246822519u) ^
                    (threadIdx.z * 3266489917u) ^ (blockIdx.x * 668265263u) ^ (blockIdx.y * 374761393u) ^
                    (blockIdx.z * 1103515245u);

    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;

    uint32_t range = max_delay_ns - min_delay_ns;
    delay = min_delay_ns + (range > 0 ? seed % (range + 1) : 0);
  }

  sleep_for_ns(delay);
#else
  // Reference args to silence unused-parameter warnings under -Wall.
  (void)pred;
  (void)min_delay_ns;
  (void)max_delay_ns;
  (void)cluster_seed;
  (void)cta_id_override;
  (void)use_fixed_delay;
#endif
}

/**
 * @brief Device function to inject a warp-targeted fixed delay within a CTA.
 *
 * Stalls only the warps whose CTA-local warp id is set in warp_mask. Within a
 * selected warp every thread sleeps the same amount, preserving warp lock-step
 * so the warp stalls as a single scheduling unit. This is what produces the
 * warpgroup-vs-warpgroup timing skew that intra-CTA races (e.g. consumer
 * warpgroup vs. destructor warpgroup) require — per-thread randomness washes
 * out at the warp boundary and cannot reproduce this class of bug. See
 * cta_warp_selected for how the CTA-local warp id is computed.
 *
 * @param pred       Guard predicate value (per-thread, from nvbit_add_call_arg_guard_pred_val).
 * @param delay_ns   Fixed delay in nanoseconds for every thread in each selected warp.
 * @param warp_mask  Bitmask of CTA-local warp ids (bit i set = delay warp i).
 *                   Use 0 to select no warps (no-op).
 */
extern "C" __device__ __noinline__ void instrument_delay_warpgroup(int pred, uint32_t delay_ns, uint32_t warp_mask) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  if (!pred || !cta_warp_selected(warp_mask)) {
    return;
  }
  sleep_for_ns(delay_ns);
#else
  // Reference args to silence unused-parameter warnings under -Wall.
  (void)pred;
  (void)delay_ns;
  (void)warp_mask;
#endif
}

/**
 * @brief Device function to inject a fixed delay on selected warps of one CTA per cluster.
 *
 * A thread sleeps only when its CTA is the selected CTA of its cluster (see
 * cluster_cta_selected) and its CTA-local warp is set in warp_mask (see
 * cta_warp_selected). This stalls one warp role on one cluster rank, for
 * example the MMA warp of the peer CTA of a 2-CTA kernel, while every other
 * warp, including the same role on the other ranks, runs at full speed. Within
 * the selected warps every thread sleeps delay_ns, so each warp stalls as one
 * unit. A launch without clusters is not delayed, as in the cluster-only mode.
 *
 * @param pred            Guard predicate value (from nvbit_add_call_arg_guard_pred_val).
 * @param delay_ns        Fixed delay in nanoseconds.
 * @param warp_mask       Bitmask of CTA-local warp ids (bit i set = delay warp i).
 * @param cluster_seed    Host-generated seed selecting the CTA when cta_id_override < 0.
 * @param cta_id_override >= 0 delays this CTA index in every cluster.
 */
extern "C" __device__ __noinline__ void instrument_delay_cluster_warp(int pred, uint32_t delay_ns, uint32_t warp_mask,
                                                                      uint32_t cluster_seed, int32_t cta_id_override) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (!pred || !cta_warp_selected(warp_mask) || !cluster_cta_selected(cluster_seed, cta_id_override)) {
    return;
  }
  sleep_for_ns(delay_ns);
#else
  // Reference args to silence unused-parameter warnings under -Wall.
  (void)pred;
  (void)delay_ns;
  (void)warp_mask;
  (void)cluster_seed;
  (void)cta_id_override;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ uint32_t lane_id() {
  uint32_t lane;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}

__device__ __forceinline__ void record_exit_quarantine_change(ExitQuarantineState* state, uint64_t cta, uint32_t offset,
                                                              uint64_t observed, uint64_t mask) {
  const unsigned long long slot = atomicAdd(&state->changed_words, 1ull);
  if (slot >= kExitQuarantineMaxReports) {
    return;
  }
  ExitQuarantineReport& report = state->reports[slot];
  report.ctaid[0] = blockIdx.x;
  report.ctaid[1] = blockIdx.y;
  report.ctaid[2] = blockIdx.z;
  report.offset = offset;
  report.expected = exit_quarantine_poison(offset, cta) & mask;
  report.observed = observed & mask;
  report.mask = mask;
}

// The address of this CTA's shared-memory byte `offset`. In a cluster launch a
// CTA's own shared addresses carry its cluster rank above bit 24 (kernel code
// adds SR_CgaCtaId); a bare offset would name rank 0's shared memory.
__device__ __forceinline__ uint32_t own_shared_address(uint32_t rank, uint32_t offset) {
  uint32_t address;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(address) : "r"(offset), "r"(rank));
  return address;
}

/**
 * @brief Poison this CTA's shared memory, wait, and report the words that changed.
 *
 * Runs in the warp of the CTA's last exiting thread, before that EXIT, so the
 * shared memory is still the CTA's. The kernel's window starts after the
 * reserved region, at the device's reserved size per block (tool code cannot
 * read %reserved_smem_offset_cap: in an NVBit-injected function it does not
 * give the kernel's value, and poisoning the reserved region of a cluster CTA
 * faults). The host supplies the supported direct launch's static plus dynamic
 * shared-memory size; graph and plan execution are rejected before launch.
 */
__device__ void quarantine_shared_memory(ExitQuarantineState* state, uint64_t cta, uint32_t active,
                                         uint32_t quarantine_ns) {
  const uint32_t base = state->smem_base;
  const uint32_t size = state->launch_smem_bytes;
  uint32_t cluster_rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cluster_rank));
  const uint32_t lane = lane_id();
  const uint32_t rank = __popc(active & ((1u << lane) - 1u));
  const uint32_t lanes = __popc(active);
  const uint32_t words = size / 8u + (size % 8u != 0u);
  for (uint32_t word = rank; word < words; word += lanes) {
    const uint32_t offset = base + word * 8u;
    const uint32_t bytes = min(8u, size - word * 8u);
    const uint64_t poison = exit_quarantine_poison(offset, cta);
    if (bytes == 8u) {
      asm volatile("st.shared::cluster.u64 [%0], %1;" ::"r"(own_shared_address(cluster_rank, offset)), "l"(poison)
                   : "memory");
    } else {
      for (uint32_t b = 0; b < bytes; ++b) {
        const uint32_t value = static_cast<uint32_t>(poison >> (b * 8u)) & 0xffu;
        asm volatile("st.shared::cluster.u8 [%0], %1;" ::"r"(own_shared_address(cluster_rank, offset + b)), "r"(value)
                     : "memory");
      }
    }
  }
  __syncwarp(active);
  sleep_for_ns(quarantine_ns);
  for (uint32_t word = rank; word < words; word += lanes) {
    const uint32_t offset = base + word * 8u;
    const uint32_t bytes = min(8u, size - word * 8u);
    const uint64_t mask = exit_quarantine_word_mask(bytes);
    uint64_t observed = 0;
    if (bytes == 8u) {
      asm volatile("ld.volatile.shared::cluster.u64 %0, [%1];"
                   : "=l"(observed)
                   : "r"(own_shared_address(cluster_rank, offset))
                   : "memory");
    } else {
      for (uint32_t b = 0; b < bytes; ++b) {
        uint32_t value;
        asm volatile("ld.volatile.shared::cluster.u8 %0, [%1];"
                     : "=r"(value)
                     : "r"(own_shared_address(cluster_rank, offset + b))
                     : "memory");
        observed |= static_cast<uint64_t>(value) << (b * 8u);
      }
    }
    const uint64_t expected = exit_quarantine_poison(offset, cta) & mask;
    if (observed != expected && !exit_quarantine_is_quiescent_mbarrier(observed, mask)) {
      record_exit_quarantine_change(state, cta, offset, observed, mask);
    }
  }
  if (rank == 0u) {
    atomicAdd(&state->ctas_quarantined, 1u);
  }
}
#endif

/**
 * @brief Quarantine a CTA's shared memory when its last thread exits.
 *
 * Inserted before every EXIT, independently of the instruction interval.
 * Each warp adds its exiting lanes; the last cohort runs the quarantine.
 * The host resets counters at the next verified idle launch boundary.
 *
 * @param pred          Guard predicate of the EXIT (lanes that exit here).
 * @param pstate        ExitQuarantineState in device memory.
 * @param launch_id     Existing NVBit per-launch value.
 * @param quarantine_ns How long to wait after poisoning before the check.
 */
extern "C" __device__ __noinline__ void instrument_exit_quarantine(int pred, uint64_t pstate, uint64_t launch_id,
                                                                   uint32_t quarantine_ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  auto* state = reinterpret_cast<ExitQuarantineState*>(pstate);
  if (!exit_quarantine_launch_matches(*state, launch_id)) return;
  const uint32_t active = __activemask();
  const uint32_t exiting = __ballot_sync(active, pred);
  if (exiting == 0u) {
    return;
  }
  // Every reaching lane orders its earlier shared stores before the leader counts EXIT.
  __threadfence_block();
  __syncwarp(active);
  const uint32_t leader = __ffs(exiting) - 1u;
  const uint64_t cta =
      blockIdx.x + static_cast<uint64_t>(gridDim.x) * (blockIdx.y + static_cast<uint64_t>(gridDim.y) * blockIdx.z);
  const uint32_t threads = blockDim.x * blockDim.y * blockDim.z;
  uint32_t last = 0u;
  if (lane_id() == leader) {
    if (cta < state->capacity) {
      const uint32_t count = __popc(exiting);
      uint32_t previous;
      const uint64_t counter = reinterpret_cast<uint64_t>(&state->exited_threads[cta]);
      asm volatile("atom.acq_rel.cta.global.add.u32 %0, [%1], %2;"
                   : "=r"(previous)
                   : "l"(counter), "r"(count)
                   : "memory");
      last = previous + count == threads ? 1u : 0u;
    } else {
      atomicAdd(&state->exits_skipped, 1u);
    }
  }
  last = __shfl_sync(active, last, leader);
  if (last) {
    __syncwarp(active);
    __threadfence_block();
    quarantine_shared_memory(state, cta, active, quarantine_ns);
  }
#else
  (void)pred;
  (void)pstate;
  (void)launch_id;
  (void)quarantine_ns;
#endif
}
