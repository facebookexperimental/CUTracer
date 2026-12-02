/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#ifndef EXIT_QUARANTINE_H
#define EXIT_QUARANTINE_H

#include <stdint.h>

/*
 * The last exiting cohort of a CTA poisons its shared memory, waits, and
 * reports changed 8-byte words. Supported only for direct, blocking launches.
 * On SM100 an arrive on an uncached poisoned barrier word changes nothing, while
 * an mbarrier word still cached in the hardware mbarrier unit (or a late async
 * arrive after EXIT) writes back its state word; a quiescent one is filtered
 * out by `exit_quarantine_is_quiescent_mbarrier`, while any non-quiescent
 * barrier state (with pending arrivals or tx) is still reported. State and
 * counters use device memory: managed memory migrated on first access and
 * delayed the first quarantines by tens of us.
 */
constexpr uint32_t kExitQuarantineMaxReports = 16;

struct ExitQuarantineReport {
  uint32_t ctaid[3];
  uint32_t offset;  // shared-window byte offset of the changed word
  uint64_t expected;
  uint64_t observed;
  uint64_t mask;
};

struct ExitQuarantineState {
  // Parameters and counters are reset by the host at an idle launch boundary.
  uint32_t* exited_threads;
  uint64_t capacity;
  uint64_t launch_id;
  uint32_t enabled;
  uint32_t launch_smem_bytes;
  // cudaDevAttrReservedSharedMemoryPerBlock, below the kernel's shared window.
  uint32_t smem_base;
  uint32_t ctas_quarantined;
  unsigned long long changed_words;
  uint32_t exits_skipped;
  ExitQuarantineReport reports[kExitQuarantineMaxReports];
};

#if defined(__CUDACC__)
#define EXIT_QUARANTINE_HOST_DEVICE __host__ __device__
#else
#define EXIT_QUARANTINE_HOST_DEVICE
#endif

EXIT_QUARANTINE_HOST_DEVICE inline bool exit_quarantine_launch_matches(const ExitQuarantineState& state,
                                                                       uint64_t launch_id) {
  return state.enabled != 0u && state.launch_id == launch_id;
}

EXIT_QUARANTINE_HOST_DEVICE inline uint64_t exit_quarantine_word_mask(uint32_t bytes) {
  return bytes >= 8u ? UINT64_MAX : (uint64_t{1} << (bytes * 8u)) - 1u;
}

/* Distinct for every CTA at a fixed offset, and every offset in a fixed CTA. */
EXIT_QUARANTINE_HOST_DEVICE inline uint64_t exit_quarantine_poison(uint32_t offset, uint64_t cta) {
  return 0xC5C5C5C500000000ull ^ (cta * 0x9E3779B97F4A7C15ull) ^ offset;
}

/*
 * On SM90+, SYNCS.EXCH.64 (.layout::v0, PTX ISA 9.5 Table 43: arrival count N
 * in [1, 2^20 - 1]; .layout::v1 uses a different layout) initializes a 64-bit
 * mbarrier word as:
 *   neg = (0x100000 - N) & 0xfffff
 *   lo  = neg << 1
 *   hi  = (neg << 11) | (phase << 31)
 * When an mbarrier word cached in the hardware mbarrier unit completes an
 * unwaited phase flip, evicts back to shared memory after poisoning, or
 * receives a late async arrive that completes a phase after EXIT, it writes a
 * quiescent state word (tx_count == 0 in bits [42:21], pending count equal to
 * initial count in bits [20:1] and [62:43], bit 0 == 0). Those barrier state
 * writebacks are not shared-memory data stores; 4096 is a deliberate heuristic
 * cap for .layout::v0 arrival counts (a quiescent barrier with a larger count
 * is still reported).
 */
constexpr uint32_t kExitQuarantineMaxMbarrierCount = 4096u;

EXIT_QUARANTINE_HOST_DEVICE inline bool exit_quarantine_is_quiescent_mbarrier(uint64_t observed, uint64_t mask) {
  if (mask != UINT64_MAX) {
    return false;
  }
  if ((observed & 1ull) != 0ull) {
    return false;
  }
  if (((observed >> 21u) & 0x3fffffull) != 0ull) {
    return false;
  }
  const uint32_t pending_neg = static_cast<uint32_t>((observed >> 1u) & 0xfffffull);
  const uint32_t init_neg = static_cast<uint32_t>((observed >> 43u) & 0xfffffull);
  if (pending_neg != init_neg) {
    return false;
  }
  const uint32_t count = 0x100000u - init_neg;
  return count >= 1u && count <= kExitQuarantineMaxMbarrierCount;
}

#endif /* EXIT_QUARANTINE_H */
