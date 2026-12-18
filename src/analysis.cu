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

#include <assert.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>

#include <chrono>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "analysis.h"
#include "common.h"
#include "cuda.h"
#include "env_config.h"
#include "instrument.h"
#include "instrument_metadata.h"
#include "log.h"
#include "message_launch_id.h"
#include "plan_runtime.h"
#include "trace_writer.h"
#include "utils/channel.hpp"
#include "warp_status.h"

#define LOOP_REPEAT_THRESH 3
// An exited warp leaves the hang check once it has been quiet for this many
// time() seconds after its EXIT (1 to 2 s of wall time), so a warp whose other
// lanes are still running is not dropped at its first EXIT record.
#define EXIT_PRUNE_SECS 1
// Throttle interval for periodic TraceWriter/log flush (seconds)
#define PERIODIC_FLUSH_SECS 1
// Throttle interval for trace size limit checks (recv loop iterations)
#define SIZE_CHECK_INTERVAL 10000

extern pthread_mutex_t mutex;
extern std::mutex kernel_launch_state_mutex;
extern std::unordered_map<CUcontext, CTXstate*> ctx_state_map;
extern std::map<uint64_t, std::pair<CUcontext, CUfunction>> kernel_launch_to_func_map;
extern std::map<uint64_t, uint32_t> kernel_launch_to_iter_map;
extern std::map<uint64_t, KernelDimensions> kernel_launch_to_dimensions_map;
extern std::unordered_map<CUfunction, KernelFuncMetadata> kernel_metadata_by_func;

struct KernelLaunchStateSnapshot {
  CUcontext ctx = nullptr;
  CUfunction func = nullptr;
  uint32_t iteration = 0;
  KernelDimensions dimensions{};
  bool has_dimensions = false;
};

static bool copy_kernel_launch_state(uint64_t kernel_launch_id, KernelLaunchStateSnapshot& snapshot) {
  std::lock_guard<std::mutex> lock(kernel_launch_state_mutex);
  auto func_it = kernel_launch_to_func_map.find(kernel_launch_id);
  if (func_it == kernel_launch_to_func_map.end()) return false;

  snapshot.ctx = func_it->second.first;
  snapshot.func = func_it->second.second;
  auto iter_it = kernel_launch_to_iter_map.find(kernel_launch_id);
  if (iter_it != kernel_launch_to_iter_map.end()) snapshot.iteration = iter_it->second;
  auto dimensions_it = kernel_launch_to_dimensions_map.find(kernel_launch_id);
  if (dimensions_it != kernel_launch_to_dimensions_map.end()) {
    snapshot.dimensions = dimensions_it->second;
    snapshot.has_dimensions = true;
  }
  return true;
}

static bool take_kernel_launch_state(uint64_t kernel_launch_id, KernelLaunchStateSnapshot& snapshot) {
  std::lock_guard<std::mutex> lock(kernel_launch_state_mutex);
  auto func_it = kernel_launch_to_func_map.find(kernel_launch_id);
  if (func_it == kernel_launch_to_func_map.end()) return false;

  snapshot.ctx = func_it->second.first;
  snapshot.func = func_it->second.second;
  auto iter_it = kernel_launch_to_iter_map.find(kernel_launch_id);
  if (iter_it != kernel_launch_to_iter_map.end()) snapshot.iteration = iter_it->second;
  auto dimensions_it = kernel_launch_to_dimensions_map.find(kernel_launch_id);
  if (dimensions_it != kernel_launch_to_dimensions_map.end()) {
    snapshot.dimensions = dimensions_it->second;
    snapshot.has_dimensions = true;
  }
  kernel_launch_to_func_map.erase(func_it);
  kernel_launch_to_iter_map.erase(kernel_launch_id);
  kernel_launch_to_dimensions_map.erase(kernel_launch_id);
  return true;
}

// Forward declaration for helper defined below in this file
std::string extract_instruction_name(const std::string& sass_line);

/**
 * @brief Get current timestamp in nanoseconds.
 *
 * This helper function provides high-resolution timestamps for trace records,
 * allowing precise timing analysis of GPU execution.
 *
 * @return Current time since epoch in nanoseconds
 */
static inline uint64_t get_timestamp_ns() {
  auto now = std::chrono::high_resolution_clock::now();
  auto duration = now.time_since_epoch();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
}

static inline bool matches_barrier_defer_blocking(const std::string& mnemonic) {
  if (mnemonic == "BAR.SYNC.DEFER_BLOCKING") return true;
  // Conservative fallback: prefix BAR.SYNC and contains .DEFER_BLOCKING
  if (mnemonic.rfind("BAR.SYNC", 0) == 0 && mnemonic.find(".DEFER_BLOCKING") != std::string::npos) return true;
  return false;
}

// SASS of the instruction a record of a launch of `root` names: a root
// instruction, or a device function's for an id in that function's range.
// Callers hold instr_tables_mutex.
static std::string record_sass(CTXstate* ctx_state, CUfunction root, int opcode_id) {
  const auto table = ctx_state->id_to_sass_map.find(ctx_state->function_for_opcode(root, opcode_id));
  if (table == ctx_state->id_to_sass_map.end()) return {};
  const auto sass = table->second.find(opcode_id);
  return sass == table->second.end() ? std::string() : sass->second;
}

static bool is_barrier_defer_blocking_for_opcode(CTXstate* ctx_state, CUfunction func, int opcode_id) {
  if (!ctx_state) return false;
  const std::string sass_line = record_sass(ctx_state, func, opcode_id);
  if (sass_line.empty()) return false;
  std::string mnemonic = extract_instruction_name(sass_line);
  return matches_barrier_defer_blocking(mnemonic);
}

/**
 * @brief Extracts the full instruction mnemonic from a SASS line.
 *
 * This function parses a SASS instruction string to extract the mnemonic,
 * which includes the base instruction and any dot-separated modifiers
 * (e.g., "IMAD.MOV.U32"). It correctly handles and skips optional
 * predicates (e.g., "@!P0").
 *
 * @param sass_line The full SASS instruction line.
 * @return The extracted instruction mnemonic as a string.
 */
std::string extract_instruction_name(const std::string& sass_line) {
  // SASS format examples:
  // CS2R.32 R7, SR_CLOCKLO ;
  // @!P0 IMAD.MOV.U32 R6, RZ, RZ, 0x800000 ;

  size_t start_pos = 0;

  // Skip whitespace
  while (start_pos < sass_line.length() && isspace(sass_line[start_pos])) {
    start_pos++;
  }

  // Skip predicate if present (starts with @)
  if (start_pos < sass_line.length() && sass_line[start_pos] == '@') {
    // Find the end of predicate part (next space)
    while (start_pos < sass_line.length() && !isspace(sass_line[start_pos])) {
      start_pos++;
    }
    // Skip whitespace after predicate
    while (start_pos < sass_line.length() && isspace(sass_line[start_pos])) {
      start_pos++;
    }
  }

  // Extract instruction name (until first space)
  size_t end_pos = start_pos;
  while (end_pos < sass_line.length() && !isspace(sass_line[end_pos])) {
    end_pos++;
  }

  if (start_pos >= sass_line.length() || end_pos <= start_pos) {
    return "UNKNOWN";
  }

  return sass_line.substr(start_pos, end_pos - start_pos);
}

/**
 * @brief Processes a single instruction packet for histogram analysis.
 *
 * This function is the core of the instruction histogram feature. It uses
 * special "clock" instructions (generated by `pl.scope`) as markers to define
 * regions of interest.
 *
 * The logic operates in a start/stop fashion:
 * - The first clock instruction encountered by a warp starts the collection.
 * - The second clock instruction stops the collection and saves the histogram for
 *   the completed region.
 * - The third starts a new region, the fourth stops it, and so on.
 *
 * @warning This start/stop model does not support nested `pl.scope` blocks.
 * A nested scope will be flattened into a single sequence of start/stop
 * markers, which may lead to unintended region definitions.
 *
 * @param ri Pointer to the received opcode data packet (`opcode_only_t`).
 * @param ctx_state Pointer to the state for the current CUDA context.
 * @param warp_states A map tracking the collection state of each warp.
 * @param completed_histograms A vector where histograms of completed regions are
 * stored.
 */
void process_instruction_histogram(const opcode_only_t* ri, CTXstate* ctx_state,
                                   std::unordered_map<int, WarpState>& warp_states,
                                   std::vector<RegionHistogram>& completed_histograms) {
  // Get current function from kernel launch ID to find the correct SASS maps.
  KernelLaunchStateSnapshot launch_state;
  if (!copy_kernel_launch_state(ri->kernel_launch_id, launch_state)) {
    return;  // Unknown kernel, skip histogram processing
  }

  std::shared_lock<std::shared_mutex> tables(ctx_state->instr_tables_mutex);
  // The root's tables, or a device function's for an id in its range.
  CUfunction current_func = ctx_state->function_for_opcode(launch_state.func, ri->opcode_id);

  // Get clock opcode IDs for this function, which mark region boundaries.
  const std::unordered_set<int>* clock_opcode_ids = nullptr;
  if (ctx_state->clock_opcode_ids.count(current_func)) {
    clock_opcode_ids = &ctx_state->clock_opcode_ids.at(current_func);
  }

  // Get SASS mapping for this function
  const std::map<int, std::string>* sass_map_for_func = nullptr;
  if (ctx_state->id_to_sass_map.count(current_func)) {
    sass_map_for_func = &ctx_state->id_to_sass_map.at(current_func);
  }

  if (!clock_opcode_ids || !sass_map_for_func) {
    return;  // No SASS or clock instruction mapping available for this function.
  }

  int warp_id = ri->warp_id;
  WarpState& current_state = warp_states[warp_id];
  bool is_clock_instruction = clock_opcode_ids->count(ri->opcode_id) > 0;

  // This block implements the start/stop logic for regions.
  if (is_clock_instruction) {
    if (current_state.is_collecting) {
      // This is an "end" clock: the region is complete.
      if (!current_state.histogram.empty()) {
        // Save the completed histogram.
        completed_histograms.push_back({warp_id, current_state.region_counter, current_state.histogram});
        current_state.histogram.clear();
        current_state.region_counter++;
      }
      // Stop collecting until the next "start" clock is found.
      current_state.is_collecting = false;
    } else {
      // This is a "start" clock: begin collecting instructions.
      current_state.is_collecting = true;
    }
  }

  // If collection is active, record the current instruction.
  if (current_state.is_collecting && sass_map_for_func->count(ri->opcode_id)) {
    // Extract the base instruction name from the full SASS string.
    const std::string& sass_line = sass_map_for_func->at(ri->opcode_id);
    std::string instruction_name = extract_instruction_name(sass_line);
    current_state.histogram[instruction_name]++;
  }
}

/**
 * @brief Dumps the collected histograms for a completed kernel launch to a file.
 *
 * This function is called when a kernel boundary is detected (i.e., when a new
 * kernel_launch_id is seen). It collates all histograms from the *previous*
 * kernel launch and triggers the process to write them to a CSV file.
 *
 * @param kernel_launch_id The ID of the kernel launch that has just finished.
 * @param histograms A vector containing all the completed region histograms for
 * that kernel.
 */
void dump_previous_kernel_data(uint64_t kernel_launch_id, const std::vector<RegionHistogram>& histograms) {
  if (histograms.empty()) {
    return;  // Nothing to dump.
  }

  KernelLaunchStateSnapshot launch_state;
  if (!take_kernel_launch_state(kernel_launch_id, launch_state)) return;

  dump_histograms_to_csv(launch_state.ctx, launch_state.func, launch_state.iteration, histograms);
}

/**
 * @brief Writes a set of histograms to a formatted CSV file.
 *
 * This function handles the file I/O for persisting the analysis results. It
 * creates a uniquely named CSV file for a given kernel launch and writes the
 * histogram data in a structured format.
 *
 * @param ctx The CUDA context of the kernel.
 * @param func The kernel function.
 * @param iteration The iteration number of the kernel launch.
 * @param histograms The histogram data to be written to the file.
 */
void dump_histograms_to_csv(CUcontext ctx, CUfunction func, uint32_t iteration,
                            const std::vector<RegionHistogram>& histograms) {
  if (histograms.empty()) {
    return;  // Nothing to dump.
  }

  std::string checksum;
  auto meta_it = kernel_metadata_by_func.find(func);
  if (meta_it != kernel_metadata_by_func.end()) {
    checksum = meta_it->second.kernel_checksum;
  }

  std::string basename = generate_kernel_log_basename(ctx, func, iteration, checksum);
  std::string csv_filename = basename + "_hist.csv";

  FILE* fp = fopen(csv_filename.c_str(), "w");
  if (!fp) {
    oprintf("ERROR: Could not open histogram file %s\n", csv_filename.c_str());
    return;
  }

  // Header for the CSV file.
  fprintf(fp, "warp_id,region_id,instruction,count\n");
  // Iterate through each completed region and write its histogram data.
  for (const RegionHistogram& region_result : histograms) {
    for (const std::pair<const std::string, int>& pair : region_result.histogram) {
      const std::string& instruction_name = pair.first;
      int count = pair.second;
      fprintf(fp, "%d,%d,\"%s\",%d\n", region_result.warp_id, region_result.region_id, instruction_name.c_str(), count);
    }
  }
  fclose(fp);
  loprintf("Histogram data dumped to %s\n", csv_filename.c_str());
}

static size_t get_message_size(message_type_t type) {
  switch (type) {
    case MSG_TYPE_REG_INFO:
      return sizeof(reg_info_t);
    case MSG_TYPE_OPCODE_ONLY:
      return sizeof(opcode_only_t);
    case MSG_TYPE_MEM_ADDR_ACCESS:
      return sizeof(mem_addr_access_t);
    case MSG_TYPE_MEM_VALUE_ACCESS:
      return sizeof(mem_value_access_t);
    case MSG_TYPE_TMA_ACCESS:
      return sizeof(tma_access_t);
    case MSG_TYPE_PLAN_OBSERVATION:
      return sizeof(plan_observation_t);
    case MSG_TYPE_LOAD_VALUE:
      return sizeof(load_value_t);
    default:
      return 0;
  }
}

/**
 * @brief Computes a canonical signature for a sequence of PCs to detect loops.
 *
 * This function analyzes the recent history of Program Counters (PCs) for a warp
 * to identify repeating patterns, which indicate a loop. The process involves:
 * 1.  **Period Detection**: It finds the shortest repeating sequence of PCs in
 *     the history buffer. If no repeating pattern is found, it returns 0.
 * 2.  **Canonicalization**: To ensure that the same loop produces the same
 *     signature regardless of the entry point, it finds the lexicographically
 *     smallest rotation of the detected period. For example, `[3,1,2]` becomes
 *     `[1,2,3]`.
 * 3.  **Hashing**: It computes an FNV-1a hash of the canonical sequence, seeded
 *     with the period length, to produce the final signature.
 *
 * @param history A constant reference to the ring buffer of merged trace records.
 * @param ring_size The total size of the ring buffer (must be `PC_HISTORY_LEN`).
 * @param head The index of the oldest element in the ring buffer.
 * @param out_period A reference to a `uint8_t` that will be set to the detected
 *                   period length. If no period is found, it's set to 0.
 * @return A 64-bit canonical signature of the loop, or 0 if no loop is detected.
 */
static uint64_t compute_canonical_signature(const std::vector<TraceRecordMerged>& history, int ring_size, uint8_t head,
                                            uint8_t& out_period) {
  // Reconstruct linear PC sequence in chronological order (oldest -> newest).
  uint64_t pcs[PC_HISTORY_LEN];
  for (int i = 0; i < ring_size; ++i) {
    int idx = (head + i) % ring_size;  // head points to oldest element position
    pcs[i] = history[idx].reg.pc;
  }

  // Detect the shortest repeating period p (1..N-1) such that pcs[i] == pcs[i-p]
  uint8_t period = 0;
  for (uint8_t p = 1; p < ring_size; ++p) {
    bool match = true;
    for (uint8_t i = p; i < ring_size; ++i) {
      if (pcs[i] != pcs[i - p]) {
        match = false;
        break;
      }
    }
    if (match) {
      period = p;
      break;
    }
  }
  if (period == 0) {
    out_period = 0;
    return 0;
  }

  // Find minimal rotation of the period segment to get canonical representation
  // Build candidate of length period from the first period entries
  uint64_t seg[PC_HISTORY_LEN];
  for (uint8_t i = 0; i < period; ++i) seg[i] = pcs[i];
  uint8_t min_rot = 0;
  for (uint8_t r = 1; r < period; ++r) {
    // Compare rotation r with current min_rot lexicographically
    bool smaller = false;
    for (uint8_t i = 0; i < period; ++i) {
      uint64_t a = seg[(i + r) % period];
      uint64_t b = seg[(i + min_rot) % period];
      if (a == b) continue;
      if (a < b) smaller = true;
      break;
    }
    if (smaller) min_rot = r;
  }

  // FNV-1a style hash seeded by period for better distribution
  const uint64_t FNV_OFFSET = 14695981039346656037ULL;
  const uint64_t FNV_PRIME = 1099511628211ULL;
  uint64_t h = FNV_OFFSET ^ period;
  for (uint8_t i = 0; i < period; ++i) {
    uint64_t pcv = seg[(i + min_rot) % period];
    h = (h ^ pcv) * FNV_PRIME;
  }
  out_period = period;
  return h;
}

/**
 * @brief Updates the loop detection state for a given warp.
 *
 * This function is the core of the host-side loop detection logic. It maintains
 * a history of instructions for each warp and uses it to detect when a warp
 * enters a stable loop.
 *
 * The process for each new instruction is as follows:
 * 1.  **History Update**: The new instruction record (`reg_info_t`) is added to
 *     the warp's ring buffer. The function also tries to match it with any
 *     pending memory access records for the same instruction.
 * 2.  **Signature Calculation**: Once the history buffer is full, it calls
 *     `compute_canonical_signature` to get a signature of the current PC sequence.
 * 3.  **Loop State Tracking**:
 *     - If the new signature and period match the previous one, a `repeat_cnt`
 *       is incremented.
 *     - If they don't match, the counter is reset.
 *     - When `repeat_cnt` exceeds `LOOP_REPEAT_THRESH`, the warp is officially
 *       considered to be in a loop (`loop_flag` is set to true), and the loop
 *       body (one full period) is captured and stored.
 *
 * @param ctx_state Pointer to the state for the current CUDA context.
 * @param key The `WarpKey` identifying the warp to be updated.
 * @param ri Pointer to the `reg_info_t` packet for the current instruction.
 */
static void update_loop_state(CTXstate* ctx_state, const WarpKey& key, const reg_info_t* ri) {
  WarpLoopState& state = ctx_state->loop_states[key];
  // One-time buffer allocation per warp
  if (state.history.size() != PC_HISTORY_LEN) {
    state.history.assign(PC_HISTORY_LEN, TraceRecordMerged());
    state.head = 0;
    state.filled = 0;
  }

  // Write the incoming reg record into ring buffer
  TraceRecordMerged& slot = state.history[state.head];
  slot.reg = *ri;
  slot.has_mem = false;  // will be flipped if we find a matching pending mem
  memset(slot.mem_addrs, 0, sizeof(slot.mem_addrs));

  // Try to match any pending mem for this warp (mem may arrive before reg)
  auto& pending = ctx_state->pending_mem_by_warp[key];
  if (!pending.empty()) {
    // Find first matching mem by pc/opcode
    for (auto it = pending.begin(); it != pending.end(); ++it) {
      if (it->pc == ri->pc && it->opcode_id == ri->opcode_id) {
        slot.has_mem = true;
        memcpy(slot.mem_addrs, it->addrs, sizeof(slot.mem_addrs));
        pending.erase(it);
        break;
      }
    }
  }

  // Advance ring pointers
  state.head = (uint8_t)((state.head + 1) % PC_HISTORY_LEN);
  if (state.filled < PC_HISTORY_LEN) state.filled++;

  // Only check for loops once the history buffer is full
  if (state.filled < PC_HISTORY_LEN) {
    return;
  }

  // Compute canonical signature and period from the ring buffer
  uint8_t period = 0;
  uint64_t current_sig = compute_canonical_signature(state.history, PC_HISTORY_LEN, state.head, period);

  if (current_sig != 0 && current_sig == state.last_sig && period == state.last_period) {
    state.repeat_cnt++;
  } else {
    state.repeat_cnt = 1;  // current observed once
    state.loop_flag = false;
  }

  if (state.repeat_cnt > LOOP_REPEAT_THRESH) {
    if (!state.loop_flag) {
      state.loop_flag = true;
      // Capture the loop body records (one period) from the ring buffer in chronological order
      state.current_loop.period = period;
      state.current_loop.instructions.clear();
      state.current_loop.instructions.reserve(period);
      // head points to oldest, so sequence starts from head index
      for (uint8_t i = 0; i < period; ++i) {
        int idx = (state.head + i) % PC_HISTORY_LEN;
        state.current_loop.instructions.push_back(state.history[idx]);
      }
    }
  }
  state.last_sig = current_sig;
  state.last_period = period;
}

/**
 * @brief Clears all state related to deadlock and hang detection.
 *
 * This function is called at the boundary of a new kernel launch to ensure that
 * the state from the previous kernel does not interfere with the analysis of the
 * new one. It clears all maps and sets that track warp activity, loop states,
 * and pending memory operations.
 *
 * @param ctx_state Pointer to the state for the current CUDA context.
 * @param kernel_launch_id The kernel launch ID to clear tracking data for (0 to skip).
 */
static void clear_deadlock_state(CTXstate* ctx_state, uint64_t kernel_launch_id = 0) {
  ctx_state->loop_states.clear();
  ctx_state->active_warps.clear();
  ctx_state->pending_mem_by_warp.clear();
  ctx_state->last_seen_time_by_warp.clear();
  ctx_state->exit_candidate_since_by_warp.clear();
  ctx_state->last_is_defer_blocking_by_warp.clear();
  ctx_state->kernel_start_time = 0;
  ctx_state->last_data_received_time = 0;
  // A hit on an earlier launch says nothing about this one.
  ctx_state->hang_check.restart(cutracer::HangCheckPolicy::Clock::now());

  // Clear kernel warp tracking for the specified kernel
  if (kernel_launch_id != 0) {
    ctx_state->kernel_warp_tracking.erase(kernel_launch_id);
  }
}

static WarpStatusTrigger warp_status_trigger(const CTXstate* ctx_state, const char* source, bool terminating) {
  const auto& policy = ctx_state->hang_check;
  const auto stalled = policy.stalled_for(cutracer::HangCheckPolicy::Clock::now());
  return {source, terminating, policy.hits(), static_cast<uint64_t>(stalled.count())};
}

static void print_warp_status_summary(CTXstate* ctx_state, uint64_t current_kernel_launch_id,
                                      const WarpStatusTrigger& trigger) {
  auto summary = collect_warp_status(ctx_state, current_kernel_launch_id);
  summary.trigger = trigger;
  if (trace_format == 0) {
    print_warp_status_text(summary);
  } else {
    KernelLaunchStateSnapshot launch_state;
    if (copy_kernel_launch_state(current_kernel_launch_id, launch_state)) {
      std::string checksum;
      auto meta_it = kernel_metadata_by_func.find(launch_state.func);
      if (meta_it != kernel_metadata_by_func.end()) checksum = meta_it->second.kernel_checksum;
      std::string basename =
          generate_kernel_log_basename(launch_state.ctx, launch_state.func, launch_state.iteration, checksum);
      write_warp_status_json(summary, basename);
    } else {
      loprintf(
          "WARNING: kernel_launch_id=%lu not found in kernel_launch_to_func_map; skipping JSON warp status output\n",
          current_kernel_launch_id);
    }
    print_warp_status_text(summary);
  }
}

bool is_silent_warp(const CTXstate* ctx_state, const WarpKey& key, time_t now) {
  if (no_data_timeout_s == 0) return false;
  const auto seen = ctx_state->last_seen_time_by_warp.find(key);
  return seen != ctx_state->last_seen_time_by_warp.end() &&
         now - seen->second >= static_cast<time_t>(no_data_timeout_s);
}

// Checks whether any active warp is still making progress, that is, neither at
// a blocking barrier, in a stable loop, nor silent. ctx_state->hang_check
// decides when a check is due and when a run of checks without progress ends
// the process. Exited warps that have been quiet since their EXIT are pruned
// first.
static void check_kernel_hang(CTXstate* ctx_state, uint64_t current_kernel_launch_id) {
  const auto check_time = cutracer::HangCheckPolicy::Clock::now();
  if (!ctx_state->hang_check.due(check_time)) {
    return;
  }

  time_t now = time(nullptr);
  // Cleanup exit-candidate warps before evaluating loop state
  std::vector<WarpKey> to_remove;
  to_remove.reserve(ctx_state->active_warps.size());
  for (const WarpKey& key : ctx_state->active_warps) {
    auto itExit = ctx_state->exit_candidate_since_by_warp.find(key);
    if (itExit == ctx_state->exit_candidate_since_by_warp.end()) continue;
    time_t exit_since = itExit->second;
    time_t last_seen = 0;
    auto itSeen = ctx_state->last_seen_time_by_warp.find(key);
    if (itSeen != ctx_state->last_seen_time_by_warp.end()) last_seen = itSeen->second;
    // Remove only if no activity since EXIT and the prune delay has passed
    if (last_seen <= exit_since && (now - exit_since) >= EXIT_PRUNE_SECS) {
      to_remove.push_back(key);
    }
  }
  if (!to_remove.empty()) {
    for (const WarpKey& key : to_remove) {
      // Track this warp as finished before removing it from active_warps
      if (ctx_state->kernel_warp_tracking.count(current_kernel_launch_id)) {
        ctx_state->kernel_warp_tracking[current_kernel_launch_id].finished_warps.insert(key);
      }

      ctx_state->active_warps.erase(key);
      ctx_state->loop_states.erase(key);
      ctx_state->pending_mem_by_warp.erase(key);
      ctx_state->last_seen_time_by_warp.erase(key);
      ctx_state->exit_candidate_since_by_warp.erase(key);
    }
  }

  size_t looping_cnt = 0;
  size_t barrier_cnt = 0;
  size_t silent_cnt = 0;
  size_t progressing_cnt = 0;
  for (const WarpKey& warp_key : ctx_state->active_warps) {
    bool is_looping = false;
    {
      std::map<WarpKey, WarpLoopState>::const_iterator it = ctx_state->loop_states.find(warp_key);
      if (it != ctx_state->loop_states.end() && it->second.loop_flag) is_looping = true;
    }

    bool is_barrier = false;
    {
      std::unordered_map<WarpKey, bool, WarpKey::Hash>::const_iterator itBar =
          ctx_state->last_is_defer_blocking_by_warp.find(warp_key);
      if (itBar != ctx_state->last_is_defer_blocking_by_warp.end()) is_barrier = itBar->second;
    }

    if (is_barrier)
      barrier_cnt++;
    else if (is_looping)
      looping_cnt++;
    else if (is_silent_warp(ctx_state, warp_key, now))
      silent_cnt++;
    else
      progressing_cnt++;
  }

  // Hang trigger: no warp is progressing → kernel is effectively stalled.
  // We partition active warps into four mutually exclusive categories:
  //  - barrier: the last observed instruction is BAR.SYNC.DEFER_BLOCKING
  //  - looping: not barrier and loop_flag == true (stable PC cycle detected)
  //  - silent: neither, and no record for the no-data timeout (is_silent_warp)
  //  - progressing: the rest (still making forward progress)
  // If progressing_cnt == 0 and warps remain after pruning, the system is stalled.

  const auto outcome = ctx_state->hang_check.record(check_time, ctx_state->active_warps.size(), progressing_cnt);
  if (outcome == cutracer::HangCheckPolicy::Outcome::Idle || outcome == cutracer::HangCheckPolicy::Outcome::Progress) {
    return;
  }

  loprintf(
      "Possible kernel hang: launch_id=%lu — state(looping=%zu, barrier=%zu, silent=%zu, progressing=%zu) for %lld "
      "ms.\n",
      current_kernel_launch_id, looping_cnt, barrier_cnt, silent_cnt, progressing_cnt,
      static_cast<long long>(ctx_state->hang_check.stalled_for(check_time).count()));
  // The per-warp report can run to megabytes on a large grid. A long minimum
  // stall means many stalled checks, so report at the first and the last.
  const bool terminate = outcome == cutracer::HangCheckPolicy::Outcome::Terminate;
  if (terminate || ctx_state->hang_check.hits() == 1) {
    print_warp_status_summary(ctx_state, current_kernel_launch_id,
                              warp_status_trigger(ctx_state, "hang_check", terminate));
  }
  if (!terminate || ctx_state->deadlock_termination_initiated) {
    return;
  }
  // Keep the "Deadlock sustained for " prefix: cutracer.watchdog, .ci/run_tests.sh,
  // tests/hang_test/test_hang_e2e.py and the barrier capture audit match it.
  const auto& policy = ctx_state->hang_check.config();
  loprintf(
      "Deadlock sustained for %u checks at least %lld ms apart over %lld ms (minimum stall %lld ms): launch_id=%lu, "
      "no active warp progressing (looping=%zu, barrier=%zu, silent=%zu); sending SIGTERM.\n",
      ctx_state->hang_check.hits(), static_cast<long long>(policy.interval.count()),
      static_cast<long long>(ctx_state->hang_check.stalled_for(check_time).count()),
      static_cast<long long>(policy.min_stall.count()), current_kernel_launch_id, looping_cnt, barrier_cnt, silent_cnt);
  ctx_state->deadlock_termination_initiated = true;
  flush_log_files();
  fflush(stdout);
  fflush(stderr);
  raise(SIGTERM);
  sleep(2);
  loprintf("Process still alive after SIGTERM; sending SIGKILL.\n");
  raise(SIGKILL);
}

/**
 * @brief Check if the current kernel has exceeded the configured wall-clock timeout.
 *
 * Independent of deadlock detection — this is a general safety valve that
 * terminates any kernel running longer than CUTRACER_KERNEL_TIMEOUT_S seconds.
 * Does not require AnalysisType::DEADLOCK_DETECTION to be enabled.
 *
 * @param ctx_state Pointer to the state for the current CUDA context.
 * @param current_kernel_launch_id The current kernel launch ID.
 */
// A non-blocking launch can wait in its stream behind other work, so the
// timers judge only launches whose kernels have sent a record.
static bool has_started_capture(CTXstate* ctx_state) {
  std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
  for (const auto& [launch_id, next_index] : ctx_state->trace_index_by_kernel) {
    if (next_index > 0) return true;
  }
  return false;
}

static void check_kernel_timeout(CTXstate* ctx_state, uint64_t current_kernel_launch_id) {
  if (kernel_timeout_s == 0) return;
  if (ctx_state->deadlock_termination_initiated) return;
  if (ctx_state->kernel_start_time == 0) return;

  time_t now = time(nullptr);
  time_t kernel_running_time = now - ctx_state->kernel_start_time;
  if (kernel_running_time >= static_cast<time_t>(kernel_timeout_s)) {
    if (nonblocking_launches && !has_started_capture(ctx_state)) return;
    std::string kernel_name;
    {
      std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
      kernel_name = ctx_state->kernel_start_name;
    }
    loprintf("Kernel timeout: running for %ld seconds (limit: %u seconds); sending SIGTERM. kernel=%s\n",
             kernel_running_time, kernel_timeout_s, kernel_name.c_str());
    if (is_analysis_type_enabled(AnalysisType::DEADLOCK_DETECTION)) {
      print_warp_status_summary(ctx_state, current_kernel_launch_id,
                                warp_status_trigger(ctx_state, "kernel_timeout", true));
    }
    ctx_state->deadlock_termination_initiated = true;
    flush_log_files();
    fflush(stdout);
    fflush(stderr);
    raise(SIGTERM);
    sleep(2);
    loprintf("Process still alive after SIGTERM; sending SIGKILL.\n");
    raise(SIGKILL);
  }
}

/**
 * @brief Check if the kernel has gone silent (no trace data for too long).
 *
 * Independent of deadlock detection — this is a safety valve that detects
 * "silent hangs" where the kernel produces zero trace output (e.g., all warps
 * blocked on BAR.SYNC). Does not require AnalysisType::DEADLOCK_DETECTION.
 *
 * Handles two scenarios:
 * - Delayed silence: kernel produced some data then went silent.
 *   Uses last_data_received_time as the reference.
 * - Immediate silence: kernel never produced any trace data since launch
 *   (e.g., all warps blocked from the first instruction).
 *   Falls back to kernel_start_time (set at launch) as the reference.
 *
 * @param ctx_state Pointer to the state for the current CUDA context.
 * @param current_kernel_launch_id The current kernel launch ID (may be UINT64_MAX
 *        if no data has been received yet).
 */
static void check_no_data_timeout(CTXstate* ctx_state, uint64_t current_kernel_launch_id) {
  if (no_data_timeout_s == 0) return;
  if (ctx_state->deadlock_termination_initiated) return;

  // Use last_data_received_time if available (data arrived then silence).
  // Fall back to kernel_start_time (no data ever arrived since launch).
  time_t reference_time = ctx_state->last_data_received_time;
  if (reference_time == 0) {
    reference_time = ctx_state->kernel_start_time;
  }
  if (reference_time == 0) return;

  time_t now = time(nullptr);
  time_t silence_duration = now - reference_time;
  if (silence_duration >= static_cast<time_t>(no_data_timeout_s)) {
    if (nonblocking_launches && !has_started_capture(ctx_state)) return;
    if (ctx_state->last_data_received_time == 0) {
      loprintf(
          "No-data hang detected: kernel launched %ld seconds ago but never "
          "produced any trace data (limit: %u seconds); sending SIGTERM.\n",
          silence_duration, no_data_timeout_s);
    } else {
      loprintf(
          "No-data hang detected: no trace data received for %ld seconds "
          "(limit: %u seconds); sending SIGTERM.\n",
          silence_duration, no_data_timeout_s);
    }
    if (is_analysis_type_enabled(AnalysisType::DEADLOCK_DETECTION)) {
      print_warp_status_summary(ctx_state, current_kernel_launch_id,
                                warp_status_trigger(ctx_state, "no_data_timeout", true));
    }
    ctx_state->deadlock_termination_initiated = true;
    flush_log_files();
    fflush(stdout);
    fflush(stderr);
    raise(SIGTERM);
    sleep(2);
    loprintf("Process still alive after SIGTERM; sending SIGKILL.\n");
    raise(SIGKILL);
  }
}

/**
 * @brief Check if any trace file exceeds the configured size limit.
 *
 * When CUTRACER_TRACE_SIZE_LIMIT_MB is set to a non-zero value, this function
 * checks all active TraceWriter instances for the given context. If any file
 * exceeds the limit, that writer is flushed and disabled (truncated) so future
 * writes become no-ops. The process continues running, allowing subsequent
 * kernel launches to create fresh trace files.
 *
 * @param ctx_state Pointer to the state for the current CUDA context.
 */
static void check_trace_size_limit(CTXstate* ctx_state) {
  if (trace_size_limit_mb == 0) return;

  size_t limit_bytes = static_cast<size_t>(trace_size_limit_mb) * 1024 * 1024;

  std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
  for (const auto& pair : ctx_state->trace_writers) {
    if (pair.second && pair.second->is_enabled()) {
      size_t file_size = pair.second->get_file_size_bytes();
      if (file_size > limit_bytes) {
        loprintf(
            "Trace size limit exceeded for launch_id %lu: %zu bytes "
            "(limit: %u MB). Stopping tracing for this kernel; "
            "kernel execution continues.\n",
            pair.first, file_size, trace_size_limit_mb);
        pair.second->disable();
      }
    }
  }
}

static void mark_channel_failure(CTXstate* state, const std::string& reason) {
  state->channel_failed = true;
  std::shared_lock<std::shared_mutex> lock(state->writers_mutex);
  for (const auto& [launch_id, writer] : state->trace_writers) {
    if (writer) {
      writer->mark_capture_error(reason);
    }
  }
}

static void mark_dropped_record(CTXstate* state, uint64_t launch_id, const std::string& reason) {
  std::shared_lock<std::shared_mutex> lock(state->writers_mutex);
  const auto writer = state->trace_writers.find(launch_id);
  if (writer != state->trace_writers.end() && writer->second) {
    writer->second->mark_capture_error(reason, true);
  }
}

static void finish_requested_captures(CUcontext ctx, CTXstate* state) {
  for (const auto& request : state->capture_completions.take_at_chunk_boundary()) {
    state->graph_node_tags.retire(request.launch_id);
    std::unique_lock<std::shared_mutex> lock(state->writers_mutex);
    const auto writer = state->trace_writers.find(request.launch_id);
    if (writer == state->trace_writers.end() || !writer->second) {
      continue;
    }
    if (state->channel_failed) {
      writer->second->mark_capture_error("channel_failure");
    }
    if (!request.error.empty()) {
      writer->second->mark_capture_error(request.error);
    }
    if (!request.channel_drained) {
      writer->second->mark_capture_error("channel_drain_unverified");
    }
    if (auto plan = cutracer::current_runtime_plan()) {
      try {
        plan->finish_trace(ctx, request.launch_id, *writer->second);
      } catch (const std::exception& error) {
        writer->second->mark_capture_error(std::string("plan_completion_error: ") + error.what());
      }
    }
    writer->second->finish(request.launch_id, request.kernel_completed, request.channel_drained);
    delete writer->second;
    state->trace_writers.erase(writer);
    state->trace_index_by_kernel.erase(request.launch_id);
    state->kernel_warp_tracking.erase(request.launch_id);
    if (state->trace_writers.empty()) {
      clear_deadlock_state(state);
    }
  }
  state->capture_completions.finished_chunk_boundary();
}

static bool has_capture_writer(CTXstate* state, uint64_t launch_id) {
  std::shared_lock<std::shared_mutex> lock(state->writers_mutex);
  const auto writer = state->trace_writers.find(launch_id);
  return writer != state->trace_writers.end() && writer->second && state->trace_index_by_kernel.count(launch_id);
}

void* recv_thread_fun(void* args) {
  CUcontext ctx = (CUcontext)args;

  pthread_mutex_lock(&mutex);
  /* get context state from map */
  assert(ctx_state_map.find(ctx) != ctx_state_map.end());
  CTXstate* ctx_state = ctx_state_map[ctx];

  ChannelHost* ch_host = &ctx_state->channel_host;
  pthread_mutex_unlock(&mutex);
  char* recv_buffer = (char*)malloc(channel_buffer_size);

  // Per-thread, per-context state for histogram analysis.
  std::unordered_map<int, WarpState> warp_states;
  std::vector<RegionHistogram> local_completed_histograms;

  // Used to detect when a new kernel begins.
  uint64_t last_seen_kernel_launch_id = UINT64_MAX;  // Initial invalid value
  // A plan may send nothing before its kernel ends, and random_delay alone
  // sends nothing at all, so their kernel timeout counts from the launch of a
  // captured kernel instead of its first data.
  const bool timeout_from_launch =
      cutracer::current_runtime_plan() != nullptr || !has_channel_instrumentation_enabled();

  // Timer for periodic TraceWriter flush (ensures data reaches disk
  // even when json_buffer_ hasn't hit the 1MB threshold, e.g. during kernel hang).
  time_t last_periodic_flush_time = 0;

  // Throttle counter for trace size limit checks (every SIZE_CHECK_INTERVAL iterations)
  uint64_t size_check_counter = 0;
  while (ctx_state->recv_thread_done == RecvThreadState::WORKING) {
    // NVBit flush waits for recv() to copy and acknowledge its final chunk.
    // Consume requests here, after fully parsing the preceding copied chunk.
    finish_requested_captures(ctx, ctx_state);
    const auto [num_recv_bytes, chunk_tag_epoch] =
        ctx_state->graph_node_tags.receive(*ch_host, recv_buffer, channel_buffer_size);

    if (num_recv_bytes > 0) {
      // Update last data received time for no-data hang detection
      ctx_state->last_data_received_time = time(nullptr);

      // Process data packets in this chunk

      uint32_t num_processed_bytes = 0;
      while (num_processed_bytes < num_recv_bytes) {
        const uint32_t remaining = num_recv_bytes - num_processed_bytes;
        if (remaining < sizeof(message_header_t)) {
          loprintf("ERROR: truncated channel header: remaining=%u expected=%zu\n", remaining, sizeof(message_header_t));
          mark_channel_failure(ctx_state, "truncated_channel_header");
          break;
        }

        // First read the message header to determine the message type
        message_header_t* header = (message_header_t*)&recv_buffer[num_processed_bytes];
        int32_t raw_type;
        memcpy(&raw_type, header, sizeof(raw_type));
        if (raw_type < MSG_TYPE_REG_INFO || raw_type >= MSG_TYPE_COUNT) {
          loprintf("ERROR: unknown channel message type %d at offset %u/%u\n", raw_type, num_processed_bytes,
                   num_recv_bytes);
          mark_channel_failure(ctx_state, "unknown_channel_message");
          break;
        }
        const message_type_t message_type = static_cast<message_type_t>(raw_type);
        const size_t message_size = get_message_size(message_type);
        if (message_size == 0) {
          loprintf("ERROR: unsupported channel message type %d at offset %u/%u\n", raw_type, num_processed_bytes,
                   num_recv_bytes);
          mark_channel_failure(ctx_state, "unsupported_channel_message");
          break;
        }
        if (remaining < message_size) {
          loprintf("ERROR: truncated channel message type %d: remaining=%u expected=%zu\n", raw_type, remaining,
                   message_size);
          mark_channel_failure(ctx_state, "truncated_channel_message");
          break;
        }

        uint64_t current_launch_id = get_kernel_launch_id(header);
        // A replayed graph node still carries its first launch's id.
        if (const auto node_launch = ctx_state->graph_node_tags.reroute(current_launch_id, chunk_tag_epoch)) {
          set_kernel_launch_id(header, *node_launch);
          current_launch_id = *node_launch;
        }
        if (!matches_capture_writer(header, current_launch_id)) {
          mark_channel_failure(ctx_state, "capture_writer_id_mismatch");
          num_processed_bytes += message_size;
          continue;
        }
        if (!has_capture_writer(ctx_state, current_launch_id)) {
          if (!ctx_state->channel_failed) {
            loprintf("ERROR: channel record has no capture writer: launch_id=%lu type=%d\n", current_launch_id,
                     raw_type);
          }
          mark_channel_failure(ctx_state, "record_without_capture_writer");
          num_processed_bytes += message_size;
          continue;
        }
        if (message_type == MSG_TYPE_PLAN_OBSERVATION) {
          try {
            auto plan = cutracer::current_runtime_plan();
            if (!plan) throw std::runtime_error("plan packet without a loaded plan");
            std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
            plan->consume(ctx, *reinterpret_cast<const plan_observation_t*>(header),
                          *ctx_state->trace_writers.at(current_launch_id));
          } catch (const std::exception& error) {
            mark_channel_failure(ctx_state, std::string("plan_packet_error: ") + error.what());
          }
          num_processed_bytes += message_size;
          continue;
        }
        bool is_new_kernel = false;
        if (current_launch_id != last_seen_kernel_launch_id) {
          is_new_kernel = true;
          if (last_seen_kernel_launch_id != UINT64_MAX) {
            // Cleanup for the previous kernel
            if (is_analysis_type_enabled(AnalysisType::PROTON_INSTR_HISTOGRAM)) {
              // Dump any remaining histograms for warps that were collecting
              for (auto& pair : warp_states) {
                if (pair.second.is_collecting && !pair.second.histogram.empty()) {
                  local_completed_histograms.push_back({pair.first, pair.second.region_counter, pair.second.histogram});
                }
              }
              dump_previous_kernel_data(last_seen_kernel_launch_id, local_completed_histograms);
              local_completed_histograms.clear();
              warp_states.clear();
            }
            if (is_analysis_type_enabled(AnalysisType::DEADLOCK_DETECTION)) {
              clear_deadlock_state(ctx_state, last_seen_kernel_launch_id);
            }
          }
          last_seen_kernel_launch_id = current_launch_id;

          // Track kernel timing (independent of DEADLOCK_DETECTION)
          if (is_new_kernel) {
            ctx_state->kernel_start_time = time(nullptr);
            ctx_state->last_data_received_time = time(nullptr);
          }

          // Initialize kernel warp tracking for the new kernel
          if (is_analysis_type_enabled(AnalysisType::DEADLOCK_DETECTION)) {
            KernelLaunchStateSnapshot launch_state;
            if (copy_kernel_launch_state(current_launch_id, launch_state) && launch_state.has_dimensions) {
              KernelWarpStats& stats = ctx_state->kernel_warp_tracking[current_launch_id];
              stats.dimensions = launch_state.dimensions;

              stats.total_warps = calculate_total_warps(launch_state.dimensions);
            }
          }
        }

        if (header->type == MSG_TYPE_REG_INFO) {
          reg_info_t* ri = (reg_info_t*)&recv_buffer[num_processed_bytes];
          if (ri->num_regs < 0 || ri->num_regs > MAX_REG_OPERANDS || ri->num_uregs < 0 ||
              ri->num_uregs > MAX_UREG_OPERANDS) {
            loprintf(
                "ERROR: invalid reg_info_t counts: launch_id=%lu opcode_id=%d num_regs=%d num_uregs=%d "
                "active_mask=0x%x\n",
                ri->kernel_launch_id, ri->opcode_id, ri->num_regs, ri->num_uregs, ri->active_mask);
            mark_dropped_record(ctx_state, current_launch_id, "invalid_register_counts");
            num_processed_bytes += sizeof(reg_info_t);
            continue;
          }

          // One snapshot serves both the deadlock checks and the SASS lookup below.
          KernelLaunchStateSnapshot launch_state;
          const bool has_launch_state = copy_kernel_launch_state(ri->kernel_launch_id, launch_state);
          std::shared_lock<std::shared_mutex> tables(ctx_state->instr_tables_mutex);

          if (is_analysis_type_enabled(AnalysisType::DEADLOCK_DETECTION)) {
            WarpKey key = {ri->cta_id_x, ri->cta_id_y, ri->cta_id_z, ri->warp_id};
            if (is_new_kernel) {
              ctx_state->hang_check.restart(cutracer::HangCheckPolicy::Clock::now());
            }
            ctx_state->active_warps.insert(key);
            // Update last seen time for this warp
            ctx_state->last_seen_time_by_warp[key] = time(nullptr);

            // Track this warp in the kernel's all_seen_warps set
            if (ctx_state->kernel_warp_tracking.count(ri->kernel_launch_id)) {
              ctx_state->kernel_warp_tracking[ri->kernel_launch_id].all_seen_warps.insert(key);
            }

            update_loop_state(ctx_state, key, ri);

            // Determine if current instruction is BAR.SYNC.DEFER_BLOCKING
            bool is_barrier_defer = false;
            if (has_launch_state) {
              is_barrier_defer = is_barrier_defer_blocking_for_opcode(ctx_state, launch_state.func, ri->opcode_id);
            }
            ctx_state->last_is_defer_blocking_by_warp[key] = is_barrier_defer;

            // Mark EXIT candidate if this opcode_id is an EXIT of the function it names
            const CUfunction exit_func = ctx_state->function_for_opcode(launch_state.func, ri->opcode_id);
            if (exit_func != nullptr) {
              if (ctx_state->exit_opcode_ids.count(exit_func) &&
                  ctx_state->exit_opcode_ids[exit_func].count(ri->opcode_id)) {
                if (!ctx_state->exit_candidate_since_by_warp.count(key)) {
                  ctx_state->exit_candidate_since_by_warp[key] = time(nullptr);
                }
              }
            }
          }
          // Get SASS string and register indices for trace output
          std::string sass_str_cpp;
          const RegIndices* reg_indices_ptr = nullptr;
          if (has_launch_state) {
            sass_str_cpp = record_sass(ctx_state, launch_state.func, ri->opcode_id);
            // Lookup register indices (static data from instrumentation time)
            const CUfunction record_func = ctx_state->function_for_opcode(launch_state.func, ri->opcode_id);
            if (ctx_state->id_to_reg_indices_map.count(record_func) &&
                ctx_state->id_to_reg_indices_map[record_func].count(ri->opcode_id)) {
              reg_indices_ptr = &ctx_state->id_to_reg_indices_map[record_func][ri->opcode_id];
            }
          }
          // reg_indices_ptr stays valid: a published table is only erased
          // when its module unloads, after the receiver's chunk boundary.
          tables.unlock();

          // Unified trace output through TraceWriter for all modes (per-launch files)
          {
            std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
            auto it = ctx_state->trace_writers.find(ri->kernel_launch_id);
            auto index_it = ctx_state->trace_index_by_kernel.find(ri->kernel_launch_id);
            if (it != ctx_state->trace_writers.end() && it->second &&
                index_it != ctx_state->trace_index_by_kernel.end()) {
              // Get trace_index (monotonically increasing per kernel)
              uint64_t trace_idx = index_it->second++;

              // Get timestamp
              uint64_t timestamp = get_timestamp_ns();

              // Create TraceRecord and write (mode 0/1/2 handled by TraceWriter)
              auto record = TraceRecord::create_reg_trace(ctx, sass_str_cpp, trace_idx, timestamp, ri, reg_indices_ptr);
              record.reg_ipoint = reg_trace_ipoint() == IPOINT_BEFORE ? "before" : "after";
              it->second->write_trace(record);
            }
          }
          num_processed_bytes += sizeof(reg_info_t);

        } else if (header->type == MSG_TYPE_OPCODE_ONLY) {
          opcode_only_t* oi = (opcode_only_t*)&recv_buffer[num_processed_bytes];

          if (is_analysis_type_enabled(AnalysisType::PROTON_INSTR_HISTOGRAM)) {
            process_instruction_histogram(oi, ctx_state, warp_states, local_completed_histograms);
          }

          // Get SASS string for trace output
          std::string sass_str_cpp;
          KernelLaunchStateSnapshot launch_state;
          if (copy_kernel_launch_state(oi->kernel_launch_id, launch_state)) {
            std::shared_lock<std::shared_mutex> tables(ctx_state->instr_tables_mutex);
            sass_str_cpp = record_sass(ctx_state, launch_state.func, oi->opcode_id);
          }

          // Unified TraceWriter output (per-launch files)
          {
            std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
            auto it = ctx_state->trace_writers.find(oi->kernel_launch_id);
            auto index_it = ctx_state->trace_index_by_kernel.find(oi->kernel_launch_id);
            if (it != ctx_state->trace_writers.end() && it->second &&
                index_it != ctx_state->trace_index_by_kernel.end()) {
              uint64_t trace_idx = index_it->second++;
              uint64_t timestamp = get_timestamp_ns();
              auto record = TraceRecord::create_opcode_trace(ctx, sass_str_cpp, trace_idx, timestamp, oi);
              it->second->write_trace(record);
            }
          }

          num_processed_bytes += sizeof(opcode_only_t);

        } else if (header->type == MSG_TYPE_MEM_ADDR_ACCESS) {
          mem_addr_access_t* mem = (mem_addr_access_t*)&recv_buffer[num_processed_bytes];

          // Get SASS string for trace output
          std::string sass_str_cpp;
          KernelLaunchStateSnapshot launch_state;
          if (copy_kernel_launch_state(mem->kernel_launch_id, launch_state)) {
            std::shared_lock<std::shared_mutex> tables(ctx_state->instr_tables_mutex);
            sass_str_cpp = record_sass(ctx_state, launch_state.func, mem->opcode_id);
          }

          // Unified TraceWriter output (per-launch files)
          {
            std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
            auto it = ctx_state->trace_writers.find(mem->kernel_launch_id);
            auto index_it = ctx_state->trace_index_by_kernel.find(mem->kernel_launch_id);
            if (it != ctx_state->trace_writers.end() && it->second &&
                index_it != ctx_state->trace_index_by_kernel.end()) {
              uint64_t trace_idx = index_it->second++;
              uint64_t timestamp = get_timestamp_ns();
              auto record = TraceRecord::create_mem_trace(ctx, sass_str_cpp, trace_idx, timestamp, mem);
              static const char* const kMemAddrIpoint = record_ipoint_label(InstrumentType::MEM_ADDR_TRACE);
              record.addr_ipoint = kMemAddrIpoint;
              it->second->write_trace(record);
            }
          }

          num_processed_bytes += sizeof(mem_addr_access_t);

        } else if (header->type == MSG_TYPE_MEM_VALUE_ACCESS) {
          mem_value_access_t* mem_value = (mem_value_access_t*)&recv_buffer[num_processed_bytes];

          // Get SASS string for trace output
          std::string sass_str_cpp;
          KernelLaunchStateSnapshot launch_state;
          if (copy_kernel_launch_state(mem_value->kernel_launch_id, launch_state)) {
            std::shared_lock<std::shared_mutex> tables(ctx_state->instr_tables_mutex);
            sass_str_cpp = record_sass(ctx_state, launch_state.func, mem_value->opcode_id);
          }

          // Unified TraceWriter output (per-launch files)
          {
            std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
            auto it = ctx_state->trace_writers.find(mem_value->kernel_launch_id);
            auto index_it = ctx_state->trace_index_by_kernel.find(mem_value->kernel_launch_id);
            if (it != ctx_state->trace_writers.end() && it->second &&
                index_it != ctx_state->trace_index_by_kernel.end()) {
              uint64_t trace_idx = index_it->second++;
              uint64_t timestamp = get_timestamp_ns();
              auto record = TraceRecord::create_mem_value_trace(ctx, sass_str_cpp, trace_idx, timestamp, mem_value);
              static const char* const kMemValueIpoint = record_ipoint_label(InstrumentType::MEM_VALUE_TRACE);
              record.addr_ipoint = kMemValueIpoint;
              it->second->write_trace(record);
            }
          }

          num_processed_bytes += sizeof(mem_value_access_t);
        } else if (header->type == MSG_TYPE_LOAD_VALUE) {
          load_value_t* load_value = (load_value_t*)&recv_buffer[num_processed_bytes];

          std::string sass_str_cpp;
          KernelLaunchStateSnapshot launch_state;
          if (copy_kernel_launch_state(load_value->kernel_launch_id, launch_state)) {
            std::shared_lock<std::shared_mutex> tables(ctx_state->instr_tables_mutex);
            sass_str_cpp = record_sass(ctx_state, launch_state.func, load_value->opcode_id);
          }

          {
            std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
            auto it = ctx_state->trace_writers.find(load_value->kernel_launch_id);
            auto index_it = ctx_state->trace_index_by_kernel.find(load_value->kernel_launch_id);
            if (it != ctx_state->trace_writers.end() && it->second &&
                index_it != ctx_state->trace_index_by_kernel.end()) {
              uint64_t trace_idx = index_it->second++;
              uint64_t timestamp = get_timestamp_ns();
              auto record = TraceRecord::create_load_value_trace(ctx, sass_str_cpp, trace_idx, timestamp, load_value);
              static const char* const kLoadValueIpoint = record_ipoint_label(InstrumentType::LOAD_VALUE_TRACE);
              record.addr_ipoint = kLoadValueIpoint;
              it->second->write_trace(record);
            }
          }

          num_processed_bytes += sizeof(load_value_t);
        } else if (header->type == MSG_TYPE_TMA_ACCESS) {
          tma_access_t* tma = (tma_access_t*)&recv_buffer[num_processed_bytes];
          if (tma->tma_param_size > TMA_PARAM_HANDLE_MAX_BYTES) {
            loprintf("ERROR: invalid tma_access_t size: launch_id=%lu opcode_id=%d size=%u max=%d\n",
                     tma->kernel_launch_id, tma->opcode_id, tma->tma_param_size, TMA_PARAM_HANDLE_MAX_BYTES);
            mark_dropped_record(ctx_state, current_launch_id, "invalid_tma_size");
            num_processed_bytes += sizeof(tma_access_t);
            continue;
          }

          // Get SASS string for trace output
          std::string sass_str_cpp;
          KernelLaunchStateSnapshot launch_state;
          if (copy_kernel_launch_state(tma->kernel_launch_id, launch_state)) {
            std::shared_lock<std::shared_mutex> tables(ctx_state->instr_tables_mutex);
            sass_str_cpp = record_sass(ctx_state, launch_state.func, tma->opcode_id);
          }

          // Extract the FULL opcode (e.g. "UTMALDG.2D") from the SASS string.
          // nvbit_parse_tma_transfer_info()'s internal parseDim() reads the
          // dimension token (".2D") FROM this opcode string — stripping it
          // causes a fatal assert. The NVBit reference tool (mem_trace_tma)
          // uses instr->getOpcode() which returns the full form, so we mirror
          // that: stop at whitespace, NOT at '.'.
          //
          // SASS format: "[@P0 ]OPCODE[.modifiers] args ;"
          std::string opcode_full;
          {
            size_t p = 0;
            if (p < sass_str_cpp.size() && sass_str_cpp[p] == '@') {
              size_t sp = sass_str_cpp.find(' ', p);
              if (sp != std::string::npos) {
                p = sp + 1;
              }
            }
            size_t end = p;
            while (end < sass_str_cpp.size() && sass_str_cpp[end] != ' ' && sass_str_cpp[end] != '\t') {
              ++end;
            }
            opcode_full = sass_str_cpp.substr(p, end - p);
          }

          // Parse the TMA descriptor on the host side (NVBit 1.8). The full
          // opcode (with .2D / .3D modifier) is required — see the SASS
          // parser above.
          TMATransferInfo_t tma_info{};
          bool tma_info_valid = false;
          if (!opcode_full.empty() && tma->tma_param_size > 0) {
            tma_info =
                nvbit_parse_tma_transfer_info(ctx, opcode_full.c_str(), tma->tma_param_handle_raw, tma->tma_param_size);
            tma_info_valid = true;
          }

          loprintf_v("TMA: cta=[%d,%d,%d] warp=%d pc=0x%lx opcode=%s handle_size=%u\n", tma->cta_id_x, tma->cta_id_y,
                     tma->cta_id_z, tma->warp_id, tma->pc, opcode_full.c_str(), tma->tma_param_size);

          // Unified TraceWriter output (per-launch files)
          {
            std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
            auto it = ctx_state->trace_writers.find(tma->kernel_launch_id);
            auto index_it = ctx_state->trace_index_by_kernel.find(tma->kernel_launch_id);
            if (it != ctx_state->trace_writers.end() && it->second &&
                index_it != ctx_state->trace_index_by_kernel.end()) {
              uint64_t trace_idx = index_it->second++;
              uint64_t timestamp = get_timestamp_ns();
              auto record = TraceRecord::create_tma_trace(ctx, sass_str_cpp, trace_idx, timestamp, tma,
                                                          tma_info_valid ? &tma_info : nullptr);
              it->second->write_trace(record);
            } else {
              loprintf("WARNING: No TraceWriter for TMA kernel_launch_id=%lu\n", tma->kernel_launch_id);
            }
          }

          num_processed_bytes += sizeof(tma_access_t);
        } else {
          // get_message_size() rejects unknown values above. Keep this branch
          // terminating in case a new type is added without a parser here.
          loprintf("ERROR: unhandled channel message type %d at offset %u/%u\n", header->type, num_processed_bytes,
                   num_recv_bytes);
          mark_channel_failure(ctx_state, "unhandled_channel_message");
          break;
        }
      }
    }

    // Periodic flush: write all TraceWriters' json_buffer_ to disk every PERIODIC_FLUSH_SECS,
    // even if they haven't reached the 1MB threshold.
    // This ensures partial trace data (including metadata written during
    // enter_kernel_launch) is persisted during kernel hangs. We iterate ALL
    // writers because in barrier hang scenarios, no GPU data arrives and
    // last_seen_kernel_launch_id remains UINT64_MAX, so we can't rely on it.
    {
      time_t now = time(nullptr);
      if (now - last_periodic_flush_time >= PERIODIC_FLUSH_SECS) {
        last_periodic_flush_time = now;
        // Flush TraceWriter buffers
        std::shared_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
        for (auto& [launch_id, writer] : ctx_state->trace_writers) {
          if (writer) {
            writer->flush();
          }
        }
        lock.unlock();

        // Flush log file buffers
        flush_log_files();
      }
    }

    // Deadlock detection (requires -a deadlock_detection)
    if (is_analysis_type_enabled(AnalysisType::DEADLOCK_DETECTION) && last_seen_kernel_launch_id != UINT64_MAX) {
      check_kernel_hang(ctx_state, last_seen_kernel_launch_id);
    }

    // Resource protection (independent, always active when configured)
    if (kernel_timeout_s > 0 && (timeout_from_launch || last_seen_kernel_launch_id != UINT64_MAX)) {
      check_kernel_timeout(ctx_state, last_seen_kernel_launch_id);
    }
    // No-data timeout: does NOT require last_seen_kernel_launch_id because
    // immediate-silence hangs never produce any data (launch_id stays UINT64_MAX).
    // The function uses kernel_start_time (set at launch) as fallback.
    if (no_data_timeout_s > 0) {
      check_no_data_timeout(ctx_state, last_seen_kernel_launch_id);
    }
    if (trace_size_limit_mb > 0 && ++size_check_counter % SIZE_CHECK_INTERVAL == 0) {
      check_trace_size_limit(ctx_state);
    }
  }

  finish_requested_captures(ctx, ctx_state);

  // Dump data for the very last kernel if it exists.
  if (last_seen_kernel_launch_id != UINT64_MAX) {
    // Dump any remaining histograms for warps that were still collecting.
    for (const std::pair<const int, WarpState>& pair : warp_states) {
      if (pair.second.is_collecting && !pair.second.histogram.empty()) {
        local_completed_histograms.push_back({pair.first, pair.second.region_counter, pair.second.histogram});
      }
    }
    if (!local_completed_histograms.empty()) {
      dump_previous_kernel_data(last_seen_kernel_launch_id, local_completed_histograms);
    }
  }

  {
    std::unique_lock<std::shared_mutex> lock(ctx_state->writers_mutex);
    for (const auto& [launch_id, writer] : ctx_state->trace_writers) {
      if (writer) {
        writer->finish(launch_id, false, false);
        delete writer;
      }
    }
    ctx_state->trace_writers.clear();
    ctx_state->trace_index_by_kernel.clear();
  }
  free(recv_buffer);
  ctx_state->recv_thread_done = RecvThreadState::FINISHED;
  return NULL;
}
