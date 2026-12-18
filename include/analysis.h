/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 *
 * See LICENSE file in the root directory for Meta's license terms.
 */

#ifndef ANALYSIS_H
#define ANALYSIS_H
#include <atomic>
#include <cstdint>
#include <ctime>
#include <deque>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "capture_completion.h"
#include "common.h"
#include "device_function_opcodes.h"
#include "hang_check_policy.h"
#include "instr_category.h"
#include "instr_mem_info.h"
#include "kernel_types.h"
#include "launch_code_state.h"
#include "launch_drain_worker.h"
#include "nvbit.h"
/* for channel */
#include "utils/channel.hpp"

// Forward declaration for TraceWriter (defined in trace_writer.h)
class TraceWriter;

// Length of the per-warp instruction ring buffer (WarpLoopState::history).
// Defined here so warp_status.cu and analysis.cu share a single source of truth.
#define PC_HISTORY_LEN 32

/* Thread state enum */
enum class RecvThreadState {
  INIT,
  WORKING,
  STOP,
  FINISHED,
};

/* ===== Data Structures ===== */

// Merged trace record containing mandatory reg trace and optional mem trace
struct TraceRecordMerged {
  reg_info_t reg;
  bool has_mem = false;
  uint64_t mem_addrs[32] = {0};
};

// Structure to track the loop state of a warp
struct WarpLoopState {
  // Circular buffer of recent merged trace records
  std::vector<TraceRecordMerged> history;
  uint8_t head;    // Next write position in circular buffer
  uint8_t filled;  // Number of valid entries written, capped at buffer size
  uint64_t last_sig;
  uint8_t last_period;
  uint32_t repeat_cnt;
  bool loop_flag;

  // Structure to hold complete loop information
  struct LoopInfo {
    std::vector<TraceRecordMerged> instructions;  // Copy of one canonical period
    uint8_t period;
  };

  LoopInfo current_loop;

  WarpLoopState() : head(0), filled(0), last_sig(0), last_period(0), repeat_cnt(0), loop_flag(false) {
  }

  // The record written last. Requires filled > 0.
  const TraceRecordMerged& newest() const {
    return history[(head + PC_HISTORY_LEN - 1) % PC_HISTORY_LEN];
  }
};

/**
 * @brief Represents the state of a single warp during instruction histogram
 * analysis.
 *
 * This structure tracks whether a warp is currently in a region of interest
 * for collection and stores the histogram data for that region.
 */
struct WarpState {
  /**
   * @brief A flag indicating whether instruction collection is active for this
   * warp.
   *
   * This acts as a switch, turned on by a "start" clock instruction and off
   * by an "end" clock instruction.
   */
  bool is_collecting = false;
  /**
   * @brief A counter for the number of regions analyzed for this warp.
   *
   * This helps in uniquely identifying each region within a warp's execution.
   */
  int region_counter = 0;
  /**
   * @brief The histogram of instructions collected for the current region.
   *
   * Maps an instruction name (string) to its execution count (int).
   */
  std::map<std::string, int> histogram;
};

/**
 * @brief Stores the completed instruction histogram for a specific region of a
 * warp.
 */
struct RegionHistogram {
  /**
   * @brief The ID of the warp.
   */
  int warp_id;
  /**
   * @brief The ID of the region within the warp.
   */
  int region_id;
  /**
   * @brief The completed histogram for this region.
   */
  std::map<std::string, int> histogram;
};

/**
 * @brief Per-function static metadata collected once during instrumentation.
 *
 * Aggregates all per-function attributes that do not change across launches,
 * eliminating the need to re-query CUDA driver APIs on every launch.
 */
struct KernelFuncMetadata {
  std::string mangled_name;
  std::string unmangled_name;
  std::string kernel_checksum;  // FNV-1a hash hex string
  std::string cubin_path;       // Only set when dump_cubin is enabled
  std::string cubin_sha256;
  size_t instruction_count = 0;
  size_t reg_trace_instruction_count = 0;
  // Opcode ids of the root function's instructions load_value_trace records.
  std::vector<int> load_value_opcodes;
  size_t instrumentation_errors = 0;
  uint64_t func_addr = 0;       // nvbit_get_func_addr()
  int nregs = 0;                // CU_FUNC_ATTRIBUTE_NUM_REGS
  int shmem_static_nbytes = 0;  // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
  uint32_t sm_family = 0;       // nvbit_get_sm_family()
  CUcontext owner_context = nullptr;
  CUmodule owner_module = nullptr;
  nlohmann::json runtime_identity;
  bool runtime_identity_attempted = false;

  /// Serialize per-function static attributes to JSON.
  nlohmann::json to_json() const {
    nlohmann::json j;
    j["mangled_name"] = mangled_name;
    j["unmangled_name"] = unmangled_name;
    j["kernel_checksum"] = kernel_checksum;
    std::ostringstream oss;
    oss << "0x" << std::hex << func_addr;
    j["func_addr"] = oss.str();
    j["nregs"] = nregs;
    j["shmem_static"] = shmem_static_nbytes;
    j["sm_family"] = sm_family;
    if (!cubin_path.empty()) {
      j["cubin_path"] = cubin_path;
    }
    if (!cubin_sha256.empty()) {
      j["cubin_sha256"] = cubin_sha256;
    }
    return j;
  }
};

/**
 * @brief Stores the completed instruction histogram for a specific region of a
 * warp.
 */
struct ExitQuarantineState;

struct CTXstate {
  /* context id */
  int id;

  /* Channel used to communicate from GPU to CPU receiving thread */
  ChannelDev* channel_dev = nullptr;
  ChannelHost channel_host;

  /* Exit quarantine device state and host copy; null when off. */
  ExitQuarantineState* exit_quarantine = nullptr;
  ExitQuarantineState* exit_quarantine_host = nullptr;
  std::unordered_set<CUfunction> exit_quarantine_functions;

  /* Preloaded tool module for flush_channel (avoids <<<>>> module load deadlock) */
  CUmodule tool_module = nullptr;
  CUfunction flush_channel_func = nullptr;

  // Start with INIT, so that if no kernel is launched in the ctx, there is
  // no need to wait on the thread at the context termination.
  // After initialization, set it to WORKING to make recv thread get data,
  // parent thread sets it to STOP to make recv thread stop working.
  // recv thread sets it to FINISHED when it cleans up.
  // parent thread should wait until the state becomes FINISHED to clean up.
  std::atomic<RecvThreadState> recv_thread_done{RecvThreadState::INIT};
  CaptureCompletionQueue capture_completions;
  GraphNodeTags graph_node_tags;
  // Waits for launches to finish, flushes the channel and posts their capture
  // completions off the launching thread. Its flush stream is private, so a
  // flush never queues behind or ahead of application work.
  std::unique_ptr<cutracer::LaunchDrainWorker> drain_worker;
  cudaStream_t drain_stream = nullptr;
  std::atomic<bool> channel_failed{false};
  std::unordered_set<CUfunction> instrumented_launch_roots;
  // Handles of functions whose module this context unloaded.
  std::unordered_set<CUfunction> retired_function_handles;
  // Direct launches with a runtime identity launch record awaiting completion.
  // The drain worker erases entries while launching threads insert them.
  std::unordered_set<uint64_t> identified_launches;
  std::mutex identified_launches_mutex;
  // Which code each launched function runs, for non-blocking launches, and
  // the functions each launch root brings with it (itself and its callees).
  // Used only from CUDA callbacks, which hold cuda_event_mutex, and at context
  // teardown, when nothing can launch on the context. Neither member has its
  // own lock.
  cutracer::LaunchCodeState launch_code;
  std::unordered_map<CUfunction, std::vector<const void*>> launch_code_functions;

  // Whether the context and the channel need a synchronization at termination.
  // Set to true when a kernel is actually launched (not during stream capture
  // or graph build). Used by nvbit_at_ctx_term to decide whether to flush.
  bool need_sync = false;

  // Guards the per-function instruction tables below: launching threads
  // publish a function's tables when they instrument it while the receiver
  // looks records up in them, and with overlapping launches the receiver is
  // usually busy when that happens.
  mutable std::shared_mutex instr_tables_mutex;
  // Per-function SASS mappings for instruction histogram feature
  std::unordered_map<CUfunction, std::map<int, std::string>> id_to_sass_map;
  // Per-function SASS binary encoding (from Instr::getSassBinary(), nvbit 1.8+)
  std::unordered_map<CUfunction, std::map<int, std::vector<uint8_t>>> id_to_sass_binary_map;
  // Per-function register indices mapping (static data, collected at instrumentation time)
  std::unordered_map<CUfunction, std::map<int, RegIndices>> id_to_reg_indices_map;
  // Per-function memory attributes of memory instructions (static, from the
  // Instr API at instrumentation time)
  std::unordered_map<CUfunction, std::map<int, cutracer::InstrMemInfo>> id_to_mem_info_map;
  std::unordered_map<CUfunction, std::unordered_set<int>> clock_opcode_ids;
  // Per-function EXIT opcode ids (statically identified at instrumentation time)
  std::unordered_map<CUfunction, std::unordered_set<int>> exit_opcode_ids;
  // The opcode-id range of each instrumented device function and the device
  // functions each launch root calls (see device_function_opcodes.h), for
  // kernel_metadata.device_functions. Retired with their module.
  cutracer::DeviceFunctionOpcodes<CUfunction> device_function_opcodes;

  // The function whose tables describe `opcode_id` in a launch of `root`: the
  // root itself, or the device function whose range holds it (nullptr when
  // none does). Callers hold instr_tables_mutex.
  CUfunction function_for_opcode(CUfunction root, int opcode_id) const {
    if (!cutracer::is_device_function_opcode(opcode_id)) return root;
    return device_function_opcodes.function_of(static_cast<uint32_t>(opcode_id)).value_or(nullptr);
  }

  /* State for Deadlock/Hang Detection */
  std::map<WarpKey, WarpLoopState> loop_states;
  std::set<WarpKey> active_warps;
  cutracer::HangCheckPolicy hang_check;

  // Pending mem traces per warp for out-of-order arrival (mem before reg)
  std::unordered_map<WarpKey, std::deque<mem_addr_access_t>, WarpKey::Hash> pending_mem_by_warp;

  // Per-warp activity timestamps for inactive cleanup
  std::unordered_map<WarpKey, time_t, WarpKey::Hash> last_seen_time_by_warp;
  std::unordered_map<WarpKey, time_t, WarpKey::Hash> exit_candidate_since_by_warp;

  // Per-warp last observed state: whether last instruction was BAR.SYNC.DEFER_BLOCKING
  std::unordered_map<WarpKey, bool, WarpKey::Hash> last_is_defer_blocking_by_warp;

  // Deadlock handling
  std::atomic<time_t> kernel_start_time{0};
  // Kernel that set kernel_start_time, for the kernel timeout message
  // (guarded by writers_mutex)
  std::string kernel_start_name;
  std::atomic<time_t> last_data_received_time{0};
  bool deadlock_termination_initiated = false;

  // Warp statistics tracking per kernel launch
  std::unordered_map<uint64_t, KernelWarpStats> kernel_warp_tracking;

  // Per-launch TraceWriter map for JSON output (mode 1/2)
  // Maps kernel_launch_id -> TraceWriter*
  // Each kernel launch gets its own trace file
  std::map<uint64_t, TraceWriter*> trace_writers;
  mutable std::shared_mutex writers_mutex;

  // Per-kernel trace index counter (monotonically increasing)
  // Maps kernel_launch_id -> current trace_index
  std::unordered_map<uint64_t, uint64_t> trace_index_by_kernel;
};

// =================================================================================
// Function Declarations
// =================================================================================

/**
 * @brief The main thread function for receiving and processing data from the
 * GPU.
 *
 * This function runs in a separate CPU thread, continuously receiving data
 * packets (like `reg_info_t`, `mem_access_t`, `opcode_only_t`) from the GPU
 * channel and dispatching them for analysis.
 *
 * @param args A pointer to the `CUcontext` for which this thread is launched.
 * @return void*
 */
void* recv_thread_fun(void* args);

/**
 * @brief Whether a warp has sent no record for the no-data timeout.
 *
 * Such a warp waits where the deadlock check cannot see it, for example at a
 * cluster barrier or in a loop that the instruction filters leave untraced, so
 * the check does not count it as progressing. Always false when the no-data
 * timeout is off.
 */
bool is_silent_warp(const CTXstate* ctx_state, const WarpKey& key, time_t now);

/**
 * @brief Writes a set of histograms to a formatted CSV file.
 *
 * @param ctx The CUDA context.
 * @param func The kernel function.
 * @param iteration The iteration number of the kernel launch.
 * @param histograms The histogram data to be written.
 */
void dump_histograms_to_csv(CUcontext ctx, CUfunction func, uint32_t iteration,
                            const std::vector<RegionHistogram>& histograms);

#endif /* ANALYSIS_H */
