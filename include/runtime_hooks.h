/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */
#pragma once

// NVBit callback implementation details. Included once after the shared tool
// state and launch geometry definitions in cutracer.cu.
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <vector>

#include "plan_runtime.h"
#include "runtime_identity.h"
#include "stream_order.h"

static KernelFuncMetadata& get_or_create_kernel_func_metadata(CUfunction func, CUcontext ctx);
static void dump_kernel_cubin(CUcontext ctx, CUfunction func, KernelFuncMetadata& meta);

// The kernel's id of the calling thread.
static uint64_t host_thread_id() {
  return static_cast<uint64_t>(syscall(SYS_gettid));
}

static cutracer::RuntimeIdentitySession runtime_identity;
static std::atomic<bool> runtime_plan_requested{false};
static cutracer::RuntimeGraphTracker runtime_graph_tracker;

static void runtime_identity_error(const std::string& reason) {
  loprintf("WARNING: runtime identity unavailable: %s\n", reason.c_str());
  try {
    runtime_identity.event([&](auto& ledger) { ledger.gap(reason); });
  } catch (const std::exception& error) {
    loprintf("ERROR: could not preserve runtime gap: %s\n", error.what());
  }
}

template <class F>
static void runtime_event(F&& callback) {
  try {
    runtime_identity.event(std::forward<F>(callback));
  } catch (const std::exception& error) {
    runtime_identity_error(error.what());
  }
}

// NVBit caches instructions, CUBIN bytes and instrumentation per CUfunction and
// does not retire them on module unload, so a handle value reused by a later
// module in the same context cannot be inspected or instrumented reliably.
static bool reused_function_handle(CUcontext ctx, CUfunction func) {
  const auto state = ctx_state_map.find(ctx);
  return state != ctx_state_map.end() && state->second && state->second->retired_function_handles.count(func);
}

static void runtime_plan_error(const std::string& reason) {
  if (auto plan = cutracer::current_runtime_plan()) {
    try {
      plan->disable(reason);
    } catch (const std::exception& error) {
      loprintf("ERROR: could not finalize plan failure: %s\n", error.what());
    }
  }
  runtime_event([&](auto& ledger) { ledger.plan_event("plan_error", {{"reason", reason}}); });
  fprintf(stderr, "CUTracer: instrumentation plan disabled: %s\n", reason.c_str());
  fflush(stderr);
}

template <class F>
static auto apply_runtime_plan(F&& callback) -> decltype(callback(std::declval<cutracer::PlanRuntime&>())) {
  using Result = decltype(callback(std::declval<cutracer::PlanRuntime&>()));
  if (auto plan = cutracer::current_runtime_plan()) {
    try {
      return callback(*plan);
    } catch (const std::exception& error) {
      runtime_plan_error(error.what());
    }
  }
  if constexpr (!std::is_void_v<Result>) return Result{};
}

static void identify_runtime_function(CUcontext ctx, CUfunction func, KernelFuncMetadata& meta) {
  // A failed attempt already recorded its gap for this function lifetime.
  if (!runtime_identity.active() || meta.runtime_identity_attempted) return;
  meta.runtime_identity_attempted = true;
  runtime_event([&](auto& ledger) {
    meta.runtime_identity = ledger.capture_function(
        reinterpret_cast<uint64_t>(ctx), reinterpret_cast<uint64_t>(meta.owner_module),
        reinterpret_cast<uint64_t>(func), [&]() -> nlohmann::json {
          if (reused_function_handle(ctx, func)) {
            throw std::runtime_error("CUfunction handle reused after module unload; NVBit function state may be stale");
          }
          CUcontext current = nullptr;
          CUdevice device = 0;
          CUuuid uuid{};
          if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != ctx || cuCtxGetDevice(&device) != CUDA_SUCCESS ||
              cuDeviceGetUuid(&uuid, device) != CUDA_SUCCESS || !meta.owner_module) {
            throw std::runtime_error("CUDA context device or module identity unavailable");
          }
          if (meta.cubin_sha256.empty()) dump_kernel_cubin(ctx, func, meta);
          if (meta.cubin_sha256.empty()) throw std::runtime_error("NVBit cubin snapshot unavailable");
          std::string device_uuid;
          constexpr char hex[] = "0123456789abcdef";
          for (const auto byte : uuid.bytes) {
            const auto value = static_cast<unsigned char>(byte);
            device_uuid += hex[value >> 4];
            device_uuid += hex[value & 15];
          }
          nlohmann::json instructions = nlohmann::json::array();
          for (auto* instruction : nvbit_get_instrs(ctx, func)) {
            std::vector<uint8_t> bytes;
            instruction->getSassBinary(
                [](uint8_t b, void* data) { static_cast<std::vector<uint8_t>*>(data)->push_back(b); }, &bytes);
            if (bytes.empty()) throw std::runtime_error("NVBit instruction bytes unavailable");
            std::string binary;
            for (const auto byte : bytes) {
              binary += hex[byte >> 4];
              binary += hex[byte & 15];
            }
            instructions.push_back({{"pc", instruction->getOffset()},
                                    {"bytes", binary},
                                    {"opcode_index", instruction->getIdx()},
                                    {"sass", instruction->getSass()}});
          }
          int binary_version = 0, driver_version = 0;
          if (cuFuncGetAttribute(&binary_version, CU_FUNC_ATTRIBUTE_BINARY_VERSION, func) != CUDA_SUCCESS ||
              cuDriverGetVersion(&driver_version) != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA binary or driver version unavailable");
          }
          return {{"entry", meta.mangled_name},
                  {"cubin_sha256", meta.cubin_sha256},
                  {"cubin_path", meta.cubin_path},
                  {"binary_identity_source", "nvbit_dump_cubin"},
                  {"pc_namespace", "function_relative_bytes"},
                  {"instructions", instructions},
                  {"device_ordinal", device},
                  {"device_uuid", device_uuid},
                  {"sm_family", meta.sm_family},
                  {"cuda_binary_version", binary_version},
                  {"cuda_driver_version", driver_version},
                  {"target_suffix_inferred", false}};
        });
  });
}

static std::string runtime_trace_basename(const std::string& legacy, const nlohmann::json& identity) {
  if (identity.is_null()) return legacy;
  const std::string prefix = output_dir.empty() ? "" : output_dir + (output_dir.back() == '/' ? "" : "/");
  return prefix + "capture_" + identity.at("launch").get<std::string>();
}

// The memory synchronization domain and map a stream gives its launches (the
// launch's own attributes, recorded with its trace, take precedence).
static nlohmann::json runtime_stream_mem_sync_domain(uint64_t stream, bool per_thread_api) {
  CUlaunchAttributeValue domain{}, map{};
  const auto handle =
      cutracer::runtime_domain_stream(reinterpret_cast<CUstream>(stream), per_thread_api, CU_STREAM_PER_THREAD);
  if (cuStreamGetAttribute(handle, CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN, &domain) != CUDA_SUCCESS ||
      cuStreamGetAttribute(handle, CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP, &map) != CUDA_SUCCESS) {
    return nullptr;
  }
  return {{"domain", cutracer::mem_sync_domain_name(domain.memSyncDomain)},
          {"map", {{"default", map.memSyncDomainMap.default_}, {"remote", map.memSyncDomainMap.remote}}}};
}

// NVBit reports both graph default streams as zero. Preserve that ambiguity
// rather than assigning those nodes to the legacy stream.
static void runtime_stream_identity(nlohmann::json& data, CUstream stream, std::optional<bool> per_thread_api) {
  data["stream_handle"] = reinterpret_cast<uint64_t>(stream);
  if (!stream && !per_thread_api.has_value()) return;
  if (stream == CU_STREAM_PER_THREAD || (!stream && per_thread_api.value_or(false))) {
    data["stream_kind"] = "per_thread";
  } else if (!stream || stream == CU_STREAM_LEGACY) {
    data["stream_kind"] = "legacy";
  } else {
    data["stream_kind"] = "explicit";
    // A destroyed stream's handle may be reused. Do not query a capturing stream.
    CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
    unsigned long long id = 0;
    data["stream_id"] = nullptr;
    if (cuStreamIsCapturing(stream, &status) == CUDA_SUCCESS && status == CU_STREAM_CAPTURE_STATUS_NONE &&
        cuStreamGetId(stream, &id) == CUDA_SUCCESS) {
      data["stream_id"] = id;
    }
  }
}

static nlohmann::json identify_runtime_launch(CUcontext ctx, CUfunction func, uint64_t id, const KernelDimensions& dims,
                                              const ClusterLaunchInfo& cluster, uint64_t stream, const char* kind,
                                              bool selected, std::optional<bool> per_thread_api,
                                              uint64_t graph_handle = 0,
                                              std::optional<uint64_t> graph_invocation = std::nullopt) {
  nlohmann::json result;
  if (!runtime_identity.active()) return result;
  auto& meta = get_or_create_kernel_func_metadata(func, ctx);
  identify_runtime_function(ctx, func, meta);
  if (meta.runtime_identity.is_null()) return result;
  nlohmann::json attributes = {
      {"grid", {dims.gridDimX, dims.gridDimY, dims.gridDimZ}},
      {"block", {dims.blockDimX, dims.blockDimY, dims.blockDimZ}},
      {"cluster_dim", {cluster.x, cluster.y, cluster.z}},
      {"cluster_dim_source", cluster_dim_source_name(cluster.source)},
      {"launch_kind", kind},
      {"graph_node_handle", graph_handle},
      {"graph_invocation", graph_invocation ? nlohmann::json(*graph_invocation) : nlohmann::json(nullptr)},
      {"capture_selected", selected},
      {"device_uuid", meta.runtime_identity.value("device_uuid", "")},
      {"instrumentation_protocol", runtime_plan_requested.load() ? "cutracer.plan-runtime/1" : "legacy/v1"},
      {"stream_mem_sync_domain", std::string(kind) == "direct"
                                     ? runtime_stream_mem_sync_domain(stream, per_thread_api.value_or(false))
                                     : nlohmann::json(nullptr)}};
  runtime_stream_identity(attributes, reinterpret_cast<CUstream>(stream), per_thread_api);
  // Read at every launch, so a program may name each collective before it
  // launches it. The environment is process-wide and getenv races with a
  // concurrent setenv: the program may change it only while no other thread
  // launches, and launches from several threads at once share one value.
  if (const char* tags = std::getenv("CUTRACER_GROUP_TAGS"); tags && *tags) {
    try {
      attributes["group_tags"] = cutracer::runtime_group_tags(tags);
    } catch (const std::invalid_argument& error) {
      attributes["group_tags"] = nullptr;
      attributes["group_tags_error"] = error.what();
    }
  }
  runtime_event([&](auto& ledger) {
    result =
        ledger.launch(reinterpret_cast<uint64_t>(ctx), reinterpret_cast<uint64_t>(func), id, std::move(attributes));
  });
  return result;
}

// The receiver may still be parsing a chunk it acknowledged before the driver
// call returned. Retire the tables it reads only at its next chunk boundary.
static void wait_for_receiver_boundary(CTXstate* state) {
  if (!state || state->recv_thread_done != RecvThreadState::WORKING) return;
  if (!state->capture_completions.wait_for_receiver(std::chrono::seconds(120))) {
    state->channel_failed = true;
    loprintf("ERROR: trace receiver did not reach a chunk boundary before module unload\n");
  }
}

static void forget_runtime_module(CUcontext ctx, CUmodule module) {
  const auto owned = [&](const KernelFuncMetadata& meta) {
    return meta.owner_context == ctx && (!module || meta.owner_module == module);
  };
  const bool traced = std::any_of(kernel_metadata_by_func.begin(), kernel_metadata_by_func.end(),
                                  [&](const auto& entry) { return owned(entry.second); });
  // Context teardown passes no module and has already stopped the receiver.
  const auto state_it = ctx_state_map.find(ctx);
  CTXstate* const state = state_it == ctx_state_map.end() ? nullptr : state_it->second;
  if (traced) wait_for_receiver_boundary(state);
  if (runtime_plan_requested.load()) apply_runtime_plan([&](auto& plan) { plan.forget_module(ctx, module); });
  if (!traced) return;
  // Driver unload has completed. Retire cached metadata along with the real
  // module lifetime so a reused CUfunction cannot inherit the previous binary.
  for (auto it = kernel_metadata_by_func.begin(); it != kernel_metadata_by_func.end();) {
    const auto f = it->first;
    if (owned(it->second)) {
      already_instrumented.erase(f);
      pthread_mutex_lock(&g_cluster_obs_mutex);
      g_func_to_observed_cluster.erase(f);
      g_func_to_captured_launch_attributes.erase(f);
      pthread_mutex_unlock(&g_cluster_obs_mutex);
      if (state) {
        if (module) state->retired_function_handles.insert(f);
        {
          std::unique_lock<std::shared_mutex> tables(state->instr_tables_mutex);
          state->id_to_sass_map.erase(f);
          state->id_to_sass_binary_map.erase(f);
          state->id_to_reg_indices_map.erase(f);
          state->id_to_mem_info_map.erase(f);
          state->clock_opcode_ids.erase(f);
          state->exit_opcode_ids.erase(f);
          state->device_function_opcodes.forget(f);
        }
        state->instrumented_launch_roots.erase(f);
        state->exit_quarantine_functions.erase(f);
        state->launch_code.forget(f);
        // A cached callee list may name the retired function.
        state->launch_code_functions.clear();
      }
      it = kernel_metadata_by_func.erase(it);
    } else
      ++it;
  }
}

// NVBit reports graph nodes launched into either default stream as stream 0.
static uint64_t runtime_stream_key(CUstream stream) {
  return stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD ? 0 : reinterpret_cast<uint64_t>(stream);
}

// The tracker's frame for a cuGraphLaunch, taken at its exit on the launching
// thread; nullopt when runtime identity is off.
static std::optional<cutracer::RuntimeGraphTracker::Exit> take_runtime_graph(CUcontext ctx, CUstream stream, int api,
                                                                             bool entry_matched) {
  if (!runtime_identity.active()) return std::nullopt;
  return runtime_graph_tracker.take(reinterpret_cast<uint64_t>(ctx), runtime_stream_key(stream), api, entry_matched);
}

static void complete_runtime_graph(CUcontext ctx, CTXstate* ctx_state,
                                   const std::optional<cutracer::RuntimeGraphTracker::Exit>& taken,
                                   bool kernel_completed, bool channel_drained) {
  if (!taken) return;
  const auto& exit = *taken;
  if (!exit.matched) {
    ctx_state->channel_failed = true;
    runtime_identity_error("graph_completion_without_matching_invocation");
  }
  for (const auto id : exit.launches) {
    runtime_event([&](auto& ledger) {
      ledger.complete(reinterpret_cast<uint64_t>(ctx), id,
                      kernel_completed && exit.matched && !ctx_state->channel_failed,
                      channel_drained && exit.matched && !ctx_state->channel_failed);
    });
    if (runtime_plan_requested.load()) {
      const bool done = kernel_completed && exit.matched && !ctx_state->channel_failed;
      const bool drained = channel_drained && exit.matched && !ctx_state->channel_failed;
      apply_runtime_plan([&](auto& plan) { plan.device_complete(ctx, id, done, drained); });
      ctx_state->capture_completions.request({id, done, drained, done && drained ? "" : "graph_completion_unverified"});
    }
  }
}

static void finish_runtime_graph(CUcontext ctx, CTXstate* ctx_state, CUstream stream, int api, bool entry_matched,
                                 bool kernel_completed, bool channel_drained) {
  complete_runtime_graph(ctx, ctx_state, take_runtime_graph(ctx, stream, api, entry_matched), kernel_completed,
                         channel_drained);
}

// ---- Launch order ("stream_order" records of the runtime manifest) ----
//
// One record per call that succeeded and can order work between kernel
// launches, in the order the driver took the calls of each host thread: every
// kernel launch with the stream it went to and its launch attributes (written
// with its launch record, before the driver call), graph launches, event
// records and waits, event destruction and IPC sharing, host synchronization
// and queries that saw the work done, stream capture boundaries, and the
// remaining calls that may order work ("other"). Each names its host thread
// and the CLOCK_MONOTONIC times of its entry and exit callbacks. Nothing here
// infers order from timing; a consumer derives the order CUDA enforces.

static uint64_t monotonic_ns() {
  timespec now{};
  clock_gettime(CLOCK_MONOTONIC, &now);
  return static_cast<uint64_t>(now.tv_sec) * 1000000000ull + static_cast<uint64_t>(now.tv_nsec);
}

static nlohmann::json handle_json(const void* handle) {
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(handle));
}

// The capture id of a capturing stream, or nullopt.
static std::optional<uint64_t> capture_id(CUstream stream) {
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  cuuint64_t id = 0;
#if defined(__CUDA_API_VERSION_INTERNAL)  // nvbit.h declares every versioned entry point
  const auto result = cuStreamGetCaptureInfo_v2(stream, &status, &id, nullptr, nullptr, nullptr);
#elif CUDA_VERSION >= 12030
  const auto result = cuStreamGetCaptureInfo(stream, &status, &id, nullptr, nullptr, nullptr, nullptr);
#else
  const auto result = cuStreamGetCaptureInfo(stream, &status, &id, nullptr, nullptr, nullptr);
#endif
  if (result != CUDA_SUCCESS) return std::nullopt;
  return static_cast<uint64_t>(id);
}

// The stream a call names: its handle, whether handle 0 meant the legacy or
// the calling thread's per-thread stream, the stream's unique id and whether
// it is non-blocking (both left null while it captures: cuStreamGetId and
// cuStreamGetFlags would invalidate a capture), and its capture status and id.
static nlohmann::json order_stream(CUstream stream, bool per_thread_api) {
  const bool per_thread = stream == CU_STREAM_PER_THREAD || (stream == nullptr && per_thread_api);
  const bool legacy = stream == CU_STREAM_LEGACY || (stream == nullptr && !per_thread_api);
  const CUstream named = stream ? stream : (per_thread ? CU_STREAM_PER_THREAD : CU_STREAM_LEGACY);
  nlohmann::json out = {{"handle", handle_json(stream)},
                        {"per_thread", per_thread},
                        {"legacy", legacy},
                        {"id", nullptr},
                        {"non_blocking", nullptr}};
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  if (cuStreamIsCapturing(named, &status) != CUDA_SUCCESS) {
    out["capture"] = {{"status", "unknown"}, {"id", nullptr}};
    return out;
  }
  if (status != CU_STREAM_CAPTURE_STATUS_NONE) {
    const auto id = capture_id(named);
    out["capture"] = {{"status", status == CU_STREAM_CAPTURE_STATUS_ACTIVE ? "active" : "invalidated"},
                      {"id", id ? nlohmann::json(*id) : nlohmann::json(nullptr)}};
    return out;
  }
  out["capture"] = {{"status", "none"}, {"id", nullptr}};
  unsigned long long id = 0;
  if (cuStreamGetId(named, &id) == CUDA_SUCCESS) out["id"] = id;
  unsigned int flags = 0;
  if (cuStreamGetFlags(named, &flags) == CUDA_SUCCESS) out["non_blocking"] = (flags & CU_STREAM_NON_BLOCKING) != 0;
  return out;
}

static void emit_stream_order(CUcontext ctx, nlohmann::json data) {
  runtime_event([&](auto& ledger) { ledger.stream_order(reinterpret_cast<uint64_t>(ctx), std::move(data)); });
}

// The kernel launch a launch record names, as its stream_order record. Called
// with the launch record, before the driver call.
static void record_launch_order(CUcontext ctx, const nlohmann::json& launch, CUstream stream, bool per_thread_api,
                                nlohmann::json attributes) {
  if (launch.is_null() || !runtime_identity.active()) return;
  emit_stream_order(ctx, {{"call", "launch"},
                          {"launch", launch.at("launch")},
                          {"stream", order_stream(stream, per_thread_api)},
                          {"launch_attributes", std::move(attributes)},
                          {"thread", host_thread_id()},
                          {"t0_ns", monotonic_ns()}});
}

// Snapshot the capture id and stream attributes before the driver call.
static nlohmann::json captured_launch_fields(CUfunction func, CUstream stream, bool per_thread_api,
                                             const nlohmann::json& attributes) {
  if (!runtime_identity.active()) return nullptr;
  return {{"call", "captured_launch"},
          {"function_handle", handle_json(func)},
          {"stream", order_stream(stream, per_thread_api)},
          {"launch_attributes", attributes},
          {"thread", host_thread_id()},
          {"t0_ns", monotonic_ns()}};
}

// Order calls in progress on this thread (driver calls can nest between their
// entry and exit callbacks).
struct PendingOrderCall {
  int cbid;
  uint64_t t0_ns;
  std::optional<uint64_t> graph_invocation;
};

static thread_local std::vector<PendingOrderCall> pending_order_calls;

// The graph invocation the runtime graph tracker gave a cuGraphLaunch in
// progress on this thread.
static void note_graph_invocation(int cbid, uint64_t invocation) {
  if (!pending_order_calls.empty() && pending_order_calls.back().cbid == cbid) {
    pending_order_calls.back().graph_invocation = invocation;
  }
}

// The call's own fields: its event, stream and flags.
static void add_order_call_fields(nlohmann::json& data, const std::string& call, const char* name, void* params) {
  const bool per_thread = cutracer::per_thread_stream_api(name);
  const std::string api(name);
  if (call == "event_record") {
    const auto* p = static_cast<cuEventRecord_params*>(params);
    data["event"] = handle_json(p->hEvent);
    data["stream"] = order_stream(p->hStream, per_thread);
    data["flags"] =
        api.rfind("cuEventRecordWithFlags", 0) == 0 ? static_cast<cuEventRecordWithFlags_params*>(params)->flags : 0;
  } else if (call == "stream_wait_event") {
    const auto* p = static_cast<cuStreamWaitEvent_params*>(params);
    data["event"] = handle_json(p->hEvent);
    data["stream"] = order_stream(p->hStream, per_thread);
    data["flags"] = p->Flags;
  } else if (call == "event_destroy" || call == "event_synchronize" || call == "event_query") {
    data["event"] = handle_json(static_cast<cuEventDestroy_params*>(params)->hEvent);
  } else if (call == "ipc_event_get") {
    data["event"] = handle_json(static_cast<cuIpcGetEventHandle_params*>(params)->event);
  } else if (call == "ipc_event_open") {
    const auto* p = static_cast<cuIpcOpenEventHandle_params*>(params);
    data["event"] = p->phEvent ? handle_json(*p->phEvent) : nlohmann::json(nullptr);
  } else if (call == "stream_synchronize" || call == "stream_query" || call == "capture_begin" ||
             call == "capture_end" || call == "capture_dependencies") {
    data["stream"] = order_stream(static_cast<cuStreamSynchronize_params*>(params)->hStream, per_thread);
  } else if (call == "graph_launch") {
    const auto* p = static_cast<cuGraphLaunch_params*>(params);
    data["graph_exec"] = handle_json(p->hGraph);
    data["stream"] = order_stream(p->hStream, per_thread);
  } else if (call == "context_synchronize" && api.rfind("cuCtxSynchronize_v2", 0) == 0) {
    data["synchronized_context"] = handle_json(static_cast<cuCtxSynchronize_v2_params*>(params)->ctx);
  } else if (call == "other") {
    data["api"] = api;
  }
}

static void observe_stream_order(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, const char* name, void* params,
                                 CUresult* pStatus) {
  const char* call = cutracer::stream_order_call(name);
  if (call == nullptr || !runtime_identity.active()) return;
  if (!is_exit) {
    pending_order_calls.push_back({static_cast<int>(cbid), monotonic_ns(), std::nullopt});
    return;
  }
  auto pending = pending_order_calls.rbegin();
  while (pending != pending_order_calls.rend() && pending->cbid != static_cast<int>(cbid)) ++pending;
  if (pending == pending_order_calls.rend()) return;
  const PendingOrderCall entry = *pending;
  pending_order_calls.erase(std::next(pending).base());
  if (!pStatus || *pStatus != CUDA_SUCCESS) return;
  nlohmann::json data = {{"call", call}, {"thread", host_thread_id()}, {"t0_ns", entry.t0_ns}};
  add_order_call_fields(data, call, name, params);
  if (entry.graph_invocation) data["graph_invocation"] = *entry.graph_invocation;
  data["t1_ns"] = monotonic_ns();
  emit_stream_order(ctx, std::move(data));
}

static void observe_runtime_module(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, const char* name, void* params,
                                   CUresult* pStatus) {
  switch (cbid) {
    case API_CUDA_cuModuleLoad:
    case API_CUDA_cuModuleLoadData:
    case API_CUDA_cuModuleLoadDataEx:
    case API_CUDA_cuModuleLoadFatBinary: {
      if (is_exit && pStatus && *pStatus == CUDA_SUCCESS) {
        CUmodule module = nullptr;
        if (cbid == API_CUDA_cuModuleLoad)
          module = *static_cast<cuModuleLoad_params*>(params)->module;
        else if (cbid == API_CUDA_cuModuleLoadData)
          module = *static_cast<cuModuleLoadData_params*>(params)->module;
        else if (cbid == API_CUDA_cuModuleLoadDataEx)
          module = *static_cast<cuModuleLoadDataEx_params*>(params)->module;
        else
          module = *static_cast<cuModuleLoadFatBinary_params*>(params)->module;
        runtime_event([&](auto& ledger) {
          ledger.module_load(reinterpret_cast<uint64_t>(ctx), reinterpret_cast<uint64_t>(module), name);
        });
      }
    } break;
    case API_CUDA_cuModuleUnload: {
      if (is_exit && pStatus && *pStatus == CUDA_SUCCESS) {
        const auto module = static_cast<cuModuleUnload_params*>(params)->hmod;
        runtime_event([&](auto& ledger) {
          ledger.module_unload(reinterpret_cast<uint64_t>(ctx), reinterpret_cast<uint64_t>(module));
        });
        forget_runtime_module(ctx, module);
      }
    } break;
    default:
      break;
  }
}

static std::string runtime_uuid_hex(const CUuuid& uuid) {
  constexpr char hex[] = "0123456789abcdef";
  std::string out;
  for (const auto byte : uuid.bytes) {
    const auto value = static_cast<unsigned char>(byte);
    out += hex[value >> 4];
    out += hex[value & 15];
  }
  return out;
}

static nlohmann::json runtime_device(CUdevice device) {
  CUuuid uuid{};
  if (cuDeviceGetUuid(&uuid, device) != CUDA_SUCCESS) return {{"ordinal", device}, {"uuid", nullptr}};
  return {{"ordinal", device}, {"uuid", runtime_uuid_hex(uuid)}};
}

static nlohmann::json runtime_current_device() {
  CUdevice device = 0;
  if (cuCtxGetDevice(&device) != CUDA_SUCCESS) return nullptr;
  return runtime_device(device);
}

// A location of a memory allocation or access grant; a device location also
// names the device.
static nlohmann::json runtime_memory_location(const CUmemLocation& location) {
  const bool device = location.type == CU_MEM_LOCATION_TYPE_DEVICE;
  nlohmann::json out = {
      {"type", device ? "device" : "other"}, {"type_value", static_cast<int>(location.type)}, {"id", location.id}};
  CUdevice handle = 0;
  if (device && cuDeviceGet(&handle, location.id) == CUDA_SUCCESS) out["device"] = runtime_device(handle);
  return out;
}

static nlohmann::json runtime_handle_types(unsigned long long types) {
  nlohmann::json names = nlohmann::json::array();
  if (types & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) names.push_back("posix_fd");
  if (types & CU_MEM_HANDLE_TYPE_WIN32) names.push_back("win32");
  if (types & CU_MEM_HANDLE_TYPE_WIN32_KMT) names.push_back("win32_kmt");
#if CUDA_VERSION >= 12030
  if (types & CU_MEM_HANDLE_TYPE_FABRIC) names.push_back("fabric");
#endif
  return names;
}

// The shareable handle an export wrote or an import read (an import passes a
// file descriptor by value). A file descriptor names nothing outside its
// process; a fabric handle is the same bytes in every process.
static nlohmann::json runtime_shareable(const void* handle, CUmemAllocationHandleType type, bool by_value) {
  if (type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    const int fd = by_value ? static_cast<int>(reinterpret_cast<intptr_t>(handle))
                            : (handle ? *static_cast<const int*>(handle) : -1);
    return {{"type", "posix_fd"}, {"fd", fd}};
  }
#if CUDA_VERSION >= 12030
  if (type == CU_MEM_HANDLE_TYPE_FABRIC && handle) {
    return {{"type", "fabric"}, {"sha256", cutracer::runtime_bytes_sha256(handle, sizeof(CUmemFabricHandle))}};
  }
#endif
  return {{"type", "other"}, {"type_value", static_cast<int>(type)}};
}

static std::string runtime_status_name(const CUresult* status) {
  if (!status) return "unknown";
  if (*status == CUDA_SUCCESS) return "CUDA_SUCCESS";
  const char* name = nullptr;
  if (cuGetErrorName(*status, &name) == CUDA_SUCCESS && name) return name;
  return std::to_string(static_cast<int>(*status));
}

// Snapshot before the driver acts, even for success-only release records.
static void record_memory_teardown(const char* type, int is_exit, CUresult* status, uint64_t value, uint64_t size) {
  const std::string result = is_exit ? runtime_status_name(status) : "";
  runtime_event([&](auto& ledger) { ledger.memory_teardown(type, value, size, result); });
}

static void record_ipc_open(uint64_t context, CUdeviceptr va, const CUipcMemHandle& handle, unsigned int flags) {
  CUdeviceptr base = 0;
  size_t size = 0;
  if (cuMemGetAddressRange_v2(&base, &size, va) != CUDA_SUCCESS || base != va || !size) {
    runtime_identity_error("ipc_open_range_unavailable");
    return;
  }
  nlohmann::json data = {{"handle_sha256", cutracer::runtime_bytes_sha256(handle.reserved, sizeof(handle.reserved))},
                         {"flags", flags}};
  runtime_event([&](auto& ledger) { ledger.memory_mapping("ipc_open", context, va, size, 0, std::move(data)); });
}

static void record_ipc_export(uint64_t context, CUdeviceptr pointer, const CUipcMemHandle& handle) {
  CUdeviceptr base = 0;
  size_t size = 0;
  const bool ranged = cuMemGetAddressRange_v2(&base, &size, pointer) == CUDA_SUCCESS;
  nlohmann::json data = {{"pointer", pointer},
                         {"handle_sha256", cutracer::runtime_bytes_sha256(handle.reserved, sizeof(handle.reserved))},
                         {"range_known", ranged}};
  runtime_event([&](auto& ledger) {
    ledger.memory_range_event("ipc_export", context, ranged ? base : pointer, ranged ? size : 0, std::move(data));
  });
}

static void record_multicast_bind(uint64_t mc_handle, nlohmann::json data, uint64_t memory = 0) {
  runtime_event(
      [&](auto& ledger) { ledger.memory_handle_event("multicast_bind", mc_handle, std::move(data), memory); });
}

// Physical allocations, their mappings, legacy IPC imports and multicast
// objects: creations once the driver returns success, teardowns at the call and
// at its return.
static void observe_runtime_memory(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, void* params, CUresult* status) {
  if (!runtime_identity.active()) return;
  const auto context = reinterpret_cast<uint64_t>(ctx);
  const bool created = is_exit && status && *status == CUDA_SUCCESS;
  switch (cbid) {
    case API_CUDA_cuMemCreate: {
      const auto* p = static_cast<cuMemCreate_params*>(params);
      if (!created || !p->handle) break;
      nlohmann::json data = {{"size", p->size}, {"flags", p->flags}};
      if (p->prop) {
        data["location"] = runtime_memory_location(p->prop->location);
        data["handle_types"] = runtime_handle_types(p->prop->requestedHandleTypes);
        data["allocation_type"] = static_cast<int>(p->prop->type);
      }
      runtime_event([&](auto& ledger) { ledger.memory_object("memory_create", context, *p->handle, std::move(data)); });
    } break;
    case API_CUDA_cuMemImportFromShareableHandle: {
      const auto* p = static_cast<cuMemImportFromShareableHandle_params*>(params);
      if (!created || !p->handle) break;
      nlohmann::json data = {{"handle_type", static_cast<int>(p->shHandleType)},
                             {"shareable", runtime_shareable(p->osHandle, p->shHandleType, true)}};
      runtime_event([&](auto& ledger) { ledger.memory_object("memory_import", context, *p->handle, std::move(data)); });
    } break;
    case API_CUDA_cuMemExportToShareableHandle: {
      const auto* p = static_cast<cuMemExportToShareableHandle_params*>(params);
      if (!created) break;
      nlohmann::json data = {{"handle_type", static_cast<int>(p->handleType)},
                             {"shareable", runtime_shareable(p->shareableHandle, p->handleType, false)}};
      runtime_event([&](auto& ledger) { ledger.memory_handle_event("memory_export", p->handle, std::move(data)); });
    } break;
    case API_CUDA_cuMemRelease: {
      const auto handle = static_cast<cuMemRelease_params*>(params)->handle;
      record_memory_teardown("memory_release", is_exit, status, handle, 0);
    } break;
    case API_CUDA_cuMemMap: {
      const auto* p = static_cast<cuMemMap_params*>(params);
      if (!created) break;
      nlohmann::json data = {{"offset", p->offset}, {"flags", p->flags}};
      runtime_event([&](auto& ledger) {
        ledger.memory_mapping("memory_map", context, p->ptr, p->size, p->handle, std::move(data));
      });
    } break;
    case API_CUDA_cuMemSetAccess: {
      const auto* p = static_cast<cuMemSetAccess_params*>(params);
      if (!created) break;
      nlohmann::json grants = nlohmann::json::array();
      for (size_t i = 0; p->desc && i < p->count; ++i) {
        grants.push_back({{"location", runtime_memory_location(p->desc[i].location)},
                          {"flags", static_cast<int>(p->desc[i].flags)}});
      }
      runtime_event([&](auto& ledger) {
        ledger.memory_range_event("memory_access", context, p->ptr, p->size, {{"grants", grants}});
      });
    } break;
    case API_CUDA_cuMemUnmap: {
      const auto* p = static_cast<cuMemUnmap_params*>(params);
      record_memory_teardown("memory_unmap", is_exit, status, p->ptr, p->size);
    } break;
    case API_CUDA_cuMemAlloc_v2: {
      const auto* p = static_cast<cuMemAlloc_v2_params*>(params);
      if (!created || !p->dptr) break;
      nlohmann::json data = {{"device", runtime_current_device()}};
      runtime_event([&](auto& ledger) {
        ledger.memory_mapping("memory_alloc", context, *p->dptr, p->bytesize, 0, std::move(data));
      });
    } break;
    case API_CUDA_cuMemFree_v2:
      record_memory_teardown("memory_free", is_exit, status, static_cast<cuMemFree_v2_params*>(params)->dptr, 0);
      break;
    case API_CUDA_cuMemFreeAsync:
      record_memory_teardown("memory_free_async", is_exit, status, static_cast<cuMemFreeAsync_params*>(params)->dptr,
                             0);
      break;
    case API_CUDA_cuMemFreeAsync_ptsz:
      record_memory_teardown("memory_free_async", is_exit, status,
                             static_cast<cuMemFreeAsync_ptsz_params*>(params)->dptr, 0);
      break;
    case API_CUDA_cuIpcGetMemHandle: {
      const auto* p = static_cast<cuIpcGetMemHandle_params*>(params);
      if (created && p->pHandle) record_ipc_export(context, p->dptr, *p->pHandle);
    } break;
    case API_CUDA_cuIpcOpenMemHandle: {
      const auto* p = static_cast<cuIpcOpenMemHandle_params*>(params);
      if (created && p->pdptr) record_ipc_open(context, *p->pdptr, p->handle, p->Flags);
    } break;
    case API_CUDA_cuIpcOpenMemHandle_v2: {
      const auto* p = static_cast<cuIpcOpenMemHandle_v2_params*>(params);
      if (created && p->pdptr) record_ipc_open(context, *p->pdptr, p->handle, p->Flags);
    } break;
    case API_CUDA_cuIpcCloseMemHandle:
      record_memory_teardown("ipc_close", is_exit, status, static_cast<cuIpcCloseMemHandle_params*>(params)->dptr, 0);
      break;
    case API_CUDA_cuMulticastCreate: {
      const auto* p = static_cast<cuMulticastCreate_params*>(params);
      if (!created || !p->mcHandle || !p->prop) break;
      nlohmann::json data = {{"size", p->prop->size},
                             {"num_devices", p->prop->numDevices},
                             {"handle_types", runtime_handle_types(p->prop->handleTypes)},
                             {"flags", p->prop->flags}};
      runtime_event(
          [&](auto& ledger) { ledger.memory_object("multicast_create", context, *p->mcHandle, std::move(data)); });
    } break;
    case API_CUDA_cuMulticastAddDevice: {
      const auto* p = static_cast<cuMulticastAddDevice_params*>(params);
      if (!created) break;
      runtime_event([&](auto& ledger) {
        ledger.memory_handle_event("multicast_add_device", p->mcHandle, {{"device", runtime_device(p->dev)}});
      });
    } break;
    case API_CUDA_cuMulticastBindMem: {
      const auto* p = static_cast<cuMulticastBindMem_params*>(params);
      if (!created) break;
      record_multicast_bind(p->mcHandle,
                            {{"mc_offset", p->mcOffset},
                             {"mem_offset", p->memOffset},
                             {"size", p->size},
                             {"flags", p->flags},
                             {"device", nullptr}},
                            p->memHandle);
    } break;
    case API_CUDA_cuMulticastBindMem_v2: {
      const auto* p = static_cast<cuMulticastBindMem_v2_params*>(params);
      if (!created) break;
      record_multicast_bind(p->mcHandle,
                            {{"mc_offset", p->mcOffset},
                             {"mem_offset", p->memOffset},
                             {"size", p->size},
                             {"flags", p->flags},
                             {"device", runtime_device(p->dev)}},
                            p->memHandle);
    } break;
    case API_CUDA_cuMulticastBindAddr: {
      const auto* p = static_cast<cuMulticastBindAddr_params*>(params);
      if (!created) break;
      record_multicast_bind(
          p->mcHandle,
          {{"mc_offset", p->mcOffset}, {"va", p->memptr}, {"size", p->size}, {"flags", p->flags}, {"device", nullptr}});
    } break;
    case API_CUDA_cuMulticastBindAddr_v2: {
      const auto* p = static_cast<cuMulticastBindAddr_v2_params*>(params);
      if (!created) break;
      record_multicast_bind(p->mcHandle, {{"mc_offset", p->mcOffset},
                                          {"va", p->memptr},
                                          {"size", p->size},
                                          {"flags", p->flags},
                                          {"device", runtime_device(p->dev)}});
    } break;
    case API_CUDA_cuMulticastUnbind: {
      const auto* p = static_cast<cuMulticastUnbind_params*>(params);
      nlohmann::json data = {{"phase", is_exit ? "return" : "call"},
                             {"device", runtime_device(p->dev)},
                             {"mc_offset", p->mcOffset},
                             {"size", p->size}};
      if (is_exit) data["result"] = runtime_status_name(status);
      runtime_event(
          [&](auto& ledger) { ledger.memory_handle_event("multicast_unbind", p->mcHandle, std::move(data)); });
    } break;
    default:
      break;
  }
}

// A host wait for the device work of a stream or context, at its call and at
// its return. Tool-internal waits are not callbacks and are not recorded.
static void observe_runtime_sync(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, void* params, CUresult* status) {
  if (!runtime_identity.active()) return;
  nlohmann::json data = {{"phase", is_exit ? "return" : "call"}};
  std::string type = "stream_synchronize";
  if (cbid == API_CUDA_cuStreamSynchronize) {
    runtime_stream_identity(data, static_cast<cuStreamSynchronize_params*>(params)->hStream, false);
  } else if (cbid == API_CUDA_cuStreamSynchronize_ptsz) {
    runtime_stream_identity(data, static_cast<cuStreamSynchronize_ptsz_params*>(params)->hStream, true);
  } else if (cbid == API_CUDA_cuCtxSynchronize) {
    type = "context_synchronize";
  } else {
    return;
  }
  if (is_exit) data["result"] = runtime_status_name(status);
  runtime_event([&](auto& ledger) { ledger.synchronize(type, reinterpret_cast<uint64_t>(ctx), std::move(data)); });
}

static void start_runtime_identity() {
  const char* enabled = std::getenv("CUTRACER_RUNTIME_IDENTITY");
  // A plan binds every capture to its launch record, so it implies the manifest.
  if ((!enabled || std::string(enabled) != "1") && !std::getenv("CUTRACER_INSTRUMENTATION_PLAN")) return;
  try {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&nvbit_at_init), &info) || !info.dli_fname) {
      throw std::runtime_error("Loaded tool path unavailable");
    }
    const auto tool_sha256 = cubin_file_sha256(info.dli_fname);
    if (tool_sha256.empty()) throw std::runtime_error("Loaded tool bytes unavailable");
    const auto process = cutracer::runtime_process_identity(tool_sha256);
    const std::string prefix = output_dir.empty() ? "" : output_dir + (output_dir.back() == '/' ? "" : "/");
    const auto path = prefix + "cutracer_runtime_" + std::to_string(getpid()) + "_" +
                      process.at("nonce").get<std::string>() + ".ndjson";
    const int descriptor = open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
    if (descriptor < 0) throw std::runtime_error("Cannot create exclusive runtime manifest");
    auto manifest = std::shared_ptr<int>(new int(descriptor), [](int* fd) {
      close(*fd);
      delete fd;
    });
    runtime_identity.start(process, [manifest](const nlohmann::json& record) {
      const auto bytes = record.dump(-1, ' ', true) + "\n";
      size_t offset = 0;
      while (offset < bytes.size()) {
        const auto count = write(*manifest, bytes.data() + offset, bytes.size() - offset);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) throw std::runtime_error("Runtime manifest write failed");
        offset += static_cast<size_t>(count);
      }
    });
    loprintf("Runtime identity manifest: %s\n", path.c_str());
  } catch (const std::exception& error) {
    runtime_identity_error(error.what());
  }
}

static void init_runtime_observation() {
  start_runtime_identity();
  if (const auto* path = std::getenv("CUTRACER_INSTRUMENTATION_PLAN")) {
    runtime_plan_requested.store(true);
    try {
      if (!runtime_identity.active()) {
        throw std::runtime_error("Plan capture requires runtime identity");
      }
      for (const char* option :
           {"CUTRACER_INSTRUMENT", "CUTRACER_ANALYSIS", "KERNEL_FILTERS", "INSTR_BEGIN", "INSTR_END",
            "CUTRACER_INSTR_CATEGORIES", "CUTRACER_INSTRUMENT_IPOINT", "CUTRACER_INSTRUMENT_IPOINT_UNIFORM"}) {
        const auto* value = std::getenv(option);
        if (value && *value) {
          throw std::runtime_error(std::string("Plan capture cannot combine legacy selection or analysis: ") + option);
        }
      }
      if (trace_format != 1 && trace_format != 2) {
        throw std::runtime_error("Plan capture requires NDJSON trace format 1 or 2");
      }
      cutracer::publish_runtime_plan(std::make_shared<cutracer::PlanRuntime>(
          cutracer::plan::PlanLoader::load(path), output_dir, [](const std::string& type, nlohmann::json data) {
            if (!runtime_identity.event([&](auto& ledger) { ledger.plan_event(type, std::move(data)); })) {
              throw cutracer::plan::PlanError("Runtime identity session ended");
            }
          }));
    } catch (const std::exception& error) {
      runtime_plan_error(error.what());
    }
  }
}
