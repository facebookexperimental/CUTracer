/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstring>
#include <string_view>

namespace cutracer {

// The "call" of the runtime manifest's stream_order record for a CUDA driver
// API, by its name as NVBit reports it (with any _ptsz or _vN suffix), or
// nullptr for an API that orders no work. Kernel launches are recorded with
// their launch records, not here. "other" covers the remaining calls that can
// order work between launches (memory copies and sets, host functions, stream
// memory operations, stream-ordered allocation, prefetches): a consumer that
// does not model them must not treat launches on either side as unordered.
inline const char* stream_order_call(const char* api) {
  if (api == nullptr) {
    return nullptr;
  }
  const std::string_view name(api);
  const auto is = [&name](std::string_view base) {
    if (name.substr(0, base.size()) != base) {
      return false;
    }
    const auto rest = name.substr(base.size());
    return rest.empty() || rest[0] == '_';
  };
  const auto starts = [&name](std::string_view prefix) { return name.substr(0, prefix.size()) == prefix; };

  struct Exact {
    const char* api;
    const char* call;
  };

  static constexpr Exact exact[] = {
      {"cuEventRecordWithFlags", "event_record"},
      {"cuEventRecord", "event_record"},
      {"cuStreamWaitEvent", "stream_wait_event"},
      {"cuEventDestroy", "event_destroy"},
      {"cuIpcGetEventHandle", "ipc_event_get"},
      {"cuIpcOpenEventHandle", "ipc_event_open"},
      {"cuEventSynchronize", "event_synchronize"},
      {"cuEventQuery", "event_query"},
      {"cuStreamSynchronize", "stream_synchronize"},
      {"cuStreamQuery", "stream_query"},
      {"cuCtxSynchronize", "context_synchronize"},
      {"cuStreamBeginCaptureToGraph", "capture_begin"},
      {"cuStreamBeginCapture", "capture_begin"},
      {"cuStreamEndCapture", "capture_end"},
      {"cuStreamUpdateCaptureDependencies", "capture_dependencies"},
      {"cuWaitExternalSemaphoresAsync", "other"},
      {"cuSignalExternalSemaphoresAsync", "other"},
      {"cuGraphicsMapResources", "other"},
      {"cuGraphicsUnmapResources", "other"},
      {"cuGraphLaunchWithArguments", "other"},
      {"cuGraphLaunch", "graph_launch"},
  };
  for (const auto& entry : exact) {
    if (is(entry.api)) {
      return entry.call;
    }
  }
  static constexpr const char* other[] = {
      "cuMemcpy",
      "cuMemset",
      "cuLaunchHostFunc",
      "cuStreamAddCallback",
      "cuStreamWaitValue",
      "cuStreamWriteValue",
      "cuStreamBatchMemOp",
      "cuMemFreeAsync",
      "cuMemAllocAsync",
      "cuMemAllocFromPoolAsync",
      "cuMemPrefetch",
      "cuMemDiscard",
      "cuLaunchCooperativeKernelMultiDevice",
  };
  for (const auto* prefix : other) {
    if (starts(prefix)) {
      return "other";
    }
  }
  return nullptr;
}

// Whether a driver API takes stream handle 0 as the calling thread's
// per-thread default stream (its _ptsz flavour) rather than the legacy one.
inline bool per_thread_stream_api(const char* api) {
  const auto length = api == nullptr ? 0 : std::strlen(api);
  return length >= 5 && std::string_view(api + length - 5) == "_ptsz";
}

}  // namespace cutracer
