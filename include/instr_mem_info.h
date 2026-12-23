/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>

namespace cutracer {

// Names of NVBit's InstrType::MemorySpace values, in declaration order. Kept
// here so this header does not need the NVBit headers; cutracer.cu checks the
// table against InstrType::MemorySpaceStr at compile time.
inline constexpr const char* kMemorySpaceNames[] = {
    "NONE",
    "LOCAL",
    "GENERIC",
    "GLOBAL",
    "SHARED",
    "CONSTANT",
    "GLOBAL_TO_SHARED",
    "SURFACE",
    "TEXTURE",
    "DISTRIBUTED_SHARED",
    "TENSOR_MEM",
    "TENSOR_CORE_MEM",
};
inline constexpr size_t kMemorySpaceCount = sizeof(kMemorySpaceNames) / sizeof(kMemorySpaceNames[0]);

// Static memory attributes of one SASS instruction, read from NVBit's Instr
// API when the function is instrumented. Records that carry addresses
// (mem_addr_trace) do not say whether an access reads or writes, how wide it
// is or which memory it targets; the kernel_metadata instruction table does.
struct InstrMemInfo {
  int space = 0;  // InstrType::MemorySpace
  bool is_load = false;
  bool is_store = false;
  int size = 0;   // Per-lane access size in bytes, including SASS width corrections
  int mrefs = 0;  // memory-reference (MREF) operands

  nlohmann::json to_json() const {
    const bool known = space >= 0 && static_cast<size_t>(space) < kMemorySpaceCount;
    return {
        {"space", known ? nlohmann::json(kMemorySpaceNames[space]) : nlohmann::json(space)},
        {"load", is_load},
        {"store", is_store},
        {"size", size},
        {"mrefs", mrefs},
    };
  }
};

}  // namespace cutracer
