/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace cutracer {

// A record's opcode_id is its instruction's index within its function. Records
// of a launch root keep that index. Each device function a root calls gets its
// own range of ids, starting at kDeviceFunctionOpcodeBase, so a callee's record
// never shares an id with a root instruction; kernel_metadata.device_functions
// maps every range back to its function and instruction table.
inline constexpr uint32_t kDeviceFunctionOpcodeBase = 1u << 30;

inline bool is_device_function_opcode(int opcode_id) {
  return opcode_id >= 0 && static_cast<uint32_t>(opcode_id) >= kDeviceFunctionOpcodeBase;
}

// The device-function opcode ranges of one context and the device functions
// each launch root calls. Both outlive a launch: they last until the
// function's module unloads (forget). Ranges are never reused, so a record of
// a retired function cannot name a later one, even one that reuses its handle.
// Not thread safe.
template <typename Function>
class DeviceFunctionOpcodes {
 public:
  // The first id of `function`'s range, reserving `count` ids on first use;
  // nullopt when the range would not fit a non-negative int.
  std::optional<uint32_t> reserve(Function function, uint32_t count) {
    if (const auto known = base_of(function)) {
      return known;
    }
    const uint64_t span = std::max<uint32_t>(count, 1);
    if (next_ + span > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1) {
      return std::nullopt;
    }
    const auto base = static_cast<uint32_t>(next_);
    next_ += span;
    ranges_.emplace(base, Range{function, count});
    bases_.emplace(function, base);
    return base;
  }

  std::optional<uint32_t> base_of(Function function) const {
    const auto it = bases_.find(function);
    if (it == bases_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  // The device function whose range holds `opcode_id`, or nullopt.
  std::optional<Function> function_of(uint32_t opcode_id) const {
    auto it = ranges_.upper_bound(opcode_id);
    if (it == ranges_.begin()) {
      return std::nullopt;
    }
    --it;
    if (opcode_id - it->first >= it->second.count) {
      return std::nullopt;
    }
    return it->second.function;
  }

  // Records the device functions a launch of `root` can call.
  void set_callees(Function root, std::vector<Function> callees) {
    callees_[root] = std::move(callees);
  }

  // The device functions a launch of `root` can call that hold a range, in
  // the order set_callees gave them.
  std::vector<Function> callees_of(Function root) const {
    std::vector<Function> live;
    const auto it = callees_.find(root);
    if (it == callees_.end()) {
      return live;
    }
    for (const auto& callee : it->second) {
      if (bases_.count(callee)) {
        live.push_back(callee);
      }
    }
    return live;
  }

  // Retires `function`: its range, its callee list as a launch root, and its
  // place in other roots' lists, so a later function with the same handle
  // inherits none of them.
  void forget(Function function) {
    if (const auto it = bases_.find(function); it != bases_.end()) {
      ranges_.erase(it->second);
      bases_.erase(it);
    }
    callees_.erase(function);
    for (auto& [root, callees] : callees_) {
      callees.erase(std::remove(callees.begin(), callees.end(), function), callees.end());
    }
  }

 private:
  struct Range {
    Function function;
    uint32_t count;
  };

  std::map<uint32_t, Range> ranges_;
  std::unordered_map<Function, uint32_t> bases_;
  std::unordered_map<Function, std::vector<Function>> callees_;
  uint64_t next_ = kDeviceFunctionOpcodeBase;
};

}  // namespace cutracer
