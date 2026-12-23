/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <string_view>

namespace cutracer {

// NVBit numbers RZ as a register, but it is not the start of a register tuple.
inline constexpr int kZeroRegister = 255;

inline int register_word(int base, int word) {
  return base == kZeroRegister ? kZeroRegister : base + word;
}

// NVBit can report 4 bytes for LDG.E.ENL2.256 and STG.E.ENL2.256. Match a
// complete width modifier, not e.g. a cache hint containing "256B".
inline bool is_global_256(std::string_view opcode) {
  const auto dot = opcode.find('.');
  const auto mnemonic = opcode.substr(0, dot);
  if (mnemonic != "LDG" && mnemonic != "STG") {
    return false;
  }
  for (auto pos = dot; pos != std::string_view::npos;) {
    const auto next = opcode.find('.', pos + 1);
    if (opcode.substr(pos + 1, next - pos - 1) == "256") {
      return true;
    }
    pos = next;
  }
  return false;
}

inline int memory_access_size(std::string_view opcode, int reported) {
  return is_global_256(opcode) ? 32 : reported;
}

inline bool valid_wide_operands(int count, int first, int second, bool is_load) {
  const auto valid = [is_load](int base) {
    // RZ is a constant source, not a readable load destination.
    return (!is_load && base == kZeroRegister) || (base >= 0 && base <= kZeroRegister - 4 && base % 4 == 0);
  };
  return count == 2 && valid(first) && valid(second) && (!is_load || first != second);
}

// A 256-bit global transfer names two independent 128-bit register groups.
// LDG prints the high half first; STG prints the low half first. The trace
// always lists words in increasing address order, not register-number order.
inline int memory_value_register(int first, int second, bool is_load, int word) {
  if (second < 0) {
    return register_word(first, word);
  }
  const bool use_second = is_load ? word < 4 : word >= 4;
  return register_word(use_second ? second : first, word % 4);
}

}  // namespace cutracer
