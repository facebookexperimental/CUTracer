/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <string_view>

namespace cutracer {

// The register number NVBit gives RZ.
inline constexpr int kZeroRegister = 255;

// Whether load_value_trace records an instruction: a strong load (LD or LDG
// with the STRONG modifier, the lowering of ld.relaxed, ld.acquire and
// ld.volatile) or an atomic that returns a value (ATOM, ATOMG, ATOMS), whose
// destination register `dest_reg` is not RZ (-1: none) and which returns at
// most 8 bytes. A weak load cannot take part in a release/acquire pattern, and
// RED returns nothing.
inline bool is_load_value_instruction(std::string_view sass, int dest_reg, int size_bytes) {
  if (dest_reg < 0 || dest_reg == kZeroRegister || size_bytes <= 0 || size_bytes > 8) {
    return false;
  }
  size_t start = sass.find_first_not_of(' ');
  if (start != std::string_view::npos && sass[start] == '@') {
    const size_t guard_end = sass.find(' ', start);
    start = guard_end == std::string_view::npos ? guard_end : sass.find_first_not_of(' ', guard_end);
  }
  if (start == std::string_view::npos) {
    return false;
  }
  const size_t end = sass.find_first_of(" ;", start);
  const std::string_view opcode = sass.substr(start, end == std::string_view::npos ? end : end - start);
  size_t dot = opcode.find('.');
  const std::string_view mnemonic = opcode.substr(0, dot);
  if (mnemonic == "ATOM" || mnemonic == "ATOMG" || mnemonic == "ATOMS") {
    return true;
  }
  if (mnemonic != "LD" && mnemonic != "LDG") {
    return false;
  }
  while (dot != std::string_view::npos) {
    const size_t next = opcode.find('.', dot + 1);
    const size_t length = next == std::string_view::npos ? next : next - dot - 1;
    if (opcode.substr(dot + 1, length) == "STRONG") {
      return true;
    }
    dot = next;
  }
  return false;
}

// The 32-bit destination words a load_value_trace record keeps for a
// returned value of `size_bytes`.
inline int load_value_words(int size_bytes) {
  return size_bytes > 4 ? 2 : 1;
}

}  // namespace cutracer
