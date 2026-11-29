/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cutracer {

// One instruction's contribution to a kernel checksum: its SASS text and its
// byte offset within the function.
struct KernelChecksumInstruction {
  std::string sass;
  uint64_t offset = 0;
};

namespace detail {

// A SASS scalar immediate is at most 32 bits wide, so a wider hex token is a
// relocated operand (a CALL.ABS target or another absolute address), never a
// constant the kernel computes with: the driver patches it when the module
// loads, so its value differs between processes for byte-identical cubins.
inline bool is_absolute_address(uint64_t value) {
  return value > 0xffffffffULL;
}

// A MOV pair materializes a 64-bit address in two 32-bit halves. The pair is
// an address only when the combined value is a high device address and the
// high half carries nothing above the address bits.
inline constexpr uint64_t kPairAddressFloor = 1ULL << 46;
inline constexpr uint64_t kPairHighHalfMax = 0xfffffULL;
// The two halves may have unrelated instructions scheduled between them.
inline constexpr size_t kPairWindow = 8;

inline uint64_t fnv1a_extend(uint64_t hash, const std::string& text) {
  // FNV-1a constants, matching the historical checksum.
  constexpr uint64_t kFnvPrime = 1099511628211ULL;
  for (char c : text) {
    hash ^= static_cast<uint64_t>(c);
    hash *= kFnvPrime;
  }
  return hash;
}

inline uint64_t fnv1a_extend(uint64_t hash, uint64_t value) {
  constexpr uint64_t kFnvPrime = 1099511628211ULL;
  hash ^= value;
  hash *= kFnvPrime;
  return hash;
}

struct HexToken {
  size_t begin = 0;  // offset of "0x" in the SASS text
  size_t end = 0;    // one past the last hex digit
  uint64_t value = 0;
};

inline std::vector<HexToken> hex_tokens(const std::string& sass) {
  std::vector<HexToken> tokens;
  for (size_t i = 0; i + 1 < sass.size(); ++i) {
    if (sass[i] != '0' || (sass[i + 1] != 'x' && sass[i + 1] != 'X')) {
      continue;
    }
    uint64_t value = 0;
    size_t j = i + 2;
    size_t digits = 0;
    for (; j < sass.size(); ++j) {
      char c = sass[j];
      uint64_t digit;
      if (c >= '0' && c <= '9') {
        digit = static_cast<uint64_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        digit = static_cast<uint64_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        digit = static_cast<uint64_t>(c - 'A' + 10);
      } else {
        break;
      }
      value = value * 16 + digit;
      ++digits;
    }
    if (digits > 0 && digits <= 16) {
      tokens.push_back(HexToken{i, j, value});
      i = j - 1;
    }
  }
  return tokens;
}

// The destination register and immediate token of a `MOV R<dst>, 0x<imm>`
// instruction (an optional predicate and opcode modifiers are allowed), or
// nothing when the instruction has another shape.
inline std::optional<std::pair<int, HexToken>> mov_address_operand(const std::string& sass,
                                                                   const std::vector<HexToken>& tokens) {
  size_t pos = sass.find_first_not_of(" \t");
  if (pos == std::string::npos) {
    return std::nullopt;
  }
  if (sass[pos] == '@') {  // predicate: skip to the opcode
    pos = sass.find_first_of(" \t", pos);
    if (pos == std::string::npos) {
      return std::nullopt;
    }
    pos = sass.find_first_not_of(" \t", pos);
    if (pos == std::string::npos) {
      return std::nullopt;
    }
  }
  size_t opcode_end = sass.find_first_of(" \t", pos);
  std::string opcode = sass.substr(pos, opcode_end - pos);
  if (opcode != "MOV" && opcode.rfind("MOV.", 0) != 0) {
    return std::nullopt;
  }
  // The destination register is the next token; the immediate follows it.
  pos = sass.find_first_not_of(" \t", opcode_end);
  if (pos == std::string::npos || sass[pos] != 'R') {
    return std::nullopt;
  }
  size_t reg_end = pos + 1;
  int reg = 0;
  for (; reg_end < sass.size() && sass[reg_end] >= '0' && sass[reg_end] <= '9'; ++reg_end) {
    reg = reg * 10 + (sass[reg_end] - '0');
  }
  if (reg_end == pos + 1 || (reg_end < sass.size() && sass[reg_end] == '.')) {
    return std::nullopt;
  }
  // The immediate must be the operand right after the destination's comma;
  // an instruction like `MOV R20, [R10+0x1000]` has a memory operand instead.
  size_t comma = sass.find(',', reg_end);
  if (comma == std::string::npos) {
    return std::nullopt;
  }
  for (const HexToken& token : tokens) {
    if (token.begin > comma && sass.find_first_not_of(" \t", comma + 1) == token.begin) {
      return std::make_pair(reg, token);
    }
  }
  return std::nullopt;
}

// The SASS of every instruction with relocated absolute addresses replaced
// by canonical ids, assigned in order of first appearance. Two loads of the
// same cubin at different addresses canonicalize identically; a genuinely
// different instruction stream does not.
inline std::vector<std::string> canonical_sass(const std::vector<KernelChecksumInstruction>& instructions) {
  std::vector<std::vector<HexToken>> tokens_by_instr;
  tokens_by_instr.reserve(instructions.size());
  for (const KernelChecksumInstruction& instr : instructions) {
    tokens_by_instr.push_back(hex_tokens(instr.sass));
  }

  std::unordered_map<uint64_t, uint32_t> address_ids;
  auto address_id = [&address_ids](uint64_t address) {
    auto [it, inserted] = address_ids.emplace(address, static_cast<uint32_t>(address_ids.size()));
    (void)inserted;
    return it->second;
  };

  // Per instruction, the replacement text for each of its hex tokens.
  std::vector<std::unordered_map<size_t, std::string>> replacements(instructions.size());
  std::vector<bool> paired(instructions.size(), false);
  for (size_t i = 0; i < instructions.size(); ++i) {
    if (paired[i]) {
      continue;
    }
    // A MOV pair materializing one address: `MOV R<n>, <lo>` and
    // `MOV R<n+1>, <hi>`, in either order, with unrelated instructions
    // possibly scheduled between the halves. Neither half is an address on
    // its own.
    auto first = mov_address_operand(instructions[i].sass, tokens_by_instr[i]);
    bool consumed = false;
    if (first.has_value()) {
      size_t last = i + kPairWindow;
      if (last >= instructions.size()) {
        last = instructions.size() - 1;
      }
      for (size_t j = i + 1; j <= last; ++j) {
        if (paired[j]) {
          continue;
        }
        auto second = mov_address_operand(instructions[j].sass, tokens_by_instr[j]);
        if (!second.has_value()) {
          continue;
        }
        if (second->first == first->first) {
          break;  // the register is overwritten before the pair completes
        }
        size_t lo = 0;
        size_t hi = 0;
        if (second->first == first->first + 1) {
          lo = i;
          hi = j;
        } else if (second->first == first->first - 1) {
          lo = j;
          hi = i;
        } else {
          continue;
        }
        const HexToken& lo_token = lo == i ? first->second : second->second;
        const HexToken& hi_token = hi == i ? first->second : second->second;
        uint64_t address = (hi_token.value << 32) | (lo_token.value & 0xffffffffULL);
        if (hi_token.value > kPairHighHalfMax || address < kPairAddressFloor) {
          break;  // a consecutive-register pair, but a data constant
        }
        uint32_t id = address_id(address);
        replacements[lo][lo_token.begin] = "cutracer-addr-lo-" + std::to_string(id);
        replacements[hi][hi_token.begin] = "cutracer-addr-hi-" + std::to_string(id);
        paired[i] = paired[j] = true;
        consumed = true;
        break;
      }
    }
    if (consumed) {
      continue;
    }
    for (const HexToken& token : tokens_by_instr[i]) {
      if (is_absolute_address(token.value)) {
        replacements[i][token.begin] = "cutracer-addr-" + std::to_string(address_id(token.value));
      }
    }
  }

  std::vector<std::string> canonical;
  canonical.reserve(instructions.size());
  for (size_t i = 0; i < instructions.size(); ++i) {
    const std::string& sass = instructions[i].sass;
    if (replacements[i].empty()) {
      canonical.push_back(sass);
      continue;
    }
    std::string out;
    size_t pos = 0;
    for (const HexToken& token : tokens_by_instr[i]) {
      auto it = replacements[i].find(token.begin);
      if (it == replacements[i].end()) {
        continue;
      }
      out.append(sass, pos, token.begin - pos);
      out += it->second;
      pos = token.end;
    }
    out.append(sass, pos, std::string::npos);
    canonical.push_back(std::move(out));
  }
  return canonical;
}

}  // namespace detail

// FNV-1a checksum of a kernel: its name, its canonical SASS (see
// detail::canonical_sass) and each instruction's offset, as a hex string.
// Kernels without relocated operands hash exactly as the historical
// name + SASS + offset checksum did.
inline std::string kernel_checksum(const std::string& kernel_name,
                                   const std::vector<KernelChecksumInstruction>& instructions) {
  constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
  uint64_t hash = kFnvOffset;
  hash = detail::fnv1a_extend(hash, kernel_name);
  std::vector<std::string> canonical = detail::canonical_sass(instructions);
  for (size_t i = 0; i < instructions.size(); ++i) {
    hash = detail::fnv1a_extend(hash, canonical[i]);
    hash = detail::fnv1a_extend(hash, instructions[i].offset);
  }
  // Convert to hex string, as the historical checksum did.
  const char* digits = "0123456789abcdef";
  std::string out;
  bool started = false;
  for (int shift = 60; shift >= 0; shift -= 4) {
    uint64_t nibble = (hash >> shift) & 0xf;
    if (nibble != 0 || started) {
      out += digits[nibble];
      started = true;
    }
  }
  return out.empty() ? "0" : out;
}

}  // namespace cutracer
