/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 * See LICENSE file in the root directory for Meta's license terms.
 */

#ifndef INSTR_CATEGORY_H
#define INSTR_CATEGORY_H

#include <algorithm>
#include <cctype>
#include <cstring>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

/**
 * @brief Instruction categories for classification and tracing.
 *
 * This enum defines logical categories of SASS instructions that can be
 * detected and traced. Each category groups related instructions together
 * for easier analysis and extension.
 *
 * To add a new category:
 * 1. Add a new enum value here
 * 2. Add pattern(s) to INSTR_CATEGORY_PATTERNS below
 * 3. The detection and logging will happen automatically
 */
enum class InstrCategory {
  NONE = 0,  // No category / unknown instruction

  // Matrix Multiply-Accumulate instructions
  MMA,

  // Tensor Memory Access instructions
  TMA,

  // Synchronization instructions
  SYNC,

  // Data accesses to shared, global, distributed shared and tensor memory
  MEM,

  // Asynchronous copies, their commit and wait groups, tensor-memory
  // management and other asynchronous operations
  ASYNC,

  // Control flow and warp convergence (branches, BSSY/BSYNC, WARPSYNC, EXIT)
  CTRL,

  // Memory ordering: fences, cache invalidations and error barriers
  FENCE,
};

/**
 * @brief Get a human-readable name for an instruction category.
 */
inline const char* get_instr_category_name(InstrCategory cat) {
  switch (cat) {
    case InstrCategory::NONE:
      return "NONE";
    case InstrCategory::MMA:
      return "MMA";
    case InstrCategory::TMA:
      return "TMA";
    case InstrCategory::SYNC:
      return "SYNC";
    case InstrCategory::MEM:
      return "MEM";
    case InstrCategory::ASYNC:
      return "ASYNC";
    case InstrCategory::CTRL:
      return "CTRL";
    case InstrCategory::FENCE:
      return "FENCE";
    default:
      return "UNKNOWN";
  }
}

/**
 * @brief Pattern definition for instruction category matching.
 */
struct InstrCategoryPattern {
  const char* pattern;      // SASS substring to match
  InstrCategory category;   // Category this pattern belongs to
  const char* description;  // Human-readable description
};

/**
 * @brief Instruction category patterns.
 *
 * Each entry maps a SASS instruction pattern to a category.
 * Patterns are matched using substring search (strstr).
 *
 * To add support for new instructions:
 * - Add a new entry with the SASS pattern, category, and description
 * - The pattern should be specific enough to avoid false matches
 */
static const std::vector<InstrCategoryPattern> INSTR_CATEGORY_PATTERNS = {
    // MMA (Matrix Multiply-Accumulate) instructions
    // Hopper GMMA
    {"HGMMA", InstrCategory::MMA, "Hopper GMMA (sm_90)"},
    // Blackwell UTC*MMA variants (sm_100+)
    {"UTCHMMA", InstrCategory::MMA, "Blackwell UTCHMMA"},
    {"UTCIMMA", InstrCategory::MMA, "Blackwell UTCIMMA"},
    {"UTCQMMA", InstrCategory::MMA, "Blackwell UTCQMMA"},
    {"UTCOMMA", InstrCategory::MMA, "Blackwell UTCOMMA"},

    // TMA (Tensor Memory Access) instructions
    {"UTMALDG", InstrCategory::TMA, "Unified TMA Load Global"},
    {"UTMASTG", InstrCategory::TMA, "Unified TMA Store Global"},
    {"UTMAREDG", InstrCategory::TMA, "Unified TMA Store Global with Reduction"},

    // SYNC (Synchronization) instructions
    {"WARPGROUP.DEPBAR", InstrCategory::SYNC, "Warpgroup dependency barrier"},
    {"SYNCS.", InstrCategory::SYNC, "Memory barrier synchronization"},
    {"BAR.SYNC", InstrCategory::SYNC, "Named barrier synchronization"},
    {"BAR.ARV", InstrCategory::SYNC, "Named barrier arrival"},
    {"BAR.RED", InstrCategory::SYNC, "Named barrier reduction"},
    {"DEPBAR.", InstrCategory::SYNC, "Asynchronous dependency barrier"},
};

/**
 * @brief Base mnemonics of cluster and grid-dependency synchronization and of
 * the MEM, ASYNC, CTRL and FENCE categories.
 *
 * These are matched against the whole base mnemonic (the opcode without its
 * guard predicate and modifiers), after the substring patterns above, so a
 * short name such as "LD" cannot match inside a longer opcode. Local memory
 * (LDL/STL) is per thread and constant memory (LDC) read-only, so neither is
 * listed.
 */
inline const std::unordered_map<std::string_view, InstrCategory> INSTR_MNEMONIC_CATEGORIES = {
    {"UCGABAR_ARV", InstrCategory::SYNC}, {"UCGABAR_WAIT", InstrCategory::SYNC},
    {"ACQBULK", InstrCategory::SYNC},     {"PREEXIT", InstrCategory::SYNC},
    {"LD", InstrCategory::MEM},           {"ST", InstrCategory::MEM},
    {"LDS", InstrCategory::MEM},          {"STS", InstrCategory::MEM},
    {"LDG", InstrCategory::MEM},          {"STG", InstrCategory::MEM},
    {"LDSM", InstrCategory::MEM},         {"STSM", InstrCategory::MEM},
    {"ATOM", InstrCategory::MEM},         {"ATOMS", InstrCategory::MEM},
    {"ATOMG", InstrCategory::MEM},        {"RED", InstrCategory::MEM},
    {"REDG", InstrCategory::MEM},         {"REDAS", InstrCategory::MEM},
    {"LDGSTS", InstrCategory::MEM},       {"STAS", InstrCategory::MEM},
    {"LDTM", InstrCategory::MEM},         {"STTM", InstrCategory::MEM},
    {"SULD", InstrCategory::MEM},         {"SUST", InstrCategory::MEM},
    {"SUATOM", InstrCategory::MEM},       {"SURED", InstrCategory::MEM},
    {"UBLKCP", InstrCategory::ASYNC},     {"UBLKRED", InstrCategory::ASYNC},
    {"UBLKPF", InstrCategory::ASYNC},     {"UTMACMDFLUSH", InstrCategory::ASYNC},
    {"UTMACCTL", InstrCategory::ASYNC},   {"UTMAPF", InstrCategory::ASYNC},
    {"LDGDEPBAR", InstrCategory::ASYNC},  {"ARRIVES", InstrCategory::ASYNC},
    {"UTCBAR", InstrCategory::ASYNC},     {"UTCATOMSWS", InstrCategory::ASYNC},
    {"UVIRTCOUNT", InstrCategory::ASYNC}, {"UTCCP", InstrCategory::ASYNC},
    {"UTCSHIFT", InstrCategory::ASYNC},   {"UGETNEXTWORKID", InstrCategory::ASYNC},
    {"BSSY", InstrCategory::CTRL},        {"BSYNC", InstrCategory::CTRL},
    {"WARPSYNC", InstrCategory::CTRL},    {"EXIT", InstrCategory::CTRL},
    {"BRA", InstrCategory::CTRL},         {"BRX", InstrCategory::CTRL},
    {"JMP", InstrCategory::CTRL},         {"JMX", InstrCategory::CTRL},
    {"CALL", InstrCategory::CTRL},        {"RET", InstrCategory::CTRL},
    {"BREAK", InstrCategory::CTRL},       {"KILL", InstrCategory::CTRL},
    {"MEMBAR", InstrCategory::FENCE},     {"FENCE", InstrCategory::FENCE},
    {"ERRBAR", InstrCategory::FENCE},     {"CGAERRBAR", InstrCategory::FENCE},
    {"CCTL", InstrCategory::FENCE},       {"CCTLL", InstrCategory::FENCE},
    {"LDGMC", InstrCategory::MEM},
};

/**
 * @brief The base mnemonic of a SASS instruction: its opcode without the
 * guard predicate and modifiers ("@!P0 LDS.U8 R0, [R1] ;" -> "LDS").
 */
inline std::string_view sass_base_mnemonic(const char* sass) {
  std::string_view text(sass);
  const auto skip_spaces = [&text] {
    while (!text.empty() && text.front() == ' ') {
      text.remove_prefix(1);
    }
  };
  skip_spaces();
  if (!text.empty() && text.front() == '@') {
    text.remove_prefix(std::min(text.find(' '), text.size()));
    skip_spaces();
  }
  return text.substr(0, text.find_first_of(". ;"));
}

/**
 * @brief Detect the category of an instruction from its SASS string.
 *
 * @param sass The SASS instruction string
 * @return The detected category, or InstrCategory::NONE if no match
 */
inline InstrCategory detect_instr_category(const char* sass) {
  if (sass == nullptr) {
    return InstrCategory::NONE;
  }

  for (const auto& entry : INSTR_CATEGORY_PATTERNS) {
    if (strstr(sass, entry.pattern) != nullptr) {
      return entry.category;
    }
  }

  const auto mnemonic = INSTR_MNEMONIC_CATEGORIES.find(sass_base_mnemonic(sass));
  return mnemonic == INSTR_MNEMONIC_CATEGORIES.end() ? InstrCategory::NONE : mnemonic->second;
}

/**
 * @brief Get the pattern description for a matched instruction.
 *
 * @param sass The SASS instruction string
 * @return The description of the matched pattern, or nullptr if no match
 */
inline const char* get_instr_pattern_description(const char* sass) {
  if (sass == nullptr) {
    return nullptr;
  }

  for (const auto& entry : INSTR_CATEGORY_PATTERNS) {
    if (strstr(sass, entry.pattern) != nullptr) {
      return entry.description;
    }
  }

  return nullptr;
}

/**
 * @brief Check if an instruction belongs to a specific category.
 *
 * @param sass The SASS instruction string
 * @param category The category to check for
 * @return true if the instruction belongs to the category
 */
inline bool is_instr_category(const char* sass, InstrCategory category) {
  return detect_instr_category(sass) == category;
}

/**
 * @brief Get all patterns for a specific category.
 *
 * @param category The category to get patterns for
 * @return Vector of pattern strings for the category
 */
inline std::vector<const char*> get_patterns_for_category(InstrCategory category) {
  std::vector<const char*> patterns;
  for (const auto& entry : INSTR_CATEGORY_PATTERNS) {
    if (entry.category == category) {
      patterns.push_back(entry.pattern);
    }
  }
  return patterns;
}

/**
 * @brief Filter names of the categories, in enum order.
 */
inline const std::vector<std::pair<const char*, InstrCategory>> INSTR_CATEGORY_FILTER_NAMES = {
    {"mma", InstrCategory::MMA},     {"tma", InstrCategory::TMA},     {"sync", InstrCategory::SYNC},
    {"mem", InstrCategory::MEM},     {"async", InstrCategory::ASYNC}, {"ctrl", InstrCategory::CTRL},
    {"fence", InstrCategory::FENCE},
};

/**
 * @brief Filter name that selects every category a race analysis needs:
 * memory accesses, asynchronous operations, synchronization, fences and
 * control flow, MMA and TMA included.
 */
inline constexpr const char* RACE_INSTR_CATEGORY_PROFILE = "race";

/**
 * @brief Parse a comma-separated, case-insensitive category filter such as
 * "mma,tma" or "race". Tokens that name no category go to `invalid`.
 */
inline std::unordered_set<InstrCategory> parse_instr_categories(const std::string& filter,
                                                                std::vector<std::string>* invalid = nullptr) {
  std::unordered_set<InstrCategory> categories;
  std::istringstream stream(filter);
  std::string token;
  while (std::getline(stream, token, ',')) {
    while (!token.empty() && std::isspace(static_cast<unsigned char>(token.front()))) {
      token.erase(0, 1);
    }
    while (!token.empty() && std::isspace(static_cast<unsigned char>(token.back()))) {
      token.pop_back();
    }
    for (char& c : token) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (token.empty()) {
      continue;
    }
    bool known = false;
    for (const auto& [name, category] : INSTR_CATEGORY_FILTER_NAMES) {
      if (token == name || token == RACE_INSTR_CATEGORY_PROFILE) {
        categories.insert(category);
        known = true;
      }
    }
    if (!known && invalid != nullptr) {
      invalid->push_back(token);
    }
  }
  return categories;
}

/**
 * @brief Filter names of a category set, in enum order, for trace metadata.
 */
inline std::vector<std::string> instr_category_filter_names(const std::unordered_set<InstrCategory>& categories) {
  std::vector<std::string> names;
  for (const auto& [name, category] : INSTR_CATEGORY_FILTER_NAMES) {
    if (categories.count(category)) {
      names.emplace_back(name);
    }
  }
  return names;
}

#endif /* INSTR_CATEGORY_H */
