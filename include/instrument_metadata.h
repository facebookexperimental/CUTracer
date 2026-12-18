/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <nlohmann/json.hpp>
#include <utility>

#include "env_config.h"
#include "instrument_types.h"

// Where a mode's hook runs unless CUTRACER_INSTRUMENT_IPOINT or
// CUTRACER_INSTRUMENT_IPOINT_UNIFORM moves it: mem_value_trace and
// load_value_trace after their instruction, so that loaded values are
// visible, every other mode before it.
inline IPointType default_instrument_ipoint(InstrumentType type) {
  return type == InstrumentType::MEM_VALUE_TRACE || type == InstrumentType::LOAD_VALUE_TRACE ? IPointType::AFTER
                                                                                             : IPointType::BEFORE;
}

// The resolved position of a mode's hook. tma_trace always runs before its
// instruction and load_value_trace always after it.
inline IPointType effective_instrument_ipoint(InstrumentType type) {
  if (type == InstrumentType::TMA_TRACE) {
    return IPointType::BEFORE;
  }
  if (type == InstrumentType::LOAD_VALUE_TRACE) {
    return IPointType::AFTER;
  }
  return resolve_instrument_ipoint(type, default_instrument_ipoint(type));
}

// The "ipoint" label of a mode's address records: "B" when they are written
// before the instruction executes, "A" after it.
inline const char* record_ipoint_label(InstrumentType type) {
  return effective_instrument_ipoint(type) == IPointType::BEFORE ? "B" : "A";
}

// The resolved position of every enabled mode whose records describe one
// execution of their instruction: registers, addresses and TMA transfers.
inline nlohmann::json instrument_ipoints_to_json() {
  static const std::pair<InstrumentType, const char*> kModes[] = {
      {InstrumentType::REG_TRACE, "reg_trace"},
      {InstrumentType::MEM_ADDR_TRACE, "mem_addr_trace"},
      {InstrumentType::MEM_VALUE_TRACE, "mem_value_trace"},
      {InstrumentType::TMA_TRACE, "tma_trace"},
      {InstrumentType::LOAD_VALUE_TRACE, "load_value_trace"},
  };
  nlohmann::json ipoints = nlohmann::json::object();
  for (const auto& [type, name] : kModes) {
    if (instrument_type_to_index.count(type)) {
      ipoints[name] = effective_instrument_ipoint(type) == IPointType::BEFORE ? "BEFORE" : "AFTER";
    }
  }
  return ipoints;
}
