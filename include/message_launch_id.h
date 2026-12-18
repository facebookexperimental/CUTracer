// Copyright (c) Meta Platforms, Inc. and affiliates.
#pragma once

#include "common.h"

// Every packet starts with its header. The offset of kernel_launch_id varies
// by packet type, but reading it and rewriting it must use the same field.
inline uint64_t* message_launch_id(message_header_t* header) {
  switch (header->type) {
    case MSG_TYPE_REG_INFO:
      return &reinterpret_cast<reg_info_t*>(header)->kernel_launch_id;
    case MSG_TYPE_OPCODE_ONLY:
      return &reinterpret_cast<opcode_only_t*>(header)->kernel_launch_id;
    case MSG_TYPE_MEM_ADDR_ACCESS:
      return &reinterpret_cast<mem_addr_access_t*>(header)->kernel_launch_id;
    case MSG_TYPE_MEM_VALUE_ACCESS:
      return &reinterpret_cast<mem_value_access_t*>(header)->kernel_launch_id;
    case MSG_TYPE_LOAD_VALUE:
      return &reinterpret_cast<load_value_t*>(header)->kernel_launch_id;
    case MSG_TYPE_TMA_ACCESS:
      return &reinterpret_cast<tma_access_t*>(header)->kernel_launch_id;
    case MSG_TYPE_PLAN_OBSERVATION:
      return &reinterpret_cast<plan_observation_t*>(header)->kernel_launch_id;
    case MSG_TYPE_COUNT:
      return nullptr;
  }
  return nullptr;
}

inline uint64_t get_kernel_launch_id(message_header_t* header) {
  const auto* id = message_launch_id(header);
  return id ? *id : 0;
}

inline void set_kernel_launch_id(message_header_t* header, uint64_t launch_id) {
  if (auto* id = message_launch_id(header)) {
    *id = launch_id;
  }
}

inline bool matches_capture_writer(message_header_t* header, uint64_t launch_id) {
  const auto* id = message_launch_id(header);
  return id && *id == launch_id;
}
