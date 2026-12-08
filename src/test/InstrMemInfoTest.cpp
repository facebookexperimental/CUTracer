/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include "instr_mem_info.h"

namespace {

using cutracer::InstrMemInfo;

TEST(InstrMemInfo, SharedStoreJson) {
  const InstrMemInfo info{.space = 4, .is_load = false, .is_store = true, .size = 4, .mrefs = 1};
  const nlohmann::json expected = {
      {"space", "SHARED"}, {"load", false}, {"store", true}, {"size", 4}, {"mrefs", 1},
  };
  EXPECT_EQ(info.to_json(), expected);
}

TEST(InstrMemInfo, DistributedSharedSpaceName) {
  const InstrMemInfo info{.space = 9, .is_load = true, .size = 8, .mrefs = 1};
  EXPECT_EQ(info.to_json()["space"], nlohmann::json("DISTRIBUTED_SHARED"));
}

// A memory space newer than the name table is written as its number.
TEST(InstrMemInfo, UnknownSpaceIsNumeric) {
  const InstrMemInfo info{.space = 42};
  EXPECT_EQ(info.to_json()["space"], nlohmann::json(42));
}

}  // namespace
