/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include <optional>

#include "device_function_opcodes.h"
#include "instrument_metadata.h"

// Host tests supply the parsed configuration without linking the CUDA tracer.
std::unordered_map<InstrumentType, int> instrument_type_to_index;
IPointType uniform_ipoint = IPointType::DEFAULT;
std::vector<IPointType> ipoint_overrides;

namespace {

class InstrumentMetadataTest : public testing::Test {
 protected:
  void SetUp() override {
    instrument_type_to_index = {{InstrumentType::REG_TRACE, 0}};
    uniform_ipoint = IPointType::DEFAULT;
    ipoint_overrides.clear();
  }

  void TearDown() override {
    instrument_type_to_index.clear();
    uniform_ipoint = IPointType::DEFAULT;
    ipoint_overrides.clear();
  }

  // The race profile's modes, in the order CUTRACER_INSTRUMENT enables them.
  static void enable_race_modes() {
    instrument_type_to_index = {{InstrumentType::REG_TRACE, 0},
                                {InstrumentType::MEM_ADDR_TRACE, 1},
                                {InstrumentType::MEM_VALUE_TRACE, 2},
                                {InstrumentType::TMA_TRACE, 3}};
  }
};

TEST_F(InstrumentMetadataTest, DefaultRegisterTraceIsBefore) {
  EXPECT_EQ(instrument_ipoints_to_json(), (nlohmann::json{{"reg_trace", "BEFORE"}}));
  EXPECT_EQ(resolve_instrument_ipoint(InstrumentType::REG_TRACE, IPointType::BEFORE), IPointType::BEFORE);
  EXPECT_EQ(resolve_instrument_ipoint(InstrumentType::MEM_VALUE_TRACE, IPointType::AFTER), IPointType::AFTER);
}

TEST_F(InstrumentMetadataTest, UniformAfterIsSerialized) {
  uniform_ipoint = IPointType::AFTER;
  EXPECT_EQ(instrument_ipoints_to_json(), (nlohmann::json{{"reg_trace", "AFTER"}}));
  EXPECT_EQ(resolve_instrument_ipoint(InstrumentType::REG_TRACE, IPointType::BEFORE), IPointType::AFTER);
}

TEST_F(InstrumentMetadataTest, PerModeOverrideUsesEnabledOrder) {
  instrument_type_to_index = {{InstrumentType::MEM_VALUE_TRACE, 0}, {InstrumentType::REG_TRACE, 1}};
  ipoint_overrides = {IPointType::BEFORE, IPointType::AFTER};
  EXPECT_EQ(instrument_ipoints_to_json(), (nlohmann::json{{"reg_trace", "AFTER"}, {"mem_value_trace", "BEFORE"}}));
  EXPECT_EQ(resolve_instrument_ipoint(InstrumentType::MEM_VALUE_TRACE, IPointType::AFTER), IPointType::BEFORE);
}

TEST_F(InstrumentMetadataTest, PerModeBeforeOverridesUniformAfter) {
  uniform_ipoint = IPointType::AFTER;
  ipoint_overrides = {IPointType::BEFORE};
  EXPECT_EQ(instrument_ipoints_to_json(), (nlohmann::json{{"reg_trace", "BEFORE"}}));
}

TEST_F(InstrumentMetadataTest, DefaultOverrideFallsThroughToUniform) {
  uniform_ipoint = IPointType::AFTER;
  ipoint_overrides = {IPointType::DEFAULT};
  EXPECT_EQ(instrument_ipoints_to_json(), (nlohmann::json{{"reg_trace", "AFTER"}}));
}

TEST_F(InstrumentMetadataTest, DisabledRegisterTraceHasNoPosition) {
  instrument_type_to_index = {{InstrumentType::OPCODE_ONLY, 0}};
  uniform_ipoint = IPointType::AFTER;
  EXPECT_EQ(instrument_ipoints_to_json(), nlohmann::json::object());
}

TEST_F(InstrumentMetadataTest, KernelMetadataRoundTripKeepsResolvedPosition) {
  ipoint_overrides = {IPointType::AFTER};
  const nlohmann::json metadata = {{"type", "kernel_metadata"},
                                   {"instrument_modes", {"reg_trace"}},
                                   {"instrument_ipoints", instrument_ipoints_to_json()}};
  const auto restored = nlohmann::json::parse(metadata.dump());
  EXPECT_EQ(restored["instrument_ipoints"]["reg_trace"], "AFTER");
}

TEST_F(InstrumentMetadataTest, AddressModesReportTheirDefaultPositions) {
  enable_race_modes();
  const nlohmann::json expected = {
      {"reg_trace", "BEFORE"}, {"mem_addr_trace", "BEFORE"}, {"mem_value_trace", "AFTER"}, {"tma_trace", "BEFORE"}};
  EXPECT_EQ(instrument_ipoints_to_json(), expected);
  EXPECT_STREQ(record_ipoint_label(InstrumentType::MEM_ADDR_TRACE), "B");
  EXPECT_STREQ(record_ipoint_label(InstrumentType::MEM_VALUE_TRACE), "A");
}

TEST_F(InstrumentMetadataTest, LoadValueTraceIsAlwaysAfter) {
  instrument_type_to_index = {{InstrumentType::REG_TRACE, 0}, {InstrumentType::LOAD_VALUE_TRACE, 1}};
  uniform_ipoint = IPointType::BEFORE;
  ipoint_overrides = {IPointType::BEFORE, IPointType::BEFORE};
  EXPECT_EQ(instrument_ipoints_to_json(), (nlohmann::json{{"reg_trace", "BEFORE"}, {"load_value_trace", "AFTER"}}));
  EXPECT_EQ(effective_instrument_ipoint(InstrumentType::LOAD_VALUE_TRACE), IPointType::AFTER);
  EXPECT_STREQ(record_ipoint_label(InstrumentType::LOAD_VALUE_TRACE), "A");
}

TEST_F(InstrumentMetadataTest, UniformAfterMovesAddressModesButNotTma) {
  enable_race_modes();
  uniform_ipoint = IPointType::AFTER;
  const nlohmann::json expected = {
      {"reg_trace", "AFTER"}, {"mem_addr_trace", "AFTER"}, {"mem_value_trace", "AFTER"}, {"tma_trace", "BEFORE"}};
  EXPECT_EQ(instrument_ipoints_to_json(), expected);
  EXPECT_STREQ(record_ipoint_label(InstrumentType::MEM_ADDR_TRACE), "A");
}

TEST_F(InstrumentMetadataTest, UniformBeforeMovesValueTraceBeforeItsInstruction) {
  instrument_type_to_index = {{InstrumentType::MEM_VALUE_TRACE, 0}};
  uniform_ipoint = IPointType::BEFORE;
  EXPECT_EQ(instrument_ipoints_to_json(), (nlohmann::json{{"mem_value_trace", "BEFORE"}}));
  EXPECT_STREQ(record_ipoint_label(InstrumentType::MEM_VALUE_TRACE), "B");
}

TEST_F(InstrumentMetadataTest, PerModeOverridesOfAddressModesFollowEnabledOrder) {
  instrument_type_to_index = {
      {InstrumentType::REG_TRACE, 0}, {InstrumentType::MEM_ADDR_TRACE, 1}, {InstrumentType::MEM_VALUE_TRACE, 2}};
  ipoint_overrides = {IPointType::DEFAULT, IPointType::AFTER, IPointType::BEFORE};
  const nlohmann::json expected = {{"reg_trace", "BEFORE"}, {"mem_addr_trace", "AFTER"}, {"mem_value_trace", "BEFORE"}};
  EXPECT_EQ(instrument_ipoints_to_json(), expected);
  EXPECT_STREQ(record_ipoint_label(InstrumentType::MEM_ADDR_TRACE), "A");
  EXPECT_STREQ(record_ipoint_label(InstrumentType::MEM_VALUE_TRACE), "B");
}

TEST_F(InstrumentMetadataTest, DisabledAddressModesHaveNoPosition) {
  instrument_type_to_index = {{InstrumentType::REG_TRACE, 0}, {InstrumentType::OPCODE_ONLY, 1}};
  uniform_ipoint = IPointType::AFTER;
  EXPECT_EQ(instrument_ipoints_to_json(), (nlohmann::json{{"reg_trace", "AFTER"}}));
}

// Opcode ids of device functions (device_function_opcodes.h), which
// kernel_metadata.device_functions describes.
using Ranges = cutracer::DeviceFunctionOpcodes<int>;
constexpr uint32_t kBase = cutracer::kDeviceFunctionOpcodeBase;

TEST(DeviceFunctionOpcodes, CalleeIdsNeverEqualARootIndex) {
  // A root of 40 instructions and a callee whose store is its 8th instruction:
  // both have an instruction at index 7, only the root's record carries id 7.
  Ranges ranges;
  const auto callee_base = ranges.reserve(/*function=*/2, /*count=*/12);
  ASSERT_EQ(callee_base, std::optional<uint32_t>(kBase));
  const uint32_t callee_store = *callee_base + 7;
  EXPECT_TRUE(cutracer::is_device_function_opcode(static_cast<int>(callee_store)));
  EXPECT_EQ(ranges.function_of(callee_store), std::optional<int>(2));
  EXPECT_FALSE(cutracer::is_device_function_opcode(7));
  EXPECT_EQ(ranges.function_of(7), std::nullopt);
  EXPECT_FALSE(cutracer::is_device_function_opcode(-1));
}

TEST(DeviceFunctionOpcodes, EachFunctionKeepsItsOwnRange) {
  Ranges ranges;
  EXPECT_EQ(ranges.reserve(1, 12), std::optional<uint32_t>(kBase));
  EXPECT_EQ(ranges.reserve(2, 5), std::optional<uint32_t>(kBase + 12));
  EXPECT_EQ(ranges.reserve(1, 12), std::optional<uint32_t>(kBase));
  EXPECT_EQ(ranges.base_of(2), std::optional<uint32_t>(kBase + 12));
  EXPECT_EQ(ranges.function_of(kBase + 11), std::optional<int>(1));
  EXPECT_EQ(ranges.function_of(kBase + 12), std::optional<int>(2));
  EXPECT_EQ(ranges.function_of(kBase + 17), std::nullopt);
}

TEST(DeviceFunctionOpcodes, RetiredRangesAreNotReused) {
  Ranges ranges;
  ASSERT_EQ(ranges.reserve(1, 4), std::optional<uint32_t>(kBase));
  ranges.forget(1);
  EXPECT_EQ(ranges.function_of(kBase), std::nullopt);
  EXPECT_EQ(ranges.base_of(1), std::nullopt);
  EXPECT_EQ(ranges.reserve(3, 4), std::optional<uint32_t>(kBase + 4));
}

// The ranges and callee lists outlive a launch until their module unloads.
// A module loaded after the unload can reuse the handle values of the old
// one's functions; it must not inherit their ranges, so a record of the old
// callee never resolves to the new one.
TEST(DeviceFunctionOpcodes, AReloadedModuleGetsFreshRangesForReusedHandles) {
  constexpr int kRoot = 1;
  constexpr int kCallee = 2;
  Ranges ranges;
  const auto first = ranges.reserve(kCallee, 24);
  ranges.set_callees(kRoot, {kCallee});
  ASSERT_EQ(first, std::optional<uint32_t>(kBase));
  EXPECT_EQ(ranges.function_of(*first + 7), std::optional<int>(kCallee));
  EXPECT_EQ(ranges.callees_of(kRoot), std::vector<int>{kCallee});

  ranges.forget(kRoot);
  ranges.forget(kCallee);
  EXPECT_EQ(ranges.callees_of(kRoot), std::vector<int>{});
  for (uint32_t id = *first; id < *first + 24; ++id) {
    EXPECT_EQ(ranges.function_of(id), std::nullopt) << id;
  }

  // The next module's root and callee reuse both handles; its callee has 30
  // instructions.
  const auto second = ranges.reserve(kCallee, 30);
  ranges.set_callees(kRoot, {kCallee});
  ASSERT_EQ(second, std::optional<uint32_t>(kBase + 24));
  EXPECT_EQ(ranges.function_of(*first + 7), std::nullopt);
  EXPECT_EQ(ranges.function_of(*second + 7), std::optional<int>(kCallee));
  EXPECT_EQ(ranges.function_of(*second + 29), std::optional<int>(kCallee));
  EXPECT_EQ(ranges.callees_of(kRoot), std::vector<int>{kCallee});
}

TEST(DeviceFunctionOpcodes, ALaunchListsOnlyLiveCallees) {
  // Root 1 calls 2, 3 and 4: 3 never gets a range (a kernel filter skipped
  // it) and 4 is retired.
  Ranges ranges;
  ASSERT_TRUE(ranges.reserve(2, 8).has_value());
  ASSERT_TRUE(ranges.reserve(4, 8).has_value());
  ranges.set_callees(1, {2, 3, 4});
  ranges.forget(4);
  EXPECT_EQ(ranges.callees_of(1), std::vector<int>{2});

  // A later function that reuses handle 4 does not join root 1's list.
  ASSERT_TRUE(ranges.reserve(4, 8).has_value());
  EXPECT_EQ(ranges.callees_of(1), std::vector<int>{2});
  EXPECT_EQ(ranges.callees_of(5), std::vector<int>{});
}

TEST(DeviceFunctionOpcodes, RangesPastTheLargestIntAreRefused) {
  Ranges ranges;
  ASSERT_EQ(ranges.reserve(1, 1u << 30), std::optional<uint32_t>(kBase));
  EXPECT_EQ(ranges.function_of(0x7fffffffu), std::optional<int>(1));
  EXPECT_EQ(ranges.reserve(2, 1), std::nullopt);
}

}  // namespace
