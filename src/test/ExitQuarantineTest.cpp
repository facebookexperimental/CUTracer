/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>

#include <array>

#include "exit_quarantine.h"

namespace {
TEST(ExitQuarantineTest, OnlyEnabledMatchingLaunchCanUseState) {
  ExitQuarantineState state{};
  state.launch_id = 0;
  EXPECT_FALSE(exit_quarantine_launch_matches(state, 0));
  state.enabled = 1;
  EXPECT_TRUE(exit_quarantine_launch_matches(state, 0));
  EXPECT_FALSE(exit_quarantine_launch_matches(state, 1));
  state.launch_id = 7;
  EXPECT_FALSE(exit_quarantine_launch_matches(state, 0));
  EXPECT_TRUE(exit_quarantine_launch_matches(state, 7));
  state.enabled = 0;
  EXPECT_FALSE(exit_quarantine_launch_matches(state, 7));
}

TEST(ExitQuarantineTest, SameOffsetAcrossCtasHasDifferentPoison) {
  const uint32_t offset = 0x480;
  const uint64_t first = exit_quarantine_poison(offset, 0);
  for (uint64_t cta : std::array<uint64_t, 4>{1, 17, uint64_t{1} << 32, UINT64_MAX}) {
    EXPECT_NE(first, exit_quarantine_poison(offset, cta));
  }
  EXPECT_NE(exit_quarantine_poison(offset, 17), exit_quarantine_poison(offset + 8, 17));
}

TEST(ExitQuarantineTest, PartialWordMasksAreBounded) {
  EXPECT_EQ(exit_quarantine_word_mask(0), 0u);
  EXPECT_EQ(exit_quarantine_word_mask(1), 0xffu);
  EXPECT_EQ(exit_quarantine_word_mask(4), 0xffffffffull);
  EXPECT_EQ(exit_quarantine_word_mask(7), 0x00ffffffffffffffull);
  EXPECT_EQ(exit_quarantine_word_mask(8), UINT64_MAX);
}

TEST(ExitQuarantineTest, RecognizesQuiescentHardwareMbarrierStateWords) {
  // Quiescent SM90/SM100 mbarrier state words observed after EXIT on GB200/B200:
  // count=1 (phase 0 and phase 1), count=128 (phase 0 and phase 1), and the
  // heuristic cap boundary count=4096.
  EXPECT_TRUE(exit_quarantine_is_quiescent_mbarrier(0x7ffff800001ffffeull, UINT64_MAX));
  EXPECT_TRUE(exit_quarantine_is_quiescent_mbarrier(0xfffff800001ffffeull, UINT64_MAX));
  EXPECT_TRUE(exit_quarantine_is_quiescent_mbarrier(0x7ffc0000001fff00ull, UINT64_MAX));
  EXPECT_TRUE(exit_quarantine_is_quiescent_mbarrier(0xfffc0000001fff00ull, UINT64_MAX));
  EXPECT_TRUE(exit_quarantine_is_quiescent_mbarrier(0x7f800000001fe000ull, UINT64_MAX));

  // Partial-word masks, non-zero bit 0, non-zero tx_count in bits [42:21],
  // mismatched pending vs initial count, out-of-range counts (including
  // count=4097 above the heuristic cap), and poison words are not quiescent
  // mbarrier states.
  EXPECT_FALSE(exit_quarantine_is_quiescent_mbarrier(0x7f7ff800001fdffeull, UINT64_MAX));
  EXPECT_FALSE(exit_quarantine_is_quiescent_mbarrier(0x7ffff800001ffffeull, 0x00ffffffffffffffull));
  EXPECT_FALSE(exit_quarantine_is_quiescent_mbarrier(0x7ffff800001fffffull, UINT64_MAX));
  EXPECT_FALSE(exit_quarantine_is_quiescent_mbarrier(0x7ffff800003ffffeull, UINT64_MAX));
  EXPECT_FALSE(exit_quarantine_is_quiescent_mbarrier(0x7ffc0000001ffffeull, UINT64_MAX));
  EXPECT_FALSE(exit_quarantine_is_quiescent_mbarrier(0u, UINT64_MAX));
  EXPECT_FALSE(exit_quarantine_is_quiescent_mbarrier(exit_quarantine_poison(0x1770, 0), UINT64_MAX));
}
}  // namespace
