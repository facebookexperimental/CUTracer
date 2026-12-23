/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "load_value_select.h"
#include "memory_operand.h"

using cutracer::is_load_value_instruction;
using cutracer::kZeroRegister;
using cutracer::load_value_words;

TEST(LoadValueSelect, StrongLoadsAreSelected) {
  EXPECT_TRUE(is_load_value_instruction("LDG.E.STRONG.GPU R5, desc[UR22][R2.64] ;", 5, 4));
  EXPECT_TRUE(is_load_value_instruction("LDG.E.STRONG.SYS R0, desc[UR4][R2.64] ;", 0, 4));
  EXPECT_TRUE(is_load_value_instruction("LD.E.STRONG.GPU R7, [R2.64] ;", 7, 4));
  EXPECT_TRUE(is_load_value_instruction("LDG.E.64.STRONG.GPU R4, desc[UR4][R2.64] ;", 4, 8));
  EXPECT_TRUE(is_load_value_instruction("@!P0 LDG.E.STRONG.GPU R5, desc[UR22][R2.64] ;", 5, 4));
}

TEST(LoadValueSelect, AtomicsThatReturnAValueAreSelected) {
  EXPECT_TRUE(is_load_value_instruction("ATOMG.E.ADD.STRONG.GPU PT, R6, desc[UR4][R2.64], R5 ;", 6, 4));
  EXPECT_TRUE(is_load_value_instruction("ATOMG.E.EXCH.STRONG.GPU PT, R6, desc[UR4][R2.64], R5 ;", 6, 4));
  EXPECT_TRUE(is_load_value_instruction("ATOM.E.CAS.STRONG.GPU P0, R6, [R2.64], R4, R5 ;", 6, 4));
  EXPECT_TRUE(is_load_value_instruction("ATOMS.ADD R3, [R2], R4 ;", 3, 4));
}

TEST(LoadValueSelect, WeakLoadsReductionsAndOtherInstructionsAreNot) {
  EXPECT_FALSE(is_load_value_instruction("LDG.E R3, desc[UR4][R2.64] ;", 3, 4));
  EXPECT_FALSE(is_load_value_instruction("LDS R3, [R2] ;", 3, 4));
  EXPECT_FALSE(is_load_value_instruction("LDGSTS.E [R5], desc[UR4][R2.64] ;", 5, 4));
  EXPECT_FALSE(is_load_value_instruction("STG.E.STRONG.SYS desc[UR4][R2.64], R5 ;", 5, 4));
  EXPECT_FALSE(is_load_value_instruction("REDG.E.ADD.STRONG.GPU desc[UR4][R2.64], R5 ;", 5, 4));
  // STRONG must be a modifier of its own, not part of one.
  EXPECT_FALSE(is_load_value_instruction("LDG.E.STRONGISH R3, desc[UR4][R2.64] ;", 3, 4));
}

TEST(LoadValueSelect, NoDestinationOrAnUnsupportedWidthIsNotSelected) {
  EXPECT_FALSE(is_load_value_instruction("ATOMG.E.ADD.STRONG.GPU PT, RZ, desc[UR4][R2.64], R5 ;", kZeroRegister, 4));
  EXPECT_FALSE(is_load_value_instruction("LDG.E.STRONG.GPU R5, desc[UR22][R2.64] ;", -1, 4));
  EXPECT_FALSE(is_load_value_instruction("LDG.E.128.STRONG.GPU R4, desc[UR4][R2.64] ;", 4, 16));
  EXPECT_FALSE(is_load_value_instruction("", 4, 4));
  EXPECT_FALSE(is_load_value_instruction("@P0", 4, 4));
}

TEST(MemoryOperand, ZeroIsNotARegisterTuple) {
  for (int word = 0; word < 4; ++word) {
    EXPECT_EQ(kZeroRegister, cutracer::register_word(kZeroRegister, word));
    EXPECT_EQ(12 + word, cutracer::register_word(12, word));
  }
}

TEST(LoadValueSelect, WordsPerLane) {
  EXPECT_EQ(load_value_words(1), 1);
  EXPECT_EQ(load_value_words(4), 1);
  EXPECT_EQ(load_value_words(8), 2);
}
