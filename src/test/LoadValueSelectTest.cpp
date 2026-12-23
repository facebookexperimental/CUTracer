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

TEST(MemoryOperand, GlobalWidthUsesOnlyTheExactOpcodeModifier) {
  using cutracer::memory_access_size;
  EXPECT_EQ(32, memory_access_size("LDG.E.ENL2.256", 4));
  EXPECT_EQ(32, memory_access_size("STG.E.ENL2.256", 4));
  EXPECT_EQ(32, memory_access_size("LDG.E.256.STRONG.GPU", 32));
  EXPECT_EQ(4, memory_access_size("LDG.E.256B", 4));
  EXPECT_EQ(4, memory_access_size("LDGSTS.E.256", 4));
  EXPECT_EQ(16, memory_access_size("STG.E.128", 16));
  EXPECT_EQ(2, memory_access_size("LDG.E.U16", 2));
  EXPECT_EQ(4, memory_access_size("", 4));
  EXPECT_FALSE(is_load_value_instruction("LDG.E.256.STRONG.GPU R24, R4, [R2] ;", 24,
                                         memory_access_size("LDG.E.256.STRONG.GPU", 4)));
}

TEST(MemoryOperand, RejectUnsupportedWideLayouts) {
  using cutracer::valid_wide_operands;
  EXPECT_TRUE(valid_wide_operands(2, 24, 4, true));
  EXPECT_TRUE(valid_wide_operands(2, kZeroRegister, 8, false));
  EXPECT_FALSE(valid_wide_operands(2, kZeroRegister, 8, true));
  EXPECT_FALSE(valid_wide_operands(0, -1, -1, false));
  EXPECT_FALSE(valid_wide_operands(1, 4, -1, false));
  EXPECT_FALSE(valid_wide_operands(3, 4, 24, true));
  EXPECT_FALSE(valid_wide_operands(2, 4, 254, false));
  EXPECT_FALSE(valid_wide_operands(2, 4, 6, false));
  EXPECT_FALSE(valid_wide_operands(2, 4, 4, true));
  EXPECT_TRUE(valid_wide_operands(2, 4, 4, false));
  EXPECT_FALSE(valid_wide_operands(2, -1, 8, true));
}

TEST(MemoryOperand, IndependentVectorGroupsInAddressOrder) {
  using cutracer::memory_value_register;
  // LDG R24, R4, [R2] and STG [R2], R4, R24 transfer the same eight words.
  const int expected[] = {4, 5, 6, 7, 24, 25, 26, 27};
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(expected[i], memory_value_register(24, 4, true, i));
    EXPECT_EQ(expected[i], memory_value_register(4, 24, false, i));
    EXPECT_EQ(kZeroRegister, memory_value_register(kZeroRegister, kZeroRegister, false, i));
  }
  EXPECT_EQ(kZeroRegister, memory_value_register(kZeroRegister, 24, false, 3));
  EXPECT_EQ(24, memory_value_register(kZeroRegister, 24, false, 4));
  EXPECT_EQ(32, memory_value_register(12, 32, true, 0));
  EXPECT_EQ(kZeroRegister, memory_value_register(12, kZeroRegister, false, 7));
  EXPECT_EQ(15, memory_value_register(12, kZeroRegister, false, 3));
  EXPECT_EQ(6, memory_value_register(4, -1, true, 2));
}

TEST(LoadValueSelect, WordsPerLane) {
  EXPECT_EQ(load_value_words(1), 1);
  EXPECT_EQ(load_value_words(4), 1);
  EXPECT_EQ(load_value_words(8), 2);
}
