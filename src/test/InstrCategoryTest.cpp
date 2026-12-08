/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include <string>
#include <unordered_set>
#include <vector>

#include "instr_category.h"

namespace {

TEST(InstrCategory, CapturesSynchronizationFamilies) {
  const char* instructions[] = {
      "WARPGROUP.DEPBAR.LE 0x0 ;",
      "SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR15+0x380c0], R0 ;",
      "@!P0 SYNCS.ARRIVE.TRANS64 [UR4+0x20] ;",
      "BAR.SYNC.DEFER_BLOCKING 0x5, 0x40 ;",
      "BAR.ARV 0x5, 0x40 ;",
      "DEPBAR.LE SB0, 0x0 ;",
  };
  for (const auto* instruction : instructions) {
    EXPECT_EQ(InstrCategory::SYNC, detect_instr_category(instruction)) << instruction;
  }
}

TEST(InstrCategory, CompletionAndMemoryInstructionsAreNotSynchronization) {
  EXPECT_EQ(InstrCategory::CTRL, detect_instr_category("EXIT ;"));
  EXPECT_EQ(InstrCategory::CTRL, detect_instr_category("@P0 EXIT ;"));
  EXPECT_EQ(InstrCategory::ASYNC, detect_instr_category("LDGDEPBAR ;"));
  EXPECT_EQ(InstrCategory::MEM, detect_instr_category("STSM.16 [R8], R12 ;"));
  EXPECT_EQ(InstrCategory::MEM, detect_instr_category("LDG.E R0, [R2] ;"));
}

TEST(InstrCategory, SynchronizationExpansionPreservesMmaAndTma) {
  EXPECT_EQ(InstrCategory::MMA, detect_instr_category("HGMMA.16816.F32 R0, desc[UR8], desc[UR12] ;"));
  EXPECT_EQ(InstrCategory::TMA, detect_instr_category("UTMALDG.2D [UR8], [R16], P0 ;"));
  EXPECT_EQ(InstrCategory::TMA, detect_instr_category("UTMASTG.2D [UR8], [R16], R32 ;"));
}

TEST(InstrCategory, BaseMnemonicDropsGuardAndModifiers) {
  EXPECT_EQ(sass_base_mnemonic("@!P0 LDS.U8 R0, [R1] ;"), "LDS");
  EXPECT_EQ(sass_base_mnemonic("ERRBAR;"), "ERRBAR");
  EXPECT_EQ(sass_base_mnemonic("  EXIT ;"), "EXIT");
  EXPECT_EQ(sass_base_mnemonic("@P0 BRA `(.L_x_1) ;"), "BRA");
}

TEST(InstrCategory, RaceCategoriesOfRealSass) {
  EXPECT_EQ(detect_instr_category("STS.U16 [R3], R0 ;"), InstrCategory::MEM);
  EXPECT_EQ(detect_instr_category("@!P1 LDG.E R3, desc[UR4][R2.64] ;"), InstrCategory::MEM);
  EXPECT_EQ(detect_instr_category("LDGSTS.E [R5], desc[UR4][R2.64] ;"), InstrCategory::MEM);
  EXPECT_EQ(detect_instr_category("STTM tmem[UR8+0x200000], R2 ;"), InstrCategory::MEM);
  EXPECT_EQ(detect_instr_category("UBLKCP.G.S [UR6], [UR4], UR5 ;"), InstrCategory::ASYNC);
  EXPECT_EQ(detect_instr_category("LDGDEPBAR ;"), InstrCategory::ASYNC);
  EXPECT_EQ(detect_instr_category("UTMACMDFLUSH ;"), InstrCategory::ASYNC);
  EXPECT_EQ(detect_instr_category("BSSY.RECONVERGENT B0, `(.L_x_2) ;"), InstrCategory::CTRL);
  EXPECT_EQ(detect_instr_category("WARPSYNC.ALL ;"), InstrCategory::CTRL);
  EXPECT_EQ(detect_instr_category("MEMBAR.ALL.GPU ;"), InstrCategory::FENCE);
  EXPECT_EQ(detect_instr_category("FENCE.VIEW.ASYNC.S ;"), InstrCategory::FENCE);
}

TEST(InstrCategory, ClusterAndGridDependencySynchronization) {
  EXPECT_EQ(detect_instr_category("UCGABAR_ARV ;"), InstrCategory::SYNC);
  EXPECT_EQ(detect_instr_category("UCGABAR_WAIT ;"), InstrCategory::SYNC);
  EXPECT_EQ(detect_instr_category("ACQBULK ;"), InstrCategory::SYNC);
  EXPECT_EQ(detect_instr_category("PREEXIT ;"), InstrCategory::SYNC);
  EXPECT_EQ(sass_base_mnemonic("PREEXIT ;"), "PREEXIT");
}

TEST(InstrCategory, PatternCategoriesWinAndOthersStayUncategorized) {
  EXPECT_EQ(detect_instr_category("SYNCS.ARRIVE.TRANS64 RZ, [UR6], R0 ;"), InstrCategory::SYNC);
  EXPECT_EQ(detect_instr_category("DEPBAR.LE SB0, 0x0 ;"), InstrCategory::SYNC);
  EXPECT_EQ(detect_instr_category("BAR.RED.POPC.DEFER_BLOCKING 0x0, P0 ;"), InstrCategory::SYNC);
  EXPECT_EQ(detect_instr_category("UTCHMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR12], idesc[UR13], UPT ;"),
            InstrCategory::MMA);
  EXPECT_EQ(detect_instr_category("LDL R2, [R1] ;"), InstrCategory::NONE);
  EXPECT_EQ(detect_instr_category("LDC R1, c[0x0][0x28] ;"), InstrCategory::NONE);
  EXPECT_EQ(detect_instr_category("IMAD.MOV.U32 R1, RZ, RZ, R0 ;"), InstrCategory::NONE);
}

TEST(InstrCategory, ParseRaceProfileAndTokens) {
  const std::unordered_set<InstrCategory> race = {
      InstrCategory::MMA,   InstrCategory::TMA,  InstrCategory::SYNC,  InstrCategory::MEM,
      InstrCategory::ASYNC, InstrCategory::CTRL, InstrCategory::FENCE,
  };
  EXPECT_EQ(parse_instr_categories("race"), race);
  // A whole-token match: "async" does not also select "sync".
  EXPECT_EQ(parse_instr_categories("async"), std::unordered_set<InstrCategory>{InstrCategory::ASYNC});
  EXPECT_EQ(parse_instr_categories(" MMA, tma"),
            (std::unordered_set<InstrCategory>{InstrCategory::MMA, InstrCategory::TMA}));

  std::vector<std::string> invalid;
  EXPECT_EQ(parse_instr_categories("bogus,sync", &invalid), std::unordered_set<InstrCategory>{InstrCategory::SYNC});
  EXPECT_EQ(invalid, std::vector<std::string>{"bogus"});
}

// --instr-categories narrows the address and value records too, so the race
// profile must keep every instruction whose memory a race analysis reads, and
// a fence-only filter must keep no plain load or store.
TEST(InstrCategory, RaceProfileKeepsEveryAddressCarryingInstruction) {
  const auto race = parse_instr_categories("race");
  const char* instructions[] = {
      "LDS.U8 R0, [R1] ;",
      "STS.U16 [R3], R0 ;",
      "@!P1 LDG.E R3, desc[UR4][R2.64] ;",
      "STG.E desc[UR4][R2.64], R5 ;",
      "LD.E R2, desc[UR4][R2.64] ;",
      "ST.E.STRONG.GPU desc[UR4][R2.64], R5 ;",
      "LDSM.16.M88.4 R4, [R2] ;",
      "STSM.16.M88.4 [R2], R4 ;",
      "ATOMG.E.ADD.STRONG.GPU PT, R0, desc[UR4][R2.64], R5 ;",
      "ATOMS.ADD RZ, [R2], R5 ;",
      "RED.E.ADD.STRONG.GPU desc[UR4][R2.64], R5 ;",
      "REDG.E.ADD.STRONG.GPU desc[UR4][R2.64], R5 ;",
      "LDGSTS.E [R5], desc[UR4][R2.64] ;",
      "STAS [R2.64], R5 ;",
      "LDTM.x16 R4, tmem[UR8] ;",
      "STTM.x16 tmem[UR8], R4 ;",
      "SULD.P.2D.32.TRAP R4, [R2], UR4 ;",
      "UBLKCP.S.G [UR8], [UR4], UR6 ;",
      "UBLKRED.G.S.ADD.S32 [UR4], [UR8], UR6 ;",
      "UTMALDG.2D [UR8], [UR4] ;",
      "UTMASTG.2D [UR4], [UR8] ;",
      "SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR8], RZ ;",
      "ARRIVES.LDGSTSBAR.64.ARVCNT [UR8] ;",
      "CCTL.IVALL ;",
  };
  for (const auto* instruction : instructions) {
    EXPECT_EQ(race.count(detect_instr_category(instruction)), 1u) << instruction;
  }
}

TEST(InstrCategory, FenceFilterKeepsNoPlainLoadOrStore) {
  const auto fence = parse_instr_categories("fence");
  for (const auto* instruction : {"LDG.E R3, desc[UR4][R2.64] ;", "STG.E desc[UR4][R2.64], R5 ;", "LDS R0, [R1] ;"}) {
    EXPECT_EQ(fence.count(detect_instr_category(instruction)), 0u) << instruction;
  }
  EXPECT_EQ(fence.count(detect_instr_category("MEMBAR.SC.GPU ;")), 1u);
}

TEST(InstrCategory, FilterNamesInEnumOrder) {
  const std::vector<std::string> expected = {"mma", "sync", "fence"};
  EXPECT_EQ(instr_category_filter_names({InstrCategory::FENCE, InstrCategory::SYNC, InstrCategory::MMA}), expected);
}

}  // namespace
