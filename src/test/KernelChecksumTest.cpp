/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "kernel_checksum.h"

namespace {

using cutracer::kernel_checksum;
using cutracer::KernelChecksumInstruction;

KernelChecksumInstruction instr(const std::string& sass, uint64_t offset) {
  return KernelChecksumInstruction{sass, offset};
}

// The checksum CUTracer used before relocated operands were canonicalized:
// FNV-1a over the kernel name, each raw SASS string, and each offset.
std::string historical_checksum(const std::string& kernel_name,
                                const std::vector<KernelChecksumInstruction>& instructions) {
  const uint64_t kFnvOffset = 14695981039346656037ULL;
  const uint64_t kFnvPrime = 1099511628211ULL;
  uint64_t hash = kFnvOffset;
  for (char c : kernel_name) {
    hash ^= static_cast<uint64_t>(c);
    hash *= kFnvPrime;
  }
  for (const KernelChecksumInstruction& instruction : instructions) {
    for (char c : instruction.sass) {
      hash ^= static_cast<uint64_t>(c);
      hash *= kFnvPrime;
    }
    hash ^= instruction.offset;
    hash *= kFnvPrime;
  }
  std::ostringstream oss;
  oss << std::hex << std::nouppercase << hash;
  return oss.str();
}

// The combine kernel's guardrail call sites, as loaded at two different
// module addresses. The second pair has an unrelated instruction scheduled
// between its halves.
std::vector<KernelChecksumInstruction> relocated_kernel(const char* lo1, const char* hi, const char* call1,
                                                        const char* lo2, const char* call2) {
  return {
      instr("BRA 0xf80 ;", 0),
      instr((std::string("MOV R20, ") + lo1 + " ;").c_str(), 16),
      instr((std::string("MOV R21, ") + hi + " ;").c_str(), 32),
      instr("STS [UR40+0x2e7c0], R0 ;", 48),
      instr((std::string("CALL.ABS.NOINC ") + call1 + " ;").c_str(), 64),
      instr((std::string("MOV R20, ") + lo2 + " ;").c_str(), 80),
      instr("SHF.L.U32 R3, R3, R0, RZ ;", 96),
      instr((std::string("MOV R21, ") + hi + " ;").c_str(), 112),
      instr((std::string("CALL.ABS.NOINC ") + call2 + " ;").c_str(), 128),
  };
}

TEST(KernelChecksum, MatchesHistoricalChecksumWithoutRelocatedOperands) {
  const std::vector<KernelChecksumInstruction> instructions = {
      instr("BRA 0xf80 ;", 0),
      instr("MOV R20, 0x20 ;", 16),
      instr("IMAD.MOV.U32 R26, RZ, RZ, -R25 ;", 32),
      instr("LDGSTS.E.BYPASS.128 [R110+0x1000], desc[UR22][R10.64+0x40], P0 ;", 48),
  };
  EXPECT_EQ(kernel_checksum("some_kernel", instructions), historical_checksum("some_kernel", instructions));
}

TEST(KernelChecksum, StableAcrossModuleLoadAddresses) {
  const std::vector<KernelChecksumInstruction> first_load =
      relocated_kernel("0xbfc93e80", "0xfff7", "0xfff71dbff600", "0xbfc9c2a0", "0xfff71afff600");
  const std::vector<KernelChecksumInstruction> second_load =
      relocated_kernel("0xffc93e80", "0xfff9", "0xfff95dbff600", "0xffc9c2a0", "0xfff9591ff600");
  EXPECT_EQ(kernel_checksum("combine_kernel", first_load), kernel_checksum("combine_kernel", second_load));
}

TEST(KernelChecksum, StableAcrossX86StyleLoadAddresses) {
  const std::vector<KernelChecksumInstruction> first_load = {
      instr("CALL.ABS.NOINC 0x7f77a102b800 ;", 0),
  };
  const std::vector<KernelChecksumInstruction> second_load = {
      instr("CALL.ABS.NOINC 0x7f12c402b800 ;", 0),
  };
  EXPECT_EQ(kernel_checksum("some_kernel", first_load), kernel_checksum("some_kernel", second_load));
}

TEST(KernelChecksum, DistinctCallTargetsStayDistinct) {
  const std::vector<KernelChecksumInstruction> two_targets = {
      instr("CALL.ABS.NOINC 0xfff71dbff600 ;", 0),
      instr("CALL.ABS.NOINC 0xfff7191ff600 ;", 16),
  };
  const std::vector<KernelChecksumInstruction> one_target_twice = {
      instr("CALL.ABS.NOINC 0xfff71dbff600 ;", 0),
      instr("CALL.ABS.NOINC 0xfff71dbff600 ;", 16),
  };
  // The second stream calls the same target twice; canonicalization must
  // not merge the two call sites.
  EXPECT_NE(kernel_checksum("some_kernel", two_targets), kernel_checksum("some_kernel", one_target_twice));
}

TEST(KernelChecksum, DifferentSassStillDiffers) {
  const std::vector<KernelChecksumInstruction> base = {
      instr("MOV R20, 0x20 ;", 0),
      instr("BRA 0xf80 ;", 16),
  };
  const std::vector<KernelChecksumInstruction> changed_immediate = {
      instr("MOV R20, 0x21 ;", 0),
      instr("BRA 0xf80 ;", 16),
  };
  const std::vector<KernelChecksumInstruction> changed_branch = {
      instr("MOV R20, 0x20 ;", 0),
      instr("BRA 0xf90 ;", 16),
  };
  EXPECT_NE(kernel_checksum("some_kernel", base), kernel_checksum("some_kernel", changed_immediate));
  EXPECT_NE(kernel_checksum("some_kernel", base), kernel_checksum("some_kernel", changed_branch));
}

TEST(KernelChecksum, DataConstantMovPairIsNotCanonicalized) {
  const std::vector<KernelChecksumInstruction> base = {
      instr("MOV R20, 0x0 ;", 0),
      instr("MOV R21, 0x3ff00000 ;", 16),
  };
  const std::vector<KernelChecksumInstruction> changed = {
      instr("MOV R20, 0x1 ;", 0),
      instr("MOV R21, 0x3ff00000 ;", 16),
  };
  EXPECT_NE(kernel_checksum("some_kernel", base), kernel_checksum("some_kernel", changed));
}

}  // namespace
