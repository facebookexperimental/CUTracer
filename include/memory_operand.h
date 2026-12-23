/*
 * SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: MIT
 */

#pragma once

namespace cutracer {

// NVBit numbers RZ as a register, but it is not the start of a register tuple.
inline constexpr int kZeroRegister = 255;

inline int register_word(int base, int word) {
  return base == kZeroRegister ? kZeroRegister : base + word;
}

}  // namespace cutracer
