// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <cstdint>

namespace D3D12::Rgb96ImageFormat {

enum class NumberKind {
    Float,
    Uint,
    Sint,
};

constexpr std::uint32_t AlphaOneBits(NumberKind kind) noexcept {
    return kind == NumberKind::Float ? 0x3f800000u : 1u;
}

constexpr std::array<std::uint32_t, 4> ExpandToRgba32(const std::array<std::uint32_t, 3> &rgb,
                                                      NumberKind kind) noexcept {
    return {rgb[0], rgb[1], rgb[2], AlphaOneBits(kind)};
}

constexpr std::array<std::uint32_t, 3>
ContractToRgb96(const std::array<std::uint32_t, 4> &rgba) noexcept {
    return {rgba[0], rgba[1], rgba[2]};
}

} // namespace D3D12::Rgb96ImageFormat
