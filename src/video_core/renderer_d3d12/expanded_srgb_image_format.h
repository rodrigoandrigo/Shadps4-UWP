// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <cstdint>
namespace D3D12::ExpandedSrgbImageFormat {
enum class Format : std::uint8_t {
    R8,
    R8G8,
};
constexpr std::uint32_t GuestBytes(Format format) noexcept { return format == Format::R8 ? 1 : 2; }
constexpr void ExpandTexel(const std::uint8_t *guest, std::uint8_t *rgba, Format format) noexcept {
    rgba[0] = guest[0];
    rgba[1] = format == Format::R8G8 ? guest[1] : 0;
    rgba[2] = 0;
    rgba[3] = 0xff;
}
constexpr void ContractTexel(const std::uint8_t *rgba, std::uint8_t *guest,
                             Format format) noexcept {
    guest[0] = rgba[0];
    if (format == Format::R8G8)
        guest[1] = rgba[1];
}
} // namespace D3D12::ExpandedSrgbImageFormat
