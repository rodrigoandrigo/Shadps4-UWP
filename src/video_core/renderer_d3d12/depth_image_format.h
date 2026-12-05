// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstdint>

namespace D3D12::DepthImageFormat {

// D3D12 promotes guest D16_UNORM_S8_UINT to a D32_FLOAT_S8X24 DSV.
// Keep the boundary conversions explicit and independent of host aliasing.
[[nodiscard]] constexpr float D16ToFloat(std::uint16_t depth) noexcept {
    return static_cast<float>(depth) * (1.0f / 65535.0f);
}

// Round to nearest, ties upward, matching the existing D16 readback path.
// NaN is mapped deterministically to zero; finite values and infinities clamp to [0, 1].
[[nodiscard]] constexpr std::uint16_t FloatToD16(float depth) noexcept {
    if (!(depth > 0.0f)) {
        return 0;
    }
    if (depth >= 1.0f) {
        return UINT16_MAX;
    }
    return static_cast<std::uint16_t>(depth * 65535.0f + 0.5f);
}

} // namespace D3D12::DepthImageFormat
