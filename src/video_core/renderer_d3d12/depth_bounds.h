// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace D3D12::RasterizerLogic {

// Check endpoints independently: a viewport can map near to a higher
// depth than far. This is unrelated to the order of the depth-bounds test.
[[nodiscard]] constexpr bool AreDepthEndpointsWithinZeroToOne(float near_depth,
                                                              float far_depth) noexcept {
    return near_depth >= 0.0f && near_depth <= 1.0f && far_depth >= 0.0f && far_depth <= 1.0f;
}

inline constexpr unsigned InvertViewportDepth = 8u;

struct DepthBoundsRange {
    float min;
    float max;
};

[[nodiscard]] inline std::optional<DepthBoundsRange> NativeDepthBounds(float min, float max,
                                                                       bool unorm) noexcept {
    if (!std::isfinite(min) || !std::isfinite(max))
        return {};
    // An inverted interval always fails. A disjoint interval also always
    // fails for UNORM; do not clamp it into a depth-zero or depth-one match.
    if (min > max || (unorm && (max < 0.0f || min > 1.0f)))
        return DepthBoundsRange{1.0f, 0.0f};
    if (unorm)
        return DepthBoundsRange{std::max(0.0f, min), std::min(1.0f, max)};
    // Implementations may clamp arbitrary bounds to [0,1]. Avoid a silent
    // change to comparisons against stored floating-point depth outside it.
    if (!AreDepthEndpointsWithinZeroToOne(min, max))
        return {};
    return DepthBoundsRange{min, max};
}

[[nodiscard]] inline bool RequiresUnrestrictedViewportDepthRange(float min_depth,
                                                                 float max_depth) noexcept {
    return std::isfinite(min_depth) && std::isfinite(max_depth) &&
           (min_depth < 0.0f || min_depth > 1.0f || max_depth < 0.0f || max_depth > 1.0f);
}

[[nodiscard]] inline bool IsDepthRangeIntersectingZeroToOne(float min_depth,
                                                            float max_depth) noexcept {
    if (!std::isfinite(min_depth) || !std::isfinite(max_depth))
        return false;
    const float lower_depth = std::min(min_depth, max_depth);
    const float upper_depth = std::max(min_depth, max_depth);
    return lower_depth <= 1.0f && upper_depth >= 0.0f;
}

struct ViewportDepthRange {
    float min_depth;
    float max_depth;
};

[[nodiscard]] constexpr ViewportDepthRange
ClampViewportDepthRangeToZeroToOne(float min_depth, float max_depth) noexcept {
    return {std::clamp(min_depth, 0.0f, 1.0f), std::clamp(max_depth, 0.0f, 1.0f)};
}

// Depth bounds is an output-merger test over stored depth. Its enable state is
// independent of whether the guest also enables depth comparison or stencil.
[[nodiscard]] constexpr bool ShouldEnableDepthBoundsTest(bool depth_attachment_valid,
                                                         bool guest_enabled) noexcept {
    return depth_attachment_valid && guest_enabled;
}

} // namespace D3D12::RasterizerLogic
