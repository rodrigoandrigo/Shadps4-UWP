// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

namespace D3D12::RasterizerLogic {

// DepthBoundsTest observes the value already stored in the attachment; it does
// not consume the fragment's depth value. A depth comparison that is always
// pass only observes fragment depth when it also writes that value.
[[nodiscard]] constexpr bool DepthTestCanObserveFragmentDepth(bool depth_test_enabled,
                                                              bool comparison_always,
                                                              bool comparison_never,
                                                              bool depth_write_enabled) noexcept {
    return depth_test_enabled && !comparison_never && (!comparison_always || depth_write_enabled);
}

// D3D12 clamps depth at the Output Merger and exposes no switch to disable it.
// A Vulkan draw with depth clamping disabled can therefore diverge when the
// fragment depth may escape the viewport range before depth testing/writing.
[[nodiscard]] constexpr bool
RequiresDepthClampFailClosedGuard(bool guest_clamp_enabled, bool depth_clip_enabled,
                                  bool depth_value_observable, bool fragment_writes_depth,
                                  bool depth_bias_enabled,
                                  bool rasterizer_discard_enabled = false) noexcept {
    return !rasterizer_discard_enabled && !guest_clamp_enabled && depth_value_observable &&
           (!depth_clip_enabled || fragment_writes_depth || depth_bias_enabled);
}

} // namespace D3D12::RasterizerLogic
