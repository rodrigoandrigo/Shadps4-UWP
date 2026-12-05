// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include "video_core/renderer_d3d12/expanded_srgb_image_format.h"
#include <bit>
#include <cstdint>
namespace D3D12::ExpandedSrgbImagePolicy {
struct DeviceSupport {
    bool texture_2d{};
    bool shader_sample{};
    bool shader_load{};
    bool render_target{};
    bool multisample_load{};
    bool multisample_render_target{};
    bool sample_count_supported{};
};
struct MultisampleUse {
    ExpandedSrgbImageFormat::Format format{};
    std::uint32_t guest_bits{};
    std::uint32_t samples{1};
    std::uint32_t mip_levels{1};
    bool image_2d{};
    bool volume{};
    bool logic_op{};
    bool unordered_access{};
    DeviceSupport guest_view{};
    DeviceSupport transfer_view{};
};
constexpr bool SupportsMultisample(const MultisampleUse &use) noexcept {
    const auto expected_bits = ExpandedSrgbImageFormat::GuestBytes(use.format) * 8;
    const auto samples_valid =
        use.samples > 1 && use.samples <= 16 && std::has_single_bit(use.samples);
    const auto &guest = use.guest_view;
    const auto &transfer = use.transfer_view;
    return use.guest_bits == expected_bits && use.mip_levels == 1 && use.image_2d && !use.volume &&
           !use.logic_op && !use.unordered_access && samples_valid && guest.texture_2d &&
           guest.shader_sample && guest.render_target && guest.multisample_load &&
           guest.multisample_render_target && guest.sample_count_supported && transfer.texture_2d &&
           transfer.shader_load && transfer.render_target && transfer.multisample_load &&
           transfer.multisample_render_target && transfer.sample_count_supported;
}
struct SrgbResolveUse {
    ExpandedSrgbImageFormat::Format format{};
    std::uint32_t guest_bits{};
    std::uint32_t samples{1};
    std::uint32_t mip_levels{1};
    bool image_2d{};
    bool volume{};
    bool has_fmask{};
    bool source_srv_enabled{};
    bool destination_rtv_enabled{};
    DeviceSupport source_view{};
    DeviceSupport destination_view{};
};
constexpr bool SupportsResolveForMode(const SrgbResolveUse &use, bool require_fmask) noexcept {
    const bool supported_format = use.format == ExpandedSrgbImageFormat::Format::R8 ||
                                  use.format == ExpandedSrgbImageFormat::Format::R8G8;
    const auto expected_bits = ExpandedSrgbImageFormat::GuestBytes(use.format) * 8;
    const auto samples_valid =
        use.samples > 1 && use.samples <= 16 && std::has_single_bit(use.samples);
    const auto &source = use.source_view;
    const auto &destination = use.destination_view;
    return supported_format && use.guest_bits == expected_bits && use.mip_levels == 1 &&
           use.image_2d && !use.volume && use.has_fmask == require_fmask &&
           use.source_srv_enabled && use.destination_rtv_enabled && samples_valid &&
           source.texture_2d && source.shader_load && source.render_target &&
           source.multisample_load && source.multisample_render_target &&
           source.sample_count_supported && destination.texture_2d && destination.render_target;
}
constexpr bool SupportsResolve(const SrgbResolveUse &use) noexcept {
    return SupportsResolveForMode(use, false);
}
constexpr bool SupportsFmaskResolve(const SrgbResolveUse &use) noexcept {
    return SupportsResolveForMode(use, true);
}
} // namespace D3D12::ExpandedSrgbImagePolicy
