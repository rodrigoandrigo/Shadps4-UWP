// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <bit>
#include <cstdint>

namespace D3D12::PackedImageCapabilities {

enum class Usage : std::uint8_t {
    Texture2D,
    Texture3D,
    ShaderSample,
    ShaderSampleComparison,
    ShaderLoad,
    ShaderGather,
    ShaderGatherComparison,
    RenderTarget,
    BlendableRenderTarget,
    TypedUav,
    MultisampleLoad,
    MultisampleTransfer,
    MultisampleUpload,
    MultisampleRenderTarget,
    MultisampleResolve,
};

struct A2SintRenderTargetUse {
    bool format_is_a2_sint{};
    bool texture_2d{};
    std::uint32_t samples{1};
    bool blending_enabled{};
    bool logic_op_enabled{};
    bool logic_op_codec_available{};
    bool depth_enabled{};
    bool unordered_access{};
    bool alpha_to_coverage_enabled{};
};

constexpr bool CanUseA2SintRenderTarget(const A2SintRenderTargetUse &use) noexcept {
    return use.format_is_a2_sint && use.texture_2d && use.samples && use.samples <= 16 &&
           std::has_single_bit(use.samples) && !use.blending_enabled &&
           (!use.logic_op_enabled || (use.samples == 1 && use.logic_op_codec_available)) &&
           !use.depth_enabled && !use.unordered_access && !use.alpha_to_coverage_enabled;
}

struct A2SnormLogicOpUse {
    bool format_is_a2_snorm{};
    bool texture_2d{};
    std::uint32_t samples{1};
    bool render_target_enabled{};
    bool logic_op_enabled{};
    bool logic_op_codec_available{};
    bool blending_enabled{};
    bool depth_enabled{};
    bool unordered_access{};
    bool alpha_to_coverage_enabled{};
};

constexpr bool CanUseA2SnormLogicOp(const A2SnormLogicOpUse &use) noexcept {
    return use.format_is_a2_snorm && use.texture_2d && use.samples && use.samples <= 16 &&
           std::has_single_bit(use.samples) && use.render_target_enabled && use.logic_op_enabled &&
           use.logic_op_codec_available && !use.blending_enabled && !use.depth_enabled &&
           !use.unordered_access && !use.alpha_to_coverage_enabled;
}

struct A2SnormRenderTargetUse {
    bool format_is_a2_snorm{};
    bool texture_2d{};
    std::uint32_t samples{1};
    bool render_target_enabled{};
    bool codec_available{};
    bool blending_enabled{};
    bool logic_op_enabled{};
    bool depth_enabled{};
    bool native_depth_stencil_path{};
    bool depth_bounds_enabled{};
    bool depth_bounds_supported{};
    bool unordered_access{};
    bool alpha_to_coverage_enabled{};
    bool has_color_writes{};
};

constexpr bool CanUseA2SnormRenderTarget(const A2SnormRenderTargetUse &use) noexcept {
    return use.format_is_a2_snorm && use.texture_2d && use.samples && use.samples <= 16 &&
           std::has_single_bit(use.samples) && use.render_target_enabled && use.codec_available &&
           !use.blending_enabled && !use.logic_op_enabled &&
           (!use.depth_enabled || use.native_depth_stencil_path) &&
           (!use.depth_bounds_enabled ||
            (use.native_depth_stencil_path && use.depth_bounds_supported)) &&
           !use.unordered_access && !use.alpha_to_coverage_enabled && use.has_color_writes;
}

constexpr std::uint32_t EffectiveColorTargetSlot(bool independent_blend,
                                                 std::uint32_t guest_slot) noexcept {
    return independent_blend ? guest_slot : 0;
}

struct A2SnormMrtUse {
    std::uint32_t color_count{};
    std::uint32_t active_slots{};
    std::uint32_t packed_slots{};
    std::uint32_t samples{1};
    bool packed_targets_valid{};
    bool all_targets_sample_count_matches{};
    bool all_targets_disable_blend{};
    bool all_targets_disable_logic_op{};
    bool no_target_aliases{};
    bool depth_enabled{};
    bool native_depth_stencil_path{};
    bool depth_bounds_enabled{};
    bool depth_bounds_supported{};
    bool unordered_access{};
    bool alpha_to_coverage_enabled{};
    bool supported_draw_path{};
};

constexpr bool CanUseA2SnormMrt(const A2SnormMrtUse &use) noexcept {
    if (!use.color_count || use.color_count > 8 || !use.samples || use.samples > 16 ||
        !std::has_single_bit(use.samples) || !use.packed_slots || (use.active_slots & ~0xffu) ||
        (use.packed_slots & ~use.active_slots))
        return false;
    const auto expected_slots = (1u << use.color_count) - 1;
    return use.active_slots == expected_slots &&
           static_cast<std::uint32_t>(std::popcount(use.active_slots)) == use.color_count &&
           use.packed_targets_valid && use.all_targets_sample_count_matches &&
           use.all_targets_disable_blend && use.all_targets_disable_logic_op &&
           use.no_target_aliases && (!use.depth_enabled || use.native_depth_stencil_path) &&
           (!use.depth_bounds_enabled ||
            (use.native_depth_stencil_path && use.depth_bounds_supported)) &&
           !use.unordered_access && !use.alpha_to_coverage_enabled && use.supported_draw_path;
}

constexpr std::array<std::uint8_t, 8>
A2SnormMrtWriteMasks(std::uint32_t active_slots, std::uint32_t packed_slots,
                     const std::array<std::uint8_t, 8> &guest_masks) noexcept {
    std::array<std::uint8_t, 8> native_masks{};
    for (std::uint32_t slot = 0; slot < native_masks.size(); ++slot) {
        if (!(active_slots & (1u << slot)))
            continue;
        native_masks[slot] =
            packed_slots & (1u << slot) ? (guest_masks[slot] ? 0x0f : 0) : guest_masks[slot] & 0x0f;
    }
    return native_masks;
}

struct DeviceSupport {
    bool texture_2d{};
    bool texture_3d{};
    bool shader_sample{};
    bool shader_sample_comparison{};
    bool shader_load{};
    bool shader_gather{};
    bool shader_gather_comparison{};
    bool render_target{};
    bool blendable{};
    bool typed_uav_view{};
    bool typed_uav_load{};
    bool typed_uav_store{};
    bool multisample_load{};
    bool multisample_render_target{};
    bool multisample_resolve{};
    bool sample_count_supported{};
};

constexpr bool Supports(const DeviceSupport &support, Usage usage) noexcept {
    switch (usage) {
    case Usage::Texture2D:
        return support.texture_2d;
    case Usage::Texture3D:
        return support.texture_3d;
    case Usage::ShaderSample:
        return support.shader_sample;
    case Usage::ShaderSampleComparison:
        return support.shader_sample_comparison;
    case Usage::ShaderLoad:
        return support.shader_load;
    case Usage::ShaderGather:
        return support.shader_gather;
    case Usage::ShaderGatherComparison:
        return support.shader_gather_comparison;
    case Usage::RenderTarget:
        return support.render_target;
    case Usage::BlendableRenderTarget:
        return support.render_target && support.blendable;
    case Usage::TypedUav:
        return support.typed_uav_view && support.typed_uav_load && support.typed_uav_store;
    case Usage::MultisampleLoad:
        return support.multisample_load;
    case Usage::MultisampleTransfer:
        return support.texture_2d && support.shader_load && support.render_target &&
               support.multisample_load && support.sample_count_supported;
    case Usage::MultisampleUpload:
        return support.texture_2d && support.shader_load && support.render_target &&
               support.multisample_load && support.multisample_render_target &&
               support.sample_count_supported;
    case Usage::MultisampleRenderTarget:
        return support.texture_2d && support.render_target && support.multisample_render_target &&
               support.sample_count_supported;
    case Usage::MultisampleResolve:
        return support.texture_2d && support.sample_count_supported && support.multisample_resolve;
    }
    return false;
}

struct A2SintMultisampleResolveUse {
    bool format_is_a2_sint{};
    bool has_fmask{};
    std::uint32_t samples{1};
    DeviceSupport signed_view{};
    DeviceSupport transfer_view{};
};

struct A2SnormMultisampleReadUse {
    bool format_is_a2_snorm{};
    bool texture_2d{};
    std::uint32_t samples{1};
    bool shader_resource_enabled{};
    bool volume{};
    bool render_target{};
    bool depth{};
    bool unordered_access{};
    bool logic_op{};
    DeviceSupport image_view{};
    DeviceSupport transfer_view{};
};

constexpr bool CanUseA2SnormMultisampleRead(const A2SnormMultisampleReadUse &use) noexcept {
    return use.format_is_a2_snorm && use.texture_2d && use.shader_resource_enabled && !use.volume &&
           !use.render_target && !use.depth && !use.unordered_access && !use.logic_op &&
           use.samples > 1 && use.samples <= 16 && std::has_single_bit(use.samples) &&
           Supports(use.image_view, Usage::Texture2D) &&
           Supports(use.image_view, Usage::ShaderLoad) &&
           Supports(use.image_view, Usage::MultisampleLoad) &&
           use.image_view.sample_count_supported &&
           Supports(use.transfer_view, Usage::MultisampleUpload);
}

constexpr bool CanUseA2SintMultisampleResolve(const A2SintMultisampleResolveUse &use) noexcept {
    return use.format_is_a2_sint && !use.has_fmask && use.samples > 1 && use.samples <= 16 &&
           std::has_single_bit(use.samples) &&
           Supports(use.signed_view, Usage::MultisampleRenderTarget) &&
           Supports(use.transfer_view, Usage::MultisampleTransfer);
}

constexpr std::uint32_t A2SintSampleZeroPlaneSubresource(std::uint32_t layer,
                                                         std::uint32_t samples) noexcept {
    return layer * samples;
}

constexpr bool CanUseA2SintMultisampleRenderTarget(const DeviceSupport &render_target,
                                                   const DeviceSupport &transfer) noexcept {
    return Supports(render_target, Usage::MultisampleRenderTarget) &&
           Supports(transfer, Usage::MultisampleUpload);
}

constexpr bool CanUseA2SnormMultisampleRenderTarget(std::uint32_t samples,
                                                    const DeviceSupport &render_target,
                                                    const DeviceSupport &transfer) noexcept {
    return samples > 1 && samples <= 16 && std::has_single_bit(samples) &&
           Supports(render_target, Usage::MultisampleRenderTarget) &&
           Supports(transfer, Usage::MultisampleUpload);
}

} // namespace D3D12::PackedImageCapabilities
