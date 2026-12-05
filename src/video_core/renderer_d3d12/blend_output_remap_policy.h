#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace D3D12::BlendOutputRemapPolicy {

[[nodiscard]] inline constexpr bool
CanReplayWithDepthStencil(bool has_dsv, bool depth_test_enabled, bool depth_write_enabled,
                          bool stencil_test_enabled, bool stencil_write_enabled, bool clear_depth,
                          bool clear_stencil) noexcept {
    if (clear_depth || clear_stencil)
        return false;
    if (!has_dsv)
        return !depth_test_enabled && !stencil_test_enabled;
    return (!depth_test_enabled || !depth_write_enabled) &&
           (!stencil_test_enabled || !stencil_write_enabled);
}

[[nodiscard]] inline constexpr bool
CanReplayWithSampleState(std::uint32_t samples, bool alpha_to_coverage, bool sample_shading,
                         std::uint32_t sample_iterations) noexcept {
    const bool supported_sample_count =
        samples == 1 || samples == 2 || samples == 4 || samples == 8 || samples == 16;
    return supported_sample_count && !alpha_to_coverage && !sample_shading &&
           (sample_iterations == 0 || sample_iterations == 1);
}

struct ActiveTarget {
    std::uint32_t guest_slot{};
    std::uint32_t format{};
    std::uint8_t write_mask{};
    bool blendable{};
    bool blend_enabled{true};
    bool direct_integer_format{};
};

struct ShaderOutput {
    std::uint32_t guest_slot{};
    std::uint8_t component_mask{};
    bool integer{};
    bool signed_integer{};
};

struct Plan {
    bool supported{};
    std::uint32_t guest_slot{};
    std::uint32_t native_slot{};
    std::uint32_t format{};
    std::uint8_t write_mask{};
};

struct MultipleTargetPlan {
    bool supported{};
    std::array<Plan, 8> passes{};
    std::size_t count{};
};

[[nodiscard]] inline constexpr bool SupportsDualSourceBlendOperations(
    std::uint32_t color_operation, std::uint32_t alpha_operation, std::uint32_t add,
    std::uint32_t subtract, std::uint32_t reverse_subtract) noexcept {
    const auto supported = [&](std::uint32_t operation) {
        return operation == add || operation == subtract || operation == reverse_subtract;
    };
    return supported(color_operation) && supported(alpha_operation);
}

// D3D12 dual-source blending consumes SV_Target0/SV_Target1 for one physical
// RTV at slot zero. Preserve the guest resource, format, and channel mask while
// compacting only a single, fully reflected floating-point guest output.
[[nodiscard]] inline Plan TryPlanSingleTargetToSlotZero(std::span<const ActiveTarget> targets,
                                                        std::span<const ShaderOutput> outputs,
                                                        bool guest_dual_source_factors) noexcept {
    if (targets.size() != 1 || guest_dual_source_factors)
        return {};

    const auto& target = targets.front();
    if (target.guest_slot >= 8 || !target.format || !target.write_mask || !target.blendable ||
        !target.blend_enabled || (target.write_mask & ~std::uint8_t{0x0f}))
        return {};

    const ShaderOutput* matching_output{};
    for (const auto& output : outputs) {
        if (output.guest_slot != target.guest_slot)
            continue;
        if (matching_output)
            return {};
        matching_output = &output;
    }
    if (!matching_output || matching_output->integer || matching_output->component_mask != 0x0f)
        return {};

    return {.supported = true,
            .guest_slot = target.guest_slot,
            .native_slot = 0,
            .format = target.format,
            .write_mask = target.write_mask};
}

[[nodiscard]] inline MultipleTargetPlan TryPlanMultipleTargetsToSlotZero(
    std::span<const ActiveTarget> targets, std::span<const ShaderOutput> outputs,
    bool guest_dual_source_factors, std::uint32_t uint_format, std::uint32_t sint_format) noexcept {
    if (targets.size() < 2 || targets.size() > 8 || guest_dual_source_factors)
        return {};

    MultipleTargetPlan plan{};
    std::array<bool, 8> seen_slots{};
    for (const auto &target : targets) {
        if (target.guest_slot >= seen_slots.size() || seen_slots[target.guest_slot] ||
            !target.format || !target.write_mask || (target.blend_enabled && !target.blendable) ||
            (target.write_mask & ~std::uint8_t{0x0f}))
            return {};
        seen_slots[target.guest_slot] = true;

        const ShaderOutput *matching_output{};
        for (const auto &output : outputs) {
            if (output.guest_slot != target.guest_slot)
                continue;
            if (matching_output)
                return {};
            matching_output = &output;
        }
        if (!matching_output || matching_output->component_mask != 0x0f)
            return {};
        if (matching_output->integer &&
            (!target.direct_integer_format || target.blend_enabled ||
             (target.format == uint_format && matching_output->signed_integer) ||
             (target.format == sint_format && !matching_output->signed_integer) ||
             (target.format != uint_format && target.format != sint_format)))
            return {};

        plan.passes[plan.count++] = {.supported = true,
                                     .guest_slot = target.guest_slot,
                                     .native_slot = 0,
                                     .format = target.format,
                                     .write_mask = target.write_mask};
    }
    plan.supported = true;
    return plan;
}

} // namespace D3D12::BlendOutputRemapPolicy
