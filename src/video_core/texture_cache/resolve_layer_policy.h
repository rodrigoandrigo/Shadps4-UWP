#pragma once

#include "common/types.h"

#include <optional>

namespace VideoCore::ResolveLayerPolicy {

constexpr std::optional<u32> SelectCommonLayerCount(u32 source_total, u32 source_base,
                                                    u32 source_count, u32 destination_total,
                                                    u32 destination_base,
                                                    u32 destination_count) noexcept {
    if (!source_total || !destination_total || source_base >= source_total ||
        destination_base >= destination_total)
        return std::nullopt;

    // A zero requested count selects the remaining layers from that base.
    const u32 source_remaining = source_total - source_base;
    const u32 destination_remaining = destination_total - destination_base;
    const u32 source_selected = source_count ? source_count : source_remaining;
    const u32 destination_selected = destination_count ? destination_count : destination_remaining;
    if (source_selected > source_remaining || destination_selected > destination_remaining)
        return std::nullopt;

    return source_selected < destination_selected ? source_selected : destination_selected;
}

} // namespace VideoCore::ResolveLayerPolicy
