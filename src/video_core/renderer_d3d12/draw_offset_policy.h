#pragma once

#include "common/types.h"
#include <optional>

namespace D3D12::DrawOffsetPolicy {

struct DirectDrawOffsets {
    u32 vertex{};
    u32 instance{};
};

constexpr DirectDrawOffsets
ResolveDirectDrawOffsets(u32 register_vertex_offset, std::optional<u32> fetch_vertex_offset,
                         std::optional<u32> fetch_instance_offset) noexcept {
    return {
        register_vertex_offset == 0 && fetch_vertex_offset ? *fetch_vertex_offset
                                                           : register_vertex_offset,
        fetch_instance_offset.value_or(0),
    };
}

} // namespace D3D12::DrawOffsetPolicy
