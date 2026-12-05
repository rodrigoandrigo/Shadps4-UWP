#pragma once

#include "common/types.h"

namespace D3D12::ResolveRegionPolicy {

struct Extent2D {
    u32 width{};
    u32 height{};
};

constexpr bool CanCopySourceExtentToDestination(Extent2D source, Extent2D destination) noexcept {
    return source.width != 0 && source.height != 0 && source.width <= destination.width &&
           source.height <= destination.height;
}

constexpr bool CanCopySourceBlockExtentToDestination(Extent2D source, Extent2D destination,
                                                     u32 block_width, u32 block_height) noexcept {
    return block_width != 0 && block_height != 0 &&
           CanCopySourceExtentToDestination(source, destination) &&
           (source.width == destination.width || source.width % block_width == 0) &&
           (source.height == destination.height || source.height % block_height == 0);
}

constexpr bool HasSameBlockGrid(Extent2D block_extent, Extent2D texel_extent, u32 block_width,
                                u32 block_height) noexcept {
    if (block_width == 0 || block_height == 0 || block_extent.width == 0 ||
        block_extent.height == 0 || texel_extent.width == 0 || texel_extent.height == 0)
        return false;
    const u32 block_columns =
        block_extent.width / block_width + (block_extent.width % block_width != 0);
    const u32 block_rows =
        block_extent.height / block_height + (block_extent.height % block_height != 0);
    return block_columns == texel_extent.width && block_rows == texel_extent.height;
}

} // namespace D3D12::ResolveRegionPolicy
