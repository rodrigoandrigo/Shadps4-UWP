// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <bit>
#include <optional>

#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/tile.h"

namespace D3D12 {

struct LinearBcLayout {
    u32 pitch_blocks;
    u32 rows;
    u32 depth_slices;
    u64 subresource_bytes;
};

inline std::optional<LinearBcLayout> DescribeLinearBcMip(const VideoCore::ImageInfo& info,
                                                         u32 mip) {
    const bool volume = info.props.is_volume;
    if (!info.props.is_block || info.props.is_tiled ||
        (volume ? (info.resources.layers != 1 || !info.size.depth || info.size.depth > 2048)
                : info.size.depth != 1) ||
        info.num_samples != 1 || info.array_mode != AmdGpu::ArrayMode::ArrayLinearAligned ||
        info.tile_mode != AmdGpu::TileMode::DisplayLinearAligned ||
        (info.num_bits != 64 && info.num_bits != 128) || !info.resources.layers ||
        mip >= info.resources.levels || mip >= VideoCore::MAX_MIPS || !info.size.width ||
        !info.size.height || info.size.height > 16384 || info.pitch < info.size.width ||
        info.pitch > 16384)
        return {};
    u32 width = std::max(1u, ((info.pitch >> mip) + 3u) / 4u);
    u32 height = std::max(1u, ((info.size.height >> mip) + 3u) / 4u);
    u32 depth = volume ? std::max(1u, info.size.depth >> mip) : 1u;
    if (info.props.is_pow2) {
        width = std::bit_ceil(width);
        height = std::bit_ceil(height);
        depth = std::bit_ceil(depth);
    }
    const auto [pitch_blocks, rows, slice_bytes] =
        VideoCore::ImageSizeLinearAligned(width, height, info.num_bits, 1);
    const u64 subresource_bytes = u64(slice_bytes) * depth;
    const auto& mip_layout = info.mips_layout[mip];
    if (!pitch_blocks || !rows || mip_layout.pitch != std::max(u32(pitch_blocks) * 4, 32u) ||
        mip_layout.height != u32(rows) * 4 || !subresource_bytes ||
        subresource_bytes * info.resources.layers != mip_layout.size ||
        mip_layout.offset % (info.num_bits / 8) ||
        u64(mip_layout.offset) + mip_layout.size > info.guest_size)
        return {};
    return LinearBcLayout{pitch_blocks, rows, depth, subresource_bytes};
}

} // namespace D3D12
