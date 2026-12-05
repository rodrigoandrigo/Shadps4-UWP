// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>

#include "video_core/renderer_d3d12/rgb96_image_format.h"
#include "video_core/texture_cache/cpu_tiling.h"

namespace D3D12::Rgb96GpuTiling {

inline constexpr std::uint32_t GuestTexelBytes = 12;
inline constexpr std::uint32_t HostTexelBytes = 16;

constexpr bool IsFormat(vk::Format format) noexcept {
    switch (format) {
    case vk::Format::eR32G32B32Sfloat:
    case vk::Format::eR32G32B32Uint:
    case vk::Format::eR32G32B32Sint:
        return true;
    default:
        return false;
    }
}

constexpr bool IsFloatFormat(vk::Format format) noexcept {
    return format == vk::Format::eR32G32B32Sfloat;
}

constexpr std::uint32_t AlphaOneBits(vk::Format format) noexcept {
    return Rgb96ImageFormat::AlphaOneBits(IsFloatFormat(format)
                                              ? Rgb96ImageFormat::NumberKind::Float
                                              : Rgb96ImageFormat::NumberKind::Uint);
}

inline bool Supports(const VideoCore::ImageInfo &info) {
    return info.num_bits == 96 && IsFormat(info.pixel_format) &&
           VideoCore::SupportsRgb96Tiling(info);
}

} // namespace D3D12::Rgb96GpuTiling
