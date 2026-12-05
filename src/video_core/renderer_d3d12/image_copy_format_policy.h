// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

namespace D3D12::ImageCopyFormatPolicy {
enum class FormatFamily {
    None,
    R8,
    R8G8,
    R8G8B8A8,
    B8G8R8A8,
    R10G10B10A2,
    R16,
    R5G6B5,
    R16G16,
    R16G16B16A16,
    R32,
    B10G11R11,
    E5B9G9R9,
    R32G32,
    R32G32B32,
    R32G32B32A32,
    BC1,
    BC2,
    BC3,
    BC4,
    BC5,
    BC6H,
    BC7,
};

[[nodiscard]] constexpr bool AllowsSameFamilyCopy(bool single_sample, bool formats_differ,
                                                  FormatFamily source,
                                                  FormatFamily destination) noexcept {
    return single_sample && formats_differ && source != FormatFamily::None && source == destination;
}

[[nodiscard]] constexpr unsigned SizeCompatibleTexelBytes(FormatFamily source,
                                                          FormatFamily destination) noexcept {
    const bool source_packed32 =
        source == FormatFamily::B10G11R11 || source == FormatFamily::E5B9G9R9;
    const bool destination_packed32 =
        destination == FormatFamily::B10G11R11 || destination == FormatFamily::E5B9G9R9;
    if (source_packed32 && destination_packed32 && source != destination)
        return 4;
    if ((source == FormatFamily::R32 && destination_packed32) ||
        (source_packed32 && destination == FormatFamily::R32))
        return 4;
    if ((source == FormatFamily::R32 && destination == FormatFamily::R16G16) ||
        (source == FormatFamily::R16G16 && destination == FormatFamily::R32))
        return 4;
    const bool source_16bit_no_alpha = source == FormatFamily::R16 ||
                                       source == FormatFamily::R8G8 ||
                                       source == FormatFamily::R5G6B5;
    const bool destination_16bit_no_alpha = destination == FormatFamily::R16 ||
                                            destination == FormatFamily::R8G8 ||
                                            destination == FormatFamily::R5G6B5;
    if (source != destination && source_16bit_no_alpha && destination_16bit_no_alpha)
        return 2;
    const bool source_alpha32 = source == FormatFamily::R8G8B8A8 ||
                                source == FormatFamily::B8G8R8A8 ||
                                source == FormatFamily::R10G10B10A2;
    const bool destination_alpha32 = destination == FormatFamily::R8G8B8A8 ||
                                     destination == FormatFamily::B8G8R8A8 ||
                                     destination == FormatFamily::R10G10B10A2;
    if (source != destination && source_alpha32 && destination_alpha32)
        return 4;
    return 0;
}

[[nodiscard]] constexpr bool AllowsSizeCompatibleBufferCopy(bool single_sample, bool same_extent,
                                                            bool formats_differ,
                                                            FormatFamily source,
                                                            FormatFamily destination) noexcept {
    return single_sample && same_extent && formats_differ &&
           SizeCompatibleTexelBytes(source, destination) != 0;
}

[[nodiscard]] constexpr unsigned SizeCompatibleBlockBytes(FormatFamily source,
                                                          FormatFamily destination) noexcept {
    const bool source_alpha =
        source == FormatFamily::BC2 || source == FormatFamily::BC3 || source == FormatFamily::BC7;
    const bool destination_alpha = destination == FormatFamily::BC2 ||
                                   destination == FormatFamily::BC3 ||
                                   destination == FormatFamily::BC7;
    const bool source_opaque = source == FormatFamily::BC5 || source == FormatFamily::BC6H;
    const bool destination_opaque =
        destination == FormatFamily::BC5 || destination == FormatFamily::BC6H;
    return source != destination &&
                   ((source_alpha && destination_alpha) || (source_opaque && destination_opaque))
               ? 16
               : 0;
}

[[nodiscard]] constexpr bool IsBlockFamily(FormatFamily format) noexcept {
    return format == FormatFamily::BC1 || format == FormatFamily::BC2 ||
           format == FormatFamily::BC3 || format == FormatFamily::BC4 ||
           format == FormatFamily::BC5 || format == FormatFamily::BC6H ||
           format == FormatFamily::BC7;
}

[[nodiscard]] constexpr unsigned BlockBytesPerBlock(FormatFamily format) noexcept {
    return format == FormatFamily::BC1 || format == FormatFamily::BC4 ? 8
           : IsBlockFamily(format)                                    ? 16
                                                                      : 0;
}

[[nodiscard]] constexpr unsigned SizeCompatibleBlockTexelBytes(FormatFamily source,
                                                               FormatFamily destination) noexcept {
    const bool bc1_rgba16 =
        (source == FormatFamily::BC1 && destination == FormatFamily::R16G16B16A16) ||
        (destination == FormatFamily::BC1 && source == FormatFamily::R16G16B16A16);
    const bool bc4_rg32 = (source == FormatFamily::BC4 && destination == FormatFamily::R32G32) ||
                          (destination == FormatFamily::BC4 && source == FormatFamily::R32G32);
    const bool bc_alpha_rgba32 =
        ((source == FormatFamily::BC2 || source == FormatFamily::BC3 ||
          source == FormatFamily::BC7) &&
         destination == FormatFamily::R32G32B32A32) ||
        ((destination == FormatFamily::BC2 || destination == FormatFamily::BC3 ||
          destination == FormatFamily::BC7) &&
         source == FormatFamily::R32G32B32A32);
    return bc1_rgba16 || bc4_rg32 ? 8 : bc_alpha_rgba32 ? 16 : 0;
}

[[nodiscard]] constexpr bool
AllowsSizeCompatibleBlockTexelCopy(bool single_sample, bool same_block_grid, bool formats_differ,
                                   bool source_is_block, bool destination_is_block,
                                   FormatFamily source, FormatFamily destination) noexcept {
    return single_sample && same_block_grid && formats_differ &&
           source_is_block != destination_is_block &&
           SizeCompatibleBlockTexelBytes(source, destination) != 0;
}

[[nodiscard]] constexpr bool AllowsPartialBlockCopy(bool single_sample, bool valid_region,
                                                    bool source_is_block, bool destination_is_block,
                                                    FormatFamily source,
                                                    FormatFamily destination) noexcept {
    const bool same_block_family = source == destination && IsBlockFamily(source);
    return single_sample && valid_region && source_is_block && destination_is_block &&
           (same_block_family || SizeCompatibleBlockBytes(source, destination) != 0);
}

[[nodiscard]] constexpr bool
AllowsPartialSizeCompatibleBufferCopy(bool single_sample, bool valid_region, bool formats_differ,
                                      FormatFamily source, FormatFamily destination) noexcept {
    return single_sample && valid_region && formats_differ &&
           SizeCompatibleTexelBytes(source, destination) != 0;
}

[[nodiscard]] constexpr bool AllowsSizeCompatibleBlockCopy(bool single_sample, bool same_extent,
                                                           bool source_is_block,
                                                           bool destination_is_block,
                                                           FormatFamily source,
                                                           FormatFamily destination) noexcept {
    return single_sample && same_extent && source_is_block && destination_is_block &&
           SizeCompatibleBlockBytes(source, destination) != 0;
}

template <typename Depth>
[[nodiscard]] constexpr bool CanCopyResolveShape(bool same_image_type, bool source_is_volume,
                                                 bool destination_is_volume, Depth source_depth,
                                                 Depth destination_depth) noexcept {
    return same_image_type && source_is_volume == destination_is_volume && source_depth != 0 &&
           destination_depth != 0 && (source_is_volume || source_depth == destination_depth);
}

template <typename Format>
[[nodiscard]] constexpr bool AllowsRgba8UnormSrgbCopy(bool single_sample, Format source,
                                                      Format destination, Format unorm,
                                                      Format srgb) noexcept {
    return single_sample && source != destination &&
           ((source == unorm && destination == srgb) || (source == srgb && destination == unorm));
}

template <typename Format>
[[nodiscard]] constexpr bool AllowsR16UnormSfloatCopy(bool single_sample, Format source,
                                                      Format destination, Format unorm,
                                                      Format sfloat) noexcept {
    return single_sample && source != destination &&
           ((source == unorm && destination == sfloat) ||
            (source == sfloat && destination == unorm));
}
} // namespace D3D12::ImageCopyFormatPolicy
