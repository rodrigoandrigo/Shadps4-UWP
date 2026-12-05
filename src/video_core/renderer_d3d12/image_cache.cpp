#include "core/uwp/memory_pressure.h"
#include "video_core/renderer_d3d12/image_cache.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <fmt/format.h>
#include <winrt/base.h>
#include "video_core/amdgpu/resource.h"
#include "video_core/renderer_d3d12/depth_image_format.h"
#include "video_core/renderer_d3d12/expanded_srgb_image_format.h"
#include "video_core/renderer_d3d12/expanded_srgb_image_policy.h"
#include "video_core/renderer_d3d12/format_views.h"
#include "video_core/renderer_d3d12/image_copy_format_policy.h"
#include "video_core/renderer_d3d12/linear_bc_layout.h"
#include "video_core/renderer_d3d12/logic_op_format.h"
#include "video_core/renderer_d3d12/packed_image_capabilities.h"
#include "video_core/renderer_d3d12/packed_image_format.h"
#include "video_core/renderer_d3d12/profile.h"
#include "video_core/renderer_d3d12/resolve_region_policy.h"
#include "video_core/renderer_d3d12/rgb96_image_format.h"
#include "video_core/renderer_d3d12/shader_cache.h"
#include "video_core/renderer_d3d12/storage_image_policy.h"
#include "video_core/texture_cache/cpu_tiling.h"

namespace D3D12 {
namespace {

bool IsColorMicrotileLayout(const VideoCore::ImageInfo& info) {
    using T = AmdGpu::TileMode;
    if (!info.props.is_tiled || info.props.is_depth ||
        info.array_mode != AmdGpu::ArrayMode::Array1DTiledThin1)
        return false;
    if (info.tile_mode == T::Thin1DThin)
        return true;
    // Display ordering is defined by the tiler only for these element widths.
    // Do not infer support for compressed display tiles or the RGB96 carrier.
    return info.tile_mode == T::Display1DThin && !info.props.is_block &&
           !(info.guest_address & 255u) &&
           (info.num_bits == 8 || info.num_bits == 16 || info.num_bits == 32 ||
            info.num_bits == 64 || info.num_bits == 128);
}

bool SupportsColorResolveRegion(ID3D12Device* device) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS2 options{};
    return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &options,
                                                 sizeof(options))) &&
           options.ProgrammableSamplePositionsTier >= D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_1;
}

bool CanResolveColorNatively(ID3D12Device* device, DXGI_FORMAT format,
                             D3D12_FORMAT_SUPPORT1 support, bool partial, bool fmask) {
    // The shader preserves sample zero for integer data and applies the
    // guest sample-to-fragment map when FMASK is present.
    return !fmask && !IsIntegerResolveFormat(format) &&
           (support & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE) &&
           (!partial || SupportsColorResolveRegion(device));
}

bool CanResolveColorWithShader(D3D12_FORMAT_SUPPORT1 support, D3D12_RESOURCE_FLAGS source_flags) {
    constexpr auto required = D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD |
                              D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                              D3D12_FORMAT_SUPPORT1_RENDER_TARGET;
    return (support & required) == required &&
           !(source_flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
}

bool CompatibleImageViews(DXGI_FORMAT resource, DXGI_FORMAT first, DXGI_FORMAT second) {
    return CompatibleTypelessView(resource, first) && CompatibleTypelessView(resource, second);
}

bool MatchesColorDepthAlias(const VideoCore::ImageInfo& a, const VideoCore::ImageInfo& b,
                            DXGI_FORMAT resource_format) {
    if (a.props.is_depth == b.props.is_depth || a.guest_address != b.guest_address ||
        a.guest_size != b.guest_size || a.num_samples != 1 || b.num_samples != 1 ||
        a.type != AmdGpu::ImageType::Color2D || b.type != AmdGpu::ImageType::Color2D ||
        a.size != b.size || a.pitch != b.pitch || a.num_bits != b.num_bits ||
        a.props.is_tiled != b.props.is_tiled || a.props.is_pow2 != b.props.is_pow2 ||
        a.tile_mode != b.tile_mode || a.array_mode != b.array_mode || a.alt_tile != b.alt_tile ||
        a.bank_swizzle != b.bank_swizzle || a.micro_tiled_mips != b.micro_tiled_mips ||
        a.resources.levels != 1 || b.resources.levels != 1 ||
        a.resources.layers != b.resources.layers)
        return false;
    const auto plain = [](const VideoCore::ImageInfo& info) {
        return !info.props.has_stencil && !info.stencil_addr && !info.stencil_size &&
               !info.props.is_block && !info.props.is_volume && info.size.depth == 1 &&
               !info.meta_info.htile_addr && !info.meta_info.cmask_addr &&
               !info.meta_info.fmask_addr;
    };
    if (!plain(a) || !plain(b))
        return false;
    const auto& depth = a.props.is_depth ? a : b;
    const auto& color = a.props.is_depth ? b : a;
    const bool supported = (resource_format == DXGI_FORMAT_R16_TYPELESS && depth.num_bits == 16 &&
                            depth.pixel_format == vk::Format::eD16Unorm &&
                            color.pixel_format == vk::Format::eR16Unorm) ||
                           (resource_format == DXGI_FORMAT_R32_TYPELESS && depth.num_bits == 32 &&
                            depth.pixel_format == vk::Format::eD32Sfloat &&
                            color.pixel_format == vk::Format::eR32Sfloat);
    if (!supported)
        return false;
    const auto& da = depth.mips_layout[0];
    const auto& ca = color.mips_layout[0];
    if (da.offset || ca.offset || da.size != a.guest_size || ca.size != a.guest_size ||
        da.pitch != ca.pitch || da.height != ca.height)
        return false;
    if (!depth.props.is_tiled) {
        // DepthTransferLayout may correct an unaligned register pitch. Only
        // reuse if both declared layouts already match the actual row layout.
        const auto [pitch, height, slice_bytes] =
            VideoCore::ImageSizeLinearAligned(depth.pitch, depth.size.height, depth.num_bits, 1);
        if (pitch != da.pitch || height != da.height ||
            slice_bytes * depth.resources.layers != da.size)
            return false;
    }
    return true;
}

bool MatchesColorMsaaDepthLayout(const VideoCore::ImageInfo& color,
                                 const VideoCore::ImageInfo& depth) {
    if (color.props.is_depth || !depth.props.is_depth || color.num_samples != 1 ||
        depth.pixel_format != vk::Format::eD16Unorm || depth.num_bits != 16 ||
        color.size != depth.size || color.size.depth != 1 || color.pitch != depth.pitch ||
        color.resources.layers != depth.resources.layers || color.guest_size != depth.guest_size)
        return false;
    if (depth.num_samples != 2 && depth.num_samples != 4 && depth.num_samples != 8)
        return false;
    if (color.num_bits != 16 * depth.num_samples)
        return false;
    try {
        if (GetD16AliasEncoding(ConvertImageFormat(color.pixel_format), depth.num_samples) ==
            D16AliasEncoding::Unsupported)
            return false;
    } catch (const std::runtime_error&) {
        return false;
    }
    const auto plain = [](const VideoCore::ImageInfo& info) {
        return info.type == AmdGpu::ImageType::Color2D && info.props.is_tiled &&
               !info.props.is_pow2 && !info.props.is_block && !info.props.is_volume &&
               !info.props.has_stencil && !info.stencil_addr && !info.stencil_size &&
               !info.meta_info.cmask_addr && !info.meta_info.fmask_addr &&
               !info.meta_info.htile_addr && !info.alt_tile && !info.bank_swizzle &&
               !info.micro_tiled_mips && info.resources.levels == 1 &&
               info.array_mode == AmdGpu::ArrayMode::Array1DTiledThin1;
    };
    if (!plain(color) || !plain(depth) || color.tile_mode != AmdGpu::TileMode::Thin1DThin ||
        depth.tile_mode != AmdGpu::TileMode::Depth1DThin)
        return false;
    // Both modes use the same thin Morton index and texel stride. In each texel,
    // depth samples occupy consecutive 16-bit words, low word first for packed UINT.
    // Linear and macro layouts are not equivalent.
    const auto& a = color.mips_layout[0];
    const auto& b = depth.mips_layout[0];
    return !a.offset && !b.offset && a.pitch == b.pitch && a.height == b.height &&
           a.pitch >= color.size.width && a.height >= color.size.height && a.pitch % 8 == 0 &&
           a.height % 8 == 0 && a.size == color.guest_size && b.size == depth.guest_size &&
           u64(a.pitch) * a.height * color.resources.layers * (color.num_bits / 8) == a.size;
}

bool MatchesDepthStencilStorage(const VideoCore::ImageInfo& a, const VideoCore::ImageInfo& b) {
    if (!a.props.is_depth || !b.props.is_depth || a.props.has_stencil != b.props.has_stencil ||
        a.props.is_volume || b.props.is_volume || a.props.is_block || b.props.is_block ||
        a.props.is_tiled != b.props.is_tiled || a.props.is_pow2 != b.props.is_pow2 ||
        !a.num_samples || a.num_samples != b.num_samples || a.pixel_format != b.pixel_format ||
        (a.num_bits != 16 && a.num_bits != 32) || a.num_bits != b.num_bits || a.size != b.size ||
        a.type != b.type || a.pitch != b.pitch || a.tile_mode != b.tile_mode ||
        a.array_mode != b.array_mode || a.alt_tile != b.alt_tile ||
        a.bank_swizzle != b.bank_swizzle || a.micro_tiled_mips != b.micro_tiled_mips ||
        a.meta_info.htile_addr != b.meta_info.htile_addr || a.meta_info.cmask_addr ||
        b.meta_info.cmask_addr || a.meta_info.fmask_addr || b.meta_info.fmask_addr ||
        a.resources.layers != b.resources.layers || a.resources.levels != 1 ||
        b.resources.levels != 1 || a.guest_size != b.guest_size || a.stencil_size != b.stencil_size)
        return false;
    const auto& src = a.mips_layout[0];
    const auto& dst = b.mips_layout[0];
    return !src.offset && !dst.offset && src.size == a.guest_size && dst.size == b.guest_size &&
           src.pitch == dst.pitch && src.height == dst.height;
}

// These images can share one guest allocation without changing the meaning of
// any byte in the old mip chain. Additional destination mips must be outside
// that chain, not packed into its padding or interleaved between old layers.
bool MatchesColorStoragePrefix(const VideoCore::ImageInfo& a, const VideoCore::ImageInfo& b) {
    const auto plain = [](const VideoCore::ImageInfo& info) {
        return !info.props.is_depth && !info.props.has_stencil && info.num_samples &&
               info.guest_address && info.guest_size && !info.stencil_addr && !info.stencil_size &&
               !info.meta_info.cmask_addr && !info.meta_info.fmask_addr &&
               !info.meta_info.htile_addr;
    };
    if (!plain(a) || !plain(b) || a.num_samples != b.num_samples || a.type != b.type ||
        a.size != b.size || a.props.is_volume != b.props.is_volume ||
        a.props.is_block != b.props.is_block || a.props.is_tiled != b.props.is_tiled ||
        a.props.is_pow2 != b.props.is_pow2 || !MatchesColorEncoding(a, b) || a.pitch != b.pitch ||
        a.tile_mode != b.tile_mode || a.array_mode != b.array_mode || a.alt_tile != b.alt_tile ||
        a.bank_swizzle != b.bank_swizzle || a.resources.layers != b.resources.layers ||
        !a.resources.levels || a.resources.levels > b.resources.levels || b.resources.levels > 16 ||
        a.guest_size > b.guest_size)
        return false;

    // MSAA can only migrate whole 2D subresources in the same sample
    // arrangement. There is no mip-chain growth or block/volume equivalent.
    if (a.num_samples > 1 &&
        (a.type != AmdGpu::ImageType::Color2D || a.props.is_volume || a.props.is_block ||
         a.resources.levels != 1 || b.resources.levels != 1 || a.guest_size != b.guest_size ||
         a.mips_layout[0].offset || a.mips_layout[0].size != a.guest_size || !a.resources.layers ||
         a.guest_size % a.resources.layers))
        return false;
    const u32 shared_mip_mask = (1u << a.resources.levels) - 1;
    if ((a.micro_tiled_mips & shared_mip_mask) != (b.micro_tiled_mips & shared_mip_mask))
        return false;
    for (u32 mip = 0; mip < b.resources.levels; ++mip) {
        const auto& dst = b.mips_layout[mip];
        if (!dst.size || u64(dst.offset) + dst.size > b.guest_size)
            return false;
        if (mip < a.resources.levels) {
            const auto& src = a.mips_layout[mip];
            if (src.size != dst.size || src.offset != dst.offset || src.pitch != dst.pitch ||
                src.height != dst.height || u64(src.offset) + src.size > a.guest_size)
                return false;
        } else if (dst.offset < a.guest_size) {
            return false;
        }
    }
    return a.resources.levels != b.resources.levels || a.guest_size == b.guest_size;
}

bool MatchesVolumeAliasPrefix(const VideoCore::ImageInfo& a, const VideoCore::ImageInfo& b) {
    if (a.props.is_volume == b.props.is_volume || !a.guest_address || !b.guest_address ||
        !a.guest_size || a.guest_size > b.guest_size || !MatchesColorEncoding(a, b) ||
        a.props.is_block != b.props.is_block || a.size.width != b.size.width ||
        a.size.height != b.size.height || a.pitch != b.pitch || a.tile_mode != b.tile_mode)
        return false;
    const auto& volume = a.props.is_volume ? a : b;
    const auto& array = a.props.is_volume ? b : a;
    if (volume.type != AmdGpu::ImageType::Color3D || array.type != AmdGpu::ImageType::Color2D ||
        array.size.depth != 1 || volume.resources.layers != 1 || !volume.size.depth ||
        !array.resources.layers || volume.size.depth > D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION ||
        array.resources.layers > D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION || !a.resources.levels ||
        a.resources.levels > b.resources.levels || b.resources.levels > VideoCore::MAX_MIPS)
        return false;
    const auto plain = [](const VideoCore::ImageInfo& info) {
        const bool linear =
            !info.props.is_tiled && info.array_mode == AmdGpu::ArrayMode::ArrayLinearAligned;
        const bool thin = IsColorMicrotileLayout(info);
        return (linear || thin) && !info.props.is_depth && !info.props.has_stencil &&
               !info.props.is_pow2 && !info.alt_tile && !info.bank_swizzle &&
               !info.micro_tiled_mips && info.num_samples == 1 && !info.stencil_addr &&
               !info.stencil_size && !info.meta_info.cmask_addr && !info.meta_info.fmask_addr &&
               !info.meta_info.htile_addr;
    };
    if (!plain(a) || !plain(b) || a.props.is_tiled != b.props.is_tiled)
        return false;
    const bool block = a.props.is_block;
    u32 bits = block ? BcBlockBytes(ConvertImageFormat(a.pixel_format)) * 8 : 0;
    if (!block) {
        switch (a.pixel_format) {
        // These formats preserve all guest channels across the native copy.
        // Transformed formats require the same representation on both sides.
        case vk::Format::eR8Unorm:
        case vk::Format::eR8Snorm:
        case vk::Format::eR8Uint:
        case vk::Format::eR8Sint:
        case vk::Format::eR8Srgb:
            bits = 8;
            break;
        case vk::Format::eR8G8Unorm:
        case vk::Format::eR8G8Snorm:
        case vk::Format::eR8G8Uint:
        case vk::Format::eR8G8Sint:
        case vk::Format::eR8G8Srgb:
        case vk::Format::eR5G6B5UnormPack16:
        case vk::Format::eA1R5G5B5UnormPack16:
        case vk::Format::eR5G5B5A1UnormPack16:
        case vk::Format::eB4G4R4A4UnormPack16:
        case vk::Format::eR16Unorm:
        case vk::Format::eR16Snorm:
        case vk::Format::eR16Uint:
        case vk::Format::eR16Sint:
        case vk::Format::eR16Sfloat:
            bits = 16;
            break;
        case vk::Format::eR8G8B8A8Unorm:
        case vk::Format::eR8G8B8A8Snorm:
        case vk::Format::eR8G8B8A8Uint:
        case vk::Format::eR8G8B8A8Sint:
        case vk::Format::eR8G8B8A8Srgb:
        case vk::Format::eB8G8R8A8Unorm:
        case vk::Format::eB8G8R8A8Srgb:
        case vk::Format::eA2B10G10R10UnormPack32:
        case vk::Format::eA2B10G10R10UintPack32:
        case vk::Format::eA2B10G10R10SintPack32:
        case vk::Format::eA2B10G10R10SnormPack32:
        case vk::Format::eR16G16Unorm:
        case vk::Format::eR16G16Snorm:
        case vk::Format::eR16G16Uint:
        case vk::Format::eR16G16Sint:
        case vk::Format::eR16G16Sfloat:
        case vk::Format::eB10G11R11UfloatPack32:
        case vk::Format::eE5B9G9R9UfloatPack32:
        case vk::Format::eR32Sfloat:
        case vk::Format::eR32Uint:
        case vk::Format::eR32Sint:
            bits = 32;
            break;
        case vk::Format::eR16G16B16A16Unorm:
        case vk::Format::eR16G16B16A16Snorm:
        case vk::Format::eR16G16B16A16Uint:
        case vk::Format::eR16G16B16A16Sint:
        case vk::Format::eR16G16B16A16Sfloat:
        case vk::Format::eR32G32Sfloat:
        case vk::Format::eR32G32Uint:
        case vk::Format::eR32G32Sint:
            bits = 64;
            break;
        case vk::Format::eR32G32B32Sfloat:
        case vk::Format::eR32G32B32Uint:
        case vk::Format::eR32G32B32Sint:
            bits = 96;
            break;
        case vk::Format::eR32G32B32A32Sfloat:
        case vk::Format::eR32G32B32A32Uint:
        case vk::Format::eR32G32B32A32Sint:
            bits = 128;
            break;
        default:
            return false;
        }
    }
    if (!bits || a.num_bits != bits)
        return false;
    // A 2D array keeps its layer count across mips; a volume shrinks in Z.
    // Prove the same byte mapping for every resident source mip independently.
    // Unlike a layer/slice count check alone, this also rejects shifted mip
    // starts after an expansion and any hidden gap between mip layouts.
    const auto validate = [bits, block](const VideoCore::ImageInfo& info) {
        u64 end{};
        for (u32 mip = 0; mip < info.resources.levels; ++mip) {
            const auto& layout = info.mips_layout[mip];
            const u32 width = std::max(info.size.width >> mip, 1u);
            const u32 height = std::max(info.size.height >> mip, 1u);
            const u32 slices =
                info.props.is_volume ? std::max(info.size.depth >> mip, 1u) : info.resources.layers;
            u64 bytes{};
            if (block && !info.props.is_tiled) {
                const auto bc = DescribeLinearBcMip(info, mip);
                if (!bc)
                    return false;
                bytes = bc->subresource_bytes * info.resources.layers;
            } else {
                // Thickness-one microtiles do not interleave Z. Tiles are 8x8
                // storage units; cached BC dimensions are in logical texels.
                const u32 units = block ? 4 : 1;
                const u32 align = 8 * units;
                const bool matching_rows = info.props.is_tiled ? layout.height >= height &&
                                                                     layout.pitch % align == 0 &&
                                                                     layout.height % align == 0
                                                               : layout.height == height;
                if (layout.pitch < width || !matching_rows)
                    return false;
                bytes = u64(layout.pitch / units) * (layout.height / units) * (bits / 8) * slices;
            }
            if (layout.offset != end || !bytes || bytes != layout.size ||
                end + bytes > info.guest_size)
                return false;
            end += bytes;
        }
        return end == info.guest_size;
    };
    if (!validate(a) || !validate(b))
        return false;
    for (u32 mip = 0; mip < a.resources.levels; ++mip) {
        const auto& al = a.mips_layout[mip];
        const auto& bl = b.mips_layout[mip];
        if (al.offset != bl.offset || al.pitch != bl.pitch || al.height != bl.height ||
            al.size > bl.size)
            return false;
    }
    return true;
}

bool SupportsPlanarDepthStencil(ID3D12Device* device, DXGI_FORMAT dsv, u32 samples) {
    const auto supports = [&](DXGI_FORMAT format, D3D12_FORMAT_SUPPORT1 flags) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
        return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support,
                                                     sizeof(support))) &&
               (support.Support1 & flags) == flags;
    };
    const auto views = PlanarDepthStencilViews(dsv);
    if (views.stencil == DXGI_FORMAT_UNKNOWN ||
        !supports(dsv, D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL) ||
        !supports(views.depth, D3D12_FORMAT_SUPPORT1_SHADER_LOAD))
        return false;
    if (samples == 1)
        return true;
    D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS quality{dsv, samples};
    return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &quality,
                                                 sizeof(quality))) &&
           quality.NumQualityLevels &&
           supports(views.depth, D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) &&
           supports(views.stencil, D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD);
}

bool IsPackedR5G5B5A1(vk::Format format) { return format == vk::Format::eR5G5B5A1UnormPack16; }
bool IsPackedRgb16Format(vk::Format format) {
    switch (format) {
    case vk::Format::eR5G6B5UnormPack16:
    case vk::Format::eA1R5G5B5UnormPack16:
    case vk::Format::eR5G5B5A1UnormPack16:
    case vk::Format::eB4G4R4A4UnormPack16:
        return true;
    default:
        return false;
    }
}
bool IsExpandedA2B10G10R10(vk::Format format) {
    return format == vk::Format::eA2B10G10R10SnormPack32 ||
           format == vk::Format::eA2B10G10R10SintPack32;
}
bool IsExpandedRgb96Format(vk::Format format) {
    return format == vk::Format::eR32G32B32Sfloat || format == vk::Format::eR32G32B32Uint ||
           format == vk::Format::eR32G32B32Sint;
}
ImageCopyFormatPolicy::FormatFamily DirectCopyFormatFamily(vk::Format format) {
    using Family = ImageCopyFormatPolicy::FormatFamily;
    switch (format) {
    case vk::Format::eR8Unorm:
    case vk::Format::eR8Snorm:
    case vk::Format::eR8Uint:
    case vk::Format::eR8Sint:
        return Family::R8;
    case vk::Format::eR8G8Unorm:
    case vk::Format::eR8G8Snorm:
    case vk::Format::eR8G8Uint:
    case vk::Format::eR8G8Sint:
        return Family::R8G8;
    case vk::Format::eR8G8B8A8Unorm:
    case vk::Format::eR8G8B8A8Srgb:
    case vk::Format::eR8G8B8A8Uint:
    case vk::Format::eR8G8B8A8Sint:
    case vk::Format::eR8G8B8A8Snorm:
        return Family::R8G8B8A8;
    case vk::Format::eB8G8R8A8Unorm:
    case vk::Format::eB8G8R8A8Srgb:
        return Family::B8G8R8A8;
    case vk::Format::eA2B10G10R10UnormPack32:
    case vk::Format::eA2B10G10R10UintPack32:
        return Family::R10G10B10A2;
    case vk::Format::eR5G6B5UnormPack16:
        return Family::R5G6B5;
    case vk::Format::eR16Sfloat:
    case vk::Format::eR16Unorm:
    case vk::Format::eR16Snorm:
    case vk::Format::eR16Uint:
    case vk::Format::eR16Sint:
        return Family::R16;
    case vk::Format::eR16G16Sfloat:
    case vk::Format::eR16G16Unorm:
    case vk::Format::eR16G16Snorm:
    case vk::Format::eR16G16Uint:
    case vk::Format::eR16G16Sint:
        return Family::R16G16;
    case vk::Format::eR16G16B16A16Sfloat:
    case vk::Format::eR16G16B16A16Unorm:
    case vk::Format::eR16G16B16A16Snorm:
    case vk::Format::eR16G16B16A16Uint:
    case vk::Format::eR16G16B16A16Sint:
        return Family::R16G16B16A16;
    case vk::Format::eR32Sfloat:
    case vk::Format::eR32Uint:
    case vk::Format::eR32Sint:
        return Family::R32;
    case vk::Format::eB10G11R11UfloatPack32:
        return Family::B10G11R11;
    case vk::Format::eE5B9G9R9UfloatPack32:
        return Family::E5B9G9R9;
    case vk::Format::eR32G32Sfloat:
    case vk::Format::eR32G32Uint:
    case vk::Format::eR32G32Sint:
        return Family::R32G32;
    case vk::Format::eR32G32B32Sfloat:
    case vk::Format::eR32G32B32Uint:
    case vk::Format::eR32G32B32Sint:
        return Family::R32G32B32;
    case vk::Format::eR32G32B32A32Sfloat:
    case vk::Format::eR32G32B32A32Uint:
    case vk::Format::eR32G32B32A32Sint:
        return Family::R32G32B32A32;
    case vk::Format::eBc1RgbaUnormBlock:
    case vk::Format::eBc1RgbaSrgbBlock:
        return Family::BC1;
    case vk::Format::eBc2UnormBlock:
    case vk::Format::eBc2SrgbBlock:
        return Family::BC2;
    case vk::Format::eBc3UnormBlock:
    case vk::Format::eBc3SrgbBlock:
        return Family::BC3;
    case vk::Format::eBc4UnormBlock:
    case vk::Format::eBc4SnormBlock:
        return Family::BC4;
    case vk::Format::eBc5UnormBlock:
    case vk::Format::eBc5SnormBlock:
        return Family::BC5;
    case vk::Format::eBc6HUfloatBlock:
    case vk::Format::eBc6HSfloatBlock:
        return Family::BC6H;
    case vk::Format::eBc7UnormBlock:
    case vk::Format::eBc7SrgbBlock:
        return Family::BC7;
    default:
        return Family::None;
    }
}
Rgb96ImageFormat::NumberKind Rgb96NumberKind(vk::Format format) {
    switch (format) {
    case vk::Format::eR32G32B32Sfloat:
        return Rgb96ImageFormat::NumberKind::Float;
    case vk::Format::eR32G32B32Uint:
        return Rgb96ImageFormat::NumberKind::Uint;
    case vk::Format::eR32G32B32Sint:
        return Rgb96ImageFormat::NumberKind::Sint;
    default:
        throw std::runtime_error("Invalid D3D12 RGB96 image format");
    }
}
bool IsCpuPackedConversionFormat(vk::Format format) {
    return IsPackedR5G5B5A1(format) || IsExpandedA2B10G10R10(format);
}
} // namespace

bool IsExpandedSrgbFormat(vk::Format format) {
    return format == vk::Format::eR8Srgb || format == vk::Format::eR8G8Srgb;
}
namespace {
u32 ConvertedColorGuestBytes(vk::Format format) {
    if (IsRgb96(format))
        return 12;
    if (format == vk::Format::eA2B10G10R10SintPack32 ||
        format == vk::Format::eA2B10G10R10SnormPack32)
        return 4;
    if (format == vk::Format::eR5G5B5A1UnormPack16)
        return 2;
    return NarrowSrgbChannels(format);
}

bool SupportsGpuTransferFormat(const ImageCache::Image& image) {
    if (image.packed_a2_snorm_output ||
        (!image.logic_op && image.info.pixel_format == vk::Format::eA2B10G10R10SnormPack32))
        return false;
    return image.logic_op || !ConvertedColorGuestBytes(image.info.pixel_format) ||
           (image.info.num_bits == 96 && IsRgb96(image.info.pixel_format)) ||
           GpuColorTransferPacking(image.info) != ColorTransferPacking::None;
}

bool PrefersGpuTransfer(const ImageCache::Image& image) {
    return image.info.props.is_tiled || image.logic_op || image.msaa ||
           image.info.pixel_format == vk::Format::eB4G4R4A4UnormPack16 ||
           GpuColorTransferPacking(image.info) != ColorTransferPacking::None;
}

} // namespace

// Guest aliases may change the image's interpretation without changing its
// bytes. A common DXGI family is not sufficient for formats with a transformed
// carrier (expanded channels, repacked bits or synthetic alpha).
bool MatchesColorEncoding(const VideoCore::ImageInfo& a, const VideoCore::ImageInfo& b) {
    if (a.num_bits != b.num_bits)
        return false;
    if (a.pixel_format == b.pixel_format)
        return true;
    const auto converted = [](vk::Format format) {
        return ConvertedColorGuestBytes(format) || format == vk::Format::eB4G4R4A4UnormPack16;
    };
    if (converted(a.pixel_format) || converted(b.pixel_format))
        return false;
    const auto first = ConvertImageFormat(a.pixel_format);
    const auto second = ConvertImageFormat(b.pixel_format);
    return first != DXGI_FORMAT_UNKNOWN && second != DXGI_FORMAT_UNKNOWN && first != second &&
           TypelessFormat(first) == TypelessFormat(second);
}

bool CanStageColorByteCopy(const VideoCore::ImageInfo& a, const VideoCore::ImageInfo& b) {
    const auto plain = [](const VideoCore::ImageInfo& info) {
        return !info.props.is_depth && !info.props.is_volume && !info.props.has_stencil &&
               info.num_samples == 1 && info.num_bits && !(info.num_bits & 7u) &&
               info.num_bits <= 128 && !ConvertedColorGuestBytes(info.pixel_format) &&
               info.pixel_format != vk::Format::eB4G4R4A4UnormPack16;
    };
    if (!plain(a) || !plain(b) || a.num_bits != b.num_bits || a.size.depth != 1 ||
        b.size.depth != 1)
        return false;
    const auto from = TypelessFormat(ConvertImageFormat(a.pixel_format));
    const auto to = TypelessFormat(ConvertImageFormat(b.pixel_format));
    if (from == DXGI_FORMAT_UNKNOWN || to == DXGI_FORMAT_UNKNOWN || from == to)
        return false;
    const u32 from_block_bytes = BcBlockBytes(from);
    const u32 to_block_bytes = BcBlockBytes(to);
    const auto units = [](const VideoCore::ImageInfo& info, u32 block_bytes) {
        if (info.props.is_block != (block_bytes != 0) ||
            (block_bytes &&
             (block_bytes * 8 != info.num_bits || ((info.size.width | info.size.height) & 3u))))
            return std::pair{0u, 0u};
        const u32 side = block_bytes ? 4 : 1;
        return std::pair{u32(info.size.width) / side, u32(info.size.height) / side};
    };
    // The source byte grid must fit in the destination's storage grid at
    // origin. Each uncompressed texel corresponds to one complete 4x4 BC
    // block when exactly one side is compressed.
    const auto [columns, rows] = units(a, from_block_bytes);
    const auto [target_columns, target_rows] = units(b, to_block_bytes);
    return columns && rows && columns <= target_columns && rows <= target_rows;
}

ImageCache::PresentationView ImageCache::FindPresentation(const VideoCore::ImageInfo& info) {
    PresentationView result{};
    if (!info.guest_address || !info.guest_size ||
        info.guest_address > UINT64_MAX - info.guest_size || info.resources.levels != 1 ||
        info.resources.layers != 1 || info.num_samples != 1 || info.size.depth != 1 ||
        !info.size.width || !info.size.height || !info.num_bits || info.props.is_depth ||
        info.props.is_volume || info.props.is_block)
        return result;

    const auto identity = [&](VAddr address) {
        return canonicalize ? canonicalize(address, info.guest_size)
                            : ResourceCache::Identity{address, false};
    };
    const auto requested = identity(info.guest_address);
    const auto same_backing = [&](VAddr address) {
        if (address > UINT64_MAX - info.guest_size)
            return false;
        const auto candidate = identity(address);
        return candidate.address == requested.address && candidate.physical == requested.physical;
    };
    const auto target_format = ConvertImageFormat(info.pixel_format);

    for (auto& [key, entry] : images) {
        auto& image = *entry;
        const auto& source = image.info;
        const auto find_subresource = [&]() -> std::optional<u32> {
            if (!image.resident || image.cpu_dirty || image.logic_op ||
                image.packed_a2_snorm_output || source.props.is_depth || source.props.is_volume ||
                source.props.is_block || source.num_samples != 1 ||
                source.num_bits != info.num_bits || source.props.is_tiled != info.props.is_tiled ||
                source.tile_mode != info.tile_mode || source.array_mode != info.array_mode ||
                source.alt_tile != info.alt_tile || source.bank_swizzle != info.bank_swizzle ||
                ((IsCpuPackedConversionFormat(source.pixel_format) ||
                  IsCpuPackedConversionFormat(info.pixel_format) ||
                  IsExpandedSrgbFormat(source.pixel_format) ||
                  IsExpandedSrgbFormat(info.pixel_format) ||
                  IsExpandedRgb96Format(source.pixel_format) ||
                  IsExpandedRgb96Format(info.pixel_format)) &&
                 source.pixel_format != info.pixel_format))
                return {};
            const auto native = image.Native()->GetDesc();
            if (native.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
                native.DepthOrArraySize != image.native_layers ||
                native.MipLevels != source.resources.levels ||
                (!CompatibleTypelessView(native.Format, target_format) &&
                 LinearFormat(native.Format) != LinearFormat(target_format)))
                return {};

            const auto& view_layout = info.mips_layout[0];
            for (u32 mip = 0; mip < native.MipLevels; ++mip) {
                const auto& layout = source.mips_layout[mip];
                if (std::max<u64>(1, native.Width >> mip) != info.size.width ||
                    std::max(1u, native.Height >> mip) != info.size.height ||
                    layout.pitch != view_layout.pitch || !source.resources.layers ||
                    layout.size % source.resources.layers != 0 ||
                    u64(layout.offset) + layout.size > source.guest_size)
                    continue;
                const u32 slice_bytes = layout.size / source.resources.layers;
                if (source.props.is_tiled) {
                    // Keep the original base-mip/base-slice fast path for tiled color. A
                    // tiled slice or mip may change its guest address decoding/swizzle.
                    if (mip == 0 && image.base_layer == 0 && source.pitch == info.pitch &&
                        ((source.micro_tiled_mips ^ info.micro_tiled_mips) & 1) == 0 &&
                        layout.offset == 0 && info.guest_size <= slice_bytes &&
                        same_backing(source.guest_address))
                        return 0;
                    continue;
                }
                if (slice_bytes != info.guest_size || layout.height != view_layout.height ||
                    source.guest_address > UINT64_MAX - source.guest_size)
                    continue;
                const VAddr mip_base = source.guest_address + layout.offset;
                const auto from_offset = [&](u64 offset) -> std::optional<u32> {
                    if (offset >= layout.size || offset % slice_bytes)
                        return {};
                    const u64 layer = offset / slice_bytes;
                    if (layer < image.base_layer ||
                        layer - image.base_layer >= image.native_layers ||
                        !same_backing(mip_base + offset))
                        return {};
                    return mip + u32(layer - image.base_layer) * native.MipLevels;
                };
                if (info.guest_address >= mip_base) {
                    if (const auto view = from_offset(info.guest_address - mip_base))
                        return view;
                }
                if (!canonicalize || !requested.physical ||
                    !Overlaps(image, info.guest_address, info.guest_size))
                    continue;
                const auto mip_backing = canonicalize(mip_base, layout.size);
                if (mip_backing.physical) {
                    if (requested.address >= mip_backing.address) {
                        if (const auto view = from_offset(requested.address - mip_backing.address))
                            return view;
                    }
                    continue;
                }
                // A sparse mip need not have a contiguous physical identity. Ask only
                // for the complete individual slices of an overlapping allocation.
                for (u32 local = 0; local < image.native_layers; ++local) {
                    if (const auto view = from_offset(u64(image.base_layer + local) * slice_bytes))
                        return view;
                }
            }
            return {};
        };
        const auto subresource = find_subresource();
        if (!subresource) {
            if ((image.written || image.stencil_written) &&
                Overlaps(image, info.guest_address, info.guest_size))
                result.conflicting_write = true;
            continue;
        }
        if (result.image && result.image->written && image.written) {
            result.conflicting_write = true;
            continue;
        }
        if (!result.image ||
            (image.written != result.image->written ? image.written
                                                    : image.age > result.image->age)) {
            result.image = &image;
            result.subresource = *subresource;
        }
    }
    return result;
}

bool SupportsPackedColorStorage(ID3D12Device* device, DXGI_FORMAT format, bool volume,
                                bool requires_load) {
    if (!device || !IsPackedColorStorage(format))
        return false;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
    const auto dimension =
        volume ? D3D12_FORMAT_SUPPORT1_TEXTURE3D : D3D12_FORMAT_SUPPORT1_TEXTURE2D;
    return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support,
                                                 sizeof(support))) &&
           (support.Support1 & dimension) &&
           (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) &&
           (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) &&
           (!requires_load || (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD));
}

DXGI_FORMAT ConvertImageFormat(vk::Format format) {
    switch (format) {
    case vk::Format::eR32G32B32Sfloat:
        return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case vk::Format::eR32G32B32Uint:
        return DXGI_FORMAT_R32G32B32A32_UINT;
    case vk::Format::eR32G32B32Sint:
        return DXGI_FORMAT_R32G32B32A32_SINT;
    default:
        return ConvertFormat(format);
    }
}

DXGI_FORMAT ConvertFormat(vk::Format format) {
    switch (format) {
    case vk::Format::eR8Unorm:
        return DXGI_FORMAT_R8_UNORM;
    case vk::Format::eR8Snorm:
        return DXGI_FORMAT_R8_SNORM;
    case vk::Format::eR8Uint:
        return DXGI_FORMAT_R8_UINT;
    case vk::Format::eR8Sint:
        return DXGI_FORMAT_R8_SINT;
    // D3D12 has no one- or two-channel sRGB typed view. Store these guest texels in
    // RGBA8 sRGB; CopyRows packs the guest channels and SRVs restore missing defaults.
    case vk::Format::eR8Srgb:
    case vk::Format::eR8G8Srgb:
        return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case vk::Format::eR8G8Unorm:
        return DXGI_FORMAT_R8G8_UNORM;
    case vk::Format::eR8G8Snorm:
        return DXGI_FORMAT_R8G8_SNORM;
    case vk::Format::eR8G8Uint:
        return DXGI_FORMAT_R8G8_UINT;
    case vk::Format::eR8G8Sint:
        return DXGI_FORMAT_R8G8_SINT;
    case vk::Format::eR8G8B8A8Unorm:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case vk::Format::eR8G8B8A8Srgb:
        return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case vk::Format::eR8G8B8A8Uint:
        return DXGI_FORMAT_R8G8B8A8_UINT;
    case vk::Format::eR8G8B8A8Sint:
        return DXGI_FORMAT_R8G8B8A8_SINT;
    case vk::Format::eR8G8B8A8Snorm:
        return DXGI_FORMAT_R8G8B8A8_SNORM;
    case vk::Format::eB8G8R8A8Unorm:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case vk::Format::eR5G6B5UnormPack16:
        return DXGI_FORMAT_B5G6R5_UNORM;
    case vk::Format::eA1R5G5B5UnormPack16:
    case vk::Format::eB4G4R4A4UnormPack16:
        return DXGI_FORMAT_B4G4R4A4_UNORM;
    case vk::Format::eB8G8R8A8Srgb:
        return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    case vk::Format::eA2B10G10R10UnormPack32:
        return DXGI_FORMAT_R10G10B10A2_UNORM;
    case vk::Format::eA2B10G10R10UintPack32:
        return DXGI_FORMAT_R10G10B10A2_UINT;
    case vk::Format::eA2B10G10R10SnormPack32:
        return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case vk::Format::eA2B10G10R10SintPack32:
        return DXGI_FORMAT_R32G32B32A32_SINT;
    case vk::Format::eR5G5B5A1UnormPack16:
        return DXGI_FORMAT_B5G5R5A1_UNORM;
    case vk::Format::eR16Sfloat:
        return DXGI_FORMAT_R16_FLOAT;
    case vk::Format::eR16Unorm:
        return DXGI_FORMAT_R16_UNORM;
    case vk::Format::eR16Snorm:
        return DXGI_FORMAT_R16_SNORM;
    case vk::Format::eR16Uint:
        return DXGI_FORMAT_R16_UINT;
    case vk::Format::eR16Sint:
        return DXGI_FORMAT_R16_SINT;
    case vk::Format::eR16G16Sfloat:
        return DXGI_FORMAT_R16G16_FLOAT;
    case vk::Format::eR16G16Unorm:
        return DXGI_FORMAT_R16G16_UNORM;
    case vk::Format::eR16G16Snorm:
        return DXGI_FORMAT_R16G16_SNORM;
    case vk::Format::eR16G16Uint:
        return DXGI_FORMAT_R16G16_UINT;
    case vk::Format::eR16G16Sint:
        return DXGI_FORMAT_R16G16_SINT;
    case vk::Format::eR16G16B16A16Sfloat:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case vk::Format::eR16G16B16A16Unorm:
        return DXGI_FORMAT_R16G16B16A16_UNORM;
    case vk::Format::eR16G16B16A16Snorm:
        return DXGI_FORMAT_R16G16B16A16_SNORM;
    case vk::Format::eR16G16B16A16Uint:
        return DXGI_FORMAT_R16G16B16A16_UINT;
    case vk::Format::eR16G16B16A16Sint:
        return DXGI_FORMAT_R16G16B16A16_SINT;
    case vk::Format::eR32Sfloat:
        return DXGI_FORMAT_R32_FLOAT;
    case vk::Format::eR32Uint:
        return DXGI_FORMAT_R32_UINT;
    case vk::Format::eR32Sint:
        return DXGI_FORMAT_R32_SINT;
    case vk::Format::eR32G32Sfloat:
        return DXGI_FORMAT_R32G32_FLOAT;
    case vk::Format::eR32G32Uint:
        return DXGI_FORMAT_R32G32_UINT;
    case vk::Format::eR32G32Sint:
        return DXGI_FORMAT_R32G32_SINT;
    case vk::Format::eR32G32B32Sfloat:
        return DXGI_FORMAT_R32G32B32_FLOAT;
    case vk::Format::eR32G32B32Uint:
        return DXGI_FORMAT_R32G32B32_UINT;
    case vk::Format::eR32G32B32Sint:
        return DXGI_FORMAT_R32G32B32_SINT;
    case vk::Format::eR32G32B32A32Sfloat:
        return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case vk::Format::eR32G32B32A32Uint:
        return DXGI_FORMAT_R32G32B32A32_UINT;
    case vk::Format::eR32G32B32A32Sint:
        return DXGI_FORMAT_R32G32B32A32_SINT;
    case vk::Format::eB10G11R11UfloatPack32:
        return DXGI_FORMAT_R11G11B10_FLOAT;
    case vk::Format::eE5B9G9R9UfloatPack32:
        return DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    case vk::Format::eD32Sfloat:
        return DXGI_FORMAT_D32_FLOAT;
    case vk::Format::eD16Unorm:
        return DXGI_FORMAT_D16_UNORM;
    case vk::Format::eD32SfloatS8Uint:
        return DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    case vk::Format::eD16UnormS8Uint:
        return DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    case vk::Format::eD24UnormS8Uint:
        return DXGI_FORMAT_D24_UNORM_S8_UINT;
    case vk::Format::eBc1RgbaUnormBlock:
        return DXGI_FORMAT_BC1_UNORM;
    case vk::Format::eBc1RgbaSrgbBlock:
        return DXGI_FORMAT_BC1_UNORM_SRGB;
    case vk::Format::eBc2UnormBlock:
        return DXGI_FORMAT_BC2_UNORM;
    case vk::Format::eBc2SrgbBlock:
        return DXGI_FORMAT_BC2_UNORM_SRGB;
    case vk::Format::eBc3UnormBlock:
        return DXGI_FORMAT_BC3_UNORM;
    case vk::Format::eBc3SrgbBlock:
        return DXGI_FORMAT_BC3_UNORM_SRGB;
    case vk::Format::eBc4UnormBlock:
        return DXGI_FORMAT_BC4_UNORM;
    case vk::Format::eBc4SnormBlock:
        return DXGI_FORMAT_BC4_SNORM;
    case vk::Format::eBc5UnormBlock:
        return DXGI_FORMAT_BC5_UNORM;
    case vk::Format::eBc5SnormBlock:
        return DXGI_FORMAT_BC5_SNORM;
    case vk::Format::eBc6HUfloatBlock:
        return DXGI_FORMAT_BC6H_UF16;
    case vk::Format::eBc6HSfloatBlock:
        return DXGI_FORMAT_BC6H_SF16;
    case vk::Format::eBc7UnormBlock:
        return DXGI_FORMAT_BC7_UNORM;
    case vk::Format::eBc7SrgbBlock:
        return DXGI_FORMAT_BC7_UNORM_SRGB;
    default:
        throw std::runtime_error(
            fmt::format("Guest image format has no D3D12 mapping: {}", u32(format)));
    }
}
void ImageCache::Initialize(D3D12DeviceContext& context, ResourceCache::Read reader,
                            ResourceCache::Write writer,
                            std::function<ResourceCache::Identity(VAddr, u64)> resolver,
                            ShaderCache* shader_cache, std::shared_ptr<TransferPool> pool,
                            const ResourceCache* aliases) {
    device = &context;
    D3D12_FEATURE_DATA_D3D12_OPTIONS13 copy_options{};
    unrestricted_copy_pitch =
        SUCCEEDED(context.Device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13,
                                                        &copy_options, sizeof(copy_options))) &&
        copy_options.UnrestrictedBufferTextureCopyPitchSupported;
    depth_stencil_support.clear();
    alias_cache = aliases;
    transfer_pool = std::move(pool);
    if (!transfer_pool) {
        transfer_pool = std::make_shared<TransferPool>();
        transfer_pool->Initialize(context);
    }
    read = std::move(reader);
    write = std::move(writer);
    canonicalize = std::move(resolver);
    allocator.Initialize(context.Device(), 256ULL * 1024 * 1024);
    transfers.Initialize(context.Device());
    if (shader_cache) {
        tilizer = std::make_unique<TilingRuntime>();
        tilizer->Initialize(context, *shader_cache, transfer_pool);
    }
}
void ImageCache::ConfigureResidency(bool enabled, std::function<void(VAddr, u64)> callback) {
    if (enabled && !persistent)
        InvalidateCpu({}, true);
    persistent = enabled;
    synchronize = std::move(callback);
}
std::optional<ImageCache::ColorMipTarget> ImageCache::FindColorMipTarget(
    const Image& source, const VideoCore::ImageInfo& destination, u32 destination_base_layer,
    u32 destination_layers, bool allow_single_mip_array) const {
    const auto& from = source.info;
    const auto& to = destination;
    const bool volume = from.props.is_volume;
    const auto plain = [](const VideoCore::ImageInfo& info) {
        using A = AmdGpu::ArrayMode;
        const bool linear = !info.props.is_tiled && info.array_mode == A::ArrayLinearAligned;
        const bool thin = IsColorMicrotileLayout(info);
        using Shape = AmdGpu::ImageType;
        // Array descriptors use their normalized 1D/2D base type in ImageInfo.
        const bool shape =
            info.props.is_volume
                ? info.type == Shape::Color3D && (linear || thin) && info.resources.layers == 1 &&
                      info.size.depth && info.size.depth <= D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION
                : info.size.depth == 1 &&
                      ((info.type == Shape::Color2D && (linear || thin)) ||
                       (info.type == Shape::Color1D && linear && info.size.height == 1));
        return shape && !info.props.is_depth &&
               (!info.props.is_block ||
                ((info.type == Shape::Color2D || info.type == Shape::Color3D) && (linear || thin) &&
                 (info.num_bits == 64 || info.num_bits == 128))) &&
               !info.props.is_pow2 && !info.props.has_stencil && !info.stencil_addr &&
               !info.stencil_size && !info.alt_tile && !info.bank_swizzle &&
               !info.micro_tiled_mips && !info.meta_info.htile_addr && !info.meta_info.cmask_addr &&
               !info.meta_info.fmask_addr && !ConvertedColorGuestBytes(info.pixel_format) &&
               info.num_samples == 1 && info.size.width && info.size.height && info.guest_address &&
               info.guest_size && info.guest_address <= UINT64_MAX - info.guest_size;
    };
    const u32 levels = from.resources.levels;
    const u32 layers = from.resources.layers;
    // Only read-only array bindings opt in to reuse within a single mip.
    // Linear and thickness-one microtiles have an address-independent slice
    // order; other tiled modes are not eligible for interior offsets.
    const bool single_mip_array = allow_single_mip_array && !volume && levels == 1 &&
                                  to.resources.levels == 1 && destination_layers > layers;
    const bool microtile_subrange = single_mip_array && from.props.is_tiled;
    if (source.logic_op || source.has_stencil || source.base_layer || !plain(from) || !plain(to) ||
        from.type != to.type || volume != to.props.is_volume || !levels || !layers ||
        source.native_layers != layers ||
        (volume && (destination_base_layer || destination_layers != 1)) ||
        levels > to.resources.levels || (to.resources.levels < 2 && !single_mip_array) ||
        to.resources.levels > VideoCore::MAX_MIPS || layers > destination_layers ||
        destination_base_layer >= to.resources.layers ||
        destination_layers > to.resources.layers - destination_base_layer ||
        from.pixel_format != to.pixel_format || from.num_bits != to.num_bits ||
        from.props.is_block != to.props.is_block || !from.num_bits || (from.num_bits & 7u) ||
        from.num_bits > 128 || from.props.is_tiled != to.props.is_tiled ||
        from.array_mode != to.array_mode || from.tile_mode != to.tile_mode)
        return {};

    // A volume mip is one subresource, containing every z slice. For 1D
    // and 2D arrays the stride instead spans one layer of the mip.
    const bool linear_bc = from.props.is_block && !from.props.is_tiled;
    const auto subresource_size = [&](u32 mip) -> u64 {
        if (linear_bc) {
            const auto layout = DescribeLinearBcMip(from, mip);
            return layout ? layout->subresource_bytes : 0;
        }
        const auto& layout = from.mips_layout[mip];
        const u32 depth = volume ? std::max(1u, from.size.depth >> mip) : 1u;
        // Thickness-one layouts are slice-major within a mip. For BC the
        // tile is 8x8 blocks, so the stored texel dimensions must be /32 exact.
        if (from.props.is_block && ((layout.pitch | layout.height) & 31u))
            return 0;
        const u32 pitch = from.props.is_block ? u32(layout.pitch) / 4 : layout.pitch;
        const u32 rows = from.props.is_block ? u32(layout.height) / 4 : layout.height;
        return u64(pitch) * rows * (from.num_bits / 8) * depth;
    };
    u64 previous_end{};
    for (u32 mip = 0; mip < levels; ++mip) {
        const auto& layout = from.mips_layout[mip];
        const u64 stride = subresource_size(mip);
        if (!stride || layout.offset != previous_end || stride * layers != layout.size ||
            layout.pitch < std::max(1u, from.size.width >> mip) ||
            layout.height < std::max(1u, from.size.height >> mip) ||
            (from.props.is_tiled && ((layout.pitch | layout.height) & 7u)))
            return {};
        previous_end += layout.size;
    }
    if (previous_end != from.guest_size)
        return {};

    previous_end = 0;
    for (u32 mip = 0; mip < to.resources.levels; ++mip) {
        const auto& layout = to.mips_layout[mip];
        // Each destination mip has its own byte interval, including any padding.
        if (!layout.size || layout.offset < previous_end ||
            u64(layout.offset) + layout.size > to.guest_size)
            return {};
        previous_end = u64(layout.offset) + layout.size;
    }

    const auto& first = from.mips_layout[0];
    const u64 first_stride = subresource_size(0);
    if (microtile_subrange) {
        const auto& owner = to.mips_layout[0];
        // The ordinary mip comparison also checks padded pitch, height, full
        // slice sizes and tile identity. Require independently aligned bases
        // and a complete owner allocation before considering any subrange.
        if (!IsColorMicrotileLayout(from) || !IsColorMicrotileLayout(to) ||
            ((from.guest_address | to.guest_address | first_stride) & 255u) || owner.offset ||
            owner.size != to.guest_size || !alias_cache)
            return {};
        try {
            if (alias_cache->HasRepeatedBacking(from.guest_address, from.guest_size) ||
                alias_cache->HasRepeatedBacking(to.guest_address, to.guest_size))
                return {};
        } catch (const std::runtime_error&) {
            return {};
        }
    }
    std::optional<ColorMipTarget> result;
    for (u32 mip = 0; mip <= to.resources.levels - levels; ++mip) {
        const auto& layout = to.mips_layout[mip];
        if (std::max(1u, to.size.width >> mip) != from.size.width ||
            std::max(1u, to.size.height >> mip) != from.size.height ||
            (volume && std::max(1u, to.size.depth >> mip) != from.size.depth) ||
            first.pitch != layout.pitch || first.height != layout.height ||
            first_stride * to.resources.layers != layout.size)
            continue;
        const VAddr view_base =
            to.guest_address + layout.offset + u64(destination_base_layer) * first_stride;
        const u64 view_bytes = u64(destination_layers) * first_stride;
        const auto layer_in = [&](VAddr origin, VAddr address) -> std::optional<u32> {
            if (address < origin || (address - origin) % first_stride ||
                (address - origin) / first_stride > destination_layers - layers)
                return {};
            return u32((address - origin) / first_stride);
        };
        auto local_layer = layer_in(view_base, from.guest_address);
        if (!local_layer && canonicalize) {
            try {
                const auto cached = canonicalize(from.guest_address, from.guest_size);
                const auto view = canonicalize(view_base, view_bytes);
                if (cached.physical && view.physical)
                    local_layer = layer_in(view.address, cached.address);
            } catch (const std::runtime_error&) {
                // Without a complete identity the normal synchronization path is safer.
            }
        }
        if (!local_layer)
            continue;
        const u64 layer = u64(destination_base_layer) + *local_layer;
        const u64 start = u64(layout.offset) + layer * first_stride;
        if (start > to.guest_size || from.guest_size > to.guest_size - start)
            continue;
        bool exact = true;
        for (u32 i = 0; i < levels; ++i) {
            const auto& a = from.mips_layout[i];
            const auto& b = to.mips_layout[mip + i];
            const u64 stride = subresource_size(i);
            if (linear_bc) {
                const auto src = DescribeLinearBcMip(from, i);
                const auto dst = DescribeLinearBcMip(to, mip + i);
                if (!src || !dst || src->pitch_blocks != dst->pitch_blocks ||
                    src->rows != dst->rows || src->depth_slices != dst->depth_slices ||
                    src->subresource_bytes != dst->subresource_bytes) {
                    exact = false;
                    break;
                }
            }
            if (std::max(1u, from.size.width >> i) != std::max(1u, to.size.width >> (mip + i)) ||
                std::max(1u, from.size.height >> i) != std::max(1u, to.size.height >> (mip + i)) ||
                (volume &&
                 std::max(1u, from.size.depth >> i) != std::max(1u, to.size.depth >> (mip + i))) ||
                a.pitch != b.pitch || a.height != b.height ||
                stride * to.resources.layers != b.size ||
                u64(b.offset) + layer * stride != start + a.offset) {
                exact = false;
                break;
            }
        }
        if (!exact)
            continue;
        const VAddr target_base = to.guest_address + start;
        if (target_base != from.guest_address) {
            // Checking just the first destination mip cannot establish the alias
            // of a smaller chain. Prove the complete window before sharing
            // the image or moving ownership.
            if (!canonicalize)
                continue;
            try {
                const auto cached = canonicalize(from.guest_address, from.guest_size);
                const auto target = canonicalize(target_base, from.guest_size);
                if (!cached.physical || !target.physical || cached.address != target.address)
                    continue;
            } catch (const std::runtime_error&) {
                continue;
            }
        }
        if (result)
            return {}; // Do not choose between ambiguous aliases.
        result = ColorMipTarget{mip, *local_layer};
    }
    return result;
}

ImageCache::ResidentColorMip ImageCache::FindResidentColorMip(
    const VideoCore::ImageInfo& requested, DXGI_FORMAT view_format, bool array_view, bool writable,
    bool require_typed_load, const std::function<bool(const Image&)>& can_bind) {
    if (!persistent || !can_bind || !requested.guest_address || !requested.guest_size ||
        requested.props.is_depth || requested.num_samples != 1 ||
        (requested.props.is_volume && array_view) || (requested.props.is_block && writable) ||
        !requested.resources.layers || (!array_view && requested.resources.layers != 1))
        return {};
    // Represent the complete guest allocation of the smaller texture without allocating a
    // D3D12 resource. The same layout proof used for migration also applies in reverse.
    Image shape{};
    shape.info = requested;
    shape.native_layers = requested.resources.layers;
    ResidentColorMip selected;
    for (auto& [key, image] : images) {
        if (!(image->written || image->stencil_written) ||
            !Overlaps(*image, requested.guest_address, requested.guest_size))
            continue;
        if (selected.image || !image->written || image->stencil_written || !image->resident ||
            image->cpu_dirty || image->download_requested || image->invalidate_after_download ||
            image->logic_op || image->has_stencil)
            return {};
        const auto target = FindColorMipTarget(shape, image->info, image->base_layer,
                                               image->native_layers, array_view && !writable);
        if (!target)
            return {};
        const auto desc = image->Native()->GetDesc();
        const bool volume = requested.props.is_volume;
        if (desc.Dimension != (volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D
                                      : D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
            desc.SampleDesc.Count != 1 || desc.MipLevels != image->info.resources.levels ||
            target->mip >= desc.MipLevels ||
            requested.resources.levels > desc.MipLevels - target->mip ||
            (volume
                 ? (target->layer || desc.DepthOrArraySize != image->info.size.depth ||
                    std::max(1u, u32(desc.DepthOrArraySize) >> target->mip) != requested.size.depth)
                 : (desc.DepthOrArraySize != image->native_layers ||
                    (!array_view && (desc.DepthOrArraySize != 1 || target->layer)) ||
                    target->layer >= desc.DepthOrArraySize ||
                    requested.resources.layers > desc.DepthOrArraySize - target->layer)) ||
            desc.Width != image->info.size.width || desc.Height != image->info.size.height ||
            (writable ? !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                      : bool(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) ||
            !CompatibleTypelessView(desc.Format, view_format))
            return {};
        if (!target->mip && !target->layer && desc.MipLevels == requested.resources.levels &&
            (volume ? desc.DepthOrArraySize == requested.size.depth
                    : desc.DepthOrArraySize == requested.resources.layers))
            return {}; // A normal whole-image view is not a mip alias.
        selected = {image.get(), target->mip, target->layer};
    }
    if (!selected.image || !can_bind(*selected.image))
        return {};
    if (writable) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{view_format};
        if (FAILED(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support,
                                                         sizeof(support))))
            return {};
        const StorageImagePolicy::TypedUavSupport typed_support{
            (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0,
            (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD) != 0,
            (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) != 0,
        };
        if (!StorageImagePolicy::SupportsTypedUav(typed_support, require_typed_load, true))
            return {};
    }
    selected.image->batch = batch;
    selected.image->age = ++age;
    return selected;
}

bool ImageCache::Overlaps(const Image& image, VAddr address, u64 size) const {
    const auto overlap = [&](VAddr base, u64 bytes) {
        if (!base || !bytes || !address || !size)
            return false;
        return alias_cache ? alias_cache->Aliases(base, bytes, address, size)
                           : base <= UINT64_MAX - bytes && address <= UINT64_MAX - size &&
                                 base < address + size && address < base + bytes;
    };
    return overlap(image.info.guest_address, image.info.guest_size) ||
           overlap(image.info.stencil_addr, image.info.stencil_size);
}
void ImageCache::Synchronize(Image& image) {
    if (!(image.written || image.stencil_written))
        return;
    if (!synchronize)
        throw std::runtime_error("Dirty D3D12 image requires a synchronization callback");
    if (image.has_depth && image.info.guest_address)
        synchronize(image.info.guest_address, image.info.guest_size);
    if (image.has_stencil && image.info.stencil_addr)
        synchronize(image.info.stencil_addr, image.info.stencil_size);
}
std::vector<ImageCache::Watch> ImageCache::Watches() const {
    std::vector<Watch> result;
    if (!persistent)
        return result;
    for (const auto& [key, image] : images) {
        if (!image->resident || image->cpu_dirty)
            continue;
        const bool dirty = image->written || image->stencil_written;
        if (image->has_depth)
            result.push_back({image->info.guest_address, image->info.guest_size, dirty});
        if (image->has_stencil)
            result.push_back({image->info.stencil_addr, image->info.stencil_size, dirty});
    }
    return result;
}
bool ImageCache::HasDirtyImages() const {
    return std::ranges::any_of(images, [](const auto& entry) {
        return entry.second->written || entry.second->stencil_written;
    });
}
bool ImageCache::HasPendingWrites(VAddr address, u64 size) const {
    return std::ranges::any_of(images, [&](const auto& entry) {
        const auto& image = *entry.second;
        return (image.written || image.stencil_written) && Overlaps(image, address, size);
    });
}

ImageCache::Image* ImageCache::FindDmaImage(VAddr address, u64 size, bool allow_micro,
                                            bool clean_target) {
    if (!persistent || !size || !address)
        return nullptr;
    Image* selected{};
    for (auto& [key, entry] : images) {
        auto& image = *entry;
        const auto& info = image.info;
        if (!Overlaps(image, address, size))
            continue;
        const bool dirty = image.written || image.stencil_written;
        if (!clean_target && !dirty)
            continue;
        if (clean_target && dirty)
            return nullptr;
        // Stale or partial clean entries cannot win the overwrite. They
        // will be invalidated if an exact resident destination is chosen.
        if (clean_target && (!image.resident || image.cpu_dirty || info.guest_address != address ||
                             info.guest_size != size))
            continue;
        const bool block = info.props.is_block;
        const bool linear = !info.props.is_tiled &&
                            info.tile_mode == AmdGpu::TileMode::DisplayLinearAligned &&
                            info.array_mode == AmdGpu::ArrayMode::ArrayLinearAligned;
        const bool micro = IsColorMicrotileLayout(info);
        const u32 mips = info.resources.levels;
        const u32 layers = info.resources.layers;
        const bool volume = info.props.is_volume;
        using Type = AmdGpu::ImageType;
        const bool one_dimensional = info.type == Type::Color1D || info.type == Type::Color1DArray;
        // The native cache represents 1D as height-one 2D resources and cubes
        // as 2D arrays. The guest faces belong to the same mip-major layout.
        const bool supported_shape =
            volume
                ? info.type == Type::Color3D && (linear || micro) && layers == 1 &&
                      info.size.depth && info.size.depth <= D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION
                : info.size.depth == 1 &&
                      ((one_dimensional && linear && !block && info.size.height == 1) ||
                       info.type == Type::Color2D || info.type == Type::Color2DArray ||
                       (info.type == Type::Cube && layers % 6 == 0 &&
                        info.size.height == info.size.width));
        if (selected || (!image.written && !clean_target) || image.stencil_written ||
            !image.resident || image.cpu_dirty || image.download_requested ||
            image.invalidate_after_download || image.logic_op || image.msaa || image.has_stencil ||
            image.promoted_depth || image.base_layer || image.native_layers != layers ||
            info.guest_address != address || info.guest_size != size || info.props.is_depth ||
            !supported_shape || info.props.has_stencil || info.props.is_pow2 ||
            !(linear || (allow_micro && micro)) || info.num_samples != 1 || !mips ||
            mips > VideoCore::MAX_MIPS || !layers ||
            layers > D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION || !info.size.width ||
            !info.size.height || !info.num_bits || (info.num_bits & 7u) || info.num_bits > 128 ||
            info.pitch != info.size.width || info.alt_tile || info.bank_swizzle ||
            info.micro_tiled_mips || info.stencil_addr || info.stencil_size ||
            info.meta_info.cmask_addr || info.meta_info.fmask_addr || info.meta_info.htile_addr ||
            ConvertedColorGuestBytes(info.pixel_format) ||
            info.pixel_format == vk::Format::eB4G4R4A4UnormPack16)
            return nullptr;
        const auto format = ConvertImageFormat(info.pixel_format);
        const auto native = image.Native()->GetDesc();
        if (format == DXGI_FORMAT_UNKNOWN || (block && BcBlockBytes(format) * 8 != info.num_bits) ||
            !CompatibleTypelessView(native.Format, format) ||
            native.Dimension != (volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D
                                        : D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
            native.Width != info.size.width || native.Height != info.size.height ||
            native.DepthOrArraySize != (volume ? info.size.depth : layers) ||
            native.SampleDesc.Count != 1 || native.MipLevels != mips ||
            image.footprints.size() != mips * layers || image.rows.size() != mips * layers ||
            image.row_bytes.size() != mips * layers)
            return nullptr;
        u64 cursor{};
        for (u32 mip = 0; mip < mips; ++mip) {
            const u32 width = std::max(1u, info.size.width >> mip);
            const u32 height = std::max(1u, info.size.height >> mip);
            const auto& layout = info.mips_layout[mip];
            // BC footprints describe texels, but DMA transfers the complete
            // stored blocks, including the last block of a partial edge.
            const u32 units_x = block ? (width + 3) / 4 : width;
            const u32 units_y = block ? (height + 3) / 4 : height;
            const auto stored_bc = block && linear ? DescribeLinearBcMip(info, mip) : std::nullopt;
            if (block && linear && !stored_bc)
                return nullptr;
            const u32 layout_x = stored_bc ? stored_bc->pitch_blocks
                                 : block   ? (u32(layout.pitch) + 3) / 4
                                           : layout.pitch;
            const u32 layout_y = stored_bc ? stored_bc->rows
                                 : block   ? (u32(layout.height) + 3) / 4
                                           : layout.height;
            const u64 row = u64(units_x) * (info.num_bits / 8);
            const u32 depth = volume ? std::max(1u, info.size.depth >> mip) : 1u;
            if (stored_bc && stored_bc->depth_slices != depth)
                return nullptr;
            const u64 span = row * units_y * depth * layers;
            // Microtiles must cover exactly 8x8 storage units (blocks
            // for BC, texels otherwise), without edge or slice padding.
            if ((micro && ((units_x | units_y) & 7u)) || layout.offset != cursor ||
                layout_x != units_x || layout_y != units_y || layout.size != span ||
                span > size - cursor)
                return nullptr;
            cursor += span;
            for (u32 layer = 0; layer < layers; ++layer) {
                const u32 index = mip + layer * mips;
                const auto& placed = image.footprints[index];
                const auto& footprint = placed.Footprint;
                if (!CompatibleTypelessView(native.Format, footprint.Format) ||
                    (block ? (footprint.Width + 3) / 4 != units_x ||
                                 (footprint.Height + 3) / 4 != units_y
                           : footprint.Width != width || footprint.Height != height) ||
                    footprint.Depth != depth || footprint.RowPitch < row ||
                    image.rows[index] != units_y || image.row_bytes[index] != row)
                    return nullptr;
                if (placed.Offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT ||
                    footprint.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
                    return nullptr;
            }
        }
        if (cursor != size)
            return nullptr;
        selected = &image;
    }
    return selected;
}
std::vector<TilingEntry> ImageCache::PrepareDmaDetile(const Image& image, ID3D12Resource* source,
                                                      u64 offset) const {
    if (!source)
        return {};
    const auto desc = source->GetDesc();
    const auto address = source->GetGPUVirtualAddress();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) || offset > desc.Width ||
        image.info.guest_size > desc.Width - offset || !address || offset > UINT64_MAX - address ||
        (address + offset) % 16)
        return {};
    return PrepareDmaTiling(image, false);
}

std::vector<TilingEntry> ImageCache::PrepareDmaRetile(const Image& image) const {
    const auto& info = image.info;
    if (info.num_bits != 8 && info.num_bits != 16 && info.num_bits != 32 && info.num_bits != 64 &&
        info.num_bits != 128)
        return {};
    auto entries = PrepareDmaTiling(image, true);
    if (info.num_bits >= 32)
        return entries;
    // Packed stores use either the Thin Morton or Display lane permutation.
    // Both need identical native texels and complete microtiles in every mip.
    if (info.num_samples != 1 || info.props.is_block || image.logic_op ||
        GpuColorTransferPacking(info) != ColorTransferPacking::None ||
        info.pixel_format == vk::Format::eB4G4R4A4UnormPack16 ||
        std::ranges::any_of(entries, [](const TilingEntry& entry) {
            return entry.width != entry.pitch || entry.visible_height != entry.height ||
                   ((entry.pitch | entry.height) & 7u) || entry.tiled_offset % 4;
        }))
        return {};
    return entries;
}

std::vector<TilingEntry> ImageCache::PrepareDmaTiling(const Image& image, bool retile) const {
    constexpr u64 max_native_bytes = 16 * 1024 * 1024;
    constexpr size_t max_subresources = 256;
    if (!tilizer || !IsColorMicrotileLayout(image.info) || image.staging_bytes > max_native_bytes ||
        image.footprints.size() > max_subresources)
        return {};
    auto entries = TilingRuntime::Entries(image.info, image.footprints);
    if (image.info.props.is_volume) {
        // The detile/retile shader advances guest slice and native Z together.
        // Prove every mip is a whole volume with no hidden layers or padding.
        const auto& info = image.info;
        if (entries.size() != info.resources.levels || info.resources.layers != 1 ||
            info.num_samples != 1)
            return {};
        for (u32 mip = 0; mip < entries.size(); ++mip) {
            const auto& entry = entries[mip];
            const auto& layout = info.mips_layout[mip];
            const u32 depth = std::max(1u, info.size.depth >> mip);
            const u64 span = u64(entry.pitch) * entry.height * depth * (info.num_bits / 8);
            if (entry.mip != mip || entry.slice || entry.sample || entry.depth != depth ||
                entry.width != entry.pitch || entry.visible_height != entry.height ||
                ((entry.pitch | entry.height) & 7u) || entry.tiled_offset != layout.offset ||
                span != layout.size)
                return {};
        }
    }
    if (!tilizer->CanRecord(image.info, entries, retile) ||
        std::ranges::any_of(entries, [](const TilingEntry& entry) {
            return u64(entry.linear_offset) + u64(entry.depth_pitch) * entry.depth >
                   max_native_bytes;
        }))
        return {};
    return entries;
}

void ImageCache::RecordDmaDetile(Image& image, std::span<const TilingEntry> entries,
                                 D3D12_GPU_VIRTUAL_ADDRESS source,
                                 ID3D12GraphicsCommandList* commands) {
    const auto old_state = image.state;
    Barrier(image, commands, D3D12_RESOURCE_STATE_COPY_DEST);
    tilizer->DetileResident(commands, image.info, entries, source, image.Native(),
                            image.footprints);
    Barrier(image, commands, old_state);
}

void ImageCache::RecordDmaRetile(Image& image, std::span<const TilingEntry> entries,
                                 ID3D12Resource* destination, u64 offset,
                                 ID3D12GraphicsCommandList* commands) {
    const auto old_state = image.state;
    Barrier(image, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
    tilizer->TileResident(commands, image.info, entries, image.Native(), image.footprints,
                          destination, offset);
    Barrier(image, commands, old_state);
}
namespace {
u64 DmaGuestSubresourceOffset(const ImageCache::Image& image, u32 subresource) {
    const u32 mips = image.info.resources.levels;
    const u32 mip = subresource % mips;
    const u32 layer = subresource / mips;
    const u64 total_rows =
        u64(image.rows[subresource]) * image.footprints[subresource].Footprint.Depth;
    return image.info.mips_layout[mip].offset + image.row_bytes[subresource] * total_rows * layer;
}

std::optional<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> DmaDirectFootprint(const ImageCache::Image& image,
                                                                     u32 subresource,
                                                                     u64 buffer_offset,
                                                                     bool unrestricted) {
    auto placed = image.footprints[subresource];
    const u64 row = image.row_bytes[subresource];
    const u64 guest_offset = DmaGuestSubresourceOffset(image, subresource);
    if (!row || row > UINT32_MAX || buffer_offset > UINT64_MAX - guest_offset)
        return {};
    placed.Offset = buffer_offset + guest_offset;
    if (unrestricted) {
        // Whole texels for ordinary formats; whole blocks for BC. The image
        // selection has verified that these guest units match the native format.
        const u32 unit = image.info.num_bits / 8;
        if (!unit || placed.Offset % unit || row % unit)
            return {};
        placed.Footprint.RowPitch = static_cast<u32>(row);
    } else if (placed.Footprint.RowPitch != row || row % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT ||
               placed.Offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT) {
        return {};
    }
    return placed;
}
} // namespace
std::optional<u64> ImageCache::DmaImageScratchSize(const Image& image, u64 buffer_offset) const {
    constexpr u64 max_bytes = 8 * 1024 * 1024;
    constexpr u32 max_buffer_copies = 2048;
    u64 end{}, allocation{};
    u64 copies{};
    bool all_direct = true;
    for (u32 i = 0; i < image.footprints.size(); ++i) {
        const auto& placed = image.footprints[i];
        const u64 pitch = placed.Footprint.RowPitch;
        const u64 row = image.row_bytes[i];
        const u64 total_rows = u64(image.rows[i]) * placed.Footprint.Depth;
        // D3D12 packs the Z slices of a volume mip in one footprint with a
        // slice pitch of RowPitch * NumRows. Arrays instead have one per layer.
        // The D3D12 footprints are ordered by native subresource index.
        // Verify the live bytes are disjoint; trailing row padding can be shared.
        if (!total_rows || placed.Offset < end || placed.Offset > image.staging_bytes ||
            (total_rows - 1) * pitch + row > image.staging_bytes - placed.Offset)
            return {};
        end = placed.Offset + (total_rows - 1) * pitch + row;
        allocation = std::max(allocation, placed.Offset + total_rows * pitch);
        all_direct &=
            DmaDirectFootprint(image, i, buffer_offset, unrestricted_copy_pitch).has_value();
        copies += pitch == row ? 1 : total_rows;
    }
    if (!allocation)
        return {};
    if (all_direct)
        return 0;
    if (allocation > max_bytes || copies > max_buffer_copies)
        return {};
    return allocation;
}
void ImageCache::RecordDmaImageCopy(Image* source, Image* destination, ID3D12Resource* buffer,
                                    u64 offset, ID3D12GraphicsCommandList* commands,
                                    ID3D12Resource* scratch) {
    const auto texture = [](Image& image, u32 subresource) {
        D3D12_TEXTURE_COPY_LOCATION location{};
        location.pResource = image.Native();
        location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        location.SubresourceIndex = subresource;
        return location;
    };
    const auto footprint = [&](Image& image, u32 subresource) {
        D3D12_TEXTURE_COPY_LOCATION location{};
        location.pResource = scratch ? scratch : buffer;
        location.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        location.PlacedFootprint =
            scratch
                ? image.footprints[subresource]
                : DmaDirectFootprint(image, subresource, offset, unrestricted_copy_pitch).value();
        return location;
    };
    const auto repack = [&](const Image& image, bool to_scratch) {
        const auto copy = [&](u64 native, u64 guest, u64 bytes) {
            if (to_scratch)
                commands->CopyBufferRegion(scratch, native, buffer, guest, bytes);
            else
                commands->CopyBufferRegion(buffer, guest, scratch, native, bytes);
        };
        const u32 mips = image.info.resources.levels;
        for (u32 mip = 0; mip < mips; ++mip) {
            for (u32 layer = 0; layer < image.native_layers; ++layer) {
                // Guest packs all layers of a mip together; D3D12 numbers all
                // mips of a layer together. Do not rely on identical traversal.
                const u32 subresource = mip + layer * mips;
                const auto& placed = image.footprints[subresource];
                const u64 pitch = placed.Footprint.RowPitch;
                const u64 row = image.row_bytes[subresource];
                const u64 total_rows = u64(image.rows[subresource]) * placed.Footprint.Depth;
                const u64 guest = offset + DmaGuestSubresourceOffset(image, subresource);
                if (row == pitch) {
                    copy(placed.Offset, guest, row * total_rows);
                } else {
                    for (u64 y = 0; y < total_rows; ++y)
                        copy(placed.Offset + y * pitch, guest + y * row, row);
                }
            }
        }
    };
    const auto scratch_written = [&] {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {scratch, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                              D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
        commands->ResourceBarrier(1, &barrier);
    };
    const auto old_source = source ? source->state : D3D12_RESOURCE_STATE_COMMON;
    const auto old_destination = destination ? destination->state : D3D12_RESOURCE_STATE_COMMON;
    if (scratch && !source) {
        repack(*destination, true);
        scratch_written();
    }
    if (source)
        Barrier(*source, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
    if (destination)
        Barrier(*destination, commands, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto& image = source ? *source : *destination;
    const u32 count = u32(image.footprints.size());
    for (u32 index = 0; index < count; ++index) {
        const auto from = source ? texture(*source, index) : footprint(*destination, index);
        const auto to = destination ? texture(*destination, index) : footprint(*source, index);
        commands->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    }
    if (scratch && !destination) {
        scratch_written();
        repack(*source, false);
    }
    if (source)
        Barrier(*source, commands, old_source);
    if (destination)
        Barrier(*destination, commands, old_destination);
}
ImageCache::Image* ImageCache::FindResolveSource(const VideoCore::ImageInfo& requested,
                                                 u32 first_layer, u32 layers,
                                                 bool partial_destination, bool uses_fmask) {
    if (!persistent || !requested.guest_address || !requested.guest_size || !layers ||
        !requested.resources.levels || requested.resources.levels > 16 ||
        requested.props.is_depth || requested.props.is_volume ||
        (requested.props.is_block &&
         (requested.num_samples != 1 || uses_fmask ||
          (partial_destination && ((requested.size.width | requested.size.height) & 3u)))))
        return nullptr;
    Image* selected{};
    for (auto& [key, image] : images) {
        if (!(image->written || image->stencil_written) ||
            !Overlaps(*image, requested.guest_address, requested.guest_size))
            continue;
        const auto& cached = image->info;
        if (selected || !image->written || image->stencil_written || !image->resident ||
            image->cpu_dirty || image->download_requested || image->invalidate_after_download ||
            image->logic_op || image->packed_a2_snorm_output || cached.props.is_depth ||
            cached.props.is_volume || cached.props.is_block != requested.props.is_block ||
            cached.props.is_pow2 != requested.props.is_pow2 ||
            cached.props.is_tiled != requested.props.is_tiled ||
            cached.pixel_format != requested.pixel_format || cached.type != requested.type ||
            cached.size != requested.size || cached.num_bits != requested.num_bits ||
            cached.num_samples != requested.num_samples || cached.pitch != requested.pitch ||
            cached.tile_mode != requested.tile_mode || cached.array_mode != requested.array_mode ||
            cached.alt_tile != requested.alt_tile ||
            cached.bank_swizzle != requested.bank_swizzle ||
            cached.micro_tiled_mips != requested.micro_tiled_mips ||
            cached.resources.levels != requested.resources.levels ||
            cached.resources.layers != requested.resources.layers ||
            cached.guest_size != requested.guest_size ||
            cached.meta_info.cmask_addr != requested.meta_info.cmask_addr ||
            cached.meta_info.fmask_addr != requested.meta_info.fmask_addr ||
            first_layer < image->base_layer)
            return nullptr;
        const u32 local = first_layer - image->base_layer;
        if (local >= image->native_layers || layers > image->native_layers - local)
            return nullptr;
        for (u32 mip = 0; mip < requested.resources.levels; ++mip) {
            const auto& a = cached.mips_layout[mip];
            const auto& b = requested.mips_layout[mip];
            if (a.size != b.size || a.offset != b.offset || a.pitch != b.pitch ||
                a.height != b.height)
                return nullptr;
        }
        if (cached.guest_address != requested.guest_address) {
            if (!canonicalize)
                return nullptr;
            const auto cached_id = canonicalize(cached.guest_address, cached.guest_size);
            const auto requested_id = canonicalize(requested.guest_address, requested.guest_size);
            if (!cached_id.physical || !requested_id.physical ||
                cached_id.address != requested_id.address)
                return nullptr;
        }
        const auto desc = image->Native()->GetDesc();
        const auto format = ConvertImageFormat(requested.pixel_format);
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            desc.Width != requested.size.width || desc.Height != requested.size.height ||
            desc.DepthOrArraySize != image->native_layers ||
            desc.MipLevels != requested.resources.levels ||
            desc.SampleDesc.Count != requested.num_samples ||
            !CompatibleTypelessView(desc.Format, format))
            return nullptr;
        if (image->msaa) {
            D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
            if (FAILED(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support,
                                                             sizeof(support))) ||
                (!CanResolveColorNatively(device->Device(), format, support.Support1,
                                          partial_destination, uses_fmask) &&
                 !CanResolveColorWithShader(support.Support1, desc.Flags)))
                return nullptr;
        }
        selected = image.get();
    }
    if (selected) {
        // GetImage(destination) must not evict the resident source before recording.
        selected->batch = batch;
        selected->age = ++age;
    }
    return selected;
}

ImageCache::Image* ImageCache::FindDepthStencilCopySource(const VideoCore::ImageInfo& requested,
                                                          u32 first_layer, u32 layers,
                                                          bool copy_depth, bool copy_stencil) {
    if (!persistent || !requested.num_samples || !requested.props.is_depth ||
        !requested.guest_address || !requested.guest_size || !layers ||
        u64(first_layer) + layers > requested.resources.layers ||
        (copy_stencil && !requested.props.has_stencil))
        return nullptr;

    const auto same_backing = [&](VAddr a, VAddr b, u64 size) {
        if (!a || !b || !size)
            return false;
        if (a == b)
            return true;
        if (!canonicalize)
            return false;
        const auto first = canonicalize(a, size);
        const auto second = canonicalize(b, size);
        return first.physical && second.physical && first.address == second.address;
    };
    Image* selected{};
    for (auto& [key, image] : images) {
        if (!(image->written || image->stencil_written) ||
            (!Overlaps(*image, requested.guest_address, requested.guest_size) &&
             !Overlaps(*image, requested.stencil_addr, requested.stencil_size)))
            continue;

        // A plane that wasn't written can reflect a distinct guest read address.
        // Only consume native copies of planes the GPU actually owns.
        if (selected || !image->has_depth || image->has_stencil != requested.props.has_stencil ||
            (copy_depth && !image->written) || (copy_stencil && !image->stencil_written) ||
            !image->resident || image->cpu_dirty || image->download_requested ||
            image->invalidate_after_download || image->logic_op ||
            bool(image->msaa) != (requested.num_samples > 1) || first_layer < image->base_layer ||
            u64(first_layer - image->base_layer) + layers > image->native_layers ||
            !MatchesDepthStencilStorage(image->info, requested) ||
            !same_backing(image->info.guest_address, requested.guest_address,
                          requested.guest_size) ||
            (image->has_stencil && !same_backing(image->info.stencil_addr, requested.stencil_addr,
                                                 requested.stencil_size)))
            return nullptr;

        const auto desc = image->Native()->GetDesc();
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            desc.Width != requested.size.width || desc.Height != requested.size.height ||
            desc.DepthOrArraySize != image->native_layers || desc.MipLevels != 1 ||
            desc.SampleDesc.Count != requested.num_samples ||
            !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            return nullptr;
        selected = image.get();
    }
    if (selected) {
        selected->batch = batch;
        selected->age = ++age;
    }
    return selected;
}

bool ImageCache::RequestDownloads(std::span<const ResourceCache::Range> ranges, bool all) {
    bool found{};
    for (auto& [key, image] : images) {
        if (!(image->written || image->stencil_written))
            continue;
        if (all || std::ranges::any_of(ranges, [&](const auto& range) {
                return Overlaps(*image, range.address, range.size);
            })) {
            image->download_requested = true;
            found = true;
        }
    }
    return found;
}
bool ImageCache::InvalidateCpu(std::span<const ResourceCache::Range> ranges, bool all,
                               const Image* preserve) {
    bool changed{};
    for (auto& [key, image] : images) {
        if (image.get() == preserve)
            continue;
        if (!(all || std::ranges::any_of(ranges, [&](const auto& range) {
                  return Overlaps(*image, range.address, range.size);
              })))
            continue;
        if (image->written || image->stencil_written)
            throw std::runtime_error("CPU invalidation requires GPU image writeback first");
        changed |= image->resident && !image->cpu_dirty;
        image->cpu_dirty = true;
        image->resident = false;
        image->guest.clear();
        image->stencil_guest.clear();
        ++statistics.cpu_invalidations;
    }
    return changed;
}
u64 ImageCache::MemoryBytes() const {
    u64 bytes = native_bytes + allocator.Stats().live_bytes + transfers.MemoryBytes() +
                upload_scratch.capacity();
    if (tilizer)
        bytes += tilizer->MemoryBytes();
    for (const auto& [key, image] : images)
        bytes += image->guest.capacity() + image->linear.capacity() +
                 image->stencil_guest.capacity() + image->stencil_linear.capacity();
    return bytes;
}
void ImageCache::ReclaimResolveScratch() {
    const u64 completed = device->CompletedValue();
    std::erase_if(retired_resolve_scratch,
                  [completed](const auto& resource) { return resource.first <= completed; });
}
void ImageCache::TrimMemory(u64 target, bool writeback) {
    ReclaimResolveScratch();
    if (MemoryBytes() > target)
        std::vector<u8>{}.swap(upload_scratch);
    while (MemoryBytes() > target && !images.empty()) {
        auto oldest = images.end();
        for (auto it = images.begin(); it != images.end(); ++it)
            if ((!(it->second->written || it->second->stencil_written) ||
                 (writeback && persistent && synchronize)) &&
                (oldest == images.end() || it->second->age < oldest->second->age))
                oldest = it;
        if (oldest == images.end())
            break;
        if (oldest->second->written || oldest->second->stencil_written) {
            Synchronize(*oldest->second);
            if (oldest->second->written || oldest->second->stencil_written)
                break;
        }
        cpu_bytes -= (oldest->second->has_depth ? u64(oldest->second->info.guest_size) * 2 : 0) +
                     (oldest->second->has_stencil ? u64(oldest->second->info.stencil_size) * 2 : 0);
        native_bytes -= oldest->second->allocation_bytes;
        images.erase(oldest);
    }
    if (MemoryBytes() > target) {
        transfers.TrimMemory();
        if (tilizer)
            tilizer->TrimMemory();
    }
}
void ImageCache::BeginBatch() {
    if (!async_recording)
        device->WaitForGpu();
    ReclaimResolveScratch();
    if (tilizer)
        tilizer->BeginBatch();
    ++batch;
}
ImageCache::Image& ImageCache::GetImage(const VideoCore::ImageInfo& info, DXGI_FORMAT format,
                                        D3D12_RESOURCE_FLAGS flags, u32 base_layer, u32 layer_count,
                                        bool logic_op, u32 logic_mask, bool blending_enabled,
                                        bool depth_stencil_enabled, bool alpha_to_coverage_enabled,
                                        bool packed_a2_snorm_output,
                                        const ImageMigration& migrate_image) {
    if (!VideoCore::SupportsRgb96Tiling(info))
        throw std::runtime_error("D3D12 RGB96 tiled images require thin/depth 1D micro-tiling");
    if (!logic_op && !packed_a2_snorm_output)
        logic_mask = 0;
    if (packed_a2_snorm_output &&
        (logic_op || info.pixel_format != vk::Format::eA2B10G10R10SnormPack32 ||
         !(flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)))
        throw std::runtime_error("Invalid D3D12 packed A2 SNORM output image mode");
    const u32 converted_guest_bytes = ConvertedColorGuestBytes(info.pixel_format);
    if (converted_guest_bytes &&
        (info.num_bits != converted_guest_bytes * 8 || info.props.is_depth || info.props.is_block ||
         (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)))
        throw std::runtime_error("Invalid D3D12 converted color layout or UAV usage");
    const bool has_stencil =
        info.props.is_depth && info.props.has_stencil && info.stencil_addr != 0;
    // ImageInfo aliases the stencil backing into guest_address when Z is invalid and marks it
    // as an 8-bit image; do not interpret that same byte range as a depth plane.
    const bool has_depth = !info.props.is_depth || (info.guest_address != 0 && info.num_bits != 8);
    if (!info.props.is_depth && (info.stencil_addr || info.stencil_size)) {
        throw std::runtime_error(
            "D3D12 guest image requires unsupported metadata, samples or layout");
    }
    if (!has_depth && !has_stencil) {
        throw std::runtime_error(
            "D3D12 guest image requires unsupported metadata, samples or layout");
    }
    if (has_stencil) {
        if (!info.stencil_size || info.stencil_size > 64 * 1024 * 1024 || info.props.is_volume ||
            info.resources.levels != 1) {
            throw std::runtime_error(
                "D3D12 guest stencil requires unsupported metadata, samples or layout");
        }
    }
    if (has_depth) {
        if (!info.guest_address || !info.guest_size || info.guest_size > 64 * 1024 * 1024)
            throw std::runtime_error(
                "D3D12 guest image requires unsupported metadata, samples or layout");
    } else if (!info.props.is_depth) {
        throw std::runtime_error(
            "D3D12 guest image requires unsupported metadata, samples or layout");
    }
    if (!info.size.width || !info.size.height || info.size.width > 16384 ||
        info.size.height > 16384 || !info.size.depth || info.size.depth > 2048 ||
        (!info.props.is_volume && info.size.depth != 1) || !info.resources.levels ||
        info.resources.levels > 16 || !info.resources.layers || info.resources.layers > 2048 ||
        !std::has_single_bit(info.num_samples) || info.num_samples > 16)
        throw std::runtime_error(
            "D3D12 guest image requires unsupported metadata, samples or layout");
    if (base_layer >= info.resources.layers)
        throw std::runtime_error("Guest image base layer exceeds allocation");
    if (!layer_count)
        layer_count = info.resources.layers - base_layer;
    if (layer_count > info.resources.layers - base_layer)
        throw std::runtime_error("Guest image layer count exceeds allocation");
    if (info.props.is_volume && (base_layer || layer_count != 1 || info.resources.layers != 1))
        throw std::runtime_error("Invalid D3D12 volume image layer selection");
    const bool multisampled = info.num_samples > 1;
    DXGI_FORMAT view_format = logic_op || packed_a2_snorm_output
                                  ? DXGI_FORMAT_R32G32B32A32_UINT
                                  : ConvertImageFormat(info.pixel_format);
    const bool packed_rgb16_guest = IsPackedRgb16Format(info.pixel_format);
    bool packed_msaa_sample_count_checked = false;
    if (packed_rgb16_guest) {
        if (info.props.is_block || info.props.is_depth || info.num_bits != 16 ||
            (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            throw std::runtime_error(
                "D3D12 packed RGB16 image has an incompatible layout or usage");
        if (multisampled && logic_op)
            throw std::runtime_error("D3D12 packed RGB16 MSAA with logic-op is not supported");
    }
    if (IsExpandedRgb96Format(info.pixel_format)) {
        const auto forbidden_flags =
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if (info.num_bits != 96 || info.props.is_block || info.props.is_depth || logic_op ||
            (flags & forbidden_flags))
            throw std::runtime_error("D3D12 RGB96 images cannot use guest UAV or depth views");
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{view_format};
        winrt::check_hresult(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                   &support, sizeof(support)));
        const auto texture_support = info.props.is_volume ? D3D12_FORMAT_SUPPORT1_TEXTURE3D
                                                          : D3D12_FORMAT_SUPPORT1_TEXTURE2D;
        if (!(support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) ||
            !(support.Support1 & texture_support))
            throw std::runtime_error(
                "D3D12 device lacks shader-load texture support for expanded RGB96 images");
        if (multisampled) {
            const auto transfer_format = GetMsaaFormat(view_format, false).transfer;
            D3D12_FEATURE_DATA_FORMAT_SUPPORT transfer_support{transfer_format};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, &transfer_support, sizeof(transfer_support)));
            if (!(transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) ||
                !(transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET))
                throw std::runtime_error(
                    "D3D12 device lacks RGB96 multisample transfer-view support");
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS transfer_quality{transfer_format,
                                                                           info.num_samples};
            winrt::check_hresult(
                device->Device()->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                      &transfer_quality, sizeof(transfer_quality)));
            if (!transfer_quality.NumQualityLevels)
                throw std::runtime_error(
                    "D3D12 device lacks RGB96 multisample transfer-view quality levels");
        }
        format = view_format;
    }
    if (IsCpuPackedConversionFormat(info.pixel_format)) {
        const bool packed_r5 = IsPackedR5G5B5A1(info.pixel_format);
        const bool packed_a2_sint = info.pixel_format == vk::Format::eA2B10G10R10SintPack32;
        const bool packed_a2_snorm = info.pixel_format == vk::Format::eA2B10G10R10SnormPack32;
        const bool packed_a2_msaa_target = packed_a2_sint && multisampled &&
                                           (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
                                           !logic_op;
        const bool packed_a2_snorm_msaa_read =
            packed_a2_snorm && multisampled && !(flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        const bool packed_a2_snorm_msaa_target = packed_a2_snorm && multisampled &&
                                                 packed_a2_snorm_output &&
                                                 (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        const bool packed_a2_snorm_logic_msaa_target =
            packed_a2_snorm && multisampled && logic_op &&
            (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        const u32 expected_bits = packed_r5 ? 16 : 32;
        if (info.props.is_block || info.props.is_depth || info.num_bits != expected_bits ||
            (logic_op && !packed_r5 && !packed_a2_sint && !packed_a2_snorm) ||
            (logic_op && packed_a2_snorm && !(flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) ||
            (multisampled && !packed_r5 && !packed_a2_msaa_target && !packed_a2_snorm_msaa_read &&
             !packed_a2_snorm_msaa_target && !packed_a2_snorm_logic_msaa_target) ||
            (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            throw std::runtime_error(
                "D3D12 packed-format conversion rejects this depth/logic-op/MSAA use; MSAA "
                "supports R5, A2 SINT render targets, read-only A2 SNORM images, and gated A2 "
                "SNORM packed or logic-op render targets");
        if (!packed_r5 && (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) {
            if (packed_a2_snorm && packed_a2_snorm_output) {
                const PackedImageCapabilities::A2SnormRenderTargetUse usage{
                    .format_is_a2_snorm = true,
                    .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                    .samples = info.num_samples,
                    .render_target_enabled = true,
                    .codec_available = true,
                    .blending_enabled = blending_enabled,
                    .logic_op_enabled = logic_op,
                    .depth_enabled = depth_stencil_enabled || info.props.is_depth ||
                                     (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
                    .native_depth_stencil_path = packed_a2_snorm_output && depth_stencil_enabled,
                    .unordered_access = (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
                    .alpha_to_coverage_enabled = alpha_to_coverage_enabled,
                    .has_color_writes = logic_mask != 0,
                };
                if (!PackedImageCapabilities::CanUseA2SnormRenderTarget(usage))
                    throw std::runtime_error(
                        "D3D12 packed A2 SNORM output requires a 2D target with a supported "
                        "sample count "
                        "with a nonzero write mask and a compatible native depth/stencil path, "
                        "without blending, logic-op, UAV or alpha-to-coverage");
            } else if (packed_a2_snorm && logic_op) {
                const PackedImageCapabilities::A2SnormLogicOpUse usage{
                    .format_is_a2_snorm = true,
                    .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                    .samples = info.num_samples,
                    .render_target_enabled = true,
                    .logic_op_enabled = true,
                    .logic_op_codec_available = true,
                    .blending_enabled = blending_enabled,
                    .depth_enabled = depth_stencil_enabled || info.props.is_depth ||
                                     (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
                    .unordered_access = (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
                    .alpha_to_coverage_enabled = alpha_to_coverage_enabled,
                };
                if (!PackedImageCapabilities::CanUseA2SnormLogicOp(usage))
                    throw std::runtime_error(
                        "D3D12 A2 SNORM logic-op rejects unsupported dimensions, samples, "
                        "blending, depth/stencil, UAV or alpha-to-coverage");
            } else {
                const PackedImageCapabilities::A2SintRenderTargetUse usage{
                    .format_is_a2_sint = packed_a2_sint,
                    .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                    .samples = info.num_samples,
                    .logic_op_enabled = logic_op,
                    .logic_op_codec_available = packed_a2_sint,
                    .depth_enabled =
                        info.props.is_depth || (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL),
                    .unordered_access = (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
                };
                if (!PackedImageCapabilities::CanUseA2SintRenderTarget(usage))
                    throw std::runtime_error(
                        "D3D12 expanded A2 render targets require supported 2D SINT usage; "
                        "logic-op remains single-sample and blend/depth/UAV/alpha-to-coverage are "
                        "unsupported");
            }
        }
        format = view_format;
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{view_format};
        winrt::check_hresult(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                   &support, sizeof(support)));
        const auto texture_support = info.props.is_volume ? D3D12_FORMAT_SUPPORT1_TEXTURE3D
                                                          : D3D12_FORMAT_SUPPORT1_TEXTURE2D;
        if ((!multisampled && !(support.Support1 & (D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE |
                                                    D3D12_FORMAT_SUPPORT1_SHADER_LOAD))) ||
            !(support.Support1 & texture_support))
            throw std::runtime_error(
                "D3D12 device lacks sampling or texture-dimension support for the converted packed "
                "image format");
        if (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
            const bool typed_view =
                support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
            const bool typed_load = support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD;
            const bool typed_store = support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
            if (!packed_r5 || !typed_view || !typed_load || !typed_store)
                throw std::runtime_error(
                    "D3D12 packed-format UAV requires device-confirmed typed load and store");
        }
        if ((flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
            !(support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET))
            throw std::runtime_error(
                "D3D12 device lacks render-target support for the converted packed image");
        if (packed_a2_snorm_msaa_read) {
            const DXGI_FORMAT transfer_format = GetMsaaFormat(view_format, false).transfer;
            D3D12_FEATURE_DATA_FORMAT_SUPPORT transfer_support{transfer_format};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, &transfer_support, sizeof(transfer_support)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS image_quality{view_format,
                                                                        info.num_samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &image_quality, sizeof(image_quality)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS transfer_quality{transfer_format,
                                                                           info.num_samples};
            winrt::check_hresult(
                device->Device()->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                      &transfer_quality, sizeof(transfer_quality)));
            const PackedImageCapabilities::DeviceSupport image_capabilities{
                .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .multisample_render_target =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = image_quality.NumQualityLevels != 0,
            };
            const PackedImageCapabilities::DeviceSupport transfer_capabilities{
                .texture_2d = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .multisample_render_target = (transfer_support.Support1 &
                                              D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = transfer_quality.NumQualityLevels != 0,
            };
            const PackedImageCapabilities::A2SnormMultisampleReadUse use{
                .format_is_a2_snorm = packed_a2_snorm,
                .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                .samples = info.num_samples,
                .shader_resource_enabled = (flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0,
                .volume = info.props.is_volume,
                .render_target = (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0,
                .depth =
                    info.props.is_depth || (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0,
                .unordered_access = (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
                .logic_op = logic_op,
                .image_view = image_capabilities,
                .transfer_view = transfer_capabilities,
            };
            if (!PackedImageCapabilities::CanUseA2SnormMultisampleRead(use))
                throw std::runtime_error(
                    "D3D12 A2 SNORM multisample sampling requires supported read-only 2D FLOAT "
                    "and UINT transfer views at the requested sample count");
            packed_msaa_sample_count_checked = true;
        }
        if (packed_a2_snorm_msaa_target || packed_a2_snorm_logic_msaa_target) {
            const DXGI_FORMAT transfer_format = GetMsaaFormat(view_format, false).transfer;
            D3D12_FEATURE_DATA_FORMAT_SUPPORT transfer_support{transfer_format};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, &transfer_support, sizeof(transfer_support)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS view_quality{view_format,
                                                                       info.num_samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &view_quality, sizeof(view_quality)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS transfer_quality{transfer_format,
                                                                           info.num_samples};
            winrt::check_hresult(
                device->Device()->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                      &transfer_quality, sizeof(transfer_quality)));
            const PackedImageCapabilities::DeviceSupport render_target_capabilities{
                .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_render_target =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = view_quality.NumQualityLevels != 0,
            };
            const PackedImageCapabilities::DeviceSupport transfer_capabilities{
                .texture_2d = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .multisample_render_target = (transfer_support.Support1 &
                                              D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = transfer_quality.NumQualityLevels != 0,
            };
            if (!PackedImageCapabilities::CanUseA2SnormMultisampleRenderTarget(
                    info.num_samples, render_target_capabilities, transfer_capabilities))
                throw std::runtime_error(
                    "D3D12 device lacks A2 SNORM multisample target, transfer-view or quality "
                    "support for the requested count");
            packed_msaa_sample_count_checked = true;
        }
        if (packed_a2_msaa_target) {
            const DXGI_FORMAT transfer_format = GetMsaaFormat(view_format, false).transfer;
            D3D12_FEATURE_DATA_FORMAT_SUPPORT transfer_support{transfer_format};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, &transfer_support, sizeof(transfer_support)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS view_quality{view_format,
                                                                       info.num_samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &view_quality, sizeof(view_quality)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS transfer_quality{transfer_format,
                                                                           info.num_samples};
            winrt::check_hresult(
                device->Device()->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                      &transfer_quality, sizeof(transfer_quality)));
            const PackedImageCapabilities::DeviceSupport render_target_capabilities{
                .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_render_target =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = view_quality.NumQualityLevels != 0,
            };
            const PackedImageCapabilities::DeviceSupport transfer_capabilities{
                .texture_2d = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .multisample_render_target = (transfer_support.Support1 &
                                              D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = transfer_quality.NumQualityLevels != 0,
            };
            if (!PackedImageCapabilities::CanUseA2SintMultisampleRenderTarget(
                    render_target_capabilities, transfer_capabilities))
                throw std::runtime_error(
                    "D3D12 device lacks A2 SINT multisample target, transfer-view or quality "
                    "support for the requested count");
            packed_msaa_sample_count_checked = true;
        }
    }
    if (packed_rgb16_guest && !logic_op && (!IsPackedR5G5B5A1(info.pixel_format) || multisampled)) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{view_format};
        winrt::check_hresult(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                   &support, sizeof(support)));
        PackedImageCapabilities::DeviceSupport capabilities{
            .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
            .texture_3d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE3D) != 0,
            .shader_sample = (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) != 0,
            .shader_load = (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
            .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
            .blendable = (support.Support1 & D3D12_FORMAT_SUPPORT1_BLENDABLE) != 0,
            .typed_uav_view =
                (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0,
            .typed_uav_load = (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD) != 0,
            .typed_uav_store = (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) != 0,
            .multisample_load = (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
            .multisample_render_target =
                (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
            .multisample_resolve =
                (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE) != 0,
        };
        const auto texture_usage = info.props.is_volume ? PackedImageCapabilities::Usage::Texture3D
                                                        : PackedImageCapabilities::Usage::Texture2D;
        if (!PackedImageCapabilities::Supports(capabilities, texture_usage))
            throw std::runtime_error(
                "D3D12 device lacks texture-dimension support for a packed RGB16 image");
        if ((flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
            !PackedImageCapabilities::Supports(capabilities,
                                               PackedImageCapabilities::Usage::RenderTarget))
            throw std::runtime_error(
                "D3D12 device lacks render-target support for a packed RGB16 image");
        if ((flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
            !PackedImageCapabilities::Supports(capabilities,
                                               PackedImageCapabilities::Usage::TypedUav))
            throw std::runtime_error(
                "D3D12 packed RGB16 UAV requires device-confirmed typed view, load and store");
        if (multisampled) {
            const auto transfer_format = GetMsaaFormat(view_format, false).transfer;
            D3D12_FEATURE_DATA_FORMAT_SUPPORT transfer_support{transfer_format};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, &transfer_support, sizeof(transfer_support)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS view_quality{view_format,
                                                                       info.num_samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &view_quality, sizeof(view_quality)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS transfer_quality{transfer_format,
                                                                           info.num_samples};
            winrt::check_hresult(
                device->Device()->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                      &transfer_quality, sizeof(transfer_quality)));
            const bool sample_count_supported =
                view_quality.NumQualityLevels && transfer_quality.NumQualityLevels;
            capabilities.sample_count_supported = sample_count_supported;
            PackedImageCapabilities::DeviceSupport transfer_capabilities{
                .texture_2d = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load = capabilities.multisample_load,
                .sample_count_supported = sample_count_supported,
            };
            using PackedImageCapabilities::Supports;
            using PackedImageCapabilities::Usage;
            if (!Supports(capabilities, Usage::MultisampleRenderTarget))
                throw std::runtime_error(
                    "D3D12 device lacks packed RGB16 multisample render-target support or quality "
                    "levels");
            if (!Supports(transfer_capabilities, Usage::MultisampleTransfer))
                throw std::runtime_error(
                    "D3D12 device lacks packed RGB16 multisample sample-plane transfer support");
            packed_msaa_sample_count_checked = true;
        }
    }
    if (IsExpandedSrgbFormat(info.pixel_format)) {
        const auto srgb_format = info.pixel_format == vk::Format::eR8Srgb
                                     ? ExpandedSrgbImageFormat::Format::R8
                                     : ExpandedSrgbImageFormat::Format::R8G8;
        const u32 expected_bits = info.pixel_format == vk::Format::eR8Srgb ? 8 : 16;
        const auto rejected_flags =
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if (info.num_bits != expected_bits || info.props.is_depth || info.props.is_block ||
            logic_op || (flags & rejected_flags))
            throw std::runtime_error("D3D12 R8/RG8 sRGB expansion rejects incompatible format, "
                                     "logic-op, UAV or depth use");
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{view_format};
        winrt::check_hresult(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                   &support, sizeof(support)));
        const auto texture_support = info.props.is_volume ? D3D12_FORMAT_SUPPORT1_TEXTURE3D
                                                          : D3D12_FORMAT_SUPPORT1_TEXTURE2D;
        if (!(support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) ||
            !(support.Support1 & texture_support))
            throw std::runtime_error(
                "D3D12 device lacks sRGB sampling support for expanded R8/RG8 images");
        if (multisampled) {
            const auto transfer_format = GetMsaaFormat(view_format, false).transfer;
            D3D12_FEATURE_DATA_FORMAT_SUPPORT transfer_support{transfer_format};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, &transfer_support, sizeof(transfer_support)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS view_quality{view_format,
                                                                       info.num_samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &view_quality, sizeof(view_quality)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS transfer_quality{transfer_format,
                                                                           info.num_samples};
            winrt::check_hresult(
                device->Device()->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                      &transfer_quality, sizeof(transfer_quality)));
            const ExpandedSrgbImagePolicy::DeviceSupport guest_capabilities{
                .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_sample = (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) != 0,
                .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .multisample_render_target =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = view_quality.NumQualityLevels != 0,
            };
            const ExpandedSrgbImagePolicy::DeviceSupport transfer_capabilities{
                .texture_2d = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .multisample_render_target = (transfer_support.Support1 &
                                              D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = transfer_quality.NumQualityLevels != 0,
            };
            const ExpandedSrgbImagePolicy::MultisampleUse use{
                .format = srgb_format,
                .guest_bits = info.num_bits,
                .samples = info.num_samples,
                .mip_levels = info.resources.levels,
                .image_2d = IsImage2D(info.type),
                .volume = info.props.is_volume,
                .logic_op = logic_op,
                .unordered_access = (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0,
                .guest_view = guest_capabilities,
                .transfer_view = transfer_capabilities,
            };
            if (!ExpandedSrgbImagePolicy::SupportsMultisample(use))
                throw std::runtime_error(
                    "D3D12 R8/RG8 sRGB MSAA requires a 2D single-mip image and confirmed guest/"
                    "UINT-view load, RTV and exact sample-count support");
        } else if ((flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
                   !(support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET)) {
            throw std::runtime_error(
                "D3D12 device lacks sRGB render-target support for expanded R8/RG8 images");
        }
    }
    if (logic_op) {
        GetLogicOpFormat(ConvertFormat(info.pixel_format),
                         GetLogicOpPackedFormat(info.pixel_format));
        format = view_format;
    }
    const bool promoted_depth = has_stencil && info.pixel_format == vk::Format::eD16UnormS8Uint;
    DXGI_FORMAT dsv_format = view_format;
    if ((flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && IsPackedColorStorage(view_format) &&
        (multisampled ||
         !SupportsPackedColorStorage(device->Device(), view_format, info.props.is_volume, false)))
        throw std::runtime_error("D3D12 device cannot allocate a packed color storage image");
    if (info.props.is_depth && !has_stencil) {
        if (view_format == DXGI_FORMAT_D16_UNORM)
            format = DXGI_FORMAT_R16_TYPELESS;
        else if (view_format == DXGI_FORMAT_D32_FLOAT)
            format = DXGI_FORMAT_R32_TYPELESS;
    }
    if (!info.props.is_depth && !multisampled && !logic_op) {
        if (IsExpandedRgb96Format(info.pixel_format) &&
            (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) {
            D3D12_FEATURE_DATA_FORMAT_SUPPORT support{view_format};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                       &support, sizeof(support)));
            if (!(support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET))
                throw std::runtime_error("D3D12 RGB96 carrier format is not renderable");
        }
        format = TypelessFormat(format);
    }
    if (has_stencil) {
        const auto supported = [&](DXGI_FORMAT candidate) {
            const auto [entry, inserted] =
                depth_stencil_support.try_emplace({candidate, info.num_samples}, false);
            if (inserted)
                entry->second =
                    SupportsPlanarDepthStencil(device->Device(), candidate, info.num_samples);
            return entry->second;
        };
        // Like Vulkan, D16S8 can use either a wider UNORM or a float depth backing.
        // Stencil-only attachments can also use either family. Do not demote
        // a guest D32 float depth plane to 24-bit UNORM.
        if ((promoted_depth || !has_depth) && !supported(view_format))
            view_format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        if (!supported(view_format))
            throw std::runtime_error("Guest depth/stencil format or sample count is unsupported");
        dsv_format = view_format;
        format = TypelessFormat(dsv_format);
        flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    }
    if (info.props.is_depth) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT format_support{dsv_format};
        winrt::check_hresult(device->Device()->CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT, &format_support, sizeof(format_support)));
        constexpr auto required_support =
            D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL;
        if ((format_support.Support1 & required_support) != required_support) {
            throw std::runtime_error(
                "D3D12 device lacks texture/DSV support for guest depth format");
        }
    }
    MsaaFormat msaa_format{};
    if (multisampled) {
        if (info.resources.levels != 1 || info.props.is_volume || info.size.height == 0 ||
            (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
            layer_count * info.num_samples > 2048)
            throw std::runtime_error("Invalid D3D12 multisample image dimensions or UAV usage");
        msaa_format = GetMsaaFormat(view_format, info.props.is_depth);
        if (!packed_msaa_sample_count_checked && !has_stencil) {
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS quality{view_format, info.num_samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &quality, sizeof(quality)));
            if (!quality.NumQualityLevels)
                throw std::runtime_error("Guest sample count is unsupported for this D3D12 format");
        }
        flags |= info.props.is_depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                                     : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        format = msaa_format.resource;
    }
    const auto stencil_identity =
        has_stencil ? (canonicalize ? canonicalize(info.stencil_addr, info.stencil_size)
                                    : ResourceCache::Identity{info.stencil_addr, false})
                    : ResourceCache::Identity{0, false};
    const auto identity = has_depth
                              ? (canonicalize ? canonicalize(info.guest_address, info.guest_size)
                                              : ResourceCache::Identity{info.guest_address, false})
                              : ResourceCache::Identity{0, false};
    std::vector<u64> key{identity.address,      info.guest_size,   info.size.width,
                         info.size.height,      info.pitch,        info.resources.levels,
                         info.resources.layers, u64(format),       u64(flags),
                         u64(info.tile_mode),   info.bank_swizzle, u64(info.alt_tile)};
    key.insert(key.end(),
               {base_layer, layer_count, u64(logic_op), logic_mask, u64(packed_a2_snorm_output)});
    if (logic_op || packed_a2_snorm_output || IsCpuPackedConversionFormat(info.pixel_format) ||
        IsExpandedSrgbFormat(info.pixel_format) || IsExpandedRgb96Format(info.pixel_format))
        key.push_back(u64(info.pixel_format));
    key.insert(key.end(), {info.size.depth, u64(info.type), info.props.is_volume});
    key.insert(key.end(), {info.num_samples, u64(view_format)});
    const size_t view_format_key = key.size() - 1;
    key.push_back(identity.physical);
    key.insert(key.end(), {stencil_identity.address, u64(info.stencil_size)});
    key.push_back(stencil_identity.physical);
    key.insert(key.end(), {u64(has_stencil), u64(has_depth), u64(promoted_depth)});
    key.insert(key.end(), {u64(info.meta_info.cmask_addr), u64(info.meta_info.fmask_addr),
                           u64(info.meta_info.htile_addr)});
    for (u32 mip = 0; mip < info.resources.levels; ++mip) {
        const auto& layout = info.mips_layout[mip];
        key.insert(key.end(), {layout.size, layout.pitch, layout.height, layout.offset});
    }
    key.push_back(u64(info.micro_tiled_mips));
    key.push_back((IsCpuPackedConversionFormat(info.pixel_format) ||
                   IsExpandedRgb96Format(info.pixel_format) ||
                   IsExpandedSrgbFormat(info.pixel_format))
                      ? u64(info.pixel_format)
                      : 0);
    key.insert(key.end(), {info.num_bits, u64(info.array_mode), info.props.is_tiled,
                           info.props.is_block, info.props.is_pow2, info.props.is_depth});
    auto found = images.find(key);
    if (persistent) {
        const auto priority = [](const Image& image) {
            return (image.written || image.stencil_written) ? 2
                   : image.resident && !image.cpu_dirty     ? 1
                                                            : 0;
        };
        for (auto candidate = images.begin();
             candidate != images.end() && (found == images.end() || priority(*found->second) < 2);
             ++candidate) {
            const auto& other = candidate->first;
            if (candidate == found || other.size() != key.size())
                continue;
            bool compatible = true;
            for (size_t index = 0; index < key.size(); ++index) {
                if (index != 7 && index != 8 && index != view_format_key &&
                    other[index] != key[index]) {
                    compatible = false;
                    break;
                }
            }
            if (!compatible)
                continue;
            const auto description = candidate->second->Native()->GetDesc();
            const DXGI_FORMAT candidate_view_format =
                candidate->second->logic_op || candidate->second->packed_a2_snorm_output
                    ? DXGI_FORMAT_R32G32B32A32_UINT
                    : ConvertImageFormat(candidate->second->info.pixel_format);
            const bool format_compatible =
                CompatibleImageViews(description.Format, candidate_view_format, view_format);
            if (candidate->second->info.props.is_depth == info.props.is_depth &&
                (info.props.is_depth || MatchesColorEncoding(candidate->second->info, info)) &&
                (description.Flags & flags) == flags && format_compatible &&
                (found == images.end() ||
                 priority(*candidate->second) > priority(*found->second))) {
                found = candidate;
            }
        }
    }
    Image* migration_source{};
    const auto same_backing_start = [&](VAddr to, ResourceCache::Identity to_id, VAddr from,
                                        u64 from_size) {
        if (to == from)
            return true;
        if (!to_id.physical || !canonicalize)
            return false;
        try {
            const auto origin = canonicalize(from, from_size);
            return origin.physical && origin.address == to_id.address;
        } catch (const std::runtime_error&) {
            // Fragmented or stale mappings must use normal cache synchronization.
            return false;
        }
    };
    const auto same_primary_backing = [&](const Image& other) {
        return same_backing_start(info.guest_address, identity, other.info.guest_address,
                                  other.info.guest_size);
    };
    const bool destination_dirty =
        found != images.end() && (found->second->written || found->second->stencil_written);
    if (persistent && migrate_image && !logic_op && !packed_a2_snorm_output && has_depth &&
        !destination_dirty) {
        for (const auto& [other_key, other] : images) {
            if (!(other->written || other->stencil_written) ||
                (!Overlaps(*other, info.guest_address, info.guest_size) &&
                 !Overlaps(*other, info.stencil_addr, info.stencil_size)))
                continue;
            const bool same_layers =
                other->base_layer == base_layer && other->native_layers == layer_count;
            const bool whole_allocations = !other->base_layer && !base_layer &&
                                           other->native_layers == other->info.resources.layers &&
                                           layer_count == info.resources.layers;
            const bool contained_layers =
                other->base_layer >= base_layer &&
                u64(other->base_layer) + other->native_layers <= u64(base_layer) + layer_count;
            const bool color_depth =
                same_layers && MatchesColorDepthAlias(other->info, info, format);
            const bool color_msaa_depth = contained_layers &&
                                          (MatchesColorMsaaDepthLayout(other->info, info) ||
                                           MatchesColorMsaaDepthLayout(info, other->info)) &&
                                          same_primary_backing(*other);
            const bool array_volume = whole_allocations &&
                                      MatchesVolumeAliasPrefix(other->info, info) &&
                                      same_primary_backing(*other);
            const bool same_color_storage = contained_layers &&
                                            MatchesColorStoragePrefix(other->info, info) &&
                                            same_primary_backing(*other);
            const bool color_mip =
                !same_color_storage &&
                FindColorMipTarget(*other, info, base_layer, layer_count).has_value();
            const bool same_depth_storage =
                contained_layers && other->has_depth && other->has_stencil == has_stencil &&
                MatchesDepthStencilStorage(other->info, info) && same_primary_backing(*other) &&
                (!has_stencil ||
                 same_backing_start(info.stencil_addr, stencil_identity, other->info.stencil_addr,
                                    other->info.stencil_size));
            if (migration_source || other->logic_op || other->packed_a2_snorm_output ||
                !other->resident || other->cpu_dirty || other->download_requested ||
                other->invalidate_after_download ||
                (!color_msaa_depth && other->Native()->GetDesc().Format != format) ||
                (!same_depth_storage && (!other->written || other->stencil_written ||
                                         (!color_depth && !color_msaa_depth && !array_volume &&
                                          !same_color_storage && !color_mip)))) {
                migration_source = nullptr;
                break;
            }
            migration_source = other.get();
        }
        if (migration_source)
            migration_source->batch = batch;
    }
    if (persistent) {
        for (auto& [other_key, other] : images)
            if ((other->written || other->stencil_written) && other.get() != migration_source &&
                (found == images.end() || other.get() != found->second.get()) &&
                (Overlaps(*other, info.guest_address, info.guest_size) ||
                 Overlaps(*other, info.stencil_addr, info.stencil_size)))
                Synchronize(*other);
    }
    const auto finish_migration = [&](Image& destination) -> Image& {
        if (migration_source && !migrate_image(*migration_source, destination))
            Synchronize(*migration_source);
        return destination;
    };
    if (found != images.end()) {
        found->second->batch = batch;
        found->second->age = ++age;
        found->second->info = info;
        return finish_migration(*found->second);
    }
    D3D12_RESOURCE_DESC desc{};
    const bool one_dimensional =
        info.type == AmdGpu::ImageType::Color1D || info.type == AmdGpu::ImageType::Color1DArray;
    if (one_dimensional && info.size.height != 1)
        throw std::runtime_error("Invalid D3D12 1D image height");
    desc.Dimension = info.props.is_volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D
                                          : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = info.size.width;
    desc.Height = info.size.height;
    desc.DepthOrArraySize = info.props.is_volume ? info.size.depth : layer_count;
    desc.MipLevels = info.resources.levels;
    desc.Format = format;
    desc.SampleDesc.Count = info.num_samples;
    desc.Flags = flags;
    auto result = std::make_unique<Image>();
    result->info = info;
    result->logic_op = logic_op;
    result->packed_a2_snorm_output = packed_a2_snorm_output;
    result->logic_mask = logic_mask;
    result->base_layer = base_layer;
    result->native_layers = layer_count;
    result->has_stencil = has_stencil;
    result->has_depth = has_depth;
    result->promoted_depth = promoted_depth;
    result->dsv_format = has_stencil ? dsv_format : DXGI_FORMAT_UNKNOWN;
    D3D12_RESOURCE_DESC staging = desc;
    if (info.props.is_depth && !has_stencil)
        staging.Format = view_format;
    D3D12_RESOURCE_DESC stencil_planes_desc{};
    if (multisampled) {
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
            throw std::runtime_error("D3D12 multisampling requires a 2D image");
        staging.SampleDesc.Count = 1;
        staging.DepthOrArraySize = layer_count * info.num_samples;
        staging.Format = msaa_format.transfer;
        staging.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        result->msaa = std::make_unique<MsaaTransfer::Resources>();
        if (has_stencil) {
            stencil_planes_desc = staging;
            stencil_planes_desc.Format = DXGI_FORMAT_R8_UINT;
        }
    }
    const UINT count = info.resources.levels * layer_count * info.num_samples;
    u64 bytes = 0;
    u64 stencil_bytes = 0;
    if (has_stencil && !multisampled) {
        const UINT plane_count = info.resources.levels * layer_count;
        result->footprints.resize(has_depth ? plane_count : 0);
        result->rows.resize(has_depth ? plane_count : 0);
        result->row_bytes.resize(has_depth ? plane_count : 0);
        result->stencil_footprints.resize(plane_count);
        result->stencil_rows.resize(plane_count);
        result->stencil_row_bytes.resize(plane_count);
        // Query native plane footprints instead of fabricating unrelated texture descs.
        // Each plane owns its own staging buffer and starts at byte zero.
        if (has_depth) {
            device->Device()->GetCopyableFootprints(&desc, 0, plane_count, 0,
                                                    result->footprints.data(), result->rows.data(),
                                                    result->row_bytes.data(), &bytes);
        }
        device->Device()->GetCopyableFootprints(
            &desc, plane_count, plane_count, 0, result->stencil_footprints.data(),
            result->stencil_rows.data(), result->stencil_row_bytes.data(), &stencil_bytes);
    } else if (has_stencil) {
        result->footprints.resize(has_depth ? count : 0);
        result->rows.resize(has_depth ? count : 0);
        result->row_bytes.resize(has_depth ? count : 0);
        result->stencil_footprints.resize(count);
        result->stencil_rows.resize(count);
        result->stencil_row_bytes.resize(count);
        if (has_depth) {
            device->Device()->GetCopyableFootprints(&staging, 0, count, 0,
                                                    result->footprints.data(), result->rows.data(),
                                                    result->row_bytes.data(), &bytes);
        }
        device->Device()->GetCopyableFootprints(
            &stencil_planes_desc, 0, count, 0, result->stencil_footprints.data(),
            result->stencil_rows.data(), result->stencil_row_bytes.data(), &stencil_bytes);
    } else {
        result->footprints.resize(count);
        result->rows.resize(count);
        result->row_bytes.resize(count);
        device->Device()->GetCopyableFootprints(&staging, 0, count, 0, result->footprints.data(),
                                                result->rows.data(), result->row_bytes.data(),
                                                &bytes);
    }
    const u64 allocation = device->Device()->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
    u64 extra =
        multisampled ? device->Device()->GetResourceAllocationInfo(0, 1, &staging).SizeInBytes : 0;
    u64 stencil_extra = 0;
    if (multisampled && has_stencil) {
        stencil_extra =
            device->Device()->GetResourceAllocationInfo(0, 1, &stencil_planes_desc).SizeInBytes;
    }
    if (allocation == UINT64_MAX || extra == UINT64_MAX || stencil_extra == UINT64_MAX ||
        bytes > 256ULL * 1024 * 1024 || stencil_bytes > 256ULL * 1024 * 1024)
        throw std::runtime_error(fmt::format(
            "Unsupported D3D12 image allocation or footprint: {}x{}x{} levels={} layers={} "
            "samples={} format={:#x} view={:#x} flags={:#x} tile={} guest={:#x}:{} "
            "stencil={:#x}:{} "
            "allocation={} extra={} stencil_extra={} bytes={} stencil_bytes={}",
            info.size.width, info.size.height, info.size.depth, info.resources.levels,
            info.resources.layers, info.num_samples, u32(desc.Format), u32(view_format),
            static_cast<u32>(desc.Flags), u64(info.tile_mode), info.guest_address, info.guest_size,
            info.stencil_addr, info.stencil_size, allocation, extra, stencil_extra, bytes,
            stencil_bytes));
    result->staging_bytes = bytes;
    result->stencil_staging_bytes = stencil_bytes;
    const u64 cpu_required =
        (has_depth ? u64(info.guest_size) * 2 : 0) + (has_stencil ? u64(info.stencil_size) * 2 : 0);
    EnsureSpace(allocation + extra + stencil_extra, cpu_required, true);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_CLEAR_VALUE clear{};
    clear.Format = has_stencil ? dsv_format : view_format;
    clear.DepthStencil.Depth = 1.f;
    winrt::check_hresult(Core::Uwp::AllocateMemory([&] {
        return device->Device()->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
            (multisampled && info.props.is_depth) || has_stencil ? &clear : nullptr,
            IID_PPV_ARGS(&result->native));
    }));
    result->allocation_bytes = allocation + extra + stencil_extra;
    if (multisampled) {
        winrt::check_hresult(Core::Uwp::AllocateMemory([&] {
            return device->Device()->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &staging,
                                                             D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                             IID_PPV_ARGS(&result->msaa->planes));
        }));
        if (has_stencil) {
            winrt::check_hresult(Core::Uwp::AllocateMemory([&] {
                return device->Device()->CreateCommittedResource(
                    &heap, D3D12_HEAP_FLAG_NONE, &stencil_planes_desc, D3D12_RESOURCE_STATE_COMMON,
                    nullptr, IID_PPV_ARGS(&result->msaa->stencil_planes));
            }));
        }
        auto& resources = *result->msaa;
        resources.descriptors.Initialize(device->Device(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                         2, true);
        resources.targets.Initialize(device->Device(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, count,
                                     false);
        resources.depth_targets.Initialize(device->Device(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                                           layer_count, false);
        static_cast<void>(resources.descriptors.Allocate(2));
        static_cast<void>(resources.targets.Allocate(count));
        static_cast<void>(resources.depth_targets.Allocate(layer_count));
        if (has_stencil) {
            resources.stencil_descriptors.Initialize(
                device->Device(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, true);
            static_cast<void>(resources.stencil_descriptors.Allocate(2));
        }
    }
    result->age = ++age;
    result->batch = batch;
    auto& output = *result;
    images.emplace(std::move(key), std::move(result));
    native_bytes += output.allocation_bytes;
    cpu_bytes +=
        (has_depth ? u64(info.guest_size) * 2 : 0) + (has_stencil ? u64(info.stencil_size) * 2 : 0);
    return finish_migration(output);
}
void ImageCache::EnsureSpace(u64 required, u64 cpu_required, bool inserting) {
    const auto exceeds_budget = [&] {
        const auto stats = allocator.Stats();
        return stats.live_bytes > stats.budget_bytes ||
               native_bytes > stats.budget_bytes - stats.live_bytes ||
               required > stats.budget_bytes - stats.live_bytes - native_bytes;
    };
    while ((inserting && images.size() >= image_limit) || exceeds_budget() ||
           cpu_required > 256ULL * 1024 * 1024 - cpu_bytes) {
        auto oldest = images.end();
        for (auto it = images.begin(); it != images.end(); ++it)
            if (it->second->batch != batch &&
                (persistent || (!it->second->written && !it->second->stencil_written)) &&
                (oldest == images.end() || it->second->age < oldest->second->age))
                oldest = it;
        if (oldest == images.end())
            throw std::runtime_error("D3D12 image cache budget exhausted");
        if (persistent)
            Synchronize(*oldest->second);
        cpu_bytes -= (oldest->second->has_depth ? u64(oldest->second->info.guest_size) * 2 : 0) +
                     (oldest->second->has_stencil ? u64(oldest->second->info.stencil_size) * 2 : 0);
        native_bytes -= oldest->second->allocation_bytes;
        images.erase(oldest);
    }
}
void ImageCache::EnsureStaging(Image& image, bool download) {
    const auto heap = download ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_UPLOAD;
    auto& resource = download ? image.readback : image.upload;
    if (image.has_depth && !resource.Get())
        resource = transfer_pool->Acquire(image.staging_bytes, heap);
    auto& stencil_resource = download ? image.stencil_readback : image.stencil_upload;
    if (image.has_stencil && !stencil_resource.Get())
        stencil_resource = transfer_pool->Acquire(image.stencil_staging_bytes, heap);
}
void ImageCache::Barrier(Image& image, ID3D12GraphicsCommandList* commands,
                         D3D12_RESOURCE_STATES state) {
    if (image.has_stencil && image.state != image.stencil_state) {
        BarrierDepthStencilPlanes(image, commands, state, state);
        return;
    }
    if (image.msaa && image.info.props.is_depth)
        SetSamplePositions(commands, image.info.num_samples, image.sample_positions);
    if (image.state == state) {
        if (state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.UAV.pResource = image.Native();
            commands->ResourceBarrier(1, &barrier);
        }
        return;
    }
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {image.Native(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, image.state,
                          state};
    commands->ResourceBarrier(1, &barrier);
    image.state = image.stencil_state = state;
}
void ImageCache::BarrierDepthStencilPlanes(Image& image, ID3D12GraphicsCommandList* commands,
                                           D3D12_RESOURCE_STATES depth_state,
                                           D3D12_RESOURCE_STATES stencil_state) {
    if (!image.has_stencil)
        throw std::runtime_error("D3D12 split barriers require a depth/stencil image");
    if (image.state == image.stencil_state && depth_state == stencil_state) {
        Barrier(image, commands, depth_state);
        return;
    }
    // Subsequent draws and transitions out of a depth state must use the
    // sample pattern that generated the current depth contents.
    if (image.msaa)
        SetSamplePositions(commands, image.info.num_samples, image.sample_positions);

    const auto desc = image.Native()->GetDesc();
    const UINT plane_stride = UINT(desc.MipLevels) * desc.DepthOrArraySize;
    std::array<D3D12_RESOURCE_BARRIER, 32> transitions{};
    UINT count = 0;
    const auto emit = [&](UINT plane, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        if (before == after)
            return;
        for (UINT i = 0; i < plane_stride; ++i) {
            auto& barrier = transitions[count++];
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {image.Native(), plane * plane_stride + i, before, after};
            if (count == transitions.size()) {
                commands->ResourceBarrier(count, transitions.data());
                count = 0;
            }
        }
    };
    emit(0, image.state, depth_state);
    emit(1, image.stencil_state, stencil_state);
    if (count)
        commands->ResourceBarrier(count, transitions.data());
    image.state = depth_state;
    image.stencil_state = stencil_state;
}
namespace {
// Depth-buffer register descriptors retain the unaligned pitch in the guest layout even
// when allocation sizing used ImageSizeLinearAligned. Use the storage pitch for row copies.
VideoCore::MipInfo DepthTransferLayout(const VideoCore::ImageInfo& info, u32 mip) {
    const auto declared = info.mips_layout[mip];
    if (!info.num_bits || info.props.is_tiled || info.resources.levels != 1 ||
        info.props.is_volume || info.props.is_pow2)
        return declared;
    const auto [pitch, height, slice_bytes] = VideoCore::ImageSizeLinearAligned(
        info.pitch, info.size.height, info.num_bits, info.num_samples);
    if (slice_bytes * info.resources.layers == declared.size)
        return {declared.size, pitch, height, declared.offset};
    return declared;
}
} // namespace

void ImageCache::CopyRows(Image& image, void* data, bool upload) {
    auto& linear = !image.info.props.is_tiled && !image.has_stencil ? image.guest : image.linear;
    const bool expanded_srgb = IsExpandedSrgbFormat(image.info.pixel_format);
    const auto expanded_srgb_format = image.info.pixel_format == vk::Format::eR8Srgb
                                          ? ExpandedSrgbImageFormat::Format::R8
                                          : ExpandedSrgbImageFormat::Format::R8G8;
    const bool expanded_rgb96 = IsExpandedRgb96Format(image.info.pixel_format);
    const bool packed_r5 = IsPackedR5G5B5A1(image.info.pixel_format);
    const bool expanded_a2 = IsExpandedA2B10G10R10(image.info.pixel_format);
    const bool packed_conversion = packed_r5 || expanded_a2;
    const bool expanded_snorm = image.info.pixel_format == vk::Format::eA2B10G10R10SnormPack32;
    if (expanded_snorm && !upload && !image.logic_op && !image.packed_a2_snorm_output)
        throw std::runtime_error(
            "D3D12 A2B10G10R10 SNORM readback is lossy because guest negative endpoints alias");
    const u32 expanded_guest_bytes = image.info.num_bits / 8;
    const auto logic_format =
        image.logic_op ? GetLogicOpFormat(ConvertFormat(image.info.pixel_format),
                                          GetLogicOpPackedFormat(image.info.pixel_format))
                       : LogicOpFormat{};
    const bool guest_depth24 =
        image.has_stencil && image.info.pixel_format == vk::Format::eD24UnormS8Uint;
    const bool native_depth24 = image.dsv_format == DXGI_FORMAT_D24_UNORM_S8_UINT && !image.msaa;
    u64 mip_offset{};
    for (u32 mip = 0; mip < image.info.resources.levels; ++mip) {
        const auto layout = image.info.props.is_depth ? DepthTransferLayout(image.info, mip)
                                                      : image.info.mips_layout[mip];
        const bool linear_bc = image.info.props.is_block && !image.info.props.is_tiled;
        const auto stored_bc = linear_bc ? DescribeLinearBcMip(image.info, mip) : std::nullopt;
        if (linear_bc && (!stored_bc || layout.offset != mip_offset))
            throw std::runtime_error("Invalid D3D12 linear BC mip layout");
        const u64 storage_pitch = stored_bc                   ? stored_bc->pitch_blocks
                                  : image.info.props.is_block ? (u32(layout.pitch) + 3) / 4
                                                              : layout.pitch;
        const u64 height = stored_bc                   ? stored_bc->rows
                           : image.info.props.is_block ? (u32(layout.height) + 3) / 4
                                                       : layout.height;
        const u64 pitch = storage_pitch * (image.info.num_bits / 8);
        for (u32 layer = 0; layer < image.native_layers * image.info.num_samples; ++layer) {
            const u32 subresource = mip + layer * image.info.resources.levels;
            const auto& footprint = image.footprints[subresource];
            const u64 guest_row_bytes =
                (expanded_srgb || expanded_rgb96 || packed_conversion ||
                 image.packed_a2_snorm_output)
                    ? u64(footprint.Footprint.Width) * expanded_guest_bytes
                : image.promoted_depth ? u64(footprint.Footprint.Width) * sizeof(u16)
                : image.logic_op       ? u64(footprint.Footprint.Width) * logic_format.bytes
                                       : image.row_bytes[subresource];
            const u64 expanded_host_row_bytes = u64(footprint.Footprint.Width) * 4;
            const u64 rgb96_host_row_bytes = u64(footprint.Footprint.Width) * 16;
            const u64 packed_host_row_bytes = u64(footprint.Footprint.Width) * (packed_r5 ? 2 : 16);
            if (guest_row_bytes > pitch || image.rows[subresource] > height ||
                (stored_bc && footprint.Footprint.Depth > stored_bc->depth_slices) ||
                (expanded_rgb96 &&
                 image.row_bytes[subresource] != u64(footprint.Footprint.Width) * 16) ||
                (guest_depth24 && image.info.num_bits != 32) ||
                (image.promoted_depth && image.info.num_bits != 16) ||
                ((guest_depth24 || image.promoted_depth) &&
                 image.row_bytes[subresource] != u64(footprint.Footprint.Width) * sizeof(u32)))
                throw std::runtime_error("D3D12 footprint exceeds guest mip layout");
            if (expanded_srgb && expanded_host_row_bytes > footprint.Footprint.RowPitch)
                throw std::runtime_error("D3D12 expanded sRGB row exceeds host footprint");
            if (expanded_rgb96 && rgb96_host_row_bytes > footprint.Footprint.RowPitch)
                throw std::runtime_error("D3D12 expanded RGB96 row exceeds host footprint");
            if (packed_conversion && packed_host_row_bytes > footprint.Footprint.RowPitch)
                throw std::runtime_error("D3D12 packed-format row exceeds host footprint");
            for (u32 slice = 0; slice < footprint.Footprint.Depth; ++slice) {
                for (u32 row = 0; row < image.rows[subresource]; ++row) {
                    const u64 guest_offset =
                        mip_offset +
                        (image.base_layer * image.info.num_samples + layer + slice) * pitch *
                            height +
                        row * pitch;
                    if (guest_offset + guest_row_bytes > linear.size())
                        throw std::runtime_error("D3D12 image row exceeds guest backing");
                    auto* guest = linear.data() + guest_offset;
                    auto* host =
                        static_cast<u8*>(data) + footprint.Offset +
                        (slice * image.rows[subresource] + row) * footprint.Footprint.RowPitch;
                    if (image.logic_op) {
                        const u32 logic_guest_texel_bytes =
                            IsExpandedA2B10G10R10(image.info.pixel_format) ? 4 : logic_format.bytes;
                        for (u32 x = 0; x < footprint.Footprint.Width; ++x) {
                            auto* guest_texel = guest + u64(x) * logic_guest_texel_bytes;
                            auto* host_texel = host + u64(x) * 16;
                            if (image.info.pixel_format == vk::Format::eA2B10G10R10SintPack32) {
                                PackedImageFormat::CopyA2B10G10R10SintLogicOpTexel(
                                    guest_texel, host_texel, upload, image.logic_mask);
                            } else if (image.info.pixel_format ==
                                       vk::Format::eA2B10G10R10SnormPack32) {
                                PackedImageFormat::CopyA2B10G10R10SnormLogicOpTexel(
                                    guest_texel, host_texel, upload, image.logic_mask);
                            } else {
                                CopyLogicOpTexel(logic_format, guest_texel, host_texel, upload,
                                                 image.logic_mask);
                            }
                        }
                    } else if (guest_depth24 || image.promoted_depth) {
                        constexpr u32 MaxD24 = 0x00ffffffu;
                        constexpr u32 MaxD16 = 0x0000ffffu;
                        const u32 guest_stride = image.promoted_depth ? sizeof(u16) : sizeof(u32);
                        const u32 guest_max = image.promoted_depth ? MaxD16 : MaxD24;
                        for (u32 x = 0; x < footprint.Footprint.Width; ++x) {
                            auto* guest_depth = guest + u64(x) * guest_stride;
                            auto* native_depth = host + u64(x) * sizeof(u32);
                            if (upload) {
                                u32 raw{};
                                std::memcpy(&raw, guest_depth, guest_stride);
                                raw &= guest_max;
                                if (native_depth24) {
                                    const u32 encoded =
                                        u32((u64(raw) * MaxD24 + guest_max / 2) / guest_max);
                                    std::memcpy(native_depth, &encoded, sizeof(encoded));
                                } else {
                                    const float normalized = float(double(raw) / guest_max);
                                    std::memcpy(native_depth, &normalized, sizeof(normalized));
                                }
                            } else {
                                u32 raw{};
                                if (native_depth24) {
                                    u32 encoded{};
                                    std::memcpy(&encoded, native_depth, sizeof(encoded));
                                    raw = u32((u64(encoded & MaxD24) * guest_max + MaxD24 / 2) /
                                              MaxD24);
                                } else {
                                    float depth{};
                                    std::memcpy(&depth, native_depth, sizeof(depth));
                                    const double value = std::isnan(depth) ? 0.0 : double(depth);
                                    raw = u32(std::clamp(value, 0.0, 1.0) * guest_max + 0.5);
                                }
                                if (guest_depth24) {
                                    u32 previous{};
                                    std::memcpy(&previous, guest_depth, sizeof(previous));
                                    raw |= previous & ~MaxD24;
                                }
                                std::memcpy(guest_depth, &raw, guest_stride);
                            }
                        }
                    } else if (expanded_srgb) {
                        if (upload) {
                            for (u32 x = 0; x < footprint.Footprint.Width; ++x)
                                ExpandedSrgbImageFormat::ExpandTexel(
                                    guest + u64(x) * expanded_guest_bytes, host + u64(x) * 4,
                                    expanded_srgb_format);
                        } else {
                            for (u32 x = 0; x < footprint.Footprint.Width; ++x)
                                ExpandedSrgbImageFormat::ContractTexel(
                                    host + u64(x) * 4, guest + u64(x) * expanded_guest_bytes,
                                    expanded_srgb_format);
                        }
                    } else if (expanded_rgb96) {
                        const auto kind = Rgb96NumberKind(image.info.pixel_format);
                        for (u32 x = 0; x < footprint.Footprint.Width; ++x) {
                            if (upload) {
                                std::array<u32, 3> rgb{};
                                std::memcpy(rgb.data(), guest + u64(x) * 12, 12);
                                const auto rgba = Rgb96ImageFormat::ExpandToRgba32(rgb, kind);
                                std::memcpy(host + u64(x) * 16, rgba.data(), 16);
                            } else {
                                std::array<u32, 4> rgba{};
                                std::memcpy(rgba.data(), host + u64(x) * 16, 16);
                                const auto rgb = Rgb96ImageFormat::ContractToRgb96(rgba);
                                std::memcpy(guest + u64(x) * 12, rgb.data(), 12);
                            }
                        }
                    } else if (packed_conversion) {
                        for (u32 x = 0; x < footprint.Footprint.Width; ++x) {
                            if (packed_r5) {
                                u16 value;
                                std::memcpy(&value, (upload ? guest : host) + u64(x) * 2, 2);
                                value = upload ? PackedImageFormat::R5G5B5A1ToB5G5R5A1(value)
                                               : PackedImageFormat::B5G5R5A1ToR5G5B5A1(value);
                                std::memcpy((upload ? host : guest) + u64(x) * 2, &value, 2);
                            } else if (expanded_snorm && image.packed_a2_snorm_output) {
                                PackedImageFormat::CopyA2B10G10R10SnormLogicOpTexel(
                                    guest + u64(x) * 4, host + u64(x) * 16, upload,
                                    image.logic_mask);
                            } else if (expanded_snorm) {
                                u32 value;
                                std::memcpy(&value, guest + u64(x) * 4, 4);
                                const auto texel = PackedImageFormat::UnpackA2B10G10R10Snorm(value);
                                std::memcpy(host + u64(x) * 16, &texel, sizeof(texel));
                            } else if (upload) {
                                u32 value;
                                std::memcpy(&value, guest + u64(x) * 4, 4);
                                const auto texel = PackedImageFormat::UnpackA2B10G10R10Sint(value);
                                std::memcpy(host + u64(x) * 16, &texel, sizeof(texel));
                            } else {
                                PackedImageFormat::A2B10G10R10SintTexel texel;
                                std::memcpy(&texel, host + u64(x) * 16, sizeof(texel));
                                const u32 value = PackedImageFormat::PackA2B10G10R10Sint(texel);
                                std::memcpy(guest + u64(x) * 4, &value, 4);
                            }
                        }
                    } else if (image.info.pixel_format == vk::Format::eB4G4R4A4UnormPack16) {
                        for (u32 x = 0; x < footprint.Footprint.Width; ++x) {
                            u16 value;
                            std::memcpy(&value, (upload ? guest : host) + x * 2, 2);
                            value = upload ? PackedImageFormat::ToDxgi16(
                                                 value, PackedImageFormat::Format16::B4G4R4A4)
                                           : PackedImageFormat::FromDxgi16(
                                                 value, PackedImageFormat::Format16::B4G4R4A4);
                            std::memcpy((upload ? host : guest) + x * 2, &value, 2);
                        }
                    } else {
                        std::memcpy(upload ? host : guest, upload ? guest : host,
                                    image.row_bytes[subresource]);
                    }
                }
            }
        }
        mip_offset += layout.size;
    }
}
namespace {
Profile profile;
VideoCore::ImageInfo StencilImageInfo(const VideoCore::ImageInfo& info);

void CopyStencilRows(ImageCache::Image& image, void* data, bool upload) {
    const auto info = StencilImageInfo(image.info);
    for (u32 mip = 0; mip < info.resources.levels; ++mip) {
        const auto& layout = info.mips_layout[mip];
        const u64 pitch = layout.pitch;
        const u64 height = layout.height;
        for (u32 layer = 0; layer < image.native_layers * image.info.num_samples; ++layer) {
            const u32 subresource = mip + layer * image.info.resources.levels;
            const auto& footprint = image.stencil_footprints[subresource];
            if (image.stencil_row_bytes[subresource] != footprint.Footprint.Width ||
                image.stencil_row_bytes[subresource] > pitch ||
                image.stencil_rows[subresource] > height)
                throw std::runtime_error("D3D12 footprint exceeds guest mip layout");
            for (u32 slice = 0; slice < footprint.Footprint.Depth; ++slice) {
                for (u32 row = 0; row < image.stencil_rows[subresource]; ++row) {
                    const u64 guest_offset =
                        layout.offset +
                        (u64(image.base_layer) * info.num_samples + layer + slice) * pitch *
                            height +
                        row * pitch;
                    if (guest_offset + image.stencil_row_bytes[subresource] >
                        image.stencil_linear.size())
                        throw std::runtime_error("D3D12 image row exceeds guest backing");
                    auto* guest = image.stencil_linear.data() + guest_offset;
                    auto* host = static_cast<u8*>(data) + footprint.Offset +
                                 (slice * image.stencil_rows[subresource] + row) *
                                     footprint.Footprint.RowPitch;
                    std::memcpy(upload ? host : guest, upload ? guest : host,
                                image.stencil_row_bytes[subresource]);
                }
            }
        }
    }
}
u32 DepthSubresource(u32 mip, u32 layer, u32 levels) { return mip + layer * levels; }
VideoCore::ImageInfo StencilImageInfo(const VideoCore::ImageInfo& info) {
    VideoCore::ImageInfo stencil_info = info;
    stencil_info.num_bits = 8;
    stencil_info.guest_size = info.stencil_size;
    stencil_info.props.is_block = 0;
    if (info.resources.levels != 1 || info.props.is_volume)
        throw std::runtime_error("Unsupported D3D12 guest stencil layout");
    auto& layout = stencil_info.mips_layout[0];
    if (!info.props.is_tiled) {
        const auto [pitch, height, slice_bytes] =
            VideoCore::ImageSizeLinearAligned(info.pitch, info.size.height, 8, info.num_samples);
        if (slice_bytes * info.resources.layers != info.stencil_size)
            throw std::runtime_error("D3D12 linear stencil allocation does not match its pitch");
        layout = {info.stencil_size, pitch, height, 0};
    } else {
        // A tiled S8 surface keeps the register dimensions but owns its own bytes.
        layout.size = info.stencil_size;
        layout.offset = 0;
    }
    return stencil_info;
}
u32 StencilSubresource(u32 mip, u32 layer, u32 levels, u32 layers) {
    return mip + layer * levels + levels * layers;
}
} // namespace
void ImageCache::Upload(Image& image, ID3D12GraphicsCommandList* commands, VAddr read_address,
                        VAddr stencil_read_address) {
    if (persistent && image.resident && !image.cpu_dirty &&
        (!read_address || read_address == image.info.guest_address) &&
        (!stencil_read_address || stencil_read_address == image.info.stencil_addr)) {
        ++statistics.resident_hits;
        return;
    }
    image.resident = true;
    image.cpu_dirty = false;
    ++statistics.uploads;
    if (image.has_stencil) {
        if (image.msaa)
            UploadMsaaStencil(image, commands, read_address, stencil_read_address);
        else
            UploadStencil(image, commands, read_address, stencil_read_address);
        return;
    }
    bool changed{};
    bool gpu_detile{};
    const auto entries = TilingRuntime::Entries(image.info, image.footprints, image.base_layer);
    const bool gpu_supported = tilizer &&
                               !(image.msaa && IsPackedRgb16Format(image.info.pixel_format)) &&
                               SupportsGpuTransferFormat(image) && PrefersGpuTransfer(image) &&
                               tilizer->CanRecord(image.info, entries, false);
    ProfileSample(profile, "upload_read", 128, [&] {
        if (persistent && gpu_supported) {
            changed = gpu_detile = true;
            std::vector<u8>{}.swap(image.guest);
            return;
        }
        auto& guest = upload_scratch;
        guest.resize(image.info.guest_size);
        read(read_address ? read_address : image.info.guest_address, guest);
        changed = image.msaa || guest != image.guest;
        if (!changed)
            return;
        image.guest.swap(guest);
        if (gpu_supported) {
            gpu_detile = true;
            return;
        }
        if (image.info.props.is_tiled) {
            image.linear.resize(image.guest.size());
            VideoCore::ConvertTiling(image.guest, image.linear, image.info, false);
        }
        EnsureStaging(image, false);
        void* mapped;
        const D3D12_RANGE empty{0, 0};
        winrt::check_hresult(image.upload->Map(0, &empty, &mapped));
        CopyRows(image, mapped, true);
        image.upload->Unmap(0, nullptr);
    });
    if (!changed) {
        return;
    }
    if (gpu_detile) {
        ProfileSample(profile, "upload_copy", 128, [&] {
            if (image.msaa)
                MsaaTransfer::Barrier(*image.msaa, commands, D3D12_RESOURCE_STATE_COPY_DEST);
            else
                Barrier(image, commands, D3D12_RESOURCE_STATE_COPY_DEST);
            const TilingRuntime::Reader reader =
                persistent
                    ? TilingRuntime::Reader{[this, &image, read_address](std::span<u8> bytes) {
                          read(read_address ? read_address : image.info.guest_address, bytes);
                      }}
                    : TilingRuntime::Reader{};
            tilizer->Detile(commands, image.info, entries, image.guest,
                            image.msaa ? image.msaa->planes.Get() : image.Native(),
                            image.footprints, image.logic_op, image.logic_mask, reader);
            if (image.msaa) {
                SetSamplePositions(commands, image.info.num_samples, image.sample_positions);
                Barrier(image, commands,
                        image.info.props.is_depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE
                                                  : D3D12_RESOURCE_STATE_RENDER_TARGET);
                transfers.Record(commands, image.Native(), *image.msaa,
                                 image.logic_op || image.packed_a2_snorm_output
                                     ? DXGI_FORMAT_R32G32B32A32_UINT
                                     : ConvertImageFormat(image.info.pixel_format),
                                 image.info.props.is_depth, true);
            }
        });
        return;
    }
    ProfileSample(profile, "upload_copy", 128, [&] {
        if (image.msaa)
            MsaaTransfer::Barrier(*image.msaa, commands, D3D12_RESOURCE_STATE_COPY_DEST);
        else
            Barrier(image, commands, D3D12_RESOURCE_STATE_COPY_DEST);
        for (u32 subresource = 0; subresource < image.footprints.size(); ++subresource) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.upload.Get();
            source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            source.PlacedFootprint = image.footprints[subresource];
            destination.pResource = image.msaa ? image.msaa->planes.Get() : image.Native();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination.SubresourceIndex = subresource;
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
        if (image.msaa) {
            SetSamplePositions(commands, image.info.num_samples, image.sample_positions);
            Barrier(image, commands,
                    image.info.props.is_depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE
                                              : D3D12_RESOURCE_STATE_RENDER_TARGET);
            transfers.Record(commands, image.Native(), *image.msaa,
                             image.logic_op || image.packed_a2_snorm_output
                                 ? DXGI_FORMAT_R32G32B32A32_UINT
                                 : ConvertImageFormat(image.info.pixel_format),
                             image.info.props.is_depth, true);
        }
    });
}
void ImageCache::UploadStencil(Image& image, ID3D12GraphicsCommandList* commands,
                               VAddr read_address, VAddr stencil_read_address) {
    const VAddr depth_source = read_address ? read_address : image.info.guest_address;
    const VAddr stencil_source =
        stencil_read_address ? stencil_read_address : image.info.stencil_addr;
    bool depth_changed = false;
    bool stencil_changed = false;
    if (image.has_depth) {
        auto& guest = upload_scratch;
        guest.resize(image.info.guest_size);
        read(depth_source, guest);
        depth_changed = guest != image.guest;
        if (depth_changed) {
            image.guest.swap(guest);
            image.linear.resize(image.guest.size());
            VideoCore::ConvertTiling(image.guest, image.linear, image.info, false);
        }
    }
    if (image.has_stencil) {
        auto& guest = upload_scratch;
        guest.resize(image.info.stencil_size);
        read(stencil_source, guest);
        stencil_changed = guest != image.stencil_guest;
        if (stencil_changed) {
            image.stencil_guest.swap(guest);
            image.stencil_linear.resize(image.stencil_guest.size());
            const VideoCore::ImageInfo stencil_info = StencilImageInfo(image.info);
            VideoCore::ConvertTiling(image.stencil_guest, image.stencil_linear, stencil_info,
                                     false);
        }
    }
    if (!depth_changed && !stencil_changed) {
        return;
    }
    EnsureStaging(image, false);
    const D3D12_RANGE empty{0, 0};
    if (image.has_depth && depth_changed) {
        void* mapped;
        winrt::check_hresult(image.upload->Map(0, &empty, &mapped));
        CopyRows(image, mapped, true);
        image.upload->Unmap(0, nullptr);
    }
    if (image.has_stencil && stencil_changed) {
        void* mapped;
        winrt::check_hresult(image.stencil_upload->Map(0, &empty, &mapped));
        CopyStencilRows(image, mapped, true);
        image.stencil_upload->Unmap(0, nullptr);
    }
    BarrierDepthStencilPlanes(
        image, commands, depth_changed ? D3D12_RESOURCE_STATE_COPY_DEST : image.state,
        stencil_changed ? D3D12_RESOURCE_STATE_COPY_DEST : image.stencil_state);
    const u32 levels = image.info.resources.levels;
    for (u32 layer = 0; layer < image.native_layers; ++layer) {
        if (image.has_depth && depth_changed) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.upload.Get();
            source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            source.PlacedFootprint = image.footprints[layer];
            destination.pResource = image.Native();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination.SubresourceIndex = DepthSubresource(0, layer, levels);
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
        if (image.has_stencil && stencil_changed) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.stencil_upload.Get();
            source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            source.PlacedFootprint = image.stencil_footprints[layer];
            destination.pResource = image.Native();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination.SubresourceIndex =
                StencilSubresource(0, layer, levels, image.native_layers);
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
    }
}
void ImageCache::UploadMsaaStencil(Image& image, ID3D12GraphicsCommandList* commands,
                                   VAddr read_address, VAddr stencil_read_address) {
    const VAddr depth_source = read_address ? read_address : image.info.guest_address;
    const VAddr stencil_source =
        stencil_read_address ? stencil_read_address : image.info.stencil_addr;
    bool depth_changed = false;
    bool stencil_changed = false;
    if (image.has_depth) {
        auto& guest = upload_scratch;
        guest.resize(image.info.guest_size);
        read(depth_source, guest);
        depth_changed = guest != image.guest;
        if (depth_changed) {
            image.guest.swap(guest);
            image.linear.resize(image.guest.size());
            VideoCore::ConvertTiling(image.guest, image.linear, image.info, false);
        }
    }
    if (image.has_stencil) {
        auto& guest = upload_scratch;
        guest.resize(image.info.stencil_size);
        read(stencil_source, guest);
        stencil_changed = guest != image.stencil_guest;
        if (stencil_changed) {
            image.stencil_guest.swap(guest);
            image.stencil_linear.resize(image.stencil_guest.size());
            const VideoCore::ImageInfo stencil_info = StencilImageInfo(image.info);
            VideoCore::ConvertTiling(image.stencil_guest, image.stencil_linear, stencil_info,
                                     false);
        }
    }
    if (!depth_changed && !stencil_changed) {
        return;
    }
    EnsureStaging(image, false);
    const D3D12_RANGE empty{0, 0};
    if (image.has_depth && depth_changed) {
        void* mapped;
        winrt::check_hresult(image.upload->Map(0, &empty, &mapped));
        CopyRows(image, mapped, true);
        image.upload->Unmap(0, nullptr);
    }
    if (image.has_stencil && stencil_changed) {
        void* mapped;
        winrt::check_hresult(image.stencil_upload->Map(0, &empty, &mapped));
        CopyStencilRows(image, mapped, true);
        image.stencil_upload->Unmap(0, nullptr);
    }
    if (depth_changed)
        MsaaTransfer::Barrier(*image.msaa, commands, D3D12_RESOURCE_STATE_COPY_DEST);
    if (stencil_changed)
        MsaaTransfer::StencilBarrier(*image.msaa, commands, D3D12_RESOURCE_STATE_COPY_DEST);
    for (u32 ls = 0; ls < image.native_layers * image.info.num_samples; ++ls) {
        if (image.has_depth && depth_changed) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.upload.Get();
            source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            source.PlacedFootprint = image.footprints[ls];
            destination.pResource = image.msaa->planes.Get();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination.SubresourceIndex = ls;
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
        if (image.has_stencil && stencil_changed) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.stencil_upload.Get();
            source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            source.PlacedFootprint = image.stencil_footprints[ls];
            destination.pResource = image.msaa->stencil_planes.Get();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination.SubresourceIndex = ls;
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
    }
    if (image.has_depth && depth_changed) {
        BarrierDepthStencilPlanes(image, commands, D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                  D3D12_RESOURCE_STATE_DEPTH_READ);
        transfers.Record(commands, image.Native(), *image.msaa, image.dsv_format, true, true);
    }
    if (image.has_stencil && stencil_changed) {
        BarrierDepthStencilPlanes(image, commands, D3D12_RESOURCE_STATE_DEPTH_READ,
                                  D3D12_RESOURCE_STATE_DEPTH_WRITE);
        transfers.RecordStencil(commands, image.Native(), *image.msaa, image.dsv_format, true);
    }
}
void ImageCache::PrepareStencilDownloads(Image& image, ID3D12GraphicsCommandList* commands) {
    EnsureStaging(image, true);
    const u32 levels = image.info.resources.levels;
    for (u32 layer = 0; layer < image.native_layers; ++layer) {
        if (image.has_depth && image.written) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.Native();
            source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            source.SubresourceIndex = DepthSubresource(0, layer, levels);
            destination.pResource = image.readback.Get();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            destination.PlacedFootprint = image.footprints[layer];
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
        if (image.has_stencil && image.stencil_written) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.Native();
            source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            source.SubresourceIndex = StencilSubresource(0, layer, levels, image.native_layers);
            destination.pResource = image.stencil_readback.Get();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            destination.PlacedFootprint = image.stencil_footprints[layer];
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
    }
}
void ImageCache::CommitStencilDownloads(Image& image) {
    if (image.has_depth && image.written) {
        image.guest.resize(image.info.guest_size);
        image.linear.resize(image.guest.size());
        read(image.info.guest_address, image.guest);
        VideoCore::ConvertTiling(image.guest, image.linear, image.info, false);
        void* mapped;
        winrt::check_hresult(image.readback->Map(0, nullptr, &mapped));
        CopyRows(image, mapped, false);
        const D3D12_RANGE empty{0, 0};
        image.readback->Unmap(0, &empty);
        VideoCore::ConvertTiling(image.linear, image.guest, image.info, true);
        write(image.info.guest_address, image.guest);
        image.written = false;
    }
    if (image.has_stencil && image.stencil_written) {
        image.stencil_guest.resize(image.info.stencil_size);
        image.stencil_linear.resize(image.stencil_guest.size());
        read(image.info.stencil_addr, image.stencil_guest);
        const VideoCore::ImageInfo stencil_info = StencilImageInfo(image.info);
        VideoCore::ConvertTiling(image.stencil_guest, image.stencil_linear, stencil_info, false);
        void* mapped;
        winrt::check_hresult(image.stencil_readback->Map(0, nullptr, &mapped));
        CopyStencilRows(image, mapped, false);
        const D3D12_RANGE empty{0, 0};
        image.stencil_readback->Unmap(0, &empty);
        VideoCore::ConvertTiling(image.stencil_linear, image.stencil_guest, stencil_info, true);
        write(image.info.stencil_addr, image.stencil_guest);
        image.stencil_written = false;
    }
}
void ImageCache::PrepareMsaaStencilDownloads(Image& image, ID3D12GraphicsCommandList* commands) {
    EnsureStaging(image, true);
    BarrierDepthStencilPlanes(
        image, commands,
        image.has_depth && image.written ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : image.state,
        image.stencil_written ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : image.stencil_state);
    SetSamplePositions(commands, 1, {});
    if (image.has_depth && image.written) {
        transfers.Record(commands, image.Native(), *image.msaa, image.dsv_format, true, false);
    }
    if (image.has_stencil && image.stencil_written) {
        transfers.RecordStencil(commands, image.Native(), *image.msaa, image.dsv_format, false);
    }
    if (image.has_depth && image.written) {
        MsaaTransfer::Barrier(*image.msaa, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
        for (u32 ls = 0; ls < image.native_layers * image.info.num_samples; ++ls) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.msaa->planes.Get();
            source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            source.SubresourceIndex = ls;
            destination.pResource = image.readback.Get();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            destination.PlacedFootprint = image.footprints[ls];
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
    }
    if (image.has_stencil && image.stencil_written) {
        MsaaTransfer::StencilBarrier(*image.msaa, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
        for (u32 ls = 0; ls < image.native_layers * image.info.num_samples; ++ls) {
            D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
            source.pResource = image.msaa->stencil_planes.Get();
            source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            source.SubresourceIndex = ls;
            destination.pResource = image.stencil_readback.Get();
            destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            destination.PlacedFootprint = image.stencil_footprints[ls];
            commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        }
    }
}
void ImageCache::CommitMsaaStencilDownloads(Image& image) {
    if (image.has_depth && image.written) {
        image.guest.resize(image.info.guest_size);
        image.linear.resize(image.guest.size());
        read(image.info.guest_address, image.guest);
        VideoCore::ConvertTiling(image.guest, image.linear, image.info, false);
        void* mapped;
        winrt::check_hresult(image.readback->Map(0, nullptr, &mapped));
        CopyRows(image, mapped, false);
        const D3D12_RANGE empty{0, 0};
        image.readback->Unmap(0, &empty);
        VideoCore::ConvertTiling(image.linear, image.guest, image.info, true);
        write(image.info.guest_address, image.guest);
        image.written = false;
    }
    if (image.has_stencil && image.stencil_written) {
        image.stencil_guest.resize(image.info.stencil_size);
        image.stencil_linear.resize(image.stencil_guest.size());
        read(image.info.stencil_addr, image.stencil_guest);
        const VideoCore::ImageInfo stencil_info = StencilImageInfo(image.info);
        VideoCore::ConvertTiling(image.stencil_guest, image.stencil_linear, stencil_info, false);
        void* mapped;
        winrt::check_hresult(image.stencil_readback->Map(0, nullptr, &mapped));
        CopyStencilRows(image, mapped, false);
        const D3D12_RANGE empty{0, 0};
        image.stencil_readback->Unmap(0, &empty);
        VideoCore::ConvertTiling(image.stencil_linear, image.stencil_guest, stencil_info, true);
        write(image.info.stencil_addr, image.stencil_guest);
        image.stencil_written = false;
    }
}
void ImageCache::PrepareDownloads(ID3D12GraphicsCommandList* commands) {
    if (persistent) {
        for (auto& [key, owner] : images) {
            if (!(owner->written || owner->stencil_written))
                continue;
            for (auto& [other_key, other] : images) {
                if (owner.get() == other.get() ||
                    !(Overlaps(*other, owner->info.guest_address, owner->info.guest_size) ||
                      Overlaps(*other, owner->info.stencil_addr, owner->info.stencil_size)))
                    continue;
                if (other->written || other->stencil_written) {
                    owner->download_requested = true;
                    other->download_requested = true;
                    owner->invalidate_after_download = true;
                    other->invalidate_after_download = true;
                } else {
                    other->cpu_dirty = true;
                    other->resident = false;
                    other->guest.clear();
                    other->stencil_guest.clear();
                }
            }
        }
    }
    for (auto& [key, image] : images) {
        if (persistent && !image->download_requested)
            continue;
        if (image->has_stencil) {
            if (image->written || image->stencil_written) {
                if (image->msaa)
                    PrepareMsaaStencilDownloads(*image, commands);
                else {
                    BarrierDepthStencilPlanes(
                        *image, commands,
                        image->written && image->has_depth ? D3D12_RESOURCE_STATE_COPY_SOURCE
                                                           : image->state,
                        image->stencil_written ? D3D12_RESOURCE_STATE_COPY_SOURCE
                                               : image->stencil_state);
                    PrepareStencilDownloads(*image, commands);
                }
            }
        } else if (image->written) {
            if (image->msaa) {
                Barrier(*image, commands, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                SetSamplePositions(commands, 1, {});
                transfers.Record(commands, image->Native(), *image->msaa,
                                 image->logic_op || image->packed_a2_snorm_output
                                     ? DXGI_FORMAT_R32G32B32A32_UINT
                                     : ConvertImageFormat(image->info.pixel_format),
                                 image->info.props.is_depth, false);
                MsaaTransfer::Barrier(*image->msaa, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
            } else
                Barrier(*image, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
            const auto entries =
                TilingRuntime::Entries(image->info, image->footprints, image->base_layer);
            if (tilizer && !(image->msaa && IsPackedRgb16Format(image->info.pixel_format)) &&
                SupportsGpuTransferFormat(*image) && PrefersGpuTransfer(*image) &&
                tilizer->CanRecord(image->info, entries, true)) {
                image->gpu_tiled = true;
                const TilingRuntime::Reader reader =
                    [this, address = image->info.guest_address](std::span<u8> bytes) {
                        read(address, bytes);
                    };
                image->tiled_readback = tilizer->Tile(
                    commands, image->info, entries,
                    image->msaa ? image->msaa->planes.Get() : image->Native(), image->footprints,
                    {}, image->logic_op, image->logic_mask, reader);
            } else {
                EnsureStaging(*image, true);
                for (u32 subresource = 0; subresource < image->footprints.size(); ++subresource) {
                    D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
                    source.pResource = image->msaa ? image->msaa->planes.Get() : image->Native();
                    source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    source.SubresourceIndex = subresource;
                    destination.pResource = image->readback.Get();
                    destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                    destination.PlacedFootprint = image->footprints[subresource];
                    commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
                }
            }
        }
        Barrier(*image, commands, D3D12_RESOURCE_STATE_COMMON);
        if (image->msaa) {
            MsaaTransfer::Barrier(*image->msaa, commands, D3D12_RESOURCE_STATE_COMMON);
            if (image->has_stencil)
                MsaaTransfer::StencilBarrier(*image->msaa, commands, D3D12_RESOURCE_STATE_COMMON);
        }
    }
}
void ImageCache::RecordColorMsaaDepthAlias(Image& source, Image& destination,
                                           ID3D12GraphicsCommandList* commands,
                                           u32 first_destination_layer,
                                           ID3D12Resource* color_intermediate) {
    const bool to_depth = destination.info.props.is_depth;
    auto& depth = to_depth ? destination : source;
    auto& color = to_depth ? source : destination;
    Barrier(source, commands, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    if (to_depth)
        Barrier(destination, commands, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    else if (!color_intermediate)
        Barrier(destination, commands, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto* target = color_intermediate ? color_intermediate : color.Native();
    transfers.RecordColorMsaaDepthAlias(
        commands, target, depth.Native(), *depth.msaa, ConvertImageFormat(color.info.pixel_format),
        to_depth, color_intermediate ? 0 : first_destination_layer, source.native_layers);
}

void ImageCache::CopyColorBytes(Image& source, Image& destination,
                                ID3D12GraphicsCommandList* commands, u32 first_source_layer,
                                Microsoft::WRL::ComPtr<ID3D12Resource>& copy_scratch) {
    if (!CanStageColorByteCopy(source.info, destination.info) || source.msaa)
        throw std::runtime_error("Invalid staged D3D12 color byte copy");
    const u32 layers = destination.native_layers;
    const u32 width = source.info.size.width;
    const u32 height = source.info.size.height;
    const bool block = source.info.props.is_block;
    const bool dst_block = destination.info.props.is_block;
    if (destination.msaa || source.logic_op || destination.logic_op ||
        source.info.props.is_volume || destination.info.props.is_volume ||
        source.info.props.is_depth || destination.info.props.is_depth || !width || !height ||
        first_source_layer >= source.native_layers || !layers ||
        layers > source.native_layers - first_source_layer)
        throw std::runtime_error("Invalid D3D12 color resolve or copy source or destination");
    if (source.Native() == destination.Native())
        return;
    const DXGI_FORMAT format = ConvertImageFormat(source.info.pixel_format);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT src_layout{}, dst_layout{};
    u64 layer_stride{};
    {
        const auto from = source.Native()->GetDesc();
        const auto to = destination.Native()->GetDesc();
        const auto dst_format = ConvertImageFormat(destination.info.pixel_format);
        const auto compatible = [](const D3D12_RESOURCE_DESC& desc, const Image& image,
                                   DXGI_FORMAT view) {
            return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                   !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) &&
                   desc.SampleDesc.Count == 1 && desc.DepthOrArraySize == image.native_layers &&
                   desc.MipLevels == image.info.resources.levels &&
                   desc.Width == image.info.size.width && desc.Height == image.info.size.height &&
                   CompatibleTypelessView(desc.Format, view);
        };
        if (!compatible(from, source, format) || !compatible(to, destination, dst_format) ||
            (block && BcBlockBytes(format) * 8 != source.info.num_bits) ||
            (dst_block && BcBlockBytes(dst_format) * 8 != destination.info.num_bits))
            throw std::runtime_error("Incompatible D3D12 native formats for color byte copy");
        {
            const u32 storage_rows = block ? height / 4 : height;
            const u32 storage_columns = block ? width / 4 : width;
            const auto footprint = [&](const D3D12_RESOURCE_DESC& desc,
                                       D3D12_PLACED_SUBRESOURCE_FOOTPRINT& placed) {
                D3D12_FEATURE_DATA_FORMAT_INFO planes{desc.Format};
                u32 rows{};
                u64 row_bytes{}, bytes{};
                if (FAILED(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &planes,
                                                                 sizeof(planes))) ||
                    planes.PlaneCount != 1)
                    return false;
                device->Device()->GetCopyableFootprints(&desc, 0, 1, 0, &placed, &rows, &row_bytes,
                                                        &bytes);
                const auto& fp = placed.Footprint;
                return bytes != UINT64_MAX && !placed.Offset && rows == storage_rows &&
                       row_bytes == u64(storage_columns) * (source.info.num_bits / 8) &&
                       row_bytes <= fp.RowPitch &&
                       !(fp.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) &&
                       fp.Width == desc.Width && fp.Height == desc.Height && fp.Depth == 1 &&
                       CompatibleTypelessView(desc.Format, fp.Format);
            };
            const u32 dst_unit_extent = dst_block ? 4 : 1;
            auto dst_region = to;
            dst_region.Width = u64(storage_columns) * dst_unit_extent;
            dst_region.Height = storage_rows * dst_unit_extent;
            dst_region.DepthOrArraySize = dst_region.MipLevels = 1;
            dst_region.Alignment = 0;
            dst_region.Flags = D3D12_RESOURCE_FLAG_NONE;
            if (dst_region.Width > to.Width || dst_region.Height > to.Height ||
                !footprint(from, src_layout) || !footprint(dst_region, dst_layout) ||
                src_layout.Footprint.RowPitch != dst_layout.Footprint.RowPitch)
                throw std::runtime_error("D3D12 color byte copy has incompatible row footprints");
            constexpr u64 alignment = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
            constexpr u64 MaxScratchBytes = 32ULL * 1024 * 1024;
            layer_stride = (u64(storage_rows) * src_layout.Footprint.RowPitch + alignment - 1) &
                           ~(alignment - 1);
            if (!layer_stride || layer_stride > MaxScratchBytes / layers || copy_scratch)
                throw std::runtime_error("D3D12 color byte copy exceeds its staging budget");
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC buffer{};
            buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            buffer.Width = layer_stride * layers;
            buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = 1;
            buffer.SampleDesc.Count = 1;
            buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            winrt::check_hresult(Core::Uwp::AllocateMemory([&] {
                return device->Device()->CreateCommittedResource(
                    &heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                    IID_PPV_ARGS(&copy_scratch));
            }));
        }
    }
    Upload(source, commands);
    Upload(destination, commands);
    Barrier(source, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION texture{}, buffer{};
    texture.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    texture.pResource = source.Native();
    buffer.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    buffer.pResource = copy_scratch.Get();
    buffer.PlacedFootprint = src_layout;
    for (u32 layer = 0; layer < layers; ++layer) {
        texture.SubresourceIndex =
            DepthSubresource(0, first_source_layer + layer, source.info.resources.levels);
        buffer.PlacedFootprint.Offset = layer * layer_stride;
        commands->CopyTextureRegion(&buffer, 0, 0, 0, &texture, nullptr);
    }
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {copy_scratch.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
    commands->ResourceBarrier(1, &barrier);
    texture.pResource = destination.Native();
    buffer.PlacedFootprint = dst_layout;
    for (u32 layer = 0; layer < layers; ++layer) {
        texture.SubresourceIndex = DepthSubresource(0, layer, destination.info.resources.levels);
        buffer.PlacedFootprint.Offset = layer * layer_stride;
        commands->CopyTextureRegion(&texture, 0, 0, 0, &buffer, nullptr);
    }
    destination.written = true;
}
void ImageCache::Resolve(Image& source, Image& destination, ID3D12GraphicsCommandList* commands,
                         u32 first_source_layer, ID3D12Resource* fmask, u32 coverage_samples,
                         Microsoft::WRL::ComPtr<ID3D12Resource>& copy_scratch) {
    if (!fmask && CanStageColorByteCopy(source.info, destination.info)) {
        CopyColorBytes(source, destination, commands, first_source_layer, copy_scratch);
        return;
    }
    const u32 layers = destination.native_layers;
    const bool multisampled = bool(source.msaa);
    const bool a2_sint_msaa_resolve =
        multisampled && IsImage2D(source.info.type) && !source.info.props.is_volume &&
        source.info.pixel_format == vk::Format::eA2B10G10R10SintPack32 && !fmask;
    const bool expanded_srgb_msaa_resolve =
        multisampled && IsExpandedSrgbFormat(source.info.pixel_format) && !fmask;
    const bool expanded_srgb_fmask_resolve =
        multisampled && IsExpandedSrgbFormat(source.info.pixel_format) && fmask;
    if (!multisampled && source.info.pixel_format == vk::Format::eA2B10G10R10SnormPack32)
        throw std::runtime_error(
            "D3D12 A2B10G10R10 SNORM copy cannot preserve the original packed values");
    if (multisampled && IsExpandedRgb96Format(source.info.pixel_format) &&
        (source.info.pixel_format != vk::Format::eR32G32B32Sfloat || fmask))
        throw std::runtime_error(
            "D3D12 RGB96 multisample resolve is supported only for FLOAT without FMASK");
    if (multisampled && ((IsExpandedSrgbFormat(source.info.pixel_format) &&
                          !expanded_srgb_msaa_resolve && !expanded_srgb_fmask_resolve) ||
                         (IsCpuPackedConversionFormat(source.info.pixel_format) &&
                          !IsPackedRgb16Format(source.info.pixel_format) && !a2_sint_msaa_resolve)))
        throw std::runtime_error(
            "D3D12 converted packed/sRGB formats do not have a verified MSAA resolve path");
    const bool same_extent = source.info.size.width == destination.info.size.width &&
                             source.info.size.height == destination.info.size.height;
    // Vulkan ResolveImage and this D3D12 path copy only the volume slice at z=0.
    const bool same_copy_shape = ImageCopyFormatPolicy::CanCopyResolveShape(
        source.info.type == destination.info.type, source.info.props.is_volume,
        destination.info.props.is_volume, source.info.size.depth, destination.info.size.depth);
    const ResolveRegionPolicy::Extent2D source_extent{source.info.size.width,
                                                      source.info.size.height};
    const ResolveRegionPolicy::Extent2D destination_extent{destination.info.size.width,
                                                           destination.info.size.height};
    const bool contained_single_sample_copy =
        !multisampled && !source.info.props.is_volume && !destination.info.props.is_volume &&
        source.info.type == destination.info.type &&
        (source.info.props.is_block && destination.info.props.is_block
             ? ResolveRegionPolicy::CanCopySourceBlockExtentToDestination(source_extent,
                                                                          destination_extent, 4, 4)
             : !source.info.props.is_block && !destination.info.props.is_block &&
                   ResolveRegionPolicy::CanCopySourceExtentToDestination(source_extent,
                                                                         destination_extent));
    const auto source_format = source.info.pixel_format;
    const auto destination_format = destination.info.pixel_format;
    const auto source_family = DirectCopyFormatFamily(source_format);
    const auto destination_family = DirectCopyFormatFamily(destination_format);
    const auto size_compatible_texel_bytes =
        ImageCopyFormatPolicy::SizeCompatibleTexelBytes(source_family, destination_family);
    const auto size_compatible_block_bytes =
        ImageCopyFormatPolicy::SizeCompatibleBlockBytes(source_family, destination_family);
    const auto size_compatible_block_texel_bytes =
        ImageCopyFormatPolicy::SizeCompatibleBlockTexelBytes(source_family, destination_family);
    const bool same_size_compatible_block_grid =
        source.info.props.is_block != destination.info.props.is_block &&
        (source.info.props.is_block
             ? ResolveRegionPolicy::HasSameBlockGrid(source_extent, destination_extent, 4, 4)
             : ResolveRegionPolicy::HasSameBlockGrid(destination_extent, source_extent, 4, 4));
    const bool size_compatible_buffer_copy =
        IsImage2D(source.info.type) && IsImage2D(destination.info.type) &&
        !source.info.props.is_volume && !destination.info.props.is_volume &&
        !source.info.props.is_block && !destination.info.props.is_block &&
        ImageCopyFormatPolicy::AllowsSizeCompatibleBufferCopy(!multisampled, same_extent,
                                                              source_format != destination_format,
                                                              source_family, destination_family);
    const bool size_compatible_block_copy =
        IsImage2D(source.info.type) && IsImage2D(destination.info.type) &&
        !source.info.props.is_volume && !destination.info.props.is_volume &&
        ImageCopyFormatPolicy::AllowsSizeCompatibleBlockCopy(
            !multisampled, same_extent, source.info.props.is_block, destination.info.props.is_block,
            source_family, destination_family);
    const bool partial_size_compatible_buffer_copy =
        !same_extent && IsImage2D(source.info.type) && IsImage2D(destination.info.type) &&
        !source.info.props.is_volume && !destination.info.props.is_volume &&
        !source.info.props.is_block && !destination.info.props.is_block &&
        ImageCopyFormatPolicy::AllowsPartialSizeCompatibleBufferCopy(
            !multisampled,
            ResolveRegionPolicy::CanCopySourceExtentToDestination(source_extent,
                                                                  destination_extent),
            source_format != destination_format, source_family, destination_family);
    const bool partial_block_buffer_copy =
        !same_extent && same_copy_shape && IsImage2D(source.info.type) &&
        IsImage2D(destination.info.type) && !source.info.props.is_volume &&
        !destination.info.props.is_volume &&
        ImageCopyFormatPolicy::AllowsPartialBlockCopy(
            !multisampled,
            ResolveRegionPolicy::CanCopySourceBlockExtentToDestination(source_extent,
                                                                       destination_extent, 4, 4),
            source.info.props.is_block, destination.info.props.is_block, source_family,
            destination_family);
    const bool size_compatible_block_texel_copy =
        IsImage2D(source.info.type) && IsImage2D(destination.info.type) &&
        !source.info.props.is_volume && !destination.info.props.is_volume &&
        ImageCopyFormatPolicy::AllowsSizeCompatibleBlockTexelCopy(
            !multisampled, same_size_compatible_block_grid, source_format != destination_format,
            source.info.props.is_block, destination.info.props.is_block, source_family,
            destination_family);
    const bool compatible_formats =
        source_format == destination_format ||
        (same_copy_shape && (ImageCopyFormatPolicy::AllowsSameFamilyCopy(
                                 !multisampled, source_format != destination_format, source_family,
                                 destination_family) ||
                             size_compatible_buffer_copy || size_compatible_block_copy ||
                             partial_size_compatible_buffer_copy || partial_block_buffer_copy ||
                             size_compatible_block_texel_copy));
    const bool contained_multisample_resolve =
        multisampled && IsImage2D(source.info.type) && IsImage2D(destination.info.type) &&
        !source.info.props.is_volume && !destination.info.props.is_volume &&
        !source.info.props.is_block && !destination.info.props.is_block &&
        ResolveRegionPolicy::CanCopySourceExtentToDestination(
            {source.info.size.width, source.info.size.height},
            {destination.info.size.width, destination.info.size.height});
    if (destination.msaa || (fmask && !multisampled) ||
        (multisampled && (!IsImage2D(source.info.type) || source.info.props.is_volume ||
                          destination.info.props.is_volume)) ||
        source.info.props.is_depth || destination.info.props.is_depth ||
        (!same_extent && !contained_single_sample_copy && !contained_multisample_resolve &&
         !size_compatible_block_texel_copy) ||
        first_source_layer >= source.native_layers || !layers ||
        layers > source.native_layers - first_source_layer || !compatible_formats)
        throw std::runtime_error("Invalid D3D12 color resolve or copy source or destination");
    if (source.Native() == destination.Native())
        return;
    const DXGI_FORMAT format = ConvertImageFormat(source.info.pixel_format);
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList1> region_commands;
    bool shader_resolve =
        multisampled && (fmask || (IsIntegerResolveFormat(format) && !a2_sint_msaa_resolve));
    if (multisampled) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
        winrt::check_hresult(device->Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                   &support, sizeof(support)));
        shader_resolve |=
            source.info.resources.levels != destination.info.resources.levels ||
            source.native_layers != layers ||
            source.Native()->GetDesc().Width != destination.Native()->GetDesc().Width ||
            source.Native()->GetDesc().Height != destination.Native()->GetDesc().Height ||
            (!a2_sint_msaa_resolve &&
             !(support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE));
        const bool converted = IsExpandedSrgbFormat(source.info.pixel_format) ||
                               IsExpandedRgb96Format(source.info.pixel_format) ||
                               a2_sint_msaa_resolve;
        if (!converted &&
            CanResolveColorNatively(device->Device(), format, support.Support1, !same_extent,
                                    fmask != nullptr) &&
            (same_extent || SUCCEEDED(commands->QueryInterface(IID_PPV_ARGS(&region_commands)))))
            shader_resolve = false;
        const auto required =
            (shader_resolve || expanded_srgb_msaa_resolve)
                ? D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD
                : (a2_sint_msaa_resolve ? 0u : D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE);
        if (required && !(support.Support1 & required))
            throw std::runtime_error("D3D12 format does not support multisample color resolve");
        if (expanded_srgb_msaa_resolve || expanded_srgb_fmask_resolve) {
            const u32 samples = source.Native()->GetDesc().SampleDesc.Count;
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS quality{format, samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &quality, sizeof(quality)));
            const D3D12_RESOURCE_DESC source_desc = source.Native()->GetDesc();
            const D3D12_RESOURCE_DESC destination_desc = destination.Native()->GetDesc();
            const ExpandedSrgbImagePolicy::DeviceSupport source_capabilities{
                .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .multisample_render_target =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = quality.NumQualityLevels != 0,
            };
            const ExpandedSrgbImagePolicy::DeviceSupport destination_capabilities{
                .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
            };
            const auto srgb_format = source.info.pixel_format == vk::Format::eR8Srgb
                                         ? ExpandedSrgbImageFormat::Format::R8
                                         : ExpandedSrgbImageFormat::Format::R8G8;
            const ExpandedSrgbImagePolicy::SrgbResolveUse use{
                .format = srgb_format,
                .guest_bits = source.info.num_bits,
                .samples = samples,
                .mip_levels = source.info.resources.levels,
                .image_2d = IsImage2D(source.info.type),
                .volume = source.info.props.is_volume,
                .has_fmask = fmask != nullptr,
                .source_srv_enabled =
                    (source_desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0,
                .destination_rtv_enabled =
                    (destination_desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0,
                .source_view = source_capabilities,
                .destination_view = destination_capabilities,
            };
            const bool supported = fmask ? ExpandedSrgbImagePolicy::SupportsFmaskResolve(use)
                                         : ExpandedSrgbImagePolicy::SupportsResolve(use);
            if (!supported)
                throw std::runtime_error(
                    "D3D12 device or resources lack verified sRGB multisample shader-resolve "
                    "capabilities");
        }
        if (IsPackedRgb16Format(source.info.pixel_format)) {
            const u32 samples = source.Native()->GetDesc().SampleDesc.Count;
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS quality{format, samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &quality, sizeof(quality)));
            const PackedImageCapabilities::DeviceSupport capabilities{
                .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .multisample_resolve =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE) != 0,
                .sample_count_supported = quality.NumQualityLevels != 0,
            };
            const auto usage = fmask ? PackedImageCapabilities::Usage::MultisampleTransfer
                                     : PackedImageCapabilities::Usage::MultisampleResolve;
            if (!PackedImageCapabilities::Supports(capabilities, usage))
                throw std::runtime_error(
                    "D3D12 device lacks the requested packed RGB16 multisample resolve "
                    "capability");
        } else if (a2_sint_msaa_resolve) {
            const u32 samples = source.Native()->GetDesc().SampleDesc.Count;
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS signed_quality{format, samples};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &signed_quality, sizeof(signed_quality)));

            const DXGI_FORMAT transfer_format = GetMsaaFormat(format, false).transfer;
            D3D12_FEATURE_DATA_FORMAT_SUPPORT transfer_support{transfer_format};
            winrt::check_hresult(device->Device()->CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, &transfer_support, sizeof(transfer_support)));
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS transfer_quality{transfer_format,
                                                                           samples};
            winrt::check_hresult(
                device->Device()->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                      &transfer_quality, sizeof(transfer_quality)));

            const PackedImageCapabilities::DeviceSupport signed_capabilities{
                .texture_2d = (support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_render_target =
                    (support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) != 0,
                .sample_count_supported = signed_quality.NumQualityLevels != 0,
            };
            const PackedImageCapabilities::DeviceSupport transfer_capabilities{
                .texture_2d = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0,
                .shader_load = (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) != 0,
                .render_target =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
                .multisample_load =
                    (transfer_support.Support1 & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) != 0,
                .sample_count_supported = transfer_quality.NumQualityLevels != 0,
            };
            const PackedImageCapabilities::A2SintMultisampleResolveUse use{
                .format_is_a2_sint = source.info.pixel_format == vk::Format::eA2B10G10R10SintPack32,
                .has_fmask = fmask != nullptr,
                .samples = samples,
                .signed_view = signed_capabilities,
                .transfer_view = transfer_capabilities,
            };
            if (!PackedImageCapabilities::CanUseA2SintMultisampleResolve(use))
                throw std::runtime_error(
                    "D3D12 device lacks A2 SINT sample-zero resolve capabilities or requested "
                    "sample-count quality");
        }
    }
    Upload(source, commands);
    Upload(destination, commands);
    if (shader_resolve) {
        Barrier(source, commands, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        Barrier(destination, commands, D3D12_RESOURCE_STATE_RENDER_TARGET);
        SetSamplePositions(commands, 1, {});
        transfers.RecordResolve(commands, source.Native(), destination.Native(), *source.msaa,
                                fmask, format, source.info.size.width, source.info.size.height,
                                first_source_layer, layers, coverage_samples);
    } else if (expanded_srgb_msaa_resolve) {
        Barrier(source, commands, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        Barrier(destination, commands, D3D12_RESOURCE_STATE_RENDER_TARGET);
        transfers.RecordSrgbResolve(commands, source.Native(), destination.Native(), *source.msaa,
                                    format, source.info.size.width, source.info.size.height,
                                    first_source_layer, layers);
    } else if (a2_sint_msaa_resolve) {
        Barrier(source, commands, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        SetSamplePositions(commands, 1, {});
        transfers.Record(commands, source.Native(), *source.msaa, format, false, false);
        MsaaTransfer::Barrier(*source.msaa, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_DEST);
        const u32 samples = source.Native()->GetDesc().SampleDesc.Count;
        const D3D12_BOX source_region{0, 0, 0, source.info.size.width, source.info.size.height, 1};
        const D3D12_BOX* source_box = same_extent ? nullptr : &source_region;
        for (u32 layer = 0; layer < layers; ++layer) {
            D3D12_TEXTURE_COPY_LOCATION source_location{};
            source_location.pResource = source.msaa->planes.Get();
            source_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            source_location.SubresourceIndex =
                PackedImageCapabilities::A2SintSampleZeroPlaneSubresource(
                    first_source_layer + layer, samples);
            D3D12_TEXTURE_COPY_LOCATION destination_location{};
            destination_location.pResource = destination.Native();
            destination_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination_location.SubresourceIndex =
                DepthSubresource(0, layer, destination.info.resources.levels);
            commands->CopyTextureRegion(&destination_location, 0, 0, 0, &source_location,
                                        source_box);
        }
    } else if (multisampled) {
        Barrier(source, commands, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        if (region_commands) {
            Barrier(destination, commands, D3D12_RESOURCE_STATE_RESOLVE_DEST);
            D3D12_RECT region{0, 0, LONG(source.info.size.width), LONG(source.info.size.height)};
            for (u32 layer = 0; layer < layers; ++layer)
                region_commands->ResolveSubresourceRegion(
                    destination.Native(),
                    DepthSubresource(0, layer, destination.info.resources.levels), 0, 0,
                    source.Native(),
                    DepthSubresource(0, first_source_layer + layer, source.info.resources.levels),
                    &region, format, D3D12_RESOLVE_MODE_AVERAGE);
        } else if (same_extent) {
            Barrier(destination, commands, D3D12_RESOURCE_STATE_RESOLVE_DEST);
            for (u32 layer = 0; layer < layers; ++layer) {
                commands->ResolveSubresource(
                    destination.Native(),
                    DepthSubresource(0, layer, destination.info.resources.levels), source.Native(),
                    DepthSubresource(0, first_source_layer + layer, source.info.resources.levels),
                    format);
            }
        } else {
            ReclaimResolveScratch();
            auto scratch_desc = source.Native()->GetDesc();
            if (scratch_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
                scratch_desc.Width != source.info.size.width ||
                scratch_desc.Height != source.info.size.height ||
                scratch_desc.DepthOrArraySize != source.native_layers ||
                scratch_desc.MipLevels != source.info.resources.levels ||
                scratch_desc.SampleDesc.Count <= 1)
                throw std::runtime_error("Invalid D3D12 MSAA resolve scratch description");
            scratch_desc.SampleDesc.Count = 1;
            scratch_desc.SampleDesc.Quality = 0;
            D3D12Resource scratch;
            winrt::check_hresult(allocator.CreateTexture2D(
                scratch_desc, D3D12_RESOURCE_STATE_RESOLVE_DEST, scratch));
            auto* scratch_native = scratch.Get();
            pending_resolve_scratch.push_back(std::move(scratch));
            for (u32 layer = 0; layer < layers; ++layer) {
                commands->ResolveSubresource(
                    scratch_native,
                    DepthSubresource(0, first_source_layer + layer, source.info.resources.levels),
                    source.Native(),
                    DepthSubresource(0, first_source_layer + layer, source.info.resources.levels),
                    format);
            }
            D3D12_RESOURCE_BARRIER scratch_barrier{};
            scratch_barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            scratch_barrier.Transition = {scratch_native, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                          D3D12_RESOURCE_STATE_RESOLVE_DEST,
                                          D3D12_RESOURCE_STATE_COPY_SOURCE};
            commands->ResourceBarrier(1, &scratch_barrier);
            Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_DEST);
            const D3D12_BOX source_region{0, 0, 0, source.info.size.width, source.info.size.height,
                                          1};
            for (u32 layer = 0; layer < layers; ++layer) {
                D3D12_TEXTURE_COPY_LOCATION source_location{};
                source_location.pResource = scratch_native;
                source_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                source_location.SubresourceIndex =
                    DepthSubresource(0, first_source_layer + layer, source.info.resources.levels);
                D3D12_TEXTURE_COPY_LOCATION destination_location{};
                destination_location.pResource = destination.Native();
                destination_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                destination_location.SubresourceIndex =
                    DepthSubresource(0, layer, destination.info.resources.levels);
                commands->CopyTextureRegion(&destination_location, 0, 0, 0, &source_location,
                                            &source_region);
            }
        }
    } else if (partial_size_compatible_buffer_copy || partial_block_buffer_copy ||
               size_compatible_block_texel_copy) {
        const auto source_desc = source.Native()->GetDesc();
        const auto destination_desc = destination.Native()->GetDesc();
        if (source.info.num_samples != 1 || destination.info.num_samples != 1 ||
            source_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            destination_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            source_desc.Width != source.info.size.width ||
            destination_desc.Width != destination.info.size.width ||
            source_desc.Height != source.info.size.height ||
            destination_desc.Height != destination.info.size.height ||
            source_desc.DepthOrArraySize != source.native_layers ||
            destination_desc.DepthOrArraySize != destination.native_layers ||
            source_desc.MipLevels != source.info.resources.levels ||
            destination_desc.MipLevels != destination.info.resources.levels ||
            source_desc.SampleDesc.Count != 1 || destination_desc.SampleDesc.Count != 1 ||
            source_desc.SampleDesc.Quality != 0 || destination_desc.SampleDesc.Quality != 0 ||
            !CompatibleTypelessView(source_desc.Format, ConvertImageFormat(source_format)) ||
            !CompatibleTypelessView(destination_desc.Format,
                                    ConvertImageFormat(destination_format)) ||
            source_desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN ||
            destination_desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN)
            throw std::runtime_error("Invalid D3D12 raw image copy description");

        const bool block_copy = partial_block_buffer_copy;
        const bool source_block_units =
            block_copy || (size_compatible_block_texel_copy && source.info.props.is_block);
        const bool destination_block_units =
            block_copy || (size_compatible_block_texel_copy && destination.info.props.is_block);
        const UINT64 bytes_per_copy_unit =
            block_copy ? ImageCopyFormatPolicy::BlockBytesPerBlock(source_family)
            : size_compatible_block_texel_copy ? size_compatible_block_texel_bytes
                                               : size_compatible_texel_bytes;
        if (!bytes_per_copy_unit)
            throw std::runtime_error("Missing D3D12 raw image copy unit size");
        const UINT64 source_units_per_row =
            source_block_units ? (UINT64(source.info.size.width) + 3) / 4 : source.info.size.width;
        const UINT64 destination_units_per_row = destination_block_units
                                                     ? (UINT64(destination.info.size.width) + 3) / 4
                                                     : destination.info.size.width;
        const UINT64 expected_source_rows = source_block_units
                                                ? (UINT64(source.info.size.height) + 3) / 4
                                                : source.info.size.height;
        const UINT64 expected_destination_rows =
            destination_block_units ? (UINT64(destination.info.size.height) + 3) / 4
                                    : destination.info.size.height;
        const UINT64 expected_source_row_bytes = source_units_per_row * bytes_per_copy_unit;
        const UINT64 expected_destination_row_bytes =
            destination_units_per_row * bytes_per_copy_unit;
        const UINT64 copy_row_bytes = expected_source_row_bytes;
        if (size_compatible_block_texel_copy &&
            (source_units_per_row != destination_units_per_row ||
             expected_source_rows != expected_destination_rows ||
             expected_source_row_bytes != expected_destination_row_bytes))
            throw std::runtime_error("Mismatched D3D12 block/texel copy units");

        D3D12_PLACED_SUBRESOURCE_FOOTPRINT source_footprint{};
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT destination_footprint{};
        UINT source_rows{};
        UINT destination_rows{};
        UINT64 source_row_bytes{};
        UINT64 destination_row_bytes{};
        UINT64 source_total_bytes{};
        UINT64 destination_total_bytes{};
        device->Device()->GetCopyableFootprints(&source_desc, 0, 1, 0, &source_footprint,
                                                &source_rows, &source_row_bytes,
                                                &source_total_bytes);
        device->Device()->GetCopyableFootprints(&destination_desc, 0, 1, 0, &destination_footprint,
                                                &destination_rows, &destination_row_bytes,
                                                &destination_total_bytes);
        const UINT64 invalid_footprint = std::numeric_limits<UINT64>::max();
        if (source_footprint.Offset != 0 || destination_footprint.Offset != 0 ||
            source_footprint.Offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0 ||
            destination_footprint.Offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0 ||
            source_footprint.Footprint.Format != source_desc.Format ||
            destination_footprint.Footprint.Format != destination_desc.Format ||
            source_footprint.Footprint.Width != source.info.size.width ||
            destination_footprint.Footprint.Width != destination.info.size.width ||
            source_footprint.Footprint.Height != source.info.size.height ||
            destination_footprint.Footprint.Height != destination.info.size.height ||
            source_footprint.Footprint.Depth != 1 || destination_footprint.Footprint.Depth != 1 ||
            source_footprint.Footprint.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0 ||
            destination_footprint.Footprint.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0 ||
            source_rows != expected_source_rows || destination_rows != expected_destination_rows ||
            source_rows > destination_rows || source_row_bytes != expected_source_row_bytes ||
            destination_row_bytes != expected_destination_row_bytes ||
            (size_compatible_block_texel_copy && source_rows != destination_rows) ||
            source_footprint.Footprint.RowPitch < source_row_bytes ||
            destination_footprint.Footprint.RowPitch < destination_row_bytes ||
            copy_row_bytes > destination_row_bytes || source_total_bytes == 0 ||
            destination_total_bytes == 0 || source_total_bytes == invalid_footprint ||
            destination_total_bytes == invalid_footprint)
            throw std::runtime_error("Incompatible D3D12 raw image copy footprints");

        ReclaimResolveScratch();
        D3D12Resource source_scratch;
        D3D12Resource destination_scratch;
        winrt::check_hresult(allocator.CreateBuffer(source_total_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                                    source_scratch));
        winrt::check_hresult(
            allocator.CreateBuffer(destination_total_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                   D3D12_RESOURCE_STATE_COPY_DEST, destination_scratch));
        auto* source_scratch_native = source_scratch.Get();
        auto* destination_scratch_native = destination_scratch.Get();
        pending_resolve_scratch.push_back(std::move(source_scratch));
        pending_resolve_scratch.push_back(std::move(destination_scratch));
        const auto transition_scratch = [commands](ID3D12Resource* resource,
                                                   D3D12_RESOURCE_STATES before,
                                                   D3D12_RESOURCE_STATES after) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
            commands->ResourceBarrier(1, &barrier);
        };
        Barrier(source, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
        for (u32 layer = 0; layer < layers; ++layer) {
            if (layer != 0) {
                transition_scratch(source_scratch_native, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
                transition_scratch(destination_scratch_native, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
                Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
            } else {
                Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
            }

            D3D12_TEXTURE_COPY_LOCATION source_location{};
            source_location.pResource = source.Native();
            source_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            source_location.SubresourceIndex =
                DepthSubresource(0, first_source_layer + layer, source.info.resources.levels);
            D3D12_TEXTURE_COPY_LOCATION source_buffer_location{};
            source_buffer_location.pResource = source_scratch_native;
            source_buffer_location.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            source_buffer_location.PlacedFootprint = source_footprint;
            commands->CopyTextureRegion(&source_buffer_location, 0, 0, 0, &source_location,
                                        nullptr);

            D3D12_TEXTURE_COPY_LOCATION destination_location{};
            destination_location.pResource = destination.Native();
            destination_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination_location.SubresourceIndex =
                DepthSubresource(0, layer, destination.info.resources.levels);
            D3D12_TEXTURE_COPY_LOCATION destination_buffer_location{};
            destination_buffer_location.pResource = destination_scratch_native;
            destination_buffer_location.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            destination_buffer_location.PlacedFootprint = destination_footprint;
            commands->CopyTextureRegion(&destination_buffer_location, 0, 0, 0,
                                        &destination_location, nullptr);

            transition_scratch(source_scratch_native, D3D12_RESOURCE_STATE_COPY_DEST,
                               D3D12_RESOURCE_STATE_COPY_SOURCE);
            for (UINT row = 0; row < source_rows; ++row) {
                const UINT64 source_offset = UINT64(row) * source_footprint.Footprint.RowPitch;
                const UINT64 destination_offset =
                    UINT64(row) * destination_footprint.Footprint.RowPitch;
                commands->CopyBufferRegion(destination_scratch_native, destination_offset,
                                           source_scratch_native, source_offset, copy_row_bytes);
            }
            transition_scratch(destination_scratch_native, D3D12_RESOURCE_STATE_COPY_DEST,
                               D3D12_RESOURCE_STATE_COPY_SOURCE);
            Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_DEST);
            commands->CopyTextureRegion(&destination_location, 0, 0, 0,
                                        &destination_buffer_location, nullptr);
        }
    } else if (size_compatible_buffer_copy || size_compatible_block_copy) {
        const auto source_desc = source.Native()->GetDesc();
        const auto destination_desc = destination.Native()->GetDesc();
        if (source.info.num_samples != 1 || destination.info.num_samples != 1 ||
            source_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            destination_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            source_desc.Width != source.info.size.width ||
            destination_desc.Width != destination.info.size.width ||
            source_desc.Height != source.info.size.height ||
            destination_desc.Height != destination.info.size.height ||
            source_desc.DepthOrArraySize != source.native_layers ||
            destination_desc.DepthOrArraySize != destination.native_layers ||
            source_desc.MipLevels != source.info.resources.levels ||
            destination_desc.MipLevels != destination.info.resources.levels ||
            source_desc.SampleDesc.Count != 1 || destination_desc.SampleDesc.Count != 1 ||
            source_desc.SampleDesc.Quality != 0 || destination_desc.SampleDesc.Quality != 0 ||
            !CompatibleTypelessView(source_desc.Format, ConvertImageFormat(source_format)) ||
            !CompatibleTypelessView(destination_desc.Format,
                                    ConvertImageFormat(destination_format)) ||
            source_desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN ||
            destination_desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN)
            throw std::runtime_error("Invalid D3D12 size-compatible image copy description");

        D3D12_PLACED_SUBRESOURCE_FOOTPRINT source_footprint{};
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT destination_footprint{};
        const UINT64 bytes_per_copy_unit =
            size_compatible_block_copy ? size_compatible_block_bytes : size_compatible_texel_bytes;
        if (!bytes_per_copy_unit)
            throw std::runtime_error("Missing D3D12 size-compatible image copy unit size");
        const UINT64 copy_units_per_row = size_compatible_block_copy
                                              ? (UINT64(source.info.size.width) + 3) / 4
                                              : UINT64(source.info.size.width);
        const UINT64 expected_rows = size_compatible_block_copy
                                         ? (UINT64(source.info.size.height) + 3) / 4
                                         : UINT64(source.info.size.height);
        UINT source_rows{};
        UINT destination_rows{};
        UINT64 source_row_bytes{};
        UINT64 destination_row_bytes{};
        UINT64 source_total_bytes{};
        UINT64 destination_total_bytes{};
        device->Device()->GetCopyableFootprints(&source_desc, 0, 1, 0, &source_footprint,
                                                &source_rows, &source_row_bytes,
                                                &source_total_bytes);
        device->Device()->GetCopyableFootprints(&destination_desc, 0, 1, 0, &destination_footprint,
                                                &destination_rows, &destination_row_bytes,
                                                &destination_total_bytes);
        const UINT64 invalid_footprint = std::numeric_limits<UINT64>::max();
        const UINT64 expected_row_bytes = copy_units_per_row * bytes_per_copy_unit;
        if (source_footprint.Offset != 0 || destination_footprint.Offset != 0 ||
            source_footprint.Offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0 ||
            destination_footprint.Offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0 ||
            source_footprint.Footprint.Format != source_desc.Format ||
            destination_footprint.Footprint.Format != destination_desc.Format ||
            source_footprint.Footprint.Width != destination_footprint.Footprint.Width ||
            source_footprint.Footprint.Height != destination_footprint.Footprint.Height ||
            source_footprint.Footprint.Depth != 1 || destination_footprint.Footprint.Depth != 1 ||
            source_footprint.Footprint.RowPitch != destination_footprint.Footprint.RowPitch ||
            source_footprint.Footprint.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0 ||
            destination_footprint.Footprint.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT != 0 ||
            source_footprint.Footprint.Width != source.info.size.width ||
            source_footprint.Footprint.Height != source.info.size.height ||
            source_rows != expected_rows || destination_rows != source_rows ||
            source_row_bytes != expected_row_bytes || destination_row_bytes != source_row_bytes ||
            source_footprint.Footprint.RowPitch < source_row_bytes ||
            destination_footprint.Footprint.RowPitch < destination_row_bytes ||
            source_total_bytes == 0 || source_total_bytes == invalid_footprint ||
            destination_total_bytes != source_total_bytes)
            throw std::runtime_error("Incompatible D3D12 size-compatible image copy footprints");

        D3D12Resource scratch;
        winrt::check_hresult(allocator.CreateBuffer(source_total_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, scratch));
        auto* scratch_native = scratch.Get();
        pending_resolve_scratch.push_back(std::move(scratch));
        const auto transition_scratch = [commands, scratch_native](D3D12_RESOURCE_STATES before,
                                                                   D3D12_RESOURCE_STATES after) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {scratch_native, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before,
                                  after};
            commands->ResourceBarrier(1, &barrier);
        };
        Barrier(source, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_DEST);
        for (u32 layer = 0; layer < layers; ++layer) {
            D3D12_TEXTURE_COPY_LOCATION source_location{};
            source_location.pResource = source.Native();
            source_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            source_location.SubresourceIndex =
                DepthSubresource(0, first_source_layer + layer, source.info.resources.levels);
            D3D12_TEXTURE_COPY_LOCATION source_buffer_location{};
            source_buffer_location.pResource = scratch_native;
            source_buffer_location.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            source_buffer_location.PlacedFootprint = source_footprint;
            commands->CopyTextureRegion(&source_buffer_location, 0, 0, 0, &source_location,
                                        nullptr);

            transition_scratch(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION destination_location{};
            destination_location.pResource = destination.Native();
            destination_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination_location.SubresourceIndex =
                DepthSubresource(0, layer, destination.info.resources.levels);
            D3D12_TEXTURE_COPY_LOCATION destination_buffer_location{};
            destination_buffer_location.pResource = scratch_native;
            destination_buffer_location.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            destination_buffer_location.PlacedFootprint = destination_footprint;
            commands->CopyTextureRegion(&destination_location, 0, 0, 0,
                                        &destination_buffer_location, nullptr);
            if (layer + 1 < layers)
                transition_scratch(D3D12_RESOURCE_STATE_COPY_SOURCE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
        }
    } else {
        Barrier(source, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_DEST);
        const bool partial_source_region = source.info.size.width != destination.info.size.width ||
                                           source.info.size.height != destination.info.size.height;
        const D3D12_BOX source_region{0, 0, 0, source.info.size.width, source.info.size.height, 1};
        const D3D12_BOX* source_box =
            source.info.props.is_volume || destination.info.props.is_volume || partial_source_region
                ? &source_region
                : nullptr;
        for (u32 layer = 0; layer < layers; ++layer) {
            D3D12_TEXTURE_COPY_LOCATION source_location{};
            source_location.pResource = source.Native();
            source_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            source_location.SubresourceIndex =
                DepthSubresource(0, first_source_layer + layer, source.info.resources.levels);
            D3D12_TEXTURE_COPY_LOCATION destination_location{};
            destination_location.pResource = destination.Native();
            destination_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destination_location.SubresourceIndex =
                DepthSubresource(0, layer, destination.info.resources.levels);
            commands->CopyTextureRegion(&destination_location, 0, 0, 0, &source_location,
                                        source_box);
        }
    }
    destination.written = true;
}
void ImageCache::CopyDepthStencil(Image& source, Image& destination,
                                  ID3D12GraphicsCommandList* commands, bool copy_depth,
                                  bool copy_stencil, u32 first_source_layer) {
    if (!copy_depth && !copy_stencil)
        return;
    const auto source_desc = source.Native()->GetDesc();
    const auto destination_desc = destination.Native()->GetDesc();
    if (!source.info.props.is_depth || !destination.info.props.is_depth ||
        (copy_depth && (source.info.pixel_format != destination.info.pixel_format ||
                        source.info.num_bits != destination.info.num_bits)) ||
        source.info.size.width != destination.info.size.width ||
        source.info.size.height != destination.info.size.height ||
        source.info.num_samples != destination.info.num_samples ||
        source.info.resources.levels != destination.info.resources.levels ||
        u64(first_source_layer) + destination.native_layers > source.native_layers ||
        u64(source.base_layer) + first_source_layer != destination.base_layer ||
        bool(source.msaa) != bool(destination.msaa) ||
        source_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
        destination_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
        source_desc.Width != destination_desc.Width ||
        source_desc.Height != destination_desc.Height ||
        source_desc.DepthOrArraySize != source.native_layers ||
        destination_desc.DepthOrArraySize != destination.native_layers ||
        source_desc.MipLevels != destination_desc.MipLevels ||
        source_desc.Format != destination_desc.Format ||
        source_desc.SampleDesc.Count != destination_desc.SampleDesc.Count ||
        source_desc.SampleDesc.Quality != destination_desc.SampleDesc.Quality)
        throw std::runtime_error("Invalid D3D12 depth/stencil override copy source or destination");
    if ((copy_depth && (!source.has_depth || !destination.has_depth)) ||
        (copy_stencil && (!source.has_stencil || !destination.has_stencil)))
        throw std::runtime_error("D3D12 depth/stencil override copy requires a missing plane");
    if (source.Native() == destination.Native())
        return;

    Upload(source, commands);
    Upload(destination, commands);
    if (source.has_stencil && destination.has_stencil) {
        BarrierDepthStencilPlanes(
            source, commands, copy_depth ? D3D12_RESOURCE_STATE_COPY_SOURCE : source.state,
            copy_stencil ? D3D12_RESOURCE_STATE_COPY_SOURCE : source.stencil_state);
        BarrierDepthStencilPlanes(
            destination, commands, copy_depth ? D3D12_RESOURCE_STATE_COPY_DEST : destination.state,
            copy_stencil ? D3D12_RESOURCE_STATE_COPY_DEST : destination.stencil_state);
    } else {
        Barrier(source, commands, D3D12_RESOURCE_STATE_COPY_SOURCE);
        Barrier(destination, commands, D3D12_RESOURCE_STATE_COPY_DEST);
    }

    // CopyTextureRegion covers entire subresources. All native destination
    // depth layers inherit the source pattern, even if the source spans more
    // layers. In a stencil-only copy, leave the destination depth pattern intact.
    if (source.msaa) {
        SetSamplePositions(commands, source.info.num_samples, source.sample_positions);
        if (copy_depth)
            destination.sample_positions = source.sample_positions;
    }
    RecordDepthStencilCopies(source, destination, commands, first_source_layer, 0,
                             destination.native_layers, copy_depth, copy_stencil);
    if (copy_depth)
        destination.written = true;
    if (copy_stencil)
        destination.stencil_written = true;
}
void ImageCache::RecordDepthStencilCopies(const Image& source, const Image& destination,
                                          ID3D12GraphicsCommandList* commands,
                                          u32 first_source_layer, u32 first_destination_layer,
                                          u32 layers, bool copy_depth, bool copy_stencil) {
    const auto copy_subresource = [&](u32 source_subresource, u32 destination_subresource) {
        D3D12_TEXTURE_COPY_LOCATION source_location{};
        source_location.pResource = source.Native();
        source_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        source_location.SubresourceIndex = source_subresource;
        D3D12_TEXTURE_COPY_LOCATION destination_location{};
        destination_location.pResource = destination.Native();
        destination_location.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        destination_location.SubresourceIndex = destination_subresource;
        // Depth/stencil and MSAA copies must cover the entire subresource.
        commands->CopyTextureRegion(&destination_location, 0, 0, 0, &source_location, nullptr);
    };
    for (u32 layer = 0; layer < layers; ++layer) {
        const u32 src_layer = first_source_layer + layer;
        const u32 dst_layer = first_destination_layer + layer;
        for (u32 mip = 0; mip < source.info.resources.levels; ++mip) {
            if (copy_depth) {
                copy_subresource(
                    DepthSubresource(mip, src_layer, source.info.resources.levels),
                    DepthSubresource(mip, dst_layer, destination.info.resources.levels));
            }
            if (copy_stencil) {
                copy_subresource(StencilSubresource(mip, src_layer, source.info.resources.levels,
                                                    source.native_layers),
                                 StencilSubresource(mip, dst_layer,
                                                    destination.info.resources.levels,
                                                    destination.native_layers));
            }
        }
    }
}
void ImageCache::RetireUploads(u64 fence) {
    if (!pending_resolve_scratch.empty() && !fence)
        throw std::runtime_error("D3D12 resolve scratch requires a submission fence");
    transfer_fence = fence;
    for (auto& [key, image] : images) {
        transfer_pool->Retire(std::move(image->upload), fence);
        transfer_pool->Retire(std::move(image->stencil_upload), fence);
    }
    if (tilizer)
        tilizer->RetireUploads(fence);
    for (auto& resource : pending_resolve_scratch)
        retired_resolve_scratch.emplace_back(fence, std::move(resource));
    pending_resolve_scratch.clear();
    ReclaimResolveScratch();
}
void ImageCache::CommitDownloads() {
    const u64 fence = transfer_fence ? transfer_fence : device->LastSignaledValue();
    if (device->CompletedValue() < fence)
        throw std::runtime_error("D3D12 image readback requested before transfer fence");
    for (auto& [key, image] : images) {
        if (persistent && !image->download_requested)
            continue;
        if (image->written || image->stencil_written)
            ++statistics.downloads;
        image->download_requested = false;
        if (image->has_stencil) {
            if (image->msaa)
                CommitMsaaStencilDownloads(*image);
            else
                CommitStencilDownloads(*image);
            continue;
        }
        if (!image->written)
            continue;
        void* mapped;
        const auto entries =
            TilingRuntime::Entries(image->info, image->footprints, image->base_layer);
        const bool tiled =
            image->gpu_tiled && TilingRuntime::Supported(image->info, entries.size());
        if (tiled) {
            winrt::check_hresult(image->tiled_readback->Map(0, nullptr, &mapped));
        } else {
            winrt::check_hresult(image->readback->Map(0, nullptr, &mapped));
        }
        if (tiled && persistent) {
            try {
                write(image->info.guest_address,
                      {static_cast<const u8*>(mapped), image->info.guest_size});
            } catch (...) {
                const D3D12_RANGE empty{0, 0};
                image->tiled_readback->Unmap(0, &empty);
                throw;
            }
        } else if (tiled) {
            image->guest.resize(image->info.guest_size);
            std::memcpy(image->guest.data(), mapped, image->guest.size());
        } else {
            image->guest.resize(image->info.guest_size);
            read(image->info.guest_address, image->guest);
            if (image->info.props.is_tiled) {
                image->linear.resize(image->guest.size());
                VideoCore::ConvertTiling(image->guest, image->linear, image->info, false);
            }
            CopyRows(*image, mapped, false);
            if (image->info.props.is_tiled)
                VideoCore::ConvertTiling(image->linear, image->guest, image->info, true);
        }
        image->gpu_tiled = false;
        const D3D12_RANGE empty{0, 0};
        if (tiled)
            image->tiled_readback->Unmap(0, &empty);
        else
            image->readback->Unmap(0, &empty);
        if (!tiled || !persistent)
            write(image->info.guest_address, image->guest);
        image->written = false;
    }
    for (auto& [key, image] : images) {
        if (image->invalidate_after_download) {
            image->invalidate_after_download = false;
            image->resident = false;
            image->cpu_dirty = true;
            image->guest.clear();
            image->stencil_guest.clear();
        }
    }
    RetireUploads(fence);
    for (auto& [key, image] : images) {
        transfer_pool->Retire(std::move(image->readback), fence);
        transfer_pool->Retire(std::move(image->stencil_readback), fence);
        image->tiled_readback = nullptr;
        if (persistent) {
            std::vector<u8>{}.swap(image->guest);
            std::vector<u8>{}.swap(image->linear);
            std::vector<u8>{}.swap(image->stencil_guest);
            std::vector<u8>{}.swap(image->stencil_linear);
        }
    }
    if (tilizer)
        tilizer->ReleaseReadbacks(fence);
}
} // namespace D3D12
