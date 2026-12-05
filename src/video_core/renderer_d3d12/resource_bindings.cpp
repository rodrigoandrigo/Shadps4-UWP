#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <winrt/base.h>
#include "core/uwp/memory_pressure.h"
#include "video_core/renderer_d3d12/attachment_feedback.h"
#include "video_core/renderer_d3d12/format_views.h"
#include "video_core/renderer_d3d12/image_buffer_alias.h"
#include "video_core/renderer_d3d12/resource_bindings.h"
#include "video_core/renderer_d3d12/sampler_filter_policy.h"

namespace D3D12 {
namespace {
constexpr bool UsesArrayTextureView(AmdGpu::ImageType type) {
    using Type = AmdGpu::ImageType;
    return type == Type::Color1DArray || type == Type::Color2DArray ||
           type == Type::Color2DMsaaArray || type == Type::Cube;
}

// The ordinary D3D12 descriptor presents guest cube faces as a Texture2DArray.
// Accept only complete guest cubes, with no padding or truncated face range.
bool IsCompleteCubeFaceView(const AmdGpu::Image& sharp, const VideoCore::ImageInfo& info) {
    constexpr u32 FacesPerCube = 6;
    return sharp.GetType() == AmdGpu::ImageType::Cube && !info.props.is_pow2 &&
           info.num_samples == 1 && info.size.width == info.size.height &&
           info.resources.layers == sharp.NumLayers() && sharp.base_array <= sharp.last_array &&
           sharp.last_array < info.resources.layers && sharp.base_array % FacesPerCube == 0 &&
           (sharp.last_array + 1) % FacesPerCube == 0;
}

// Two descriptors may start at different slice boundaries in a plain
// thickness-one surface. Prove both mip-zero layouts independently before
// permitting an interior offset; matching the tile selector alone is not enough.
bool HasExactMicrotiledFeedbackSlices(const VideoCore::ImageInfo& view,
                                      const VideoCore::ImageInfo& target, u32 view_slices) {
    using T = AmdGpu::TileMode;
    using A = AmdGpu::ArrayMode;
    const bool supported_tile =
        view.props.is_depth ? view.tile_mode == T::Depth1DThin
                            : view.tile_mode == T::Thin1DThin || view.tile_mode == T::Display1DThin;
    if (!supported_tile || target.props.is_volume || target.size.depth != 1 ||
        view.props.is_depth != target.props.is_depth || view.tile_mode != target.tile_mode ||
        view.num_bits != target.num_bits)
        return false;
    const auto slice_bytes = [](const VideoCore::ImageInfo& image, u32 slices) -> u64 {
        const auto& mip = image.mips_layout[0];
        if (!image.props.is_tiled || image.array_mode != A::Array1DTiledThin1 ||
            image.props.is_pow2 || image.props.is_block || image.props.has_stencil ||
            image.stencil_addr || image.stencil_size || image.alt_tile || image.bank_swizzle ||
            image.micro_tiled_mips || image.meta_info.htile_addr || image.meta_info.cmask_addr ||
            image.meta_info.fmask_addr || image.num_samples != 1 || image.resources.levels != 1 ||
            !image.num_bits || (image.num_bits & 7u) || !image.guest_address ||
            (image.guest_address & 255u) || !slices || mip.offset || mip.pitch < image.size.width ||
            mip.height < image.size.height || ((mip.pitch | mip.height) & 7u))
            return 0;
        const u64 bytes = u64(mip.pitch) * mip.height * (image.num_bits / 8);
        return bytes && !(bytes & 255u) && mip.size == image.guest_size &&
                       image.guest_size % bytes == 0 && image.guest_size / bytes == slices
                   ? bytes
                   : 0;
    };
    const u64 bytes = slice_bytes(view, view_slices);
    return bytes && view.mips_layout[0].pitch == target.mips_layout[0].pitch &&
           view.mips_layout[0].height == target.mips_layout[0].height &&
           bytes == slice_bytes(target, target.resources.layers);
}

void CheckWrapMode(AmdGpu::ClampMode mode) {
    switch (mode) {
    case AmdGpu::ClampMode::Wrap:
    case AmdGpu::ClampMode::Mirror:
    case AmdGpu::ClampMode::ClampLastTexel:
    case AmdGpu::ClampMode::MirrorOnceLastTexel:
    case AmdGpu::ClampMode::ClampBorder:
    case AmdGpu::ClampMode::ClampHalfBorder:
    case AmdGpu::ClampMode::MirrorOnceHalfBorder:
    case AmdGpu::ClampMode::MirrorOnceBorder:
        return;
    default:
        throw std::runtime_error(
            "Guest sampler border/mirror mode requires shader coordinate emulation");
    }
}

D3D12_TEXTURE_ADDRESS_MODE AddressMode(AmdGpu::ClampMode mode) {
    switch (mode) {
    case AmdGpu::ClampMode::Wrap:
        return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    case AmdGpu::ClampMode::Mirror:
        return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
    case AmdGpu::ClampMode::ClampLastTexel:
        return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    case AmdGpu::ClampMode::MirrorOnceLastTexel:
        return D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE;
    case AmdGpu::ClampMode::ClampBorder:
    case AmdGpu::ClampMode::ClampHalfBorder:
    case AmdGpu::ClampMode::MirrorOnceHalfBorder:
    case AmdGpu::ClampMode::MirrorOnceBorder:
        return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
    default:
        throw std::runtime_error(
            "Guest sampler border/mirror mode requires shader coordinate emulation");
    }
}
UINT Component(AmdGpu::CompSwizzle component) {
    const u32 value = u32(component);
    if (value >= 4 && value <= 7)
        return value - 4;
    if (component == AmdGpu::CompSwizzle::Zero)
        return D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0;
    if (component == AmdGpu::CompSwizzle::One)
        return D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1;
    throw std::runtime_error("Invalid guest texture component selector");
}
} // namespace
ResourceBindings::ResourceBindings(D3D12DeviceContext& context, ResourceCache& buffer_cache,
                                   ImageCache& image_cache, std::span<CompiledShader*> shaders,
                                   std::span<const StreamOutSlot> strmout_slots,
                                   D3D12DescriptorArena* resource_heap,
                                   D3D12DescriptorArena* sampler_heap, bool fence_safe,
                                   DescriptorBindingTier descriptor_tier,
                                   bool feature_level_11_1_or_higher)
    : device{context}, buffers{buffer_cache}, images{image_cache},
      resources{resource_heap ? *resource_heap : owned_resources},
      samplers{sampler_heap ? *sampler_heap : owned_samplers} {
    if (!fence_safe && (resource_heap || sampler_heap))
        device.Wait(device.LastSignaledValue());
    u32 resource_count{}, sampler_count{}, strmout_used{};
    std::array<StageDescriptorUsage, Shader::MaxStageTypes> descriptor_usage{};
    for (auto* shader : shaders) {
        const u32 stage = static_cast<u32>(shader->info.sw_stage);
        if (stage >= descriptor_usage.size())
            throw std::runtime_error("Invalid D3D12 guest shader stage");
        auto& stage_usage = descriptor_usage[stage];
        for (const auto& binding : shader->binary->bindings) {
            if (binding.binding < shader->start_bindings.unified)
                throw std::runtime_error("Invalid guest shader binding base");
            if (binding.space != stage + 1)
                throw std::runtime_error(
                    "Guest shader descriptor register space does not match stage");
            const bool class_matches_type = (binding.kind == ResourceKind::Buffer &&
                                             binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_UAV) ||
                                            (binding.kind == ResourceKind::Constants &&
                                             binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_CBV) ||
                                            (binding.kind == ResourceKind::Image &&
                                             (binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_SRV ||
                                              binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_UAV)) ||
                                            (binding.kind == ResourceKind::Sampler &&
                                             binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER);
            if (!class_matches_type)
                throw std::runtime_error("Guest shader descriptor class/type mismatch");
            switch (binding.type) {
            case D3D12_DESCRIPTOR_RANGE_TYPE_CBV:
                stage_usage.cbv += binding.count;
                break;
            case D3D12_DESCRIPTOR_RANGE_TYPE_SRV:
                stage_usage.srv += binding.count;
                break;
            case D3D12_DESCRIPTOR_RANGE_TYPE_UAV:
                stage_usage.uav += binding.count;
                break;
            case D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER:
                stage_usage.sampler += binding.count;
                break;
            default:
                throw std::runtime_error("Invalid guest shader descriptor type");
            }
            u32 index = binding.binding - shader->start_bindings.unified;
            if (binding.kind == ResourceKind::Buffer) {
                if (index >= shader->info.buffers.size() || binding.count != 1)
                    throw std::runtime_error("Invalid guest buffer descriptor mapping");
            } else {
                if (binding.kind == ResourceKind::Constants)
                    throw std::runtime_error(
                        "D3D12 guest uniform-buffer CBV bindings are not implemented");
                if (index < shader->info.buffers.size())
                    throw std::runtime_error("Guest shader resource class mismatch");
                index -= shader->info.buffers.size();
                u32 image_index{};
                while (image_index < shader->info.images.size()) {
                    const u32 count = shader->info.images[image_index].NumBindings(shader->info);
                    if (index < count)
                        break;
                    index -= count;
                    ++image_index;
                }
                if (binding.kind == ResourceKind::Image) {
                    if (image_index >= shader->info.images.size() || index ||
                        binding.count != shader->info.images[image_index].NumBindings(shader->info))
                        throw std::runtime_error("Invalid guest image descriptor mapping");
                    index = image_index;
                } else if (binding.kind != ResourceKind::Sampler ||
                           image_index != shader->info.images.size() ||
                           index >= shader->info.samplers.size() || binding.count != 1)
                    throw std::runtime_error("Invalid guest sampler descriptor mapping");
            }
            if (!binding.count)
                throw std::runtime_error("Guest shader descriptor range is empty");
            const bool sampler = binding.kind == ResourceKind::Sampler;
            auto& count = sampler ? sampler_count : resource_count;
            auto& ranges = sampler ? sampler_ranges : resource_ranges;
            const u32 capacity = sampler ? MaxSamplerDescriptorCount : MaxResourceDescriptorCount;
            if (!CanAppendDescriptorCount(count, binding.count, capacity))
                throw std::runtime_error("Guest shader descriptor budget exceeded");
            ranges.push_back({binding.type, binding.count, binding.binding, binding.space, count});
            for (u32 element = 0; element < binding.count; ++element) {
                entries.push_back({shader, binding, index, element, count++});
                ResourceCache::Range range{};
                if (binding.kind == ResourceKind::Buffer) {
                    const auto& resource = shader->info.buffers[index];
                    if (resource.buffer_type == Shader::BufferType::Guest) {
                        const auto sharp = resource.GetSharp(shader->info);
                        range = {sharp.base_address,
                                 u64(sharp.num_records) * std::max<u32>(1, sharp.stride)};
                        if (range.address > UINT64_MAX - range.size)
                            throw std::runtime_error("Guest shader buffer address overflow");
                    } else if (resource.buffer_type == Shader::BufferType::Strmout) {
                        if (strmout_used >= 4)
                            throw std::runtime_error(
                                "D3D12 stream-out capture binding count exceeds slots");
                        range = {strmout_slots[strmout_used].address,
                                 strmout_slots[strmout_used].size};
                        ++strmout_used;
                    } else if (resource.buffer_type != Shader::BufferType::Flatbuf &&
                               resource.buffer_type != Shader::BufferType::ClipPlanes &&
                               resource.buffer_type != Shader::BufferType::GdsBuffer &&
                               resource.buffer_type != Shader::BufferType::ImageAddressTable &&
                               resource.buffer_type != Shader::BufferType::BufferAddressTable &&
                               resource.buffer_type != Shader::BufferType::SamplerTable &&
                               resource.buffer_type != Shader::BufferType::StrmoutCounter &&
                               resource.buffer_type != Shader::BufferType::SharedMemory)
                        throw std::runtime_error(
                            "D3D12 shader special buffer requires additional execution state");
                }
                guest_ranges.push_back(range);
            }
        }
    }
    if (!FitsDescriptorBindingTier(descriptor_tier, feature_level_11_1_or_higher, descriptor_usage))
        throw std::runtime_error(
            "Guest shader descriptors exceed the device ResourceBindingTier limits");
    if (!FitsDescriptorHeapUsage(resource_count, sampler_count))
        throw std::runtime_error("Guest shader descriptor budget exceeded");
    feedback_resource_views.resize(entries.size());
    resident_color_mips.resize(entries.size());
    if (!resource_heap) {
        resources.Initialize(device.Device(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                             std::max(1u, resource_count), true);
        static_cast<void>(resources.Allocate(std::max(1u, resource_count)));
    }
    if (!sampler_heap) {
        samplers.Initialize(device.Device(), D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            std::max(1u, sampler_count), true);
        static_cast<void>(samplers.Allocate(std::max(1u, sampler_count)));
    }
    static_cast<void>(resources.Cpu(std::max(1u, resource_count) - 1));
    static_cast<void>(samplers.Cpu(std::max(1u, sampler_count) - 1));
}
bool ResourceBindings::Aliases(VAddr first, u64 first_size, VAddr second, u64 second_size) const {
    return buffers.Aliases(first, first_size, second, second_size);
}
void ResourceBindings::PrepareBuffers() {
    buffer_ranges = guest_ranges;
    snapshot_buffers.assign(entries.size(), false);
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        const auto& range = guest_ranges[i];
        if (entry.binding.kind != ResourceKind::Buffer || !range.address || !range.size ||
            range.size > 4096 || (range.address & 3) || (range.size & 3))
            continue;
        const auto& resource = entry.shader->info.buffers[entry.index];
        if (resource.buffer_type != Shader::BufferType::Guest || resource.is_written ||
            resource.is_coherent ||
            buffers.HasPendingWrites(range.address, range.size) ||
            !buffers.Canonicalize(range.address, range.size).physical)
            continue;
        const bool writable_alias = std::ranges::any_of(entries, [&](const auto& other) {
            const auto index = &other - entries.data();
            return other.binding.kind == ResourceKind::Buffer &&
                   other.shader->info.buffers[other.index].is_written &&
                   Aliases(range.address, range.size, guest_ranges[index].address,
                           guest_ranges[index].size);
        });
        if (!writable_alias) {
            buffer_ranges[i] = {};
            snapshot_buffers[i] = true;
        }
    }
}
std::vector<ResourceCache::Range> ResourceBindings::AccessRanges(VAddr border_colors) const {
    auto ranges = guest_ranges;
    for (const auto& entry : entries) {
        if (entry.binding.kind == ResourceKind::Image) {
            if (entry.element != 0)
                continue; // The binding's mip descriptors share one guest allocation.
            const auto& resource = entry.shader->info.images[entry.index];
            const auto sharp = resource.GetSharp(entry.shader->info);
            if (sharp) {
                const auto info = ShaderImageLayout(sharp, resource);
                ranges.push_back({info.guest_address, info.guest_size});
                ranges.push_back({info.stencil_addr, info.stencil_size});
            }
        } else if (entry.binding.kind == ResourceKind::Sampler) {
            const auto sharp =
                entry.shader->info.samplers[entry.index].GetSharp(entry.shader->info);
            if (sharp.border_color_type.Value() == AmdGpu::BorderColor::Custom) {
                const u64 offset = sharp.border_color_ptr.Value() * 16;
                if (!border_colors || border_colors > UINT64_MAX - offset - 16)
                    throw std::runtime_error("Invalid guest custom sampler border table");
                ranges.push_back({border_colors + offset, 16});
            }
        }
    }
    AppendResidentMipRanges(ranges);
    return ranges;
}
std::vector<ResourceCache::Range> ResourceBindings::ImageRanges() const {
    std::vector<ResourceCache::Range> result;
    for (const auto& entry : entries)
        // Count each logical binding separately, not each descriptor of its mip table.
        if (entry.binding.kind == ResourceKind::Image && entry.element == 0) {
            const auto& resource = entry.shader->info.images[entry.index];
            const auto sharp = resource.GetSharp(entry.shader->info);
            if (sharp) {
                const auto info = ShaderImageLayout(sharp, resource);
                result.push_back({info.guest_address, info.guest_size});
                result.push_back({info.stencil_addr, info.stencil_size});
            }
        }
    return result;
}
void ResourceBindings::ValidateInputRange(VAddr address, u64 size) const {
    if (address > UINT64_MAX - size)
        throw std::runtime_error("Guest input range overflow");
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        if (entry.binding.kind == ResourceKind::Buffer &&
            entry.shader->info.buffers[entry.index].is_written &&
            Aliases(address, size, guest_ranges[i].address, guest_ranges[i].size))
            throw std::runtime_error(
                "D3D12 writable shader/input buffer alias requires coherent fetching");
        if (entry.binding.kind == ResourceKind::Image) {
            const auto& resource = entry.shader->info.images[entry.index];
            const auto sharp = resource.GetSharp(entry.shader->info);
            if (sharp && resource.is_written) {
                const auto info = ShaderImageLayout(sharp, resource);
                const bool aliases_depth =
                    Aliases(address, size, info.guest_address, info.guest_size);
                const bool aliases_stencil =
                    Aliases(address, size, info.stencil_addr, info.stencil_size);
                if (aliases_depth || aliases_stencil)
                    throw std::runtime_error(
                        "D3D12 writable image/input alias requires coherent fetching");
            }
        }
    }
}
void ResourceBindings::ValidateTargetRange(VAddr address, u64 size, bool written,
                                           bool allow_sampled_attachment_feedback) const {
    if (address > UINT64_MAX - size)
        throw std::runtime_error("Guest render target range overflow");
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        if (Aliases(address, size, guest_ranges[i].address, guest_ranges[i].size)) {
            const auto& resource = entry.shader->info.buffers[entry.index];
            if (written || resource.is_written ||
                resource.buffer_type == Shader::BufferType::Strmout)
                throw std::runtime_error(
                    "D3D12 writable attachment/buffer feedback requires ordered access");
        }
        if (entry.binding.kind == ResourceKind::Image) {
            const auto& resource = entry.shader->info.images[entry.index];
            const auto sharp = resource.GetSharp(entry.shader->info);
            if (sharp) {
                const auto info = ShaderImageLayout(sharp, resource);
                const bool overlap = Aliases(address, size, info.guest_address, info.guest_size) ||
                                     Aliases(address, size, info.stencil_addr, info.stencil_size);
                const bool sampled_feedback = allow_sampled_attachment_feedback && written &&
                                              !resource.is_written && !resource.is_feedback &&
                                              !resource.is_atomic &&
                                              entry.binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                if (overlap && !sampled_feedback &&
                    (written || resource.is_written || !allow_sampled_attachment_feedback))
                    throw std::runtime_error(
                        "D3D12 writable attachment/image feedback requires ordered access");
            }
        }
    }
}
std::vector<ResourceCache::Range> ResourceBindings::CpuRanges(VAddr border_colors,
                                                              bool written_only) const {
    std::vector<ResourceCache::Range> ranges;
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        if (entry.binding.kind == ResourceKind::Image || !guest_ranges[i].address ||
            !guest_ranges[i].size)
            continue;
        if (written_only && (entry.binding.kind != ResourceKind::Buffer ||
                             !entry.shader->info.buffers[entry.index].is_written))
            continue;
        ranges.push_back(guest_ranges[i]);
    }
    if (!written_only)
        for (const auto& entry : entries) {
            if (entry.binding.kind != ResourceKind::Sampler)
                continue;
            const auto sharp =
                entry.shader->info.samplers[entry.index].GetSharp(entry.shader->info);
            if (sharp.border_color_type.Value() != AmdGpu::BorderColor::Custom)
                continue;
            const u64 offset = sharp.border_color_ptr.Value() * 16;
            if (!border_colors || border_colors > UINT64_MAX - offset - 16)
                throw std::runtime_error("Invalid guest custom sampler border table");
            ranges.push_back({border_colors + offset, 16});
        }
    return ranges;
}
void ResourceBindings::PrepareImages(
    const ImageCache::ImageMigration& migrate,
    const std::function<bool(const ImageCache::Image&)>& can_bind_mip) {
    std::ranges::fill(resident_color_mips, ImageCache::ResidentColorMip{});
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        if (entry.binding.kind != ResourceKind::Image || entry.element != 0)
            continue;
        const auto& resource = entry.shader->info.images[entry.index];
        const auto sharp = resource.GetSharp(entry.shader->info);
        if (!sharp)
            continue;
        const auto type = sharp.GetViewType(resource.is_array);
        const bool array = UsesArrayTextureView(type);
        const auto info = ShaderImageLayout(sharp, resource);
        auto format = ConvertImageFormat(info.pixel_format);
        const bool writable = entry.binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        if (resource.is_depth)
            format = sharp.GetDataFmt() == AmdGpu::DataFormat::Format16 ? DXGI_FORMAT_R16_UNORM
                                                                        : DXGI_FORMAT_R32_FLOAT;
        if (writable && format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
            format = DXGI_FORMAT_R8G8B8A8_UNORM;
        if (can_bind_mip && !resource.is_depth && !resource.is_atomic &&
            (type == AmdGpu::ImageType::Color1D || type == AmdGpu::ImageType::Color1DArray ||
             type == AmdGpu::ImageType::Color2D || type == AmdGpu::ImageType::Color2DArray ||
             type == AmdGpu::ImageType::Color3D ||
             (!writable && IsCompleteCubeFaceView(sharp, info))) &&
            sharp.base_array < info.resources.layers &&
            (array ? sharp.NumViewLayers(resource.is_array) <=
                         info.resources.layers - sharp.base_array
                   : sharp.base_array == 0)) {
            using MipMode = Shader::MipStorageFallbackMode;
            const auto mode = resource.mip_fallback_mode;
            const u32 base_mip = sharp.base_level;
            const u32 storage_mip =
                base_mip + (mode == MipMode::ConstantIndex ? resource.constant_mip_index : 0);
            const bool static_store = entry.binding.count == 1 &&
                                      (mode == MipMode::None || mode == MipMode::ConstantIndex) &&
                                      storage_mip < info.resources.levels;
            const bool dynamic_store = mode == MipMode::DynamicIndex &&
                                       base_mip < info.resources.levels &&
                                       entry.binding.count <= info.resources.levels - base_mip;
            const bool storage_write = writable && resource.is_written && !resource.is_feedback &&
                                       (static_store || dynamic_store);
            const bool sampled_read =
                entry.binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_SRV && !resource.is_written &&
                !resource.is_feedback && !sharp.min_lod && mode == MipMode::None &&
                base_mip < info.resources.levels &&
                sharp.NumViewLevels(resource.is_array) <= info.resources.levels - base_mip;
            if (sampled_read || storage_write) {
                const auto& store_only = entry.shader->write_only_typed_images;
                const bool require_typed_load =
                    entry.index >= store_only.size() || !store_only[entry.index];
                const auto resident = images.FindResidentColorMip(info, format, array, writable,
                                                                  require_typed_load, can_bind_mip);
                if (resident.image) {
                    // Entries were appended contiguously for this binding. Use one
                    // owner for the entire table, or leave the entire table on the
                    // ordinary path. Upload adds each entry's guest mip offset.
                    std::fill_n(resident_color_mips.begin() + i, entry.binding.count, resident);
                    continue;
                }
            }
        }
        images.GetImage(info, TypelessFormat(format),
                        writable ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                 : D3D12_RESOURCE_FLAG_NONE,
                        array ? 0 : sharp.base_array, array ? 0 : 1, false, 15, false, false, false,
                        false, migrate);
    }
}
bool ResourceBindings::HasResidentColorMips() const {
    return std::ranges::any_of(resident_color_mips, [](const auto& view) { return view.image; });
}
void ResourceBindings::AppendResidentMipRanges(std::vector<ResourceCache::Range>& ranges) const {
    for (u32 i = 0; i < entries.size(); ++i) {
        if (entries[i].element != 0 || !resident_color_mips[i].image)
            continue;
        const auto& owner = resident_color_mips[i].image->info;
        ranges.push_back({owner.guest_address, owner.guest_size});
    }
}

bool ResourceBindings::PrepareAttachmentFeedback(std::span<ImageCache::Image*> attachments,
                                                 std::span<const bool> attachment_writes,
                                                 bool writes_only_first_layer,
                                                 ImageCache::Image* depth_attachment,
                                                 bool depth_writes,
                                                 ID3D12GraphicsCommandList* commands) {
    constexpr u64 MaxSnapshotBytes = 32ULL * 1024 * 1024;
    if (attachment_writes.size() != attachments.size())
        throw std::runtime_error("D3D12 attachment feedback write-mask count is invalid");
    feedback_resource_views.assign(entries.size(), FeedbackView{});
    feedback_snapshot_bytes = 0;
    struct SnapshotView {
        ImageCache::Image* target{};
        u32 first_layer{};
        u32 layers{};
        bool array_view{};
        bool volume{};
    };
    std::vector<SnapshotView> source_targets(entries.size());
    std::optional<bool> texture_copy_between_dimensions;
    bool bound_readonly_depth{};
    const auto same_backing = [&](VAddr first, u64 first_size, VAddr second, u64 second_size) {
        if (first_size != second_size)
            return false;
        const auto a = buffers.Canonicalize(first, first_size);
        const auto b = buffers.Canonicalize(second, second_size);
        return a.address == b.address && a.physical == b.physical;
    };
    const auto first_layer_in_backing = [&](const VideoCore::ImageInfo& info,
                                            const VideoCore::ImageInfo& target, u32 source_slices,
                                            bool exact_microtiled) -> std::optional<u32> {
        if (!info.guest_address || !target.guest_address || !info.guest_size ||
            !target.guest_size || !source_slices || !target.resources.layers)
            return {};
        if (exact_microtiled &&
            (buffers.HasRepeatedBacking(info.guest_address, info.guest_size) ||
             buffers.HasRepeatedBacking(target.guest_address, target.guest_size)))
            return {};
        if (target.resources.layers == source_slices &&
            info.mips_layout[0].size == target.mips_layout[0].size &&
            same_backing(info.guest_address, info.guest_size, target.guest_address,
                         target.guest_size))
            return 0;
        const bool linear =
            !target.props.is_tiled && target.array_mode == AmdGpu::ArrayMode::ArrayLinearAligned;
        if ((!linear && !exact_microtiled) || info.mips_layout[0].size != info.guest_size ||
            target.mips_layout[0].size != target.guest_size ||
            target.guest_size % target.resources.layers)
            return {};
        const u64 slice = target.guest_size / target.resources.layers;
        if (info.guest_size != slice * source_slices || info.guest_size > target.guest_size)
            return {};
        const auto offset_to_layer = [&](u64 offset) -> std::optional<u32> {
            if (offset > target.guest_size - info.guest_size || offset % slice)
                return {};
            return u32(offset / slice);
        };
        if (info.guest_address >= target.guest_address) {
            if (const auto same_virtual =
                    offset_to_layer(info.guest_address - target.guest_address))
                return same_virtual;
        }
        const auto target_backing = buffers.Canonicalize(target.guest_address, target.guest_size);
        const auto texture_backing = buffers.Canonicalize(info.guest_address, info.guest_size);
        if (!target_backing.physical || !texture_backing.physical ||
            texture_backing.address < target_backing.address)
            return {};
        return offset_to_layer(texture_backing.address - target_backing.address);
    };
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        if (entry.binding.kind != ResourceKind::Image)
            continue;
        const auto& resource = entry.shader->info.images[entry.index];
        const auto sharp = resource.GetSharp(entry.shader->info);
        if (!sharp)
            continue;
        const auto info = ShaderImageLayout(sharp, resource);
        ImageCache::Image* target{};
        u32 target_slot{};
        for (u32 slot = 0; slot < attachments.size(); ++slot) {
            auto* attachment = attachments[slot];
            if (!attachment || !Aliases(attachment->info.guest_address, attachment->info.guest_size,
                                        info.guest_address, info.guest_size))
                continue;
            if (target)
                throw std::runtime_error(
                    "D3D12 attachment feedback aliases multiple color targets");
            target = attachment;
            target_slot = slot;
        }
        const bool reads_depth = depth_attachment && Aliases(depth_attachment->info.guest_address,
                                                             depth_attachment->info.guest_size,
                                                             info.guest_address, info.guest_size);
        if (reads_depth && target)
            throw std::runtime_error("D3D12 feedback overlaps both color and depth attachments");
        if (!target && !reads_depth)
            continue;
        if (entry.binding.type != D3D12_DESCRIPTOR_RANGE_TYPE_SRV || resource.is_written ||
            resource.is_feedback || resource.is_atomic)
            throw std::runtime_error(
                "D3D12 attachment feedback supports sampled reads only; ordered storage "
                "access is unsupported");
        const auto view_type = sharp.GetViewType(resource.is_array);
        const bool multisampled = info.num_samples > 1;
        using Type = AmdGpu::ImageType;
        const bool array_view = UsesArrayTextureView(view_type);
        // 1D descriptors already bind through Texture2D/Texture2DArray.
        // Match only plain, height-one backing and keep the normal SRV shape.
        const bool linear_1d_view =
            (view_type == Type::Color1D || view_type == Type::Color1DArray) &&
            info.num_samples == 1 && info.size.height == 1 && info.size.depth == 1 &&
            !info.props.is_tiled && !info.props.is_pow2 && !sharp.min_lod &&
            info.tile_mode == AmdGpu::TileMode::DisplayLinearAligned &&
            info.array_mode == AmdGpu::ArrayMode::ArrayLinearAligned &&
            info.resources.layers == sharp.NumLayers();
        const bool supported_dimension =
            multisampled
                ? (view_type == Type::Color2DMsaa || view_type == Type::Color2DMsaaArray)
                : (view_type == Type::Color2D || view_type == Type::Color2DArray || linear_1d_view);
        const u32 view_layers = sharp.NumViewLayers(resource.is_array);
        if (reads_depth) {
            const auto& depth = depth_attachment->info;
            const auto& depth_mip = depth.mips_layout[0];
            const auto& read_mip = info.mips_layout[0];
            const auto desc = depth_attachment->Native()->GetDesc();
            const bool matching_samples = info.num_samples == depth.num_samples &&
                                          sharp.NumSamples() == depth.num_samples &&
                                          desc.SampleDesc.Count == depth.num_samples &&
                                          bool(depth_attachment->msaa) == multisampled;
            const auto expected_format =
                depth.num_bits == 16 ? vk::Format::eD16Unorm : vk::Format::eD32Sfloat;
            const bool compatible =
                resource.is_depth && info.props.is_depth && !info.props.has_stencil &&
                !info.props.is_block && !info.props.is_volume && depth_attachment->has_depth &&
                !depth_attachment->logic_op && matching_samples && supported_dimension &&
                (!multisampled ||
                 (depth_attachment->sample_positions.empty() && desc.SampleDesc.Quality == 0)) &&
                (depth.num_bits == 16 || depth.num_bits == 32) && depth.num_bits == info.num_bits &&
                info.pixel_format == expected_format &&
                desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                desc.Width == depth.size.width && desc.Height == depth.size.height &&
                desc.DepthOrArraySize == depth_attachment->native_layers && desc.MipLevels == 1 &&
                !(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) && sharp.base_level == 0 &&
                sharp.NumViewLevels(resource.is_array) == 1 &&
                resource.mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                info.resources.levels == 1 && depth.resources.levels == 1 &&
                info.size == depth.size && info.pitch == depth.pitch &&
                info.props.is_tiled == depth.props.is_tiled &&
                info.props.is_pow2 == depth.props.is_pow2 && info.tile_mode == depth.tile_mode &&
                info.array_mode == depth.array_mode && info.bank_swizzle == depth.bank_swizzle &&
                info.alt_tile == depth.alt_tile &&
                info.micro_tiled_mips == depth.micro_tiled_mips && !read_mip.offset &&
                !depth_mip.offset && read_mip.height == depth_mip.height &&
                (read_mip.pitch == depth_mip.pitch ||
                 (!depth.props.is_tiled && read_mip.pitch >= depth_mip.pitch &&
                  u64(read_mip.pitch) * read_mip.height * depth.resources.layers *
                          depth.num_samples * (depth.num_bits / 8) ==
                      depth_mip.size));
            const bool exact_microtiled =
                compatible && !depth_attachment->has_stencil &&
                HasExactMicrotiledFeedbackSlices(info, depth, info.resources.layers);
            const auto guest_first_layer =
                compatible
                    ? first_layer_in_backing(info, depth, info.resources.layers, exact_microtiled)
                    : std::nullopt;
            if (!guest_first_layer || u64(sharp.base_array) + view_layers > info.resources.layers ||
                (!array_view && view_layers != 1))
                throw std::runtime_error("D3D12 sampled depth feedback requires a contained "
                                         "single-mip depth view with matching sample layout");
            const u32 first_layer = *guest_first_layer + sharp.base_array;
            if (first_layer < depth_attachment->base_layer)
                throw std::runtime_error("D3D12 sampled depth view starts outside the attachment");
            const u32 local = first_layer - depth_attachment->base_layer;
            if (!AttachmentFeedback::IsSafeArrayReadRange(
                    local, view_layers, 0, depth_attachment->native_layers, false, false, 0))
                throw std::runtime_error("D3D12 sampled depth view exceeds the attached slices");
            if (depth_writes && (!writes_only_first_layer || local == 0))
                throw std::runtime_error("D3D12 writable depth feedback requires a disjoint slice "
                                         "and a known first-layer draw");

            DXGI_FORMAT depth_srv{};
            switch (desc.Format) {
            case DXGI_FORMAT_R16_TYPELESS:
                depth_srv = DXGI_FORMAT_R16_UNORM;
                break;
            case DXGI_FORMAT_R32_TYPELESS:
                depth_srv = DXGI_FORMAT_R32_FLOAT;
                break;
            default:
                depth_srv = PlanarDepthStencilViews(desc.Format).depth;
                if (depth_srv == DXGI_FORMAT_UNKNOWN)
                    throw std::runtime_error(
                        "D3D12 depth attachment has no compatible sampled view");
                break;
            }
            D3D12_FEATURE_DATA_FORMAT_SUPPORT support{depth_srv};
            winrt::check_hresult(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                      &support, sizeof(support)));
            const auto read_support = multisampled ? D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD
                                                   : D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                                                         D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
            if (!(support.Support1 & read_support))
                throw std::runtime_error("D3D12 cannot read the attached depth view");
            feedback_resource_views[i].format = depth_srv;
            if (depth_writes || (!array_view && depth_attachment->native_layers != 1)) {
                source_targets[i] = {depth_attachment, local, view_layers, array_view};
            } else {
                feedback_resource_views[i].resource = depth_attachment->Native();
                feedback_resource_views[i].first_layer = local;
                bound_readonly_depth = true;
            }
            continue;
        }
        const auto& color = target->info;
        const auto& texture_mip = info.mips_layout[0];
        const auto& target_mip = color.mips_layout[0];
        const bool volume = view_type == Type::Color3D;
        const u32 copy_layers = volume ? info.size.depth : view_layers;
        const u32 allocation_slices = volume ? info.size.depth : info.resources.layers;

        // An array and a volume can share mip zero when each consecutive
        // guest slice has exactly the same byte layout. The accepted microtile
        // modes have thickness one: the volume does not interleave Z in a tile.
        const u64 slice_bytes = u64(texture_mip.pitch) * texture_mip.height * (info.num_bits / 8);
        const bool linear_volume_layout =
            !info.props.is_tiled && info.tile_mode == AmdGpu::TileMode::DisplayLinearAligned &&
            info.array_mode == AmdGpu::ArrayMode::ArrayLinearAligned;
        const bool exact_microtiled =
            HasExactMicrotiledFeedbackSlices(info, color, allocation_slices);
        const bool volume_view =
            volume && info.props.is_volume && info.resources.layers == 1 && info.size.depth &&
            info.size.depth <= D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION &&
            info.size.width <= D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION &&
            info.size.height <= D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION && !info.props.is_pow2 &&
            !info.alt_tile && !info.bank_swizzle && !sharp.min_lod && !sharp.base_array &&
            info.num_samples == 1 && color.size.depth == 1 &&
            info.pixel_format == color.pixel_format && !(info.num_bits & 7u) && slice_bytes &&
            (linear_volume_layout || exact_microtiled) && info.guest_size % slice_bytes == 0 &&
            color.guest_size % slice_bytes == 0 &&
            info.guest_size / slice_bytes == info.size.depth &&
            color.guest_size / slice_bytes == color.resources.layers &&
            texture_mip.size == info.guest_size && target_mip.size == color.guest_size;
        const bool matching_layout =
            !resource.is_depth && !info.props.is_depth && !info.props.is_block &&
            (!info.props.is_volume || volume_view) && !color.props.is_depth &&
            !color.props.is_block && !color.props.is_volume && !target->has_stencil &&
            !target->logic_op && color.resources.levels == 1 && info.resources.levels == 1 &&
            color.resources.layers && info.resources.layers && !texture_mip.offset &&
            !target_mip.offset && texture_mip.pitch == target_mip.pitch &&
            texture_mip.height == target_mip.height && color.num_samples == info.num_samples &&
            MatchesColorEncoding(color, info) &&
            (volume ? info.size.width == color.size.width && info.size.height == color.size.height
                    : info.size == color.size) &&
            info.pitch == color.pitch && info.num_bits == color.num_bits &&
            info.tile_mode == color.tile_mode && info.props.is_tiled == color.props.is_tiled &&
            info.array_mode == color.array_mode && info.props.is_pow2 == color.props.is_pow2 &&
            info.micro_tiled_mips == color.micro_tiled_mips &&
            info.bank_swizzle == color.bank_swizzle && info.alt_tile == color.alt_tile;
        // Only color snapshots support cube views. Their array layers keep
        // the same order and count as in the ordinary cube binding.
        const bool cube_view = IsCompleteCubeFaceView(sharp, info) && !sharp.min_lod;
        const bool supported_view =
            (supported_dimension || cube_view || volume_view) && sharp.base_level == 0 &&
            sharp.NumViewLevels(resource.is_array) == 1 && sharp.NumSamples() == info.num_samples &&
            (array_view || view_layers == 1) &&
            resource.mip_fallback_mode == Shader::MipStorageFallbackMode::None;

        // Linear views and proven thickness-one layouts can start at an
        // interior slice. Other tiled layouts can change bank/swizzle with the
        // base address, so they still require the entire backing to match.
        const auto guest_first_layer =
            matching_layout
                ? first_layer_in_backing(info, color, allocation_slices, exact_microtiled)
                : std::nullopt;
        if (!supported_view || !guest_first_layer ||
            u64(sharp.base_array) + view_layers > info.resources.layers)
            throw std::runtime_error(
                "D3D12 attachment feedback requires a contained single-mip color view");
        const u32 first_target_layer = *guest_first_layer + sharp.base_array;
        if (first_target_layer < target->base_layer)
            throw std::runtime_error("D3D12 attachment feedback view starts outside the target");
        const u32 local_first_layer = first_target_layer - target->base_layer;
        if (!AttachmentFeedback::IsSafeArrayReadRange(
                local_first_layer, copy_layers, 0, target->native_layers,
                attachment_writes[target_slot], writes_only_first_layer, 0))
            throw std::runtime_error(
                "D3D12 writable attachment feedback requires a disjoint slice and a known "
                "first-layer draw");
        const auto color_view = ConvertImageFormat(info.pixel_format);
        const auto native_format = target->Native()->GetDesc().Format;
        if (!CompatibleTypelessView(native_format, color_view))
            throw std::runtime_error("D3D12 attachment feedback has an incompatible color SRV");
        // Check every shader view even when several views will share one copy.
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{color_view};
        winrt::check_hresult(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                  &support, sizeof(support)));
        const auto read_support =
            multisampled ? D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD
                         : D3D12_FORMAT_SUPPORT1_SHADER_LOAD | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
        if (!(support.Support1 & read_support))
            throw std::runtime_error("D3D12 cannot read the attachment feedback color view");
        if (volume) {
            D3D12_FEATURE_DATA_FORMAT_INFO format_info{native_format};
            if (!(support.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE3D) ||
                FAILED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &format_info,
                                                            sizeof(format_info))) ||
                format_info.PlaneCount != 1)
                throw std::runtime_error(
                    "D3D12 volume feedback requires a supported single-plane texture format");
            if (!texture_copy_between_dimensions.has_value()) {
                D3D12_FEATURE_DATA_D3D12_OPTIONS13 options{};
                texture_copy_between_dimensions =
                    SUCCEEDED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13,
                                                                   &options, sizeof(options))) &&
                    options.TextureCopyBetweenDimensionsSupported;
            }
        }
        feedback_resource_views[i].format = color_view;
        source_targets[i] = {target, local_first_layer, copy_layers, array_view, volume};
    }

    // Use separate windows for separated layer ranges. Merging the min/max of
    // all views can copy a large unused gap and exhaust the snapshot budget.
    using LayerWindow = std::pair<u32, u32>; // first layer, end (exclusive)
    std::map<ImageCache::Image*, std::vector<LayerWindow>> array_windows;
    for (const auto& view : source_targets) {
        if (view.target && view.array_view)
            array_windows[view.target].emplace_back(view.first_layer,
                                                    view.first_layer + view.layers);
    }
    for (auto& entry : array_windows) {
        auto& windows = entry.second;
        std::ranges::sort(windows);
        size_t merged{};
        for (const auto window : windows) {
            if (merged && window.first <= windows[merged - 1].second)
                windows[merged - 1].second = std::max(windows[merged - 1].second, window.second);
            else
                windows[merged++] = window;
        }
        windows.resize(merged);
    }

    using SnapshotKey = std::tuple<u32, u32, bool>; // first layer, layer count, volume
    std::map<ImageCache::Image*, std::map<SnapshotKey, ID3D12Resource*>> snapshots;
    u64 snapshot_bytes{};
    for (u32 i = 0; i < source_targets.size(); ++i) {
        const auto& view = source_targets[i];
        auto* target = view.target;
        if (!target)
            continue;
        u32 first_layer = view.first_layer;
        u32 layers = view.layers;
        if (view.array_view) {
            const auto& windows = array_windows.at(target);
            const auto window = std::ranges::find_if(windows, [&](const LayerWindow& range) {
                return range.first <= view.first_layer &&
                       view.first_layer + view.layers <= range.second;
            });
            if (window == windows.end())
                throw std::runtime_error("D3D12 attachment feedback snapshot window is missing");
            first_layer = window->first;
            layers = window->second - window->first;
        }
        feedback_resource_views[i].first_layer = view.first_layer - first_layer;
        auto& target_snapshots = snapshots[target];
        const auto key = SnapshotKey{first_layer, layers, view.volume};
        if (const auto found = target_snapshots.find(key); found != target_snapshots.end()) {
            feedback_resource_views[i].resource = found->second;
            continue;
        }
        const auto source_description = target->Native()->GetDesc();
        auto description = source_description;
        const bool depth_copy = target == depth_attachment;
        const auto attachment_format = depth_copy && target->has_stencil
                                           ? target->dsv_format
                                           : ConvertImageFormat(target->info.pixel_format);
        if (description.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
            description.Width != target->info.size.width ||
            description.Height != target->info.size.height ||
            description.DepthOrArraySize != target->native_layers || description.MipLevels != 1 ||
            description.SampleDesc.Count != target->info.num_samples ||
            (depth_copy ? !(description.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
                        : !CompatibleTypelessView(description.Format, attachment_format)))
            throw std::runtime_error(
                "D3D12 attachment feedback target has an unsupported native resource shape");
        if (description.SampleDesc.Count > 1) {
            // Load support was checked per shader view. Quality belongs to the
            // attachment format, which need not be the same as any sampled view.
            D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS quality{attachment_format,
                                                                  description.SampleDesc.Count};
            if (FAILED(device.Device()->CheckFeatureSupport(
                    D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &quality, sizeof(quality))) ||
                description.SampleDesc.Quality >= quality.NumQualityLevels)
                throw std::runtime_error(
                    "D3D12 attachment feedback source lacks the required multisample quality");
        }
        // Allocate only the needed window and express each SRV relative to it.
        // For a volume the layer window becomes Z in one subresource.
        if (view.volume)
            description.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        description.DepthOrArraySize = static_cast<UINT16>(layers);
        // Keep the depth/stencil layout and planar indexing on depth copies.
        // MSAA color textures still need RT capability even in a sampled clone.
        if (depth_copy) {
            description.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        } else {
            description.Flags = description.SampleDesc.Count > 1
                                    ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                                    : D3D12_RESOURCE_FLAG_NONE;
        }
        const auto charge_allocation = [&](const D3D12_RESOURCE_DESC& desc) {
            const auto allocation = device.Device()->GetResourceAllocationInfo(0, 1, &desc);
            if (allocation.SizeInBytes == UINT64_MAX ||
                allocation.SizeInBytes > MaxSnapshotBytes - snapshot_bytes)
                throw std::runtime_error(
                    "D3D12 attachment feedback allocations exceed the 32 MiB per-draw budget");
            snapshot_bytes += allocation.SizeInBytes;
        };
        charge_allocation(description);

        D3D12_PLACED_SUBRESOURCE_FOOTPRINT slice_layout{};
        D3D12_RESOURCE_DESC staging_description{};
        u64 slice_stride{};
        if (view.volume && !texture_copy_between_dimensions.value_or(false)) {
            // A placed footprint is a buffer location, so neither copy needs
            // direct cross-dimensional texture copies. Use the native row size,
            // not the guest pitch (packed colors may use an expanded carrier).
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT volume_layout{};
            u32 slice_rows{}, volume_rows{};
            u64 slice_row_bytes{}, volume_row_bytes{}, slice_bytes{}, volume_bytes{};
            device.Device()->GetCopyableFootprints(&source_description, 0, 1, 0, &slice_layout,
                                                   &slice_rows, &slice_row_bytes, &slice_bytes);
            device.Device()->GetCopyableFootprints(&description, 0, 1, 0, &volume_layout,
                                                   &volume_rows, &volume_row_bytes, &volume_bytes);
            const auto& fp = slice_layout.Footprint;
            const auto& volume_fp = volume_layout.Footprint;
            if (slice_bytes == UINT64_MAX || volume_bytes == UINT64_MAX || slice_layout.Offset ||
                volume_layout.Offset || !slice_rows || slice_rows != description.Height ||
                slice_rows != volume_rows || fp.Width != description.Width ||
                fp.Width != volume_fp.Width || fp.Height != description.Height ||
                fp.Height != volume_fp.Height || fp.Depth != 1 || volume_fp.Depth != layers ||
                fp.Format != volume_fp.Format ||
                !CompatibleTypelessView(source_description.Format, fp.Format) || !slice_row_bytes ||
                slice_row_bytes != volume_row_bytes || slice_row_bytes > fp.RowPitch ||
                volume_row_bytes > volume_fp.RowPitch ||
                fp.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
                throw std::runtime_error("D3D12 volume feedback has incompatible copy footprints");
            // Reserve padding after each slice too, so every footprint fits and
            // each subsequent offset obeys legacy texture placement alignment.
            constexpr u64 placement_mask = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1;
            slice_stride = (u64(slice_rows) * fp.RowPitch + placement_mask) & ~placement_mask;
            if (!slice_stride || !layers || slice_stride > MaxSnapshotBytes / layers)
                throw std::runtime_error("D3D12 volume feedback staging exceeds the draw budget");
            staging_description.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            staging_description.Width = slice_stride * layers;
            staging_description.Height = staging_description.DepthOrArraySize =
                staging_description.MipLevels = 1;
            staging_description.SampleDesc.Count = 1;
            staging_description.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            charge_allocation(staging_description);
        }
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        const auto allocate_copy_target = [&](const D3D12_RESOURCE_DESC& desc) {
            auto& resource = feedback_snapshots.emplace_back();
            winrt::check_hresult(Core::Uwp::AllocateMemory([&] {
                return device.Device()->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                                D3D12_RESOURCE_STATE_COPY_DEST,
                                                                nullptr, IID_PPV_ARGS(&resource));
            }));
            // The vector retains both allocations through the submission fence.
            return resource.Get();
        };
        auto* snapshot = allocate_copy_target(description);
        auto* staging = slice_stride ? allocate_copy_target(staging_description) : nullptr;
        const auto old_depth_state = target->state;
        const auto source_barrier = [&](D3D12_RESOURCE_STATES state) {
            if (depth_copy && target->has_stencil) {
                images.BarrierDepthStencilPlanes(*target, commands, state, target->stencil_state);
            } else {
                images.Barrier(*target, commands, state);
            }
        };
        source_barrier(D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
        source.pResource = target->Native();
        source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        destination.pResource = snapshot;
        destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION buffer{};
        buffer.pResource = staging;
        buffer.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        buffer.PlacedFootprint = slice_layout;
        for (u32 layer = 0; layer < layers; ++layer) {
            source.SubresourceIndex = first_layer + layer;
            if (staging) {
                buffer.PlacedFootprint.Offset = slice_stride * layer;
                commands->CopyTextureRegion(&buffer, 0, 0, 0, &source, nullptr);
            } else {
                destination.SubresourceIndex = view.volume ? 0 : layer;
                // A volume receives each layer at a different Z. The combined
                // depth/stencil path still copies only plane zero (depth).
                commands->CopyTextureRegion(&destination, 0, 0, view.volume ? layer : 0, &source,
                                            nullptr);
            }
        }
        source_barrier(depth_copy ? old_depth_state : D3D12_RESOURCE_STATE_RENDER_TARGET);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        if (staging) {
            barrier.Transition = {staging, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
            commands->ResourceBarrier(1, &barrier);
            destination.SubresourceIndex = 0;
            for (u32 layer = 0; layer < layers; ++layer) {
                buffer.PlacedFootprint.Offset = slice_stride * layer;
                commands->CopyTextureRegion(&destination, 0, 0, layer, &buffer, nullptr);
            }
        }
        barrier.Transition = {snapshot, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                              D3D12_RESOURCE_STATE_COPY_DEST,
                              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        commands->ResourceBarrier(1, &barrier);
        target_snapshots.emplace(key, snapshot);
        feedback_resource_views[i].resource = snapshot;
    }
    feedback_snapshot_bytes = snapshot_bytes;
    return bound_readonly_depth;
}
void ResourceBindings::Upload(ID3D12GraphicsCommandList* commands, Shader::PushData& push,
                              std::span<const float, 24> clip_planes, VAddr border_colors,
                              const ResourceCache::Read& read, std::span<const u8, 65536> gds,
                              std::span<const u8> shared_memory) {
    auto views = buffers.GetViews(buffer_ranges.empty() ? guest_ranges : buffer_ranges);
    for (u32 i = 0; i < snapshot_buffers.size(); ++i) {
        if (!snapshot_buffers[i])
            continue;
        const auto& entry = entries[i];
        const auto& range = guest_ranges[i];
        std::vector<u8> contents(range.size);
        read(range.address, contents);
        const u64 identity = 0xfff6000000000000ULL + (u64(entry.shader->info.sw_stage) << 32) +
                             (u64(entry.index) << 16);
        views[i] = {&buffers.GetHostBuffer(identity, contents),
                    0,
                    range.size,
                    range.address,
                    {{range.address, 0, range.size}}};
    }
    std::map<const CompiledShader*, std::vector<u32>> address_tables;
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        if (entry.binding.kind != ResourceKind::Buffer ||
            entry.shader->info.buffers[entry.index].buffer_type != Shader::BufferType::Guest)
            continue;
        auto& table = address_tables[entry.shader];
        if (table.empty())
            table.resize(entry.shader->info.buffers.size() * 4);
        const auto& view = views[i];
        auto segments = view.segments;
        if (segments.empty() && view.buffer)
            segments.push_back({view.guest_address, view.offset, view.size});
        u32 shift = 14;
        const u32 bias = segments.empty() ? 0 : segments.front().offset & 3;
        for (const auto& segment : segments) {
            const u64 begin = segment.address - view.guest_address + bias;
            const u64 end = begin + segment.size;
            if ((segment.offset & 3) != (begin & 3))
                throw std::runtime_error("D3D12 buffer mapping splits a physical word");
            while (shift > 2 && ((begin != bias && (begin & ((1u << shift) - 1))) ||
                                 (end != view.size + bias && (end & ((1u << shift) - 1)))))
                --shift;
        }
        const u32 mask = (1u << shift) - 1;
        const u32 pages = std::max<u64>(1, (view.size + bias + mask) >> shift);
        const u32 start = table.size();
        if (u64(start) + pages > 4ULL * 1024 * 1024)
            throw std::runtime_error("D3D12 buffer address tables exceed allocation budget");
        table.resize(start + pages, UINT32_MAX);
        table[entry.index * 4] = start;
        table[entry.index * 4 + 1] = shift;
        table[entry.index * 4 + 2] = bias;
        table[entry.index * 4 + 3] = view.size;
        for (const auto& segment : segments) {
            const u64 begin = segment.address - view.guest_address + bias;
            const u64 end = begin + segment.size;
            for (u64 page = begin >> shift; page <= (end - 1) >> shift; ++page)
                table[start + page] = u32(segment.offset + (page << shift) - begin);
        }
    }
    for (u32 i = 0; i < entries.size(); ++i) {
        if (entries[i].binding.kind != ResourceKind::Buffer || !views[i].buffer)
            continue;
        for (u32 j = 0; j < i; ++j) {
            if (entries[j].binding.kind != ResourceKind::Buffer || !views[j].buffer ||
                views[i].buffer == views[j].buffer)
                continue;
            if ((entries[i].shader->info.buffers[entries[i].index].is_written ||
                 entries[j].shader->info.buffers[entries[j].index].is_written) &&
                Aliases(guest_ranges[i].address, guest_ranges[i].size, guest_ranges[j].address,
                        guest_ranges[j].size))
                throw std::runtime_error(
                    "D3D12 segmented writable aliases require a shared allocation");
        }
    }
    std::vector<ResourceCache::Buffer*> uploaded_buffers;
    std::vector<ImageCache::Image*> uploaded_images;
    struct BoundImage {
        struct BackingRanges {
            VAddr depth_address;
            u64 depth_size;
            VAddr stencil_address;
            u64 stencil_size;
        } ranges;
        bool writable;
        ImageCache::Image* image;
    };
    const auto image_overlaps_range = [&](const BoundImage::BackingRanges& image, VAddr address,
                                          u64 size) {
        return Aliases(image.depth_address, image.depth_size, address, size) ||
               Aliases(image.stencil_address, image.stencil_size, address, size);
    };
    const auto image_ranges_overlap = [&](const BoundImage::BackingRanges& first,
                                          const BoundImage::BackingRanges& second) {
        return image_overlaps_range(first, second.depth_address, second.depth_size) ||
               image_overlaps_range(first, second.stencil_address, second.stencil_size);
    };
    std::vector<BoundImage> bound_images;
    for (u32 i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        const auto& info = entry.shader->info;
        if (entry.binding.kind == ResourceKind::Buffer) {
            const auto& resource = info.buffers[entry.index];
            auto view = views[i];
            if (resource.buffer_type == Shader::BufferType::Flatbuf) {
                const u64 bytes = (info.flattened_ud_buf.empty() ? Shader::NUM_USER_DATA_REGS
                                                                 : info.flattened_ud_buf.size()) *
                                  sizeof(u32);
                view = {&buffers.GetHostBuffer(0xffff000000000000ULL + (u64(info.sw_stage) << 32),
                                               {reinterpret_cast<const u8*>(info.flat_ud),
                                                static_cast<size_t>(bytes)}),
                        0, bytes};
            } else if (resource.buffer_type == Shader::BufferType::BufferAddressTable) {
                const auto& table = address_tables.at(entry.shader);
                const u64 identity = 0xfff9000000000000ULL + (u64(info.sw_stage) << 32);
                view = {&buffers.GetHostBuffer(identity, {reinterpret_cast<const u8*>(table.data()),
                                                          table.size() * sizeof(u32)}),
                        0, table.size() * sizeof(u32)};
            } else if (resource.buffer_type == Shader::BufferType::ImageAddressTable) {
                const auto& table = entry.shader->image_address_tables.at(entry.index);
                const u64 identity =
                    0xfffa000000000000ULL + (u64(info.sw_stage) << 32) + (u64(entry.index) << 26);
                view = {&buffers.GetHostBuffer(identity, {reinterpret_cast<const u8*>(table.data()),
                                                          table.size() * sizeof(u32)}),
                        0, table.size() * sizeof(u32)};
            } else if (resource.buffer_type == Shader::BufferType::ClipPlanes)
                view = {&buffers.GetHostBuffer(0xfffd000000000000ULL,
                                               {reinterpret_cast<const u8*>(clip_planes.data()),
                                                clip_planes.size_bytes()}),
                        0, clip_planes.size_bytes()};
            else if (resource.buffer_type == Shader::BufferType::GdsBuffer) {
                gds_buffer = &buffers.GetHostBuffer(0xfffc000000000000ULL, gds);
                view = {gds_buffer, 0, gds.size_bytes()};
            } else if (resource.buffer_type == Shader::BufferType::StrmoutCounter) {
                const std::array<u8, 16> zero{};
                strmout_counter = &buffers.GetHostBuffer(0xfff8000000000000ULL, zero);
                strmout_counter->snapshot.clear();
                view = {strmout_counter, 0, zero.size()};
            } else if (resource.buffer_type == Shader::BufferType::SharedMemory) {
                if (shared_memory.empty())
                    throw std::runtime_error("Missing D3D12 shared memory backing");
                auto& scratch = buffers.GetHostBuffer(0xfffb000000000000ULL, shared_memory);
                scratch.snapshot.clear();
                view = {&scratch, 0, shared_memory.size()};
            } else if (resource.buffer_type == Shader::BufferType::SamplerTable) {
                if (info.samplers.empty())
                    throw std::runtime_error("Missing guest sampler table for lowered sampling");
                std::vector<u32> words(info.samplers.size() * SharedSamplerWords, 0);
                for (u32 i = 0; i < info.samplers.size(); ++i) {
                    const auto sharp = info.samplers[i].GetSharp(info);
                    if (!sharp.Valid())
                        throw std::runtime_error("Invalid guest sampler");
                    CheckWrapMode(sharp.clamp_x);
                    CheckWrapMode(sharp.clamp_y);
                    CheckWrapMode(sharp.clamp_z);
                    const u32 xy_linear = sharp.xy_min_filter == AmdGpu::Filter::Bilinear ? 1U : 0U;
                    const u32 z_linear = sharp.z_filter == AmdGpu::ZFilter::Linear ? 1U : 0U;
                    u32 border = 0;
                    std::array<float, 4> border_float{};
                    switch (sharp.border_color_type.Value()) {
                    case AmdGpu::BorderColor::TransparentBlack:
                        break;
                    case AmdGpu::BorderColor::OpaqueBlack:
                        border = 0xff000000u;
                        border_float[3] = 1.f;
                        break;
                    case AmdGpu::BorderColor::White:
                        border = 0xffffffffu;
                        border_float.fill(1.f);
                        break;
                    case AmdGpu::BorderColor::Custom: {
                        const u64 offset = sharp.border_color_ptr.Value() * 16;
                        if (!border_colors || border_colors > UINT64_MAX - offset - 16)
                            throw std::runtime_error("Invalid guest custom sampler border table");
                        read(border_colors + offset,
                             {reinterpret_cast<u8*>(border_float.data()), sizeof(border_float)});
                        break;
                    }
                    }
                    const u32 entry = i * SharedSamplerWords;
                    words[entry] = u32(sharp.clamp_x.Value()) | u32(sharp.clamp_y.Value()) << 3 |
                                   u32(sharp.clamp_z.Value()) << 6 | xy_linear << 9 |
                                   z_linear << 10 | u32(sharp.depth_compare_func.Value()) << 11 |
                                   (sharp.trunc_coord ? 1U << 14 : 0U);
                    words[entry + 1] = border;
                    words[entry + 2] = std::bit_cast<u32>(sharp.MinLod());
                    words[entry + 3] = std::bit_cast<u32>(sharp.MaxLod());
                    words[entry + 4] = std::bit_cast<u32>(sharp.LodBias());
                    words[entry + 5] =
                        u32(sharp.xy_mag_filter.Value()) | (u32(sharp.xy_min_filter.Value()) << 2) |
                        (u32(sharp.mip_filter.Value()) << 4) |
                        (u32(sharp.filter_mode.Value()) << 6) |
                        (u32(sharp.max_aniso.Value()) << 8) | (u32(sharp.z_filter.Value()) << 11);
                    for (u32 c = 0; c < 4; ++c)
                        words[entry + 6 + c] = std::bit_cast<u32>(border_float[c]);
                    std::memcpy(words.data() + entry + 12, &sharp, sizeof(sharp));
                }
                const u64 identity = 0xfff7000000000000ULL + (u64(info.sw_stage) << 32);
                view = {&buffers.GetHostBuffer(identity, {reinterpret_cast<const u8*>(words.data()),
                                                          words.size() * sizeof(u32)}),
                        0, words.size() * sizeof(u32)};
            } else if (resource.buffer_type != Shader::BufferType::Guest)
                push.AddOffset(entry.shader->start_bindings.buffer + entry.index, view.offset & 15);
            D3D12_UNORDERED_ACCESS_VIEW_DESC descriptor{};
            descriptor.Format = DXGI_FORMAT_R32_TYPELESS;
            descriptor.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            const bool translated = resource.buffer_type == Shader::BufferType::Guest;
            descriptor.Buffer.FirstElement = translated ? 0 : (view.offset & ~u64{15}) / 4;
            descriptor.Buffer.NumElements =
                view.buffer
                    ? ((translated ? view.buffer->size : view.size + (view.offset & 15)) + 3) / 4
                    : 1;
            descriptor.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            device.Device()->CreateUnorderedAccessView(
                view.buffer ? view.buffer->native.Get() : nullptr, nullptr, &descriptor,
                resources.Cpu(entry.heap_index));
            if (view.buffer) {
                if (std::ranges::find(uploaded_buffers, view.buffer) == uploaded_buffers.end()) {
                    buffers.Upload(*view.buffer, commands);
                    uploaded_buffers.push_back(view.buffer);
                }
                if (resource.is_written && resource.buffer_type != Shader::BufferType::SharedMemory)
                    buffers.MarkWritten(view);
            }
        } else if (entry.binding.kind == ResourceKind::Sampler) {
            const auto& resource = info.samplers[entry.index];
            const auto sharp = resource.GetSharp(info);
            if (!sharp.Valid())
                throw std::runtime_error("Invalid guest sampler");
            D3D12_SAMPLER_DESC descriptor{};
            descriptor.AddressU = AddressMode(sharp.clamp_x);
            descriptor.AddressV = AddressMode(sharp.clamp_y);
            descriptor.AddressW = AddressMode(sharp.clamp_z);
            const bool aniso = AmdGpu::IsAnisoFilter(sharp.xy_min_filter) ||
                               AmdGpu::IsAnisoFilter(sharp.xy_mag_filter);
            const auto reduction = resource.is_depth ? D3D12_FILTER_REDUCTION_TYPE_COMPARISON
                                   : sharp.filter_mode.Value() == AmdGpu::FilterMode::Min
                                       ? D3D12_FILTER_REDUCTION_TYPE_MINIMUM
                                   : sharp.filter_mode.Value() == AmdGpu::FilterMode::Max
                                       ? D3D12_FILTER_REDUCTION_TYPE_MAXIMUM
                                       : D3D12_FILTER_REDUCTION_TYPE_STANDARD;
            const bool point_mip_aniso = SamplerFilterPolicy::UseAnisotropicPointMip(
                aniso, device.AnisoFilterWithPointMipSupported(), sharp.mip_filter.Value());
            const D3D12_FILTER anisotropic_filter =
                point_mip_aniso ? static_cast<D3D12_FILTER>(
                                      D3D12_ANISOTROPIC_FILTERING_BIT |
                                      D3D12_ENCODE_BASIC_FILTER(D3D12_FILTER_TYPE_LINEAR,
                                                                D3D12_FILTER_TYPE_LINEAR,
                                                                D3D12_FILTER_TYPE_POINT, reduction))
                                : D3D12_ENCODE_ANISOTROPIC_FILTER(reduction);
            descriptor.Filter =
                aniso
                    ? anisotropic_filter
                    : D3D12_ENCODE_BASIC_FILTER(
                          sharp.xy_min_filter == AmdGpu::Filter::Bilinear ? D3D12_FILTER_TYPE_LINEAR
                                                                          : D3D12_FILTER_TYPE_POINT,
                          sharp.xy_mag_filter == AmdGpu::Filter::Bilinear ? D3D12_FILTER_TYPE_LINEAR
                                                                          : D3D12_FILTER_TYPE_POINT,
                          sharp.mip_filter == AmdGpu::MipFilter::Linear ? D3D12_FILTER_TYPE_LINEAR
                                                                        : D3D12_FILTER_TYPE_POINT,
                          reduction);
            descriptor.MipLODBias = std::clamp(sharp.LodBias(), -16.0f, 15.99f);
            descriptor.MinLOD = sharp.MinLod();
            descriptor.MaxLOD = sharp.MaxLod();
            descriptor.MaxAnisotropy = static_cast<UINT>(sharp.MaxAniso());
            descriptor.ComparisonFunc =
                D3D12_COMPARISON_FUNC(u32(sharp.depth_compare_func.Value()) + 1);
            switch (sharp.border_color_type.Value()) {
            case AmdGpu::BorderColor::TransparentBlack:
                break;
            case AmdGpu::BorderColor::OpaqueBlack:
                descriptor.BorderColor[3] = 1;
                break;
            case AmdGpu::BorderColor::White:
                std::fill_n(descriptor.BorderColor, 4, 1.f);
                break;
            case AmdGpu::BorderColor::Custom: {
                const u64 offset = sharp.border_color_ptr.Value() * 16;
                if (!border_colors || border_colors > UINT64_MAX - offset - 16)
                    throw std::runtime_error("Invalid guest custom sampler border table");
                read(border_colors + offset, {reinterpret_cast<u8*>(descriptor.BorderColor),
                                              sizeof(descriptor.BorderColor)});
                break;
            }
            }
            device.Device()->CreateSampler(&descriptor, samplers.Cpu(entry.heap_index));
        } else {
            const auto& resource = info.images[entry.index];
            const auto sharp = resource.GetSharp(info);
            const bool writable = entry.binding.type == D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
            const auto type = sharp.GetViewType(resource.is_array);
            const bool array = UsesArrayTextureView(type);
            const bool volume = type == AmdGpu::ImageType::Color3D;
            const bool multisampled = type == AmdGpu::ImageType::Color2DMsaa ||
                                      type == AmdGpu::ImageType::Color2DMsaaArray;
            if (multisampled && (writable || sharp.NumSamples() == 1))
                throw std::runtime_error(
                    "D3D12 multisample images require read-only views and at least two samples");
            const auto image_info = ShaderImageLayout(sharp, resource);
            if (writable && IsExpandedSrgbFormat(image_info.pixel_format))
                throw std::runtime_error(
                    "D3D12 expanded R8/RG8 sRGB images do not support typed UAV storage");
            DXGI_FORMAT format = ConvertImageFormat(image_info.pixel_format);
            if (resource.is_depth)
                format = sharp.GetDataFmt() == AmdGpu::DataFormat::Format16 ? DXGI_FORMAT_R16_UNORM
                                                                            : DXGI_FORMAT_R32_FLOAT;
            if (writable && format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
                format = DXGI_FORMAT_R8G8B8A8_UNORM;
            if (writable && IsPackedColorStorage(format)) {
                const auto& store_only = entry.shader->write_only_typed_images;
                const bool requires_load = resource.is_feedback ||
                                           entry.index >= store_only.size() ||
                                           !store_only[entry.index];
                if (!SupportsPackedColorStorage(device.Device(), format, volume, requires_load))
                    throw std::runtime_error(
                        "D3D12 device lacks the required packed color UAV access");
            } else if (resource.is_feedback) {
                D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
                winrt::check_hresult(device.Device()->CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support)));
                if (!(support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD))
                    throw std::runtime_error(
                        "D3D12 image feedback requires typed UAV load support");
            }
            ImageCache::Image* image{};
            const auto& feedback = feedback_resource_views[i];
            const auto& resident = resident_color_mips[i];
            const bool use_resident_mip = resident.image && !feedback.resource;
            if (sharp) {
                const BoundImage::BackingRanges image_ranges{
                    image_info.guest_address, image_info.guest_size, image_info.stencil_addr,
                    image_info.stencil_size};
                for (const auto& bound : bound_images)
                    if (image_ranges_overlap(image_ranges, bound.ranges) &&
                        bound.writable != writable)
                        throw std::runtime_error(
                            "D3D12 SRV/UAV image alias was not lowered to shared storage");
                for (u32 buffer_index = 0; buffer_index < entries.size(); ++buffer_index) {
                    const auto& buffer_entry = entries[buffer_index];
                    const auto& range = guest_ranges[buffer_index];
                    if (buffer_entry.binding.kind == ResourceKind::Buffer &&
                        (writable || resource.is_written ||
                         buffer_entry.shader->info.buffers[buffer_entry.index].is_written) &&
                        image_overlaps_range(image_ranges, range.address, range.size))
                        throw std::runtime_error(
                            "D3D12 simultaneous image/buffer aliases require coherent views");
                }
                if (use_resident_mip) {
                    image = resident.image;
                } else if (!feedback.resource) {
                    image = &images.GetImage(image_info, TypelessFormat(format),
                                             writable ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                                      : D3D12_RESOURCE_FLAG_NONE,
                                             array ? 0 : sharp.base_array, array ? 0 : 1);
                }
                for (const auto& bound : bound_images)
                    if (image_ranges_overlap(image_ranges, bound.ranges) && bound.image != image &&
                        (writable || bound.writable))
                        throw std::runtime_error(
                            "D3D12 overlapping texture layouts require shared image views");
                bound_images.push_back({image_ranges, writable, image});
                if (image && !use_resident_mip &&
                    std::ranges::find(uploaded_images, image) == uploaded_images.end()) {
                    images.Upload(*image, commands);
                    uploaded_images.push_back(image);
                }
                if (image && resource.is_depth && !writable && image->has_stencil) {
                    format = PlanarDepthStencilViews(image->dsv_format).depth;
                    if (format == DXGI_FORMAT_UNKNOWN)
                        throw std::runtime_error(
                            "D3D12 depth/stencil image has no compatible sampled view format");
                }
                if (image && (!use_resident_mip || entry.element == 0)) {
                    // A resident mip table is backed by one native image. One
                    // transition/UAV barrier covers the table before it is bound.
                    images.Barrier(*image, commands,
                                   writable ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                                            : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                                                  D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    image->written |= resource.is_written;
                }
            }
            const u32 mip =
                sharp.base_level +
                (resource.mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex
                     ? entry.element
                 : resource.mip_fallback_mode == Shader::MipStorageFallbackMode::ConstantIndex
                     ? resource.constant_mip_index
                     : 0);
            if (mip >= sharp.NumLevels() || sharp.base_array >= sharp.NumLayers())
                throw std::runtime_error("Guest image view range exceeds image allocation");
            const u32 view_mip = use_resident_mip ? resident.mip + mip : mip;
            const u32 first_layer = feedback.resource  ? feedback.first_layer
                                    : use_resident_mip ? resident.first_layer + sharp.base_array
                                                       : sharp.base_array;
            if (writable) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC descriptor{};
                descriptor.Format = format;
                descriptor.ViewDimension = volume  ? D3D12_UAV_DIMENSION_TEXTURE3D
                                           : array ? D3D12_UAV_DIMENSION_TEXTURE2DARRAY
                                                   : D3D12_UAV_DIMENSION_TEXTURE2D;
                if (volume)
                    descriptor.Texture3D = {view_mip, 0, std::max(1u, u32(sharp.depth + 1) >> mip)};
                else if (array)
                    descriptor.Texture2DArray = {view_mip, first_layer,
                                                 sharp.NumViewLayers(resource.is_array), 0};
                else
                    descriptor.Texture2D = {view_mip, 0};
                device.Device()->CreateUnorderedAccessView(image ? image->Native() : nullptr,
                                                           nullptr, &descriptor,
                                                           resources.Cpu(entry.heap_index));
            } else {
                D3D12_SHADER_RESOURCE_VIEW_DESC descriptor{};
                descriptor.Format =
                    feedback.format != DXGI_FORMAT_UNKNOWN ? feedback.format : format;
                descriptor.ViewDimension = multisampled
                                               ? (array ? D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY
                                                        : D3D12_SRV_DIMENSION_TEXTURE2DMS)
                                           : volume ? D3D12_SRV_DIMENSION_TEXTURE3D
                                           : array  ? D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                                                    : D3D12_SRV_DIMENSION_TEXTURE2D;
                const auto mapping = sharp.DstSelect();
                const auto map_guest_component = [&](AmdGpu::CompSwizzle component) {
                    if (!IsExpandedSrgbFormat(image_info.pixel_format))
                        return component;
                    switch (component) {
                    case AmdGpu::CompSwizzle::Green:
                        return image_info.pixel_format == vk::Format::eR8Srgb
                                   ? AmdGpu::CompSwizzle::Zero
                                   : AmdGpu::CompSwizzle::Green;
                    case AmdGpu::CompSwizzle::Blue:
                        return AmdGpu::CompSwizzle::Zero;
                    case AmdGpu::CompSwizzle::Alpha:
                        return AmdGpu::CompSwizzle::One;
                    default:
                        return component;
                    }
                };
                const std::array<UINT, 4> components{Component(map_guest_component(mapping.r)),
                                                     Component(map_guest_component(mapping.g)),
                                                     Component(map_guest_component(mapping.b)),
                                                     Component(map_guest_component(mapping.a))};
                descriptor.Shader4ComponentMapping = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(
                    components[0], components[1], components[2], components[3]);
                if (multisampled && array)
                    descriptor.Texture2DMSArray = {first_layer,
                                                   sharp.NumViewLayers(resource.is_array)};
                else if (multisampled)
                    descriptor.Texture2DMS.UnusedField_NothingToDefine = 0;
                else if (volume)
                    descriptor.Texture3D = {view_mip, sharp.NumViewLevels(resource.is_array),
                                            float(sharp.min_lod) / 256};
                else if (array)
                    descriptor.Texture2DArray = {
                        view_mip,    sharp.NumViewLevels(resource.is_array),
                        first_layer, sharp.NumViewLayers(resource.is_array),
                        0,           float(sharp.min_lod) / 256};
                else
                    descriptor.Texture2D = {view_mip, sharp.NumViewLevels(resource.is_array), 0,
                                            float(sharp.min_lod) / 256};
                ID3D12Resource* resource_view = feedback.resource;
                if (!resource_view && image)
                    resource_view = image->Native();
                device.Device()->CreateShaderResourceView(resource_view, &descriptor,
                                                          resources.Cpu(entry.heap_index));
            }
        }
    }
}
void ResourceBindings::Bind(ID3D12GraphicsCommandList* commands, bool graphics, u32 resource_slot,
                            u32 sampler_slot) {
    ID3D12DescriptorHeap* heaps[]{resources.Heap(), samplers.Heap()};
    commands->SetDescriptorHeaps(2, heaps);
    if (!resource_ranges.empty()) {
        if (graphics)
            commands->SetGraphicsRootDescriptorTable(resource_slot, resources.Gpu(0));
        else
            commands->SetComputeRootDescriptorTable(resource_slot, resources.Gpu(0));
    }
    if (!sampler_ranges.empty()) {
        if (graphics)
            commands->SetGraphicsRootDescriptorTable(sampler_slot, samplers.Gpu(0));
        else
            commands->SetComputeRootDescriptorTable(sampler_slot, samplers.Gpu(0));
    }
}
void ResourceBindings::CommitGds(std::span<u8, 65536> gds) {
    if (gds_buffer)
        std::memcpy(gds.data(), gds_buffer->host_data.data(), gds.size_bytes());
}
} // namespace D3D12
