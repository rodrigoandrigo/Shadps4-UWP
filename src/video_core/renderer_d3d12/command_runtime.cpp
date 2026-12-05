#include "core/uwp/memory_pressure.h"
#include "video_core/renderer_d3d12/command_runtime.h"
#include "video_core/renderer_d3d12/image_buffer_alias.h"

#include "common/logging/log.h"
#include "video_core/renderdoc.h"
#include "video_core/renderer_d3d12/cmask_address.h"
#include "video_core/renderer_d3d12/color_clear.h"
#include "video_core/renderer_d3d12/format_views.h"
#include "video_core/renderer_d3d12/logic_op_policy.h"
#include "video_core/renderer_d3d12/profile.h"
#include "video_core/renderer_d3d12/resource_bindings.h"
#include "video_core/renderer_d3d12/temporal_jitter.h"
#include "video_core/texture_cache/cpu_tiling.h"
#include "video_core/texture_cache/resolve_layer_policy.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <winrt/base.h>

namespace D3D12 {
namespace {
Profile runtime_profile;
std::atomic<u64> runtime_identity{1};

// Legacy CMASK nibbles: low bits select the FMASK state; high bits the color state.
constexpr u32 CmaskColorClear = 0;
constexpr u32 CmaskColorWithZeroFmask = 0xC;
constexpr u32 CmaskColorUncompressed = 0xF;

constexpr u32 CmaskColorWithExplicitFmask(u32 coverage_log2) {
    return CmaskColorWithZeroFmask | coverage_log2;
}

struct FmaskResolveEncoding {
    AmdGpu::DataFormat storage;
    u32 bits_per_sample;
};

std::optional<FmaskResolveEncoding> GetFmaskResolveEncoding(u32 coverage_log2, u32 fragments_log2) {
    using F = AmdGpu::DataFormat;
    if (fragments_log2 == 0 && coverage_log2 >= 1 && coverage_log2 <= 4)
        return FmaskResolveEncoding{coverage_log2 == 4 ? F::Format16 : F::Format8, 1};
    if (coverage_log2 == 4 && fragments_log2 >= 1 && fragments_log2 <= 3)
        return fragments_log2 == 1 ? FmaskResolveEncoding{F::Format32, 2}
                                   : FmaskResolveEncoding{F::Format32_32, 4};
    if (coverage_log2 == 1 && fragments_log2 == 1)
        return FmaskResolveEncoding{F::Format8, 1};
    if (coverage_log2 == 2 && (fragments_log2 == 1 || fragments_log2 == 2))
        return FmaskResolveEncoding{F::Format8, 2};
    if (coverage_log2 == 3 && fragments_log2 == 1)
        return FmaskResolveEncoding{F::Format16, 2};
    if (coverage_log2 == 3 && (fragments_log2 == 2 || fragments_log2 == 3))
        return FmaskResolveEncoding{F::Format32, 4};
    return std::nullopt;
}

VideoCore::ImageInfo FmaskResolveLayout(const AmdGpu::ColorBuffer& buffer,
                                        const VideoCore::ImageInfo& source, bool allow_eqaa) {
    const u32 samples = source.num_samples;
    const u32 coverage_log2 = buffer.attrib.num_samples_log2;
    const u32 fragments_log2 = buffer.attrib.num_fragments_log2;
    const auto encoding = GetFmaskResolveEncoding(coverage_log2, fragments_log2);
    if (!buffer.info.compression || !buffer.FmaskAddress() || !encoding ||
        (!allow_eqaa && fragments_log2 != coverage_log2) || samples != (1u << fragments_log2) ||
        buffer.info.dcc_enable || buffer.info.cmask_addr_type || buffer.attrib.fmask_bank_height ||
        buffer.info.fmask_compression_disable_ci || buffer.info.fmask_compress_1frag_only ||
        AmdGpu::IsInteger(buffer.GetNumberFmt()))
        throw std::runtime_error("Unsupported D3D12 FMASK resolve configuration");
    const u32 pitch = (buffer.pitch.fmask_tile_max + 1) * 8;
    const u32 pixels = (buffer.fmask_slice.tile_max + 1) * 64;
    const u32 height = pixels / pitch;
    if (!source.size.width || !source.size.height || source.size.width > pitch ||
        source.size.height > height || pixels % pitch || height > 16384 ||
        !source.resources.layers || source.resources.layers > 2048)
        throw std::runtime_error("Invalid D3D12 FMASK resolve dimensions");
    auto descriptor = AmdGpu::Image::Null(false);
    descriptor.base_address = buffer.fmask_base_address;
    descriptor.type = u64(AmdGpu::ImageType::Color2DArray);
    descriptor.depth = descriptor.last_array = source.resources.layers - 1;
    descriptor.width = pitch - 1;
    descriptor.height = height - 1;
    descriptor.pitch = pitch - 1;
    descriptor.tiling_index = u32(buffer.attrib.fmask_tile_mode_index);
    descriptor.alt_tile_mode = source.alt_tile;
    descriptor.data_format = u64(encoding->storage);
    descriptor.num_format = u64(AmdGpu::NumberFormat::Uint);
    if (descriptor.GetTileMode() != AmdGpu::TileMode::Thin2DThin &&
        descriptor.GetTileMode() != AmdGpu::TileMode::Thin3DThin)
        throw std::runtime_error("Unsupported D3D12 FMASK resolve tile mode");
    VideoCore::ImageInfo layout{descriptor, false};
    const auto& mip = layout.mips_layout[0];
    const u64 expected = u64(pixels) * source.resources.layers * (layout.num_bits / 8);
    if (mip.pitch != pitch || mip.height != height || layout.guest_size != expected ||
        expected > 64ULL * 1024 * 1024 || buffer.FmaskAddress() > UINT64_MAX - expected)
        throw std::runtime_error("D3D12 FMASK resolve storage differs from the descriptor");
    return layout;
}
} // namespace
CommandRuntime::CommandRuntime() = default;
u64 CommandRuntime::NextRuntimeIdentity() {
    return runtime_identity.fetch_add(1, std::memory_order_relaxed);
}
CommandRuntime::~CommandRuntime() {
    const bool drained = DrainForDestruction();
    if (!drained) {
        LOG_ERROR(Core, "Could not prove native D3D12 queue completion while destroying runtime");
    } else if (!failed) {
        try {
            ReadGpuTiming();
        } catch (...) {
            LOG_ERROR(Core, "Could not read native D3D12 GPU timing while destroying runtime");
        }
    }
    if (gpu_timing.submissions)
        std::fprintf(stderr, "NATIVE_GPU final_average_us=%.3f submissions=%llu\n",
                     double(gpu_timing.ticks) * 1000000.0 / double(gpu_timing.frequency) /
                         double(gpu_timing.submissions),
                     static_cast<unsigned long long>(gpu_timing.submissions));
    contexts.clear();
}
bool CommandRuntime::DrainForDestruction() noexcept {
    if (destruction_drained)
        return true;
    try {
        if (failed) {
            if (!recovery_abandoned && !device.DrainAfterFailure())
                return false;
            for (auto& context : contexts) {
                context->failed = true;
                context->recovery_abandoned = recovery_abandoned;
            }
        } else {
            DrainContexts();
            if (device.DirectQueue())
                device.Wait(device.LastSignaledValue());
        }
    } catch (...) {
        if (!recovery_abandoned && !device.DrainAfterFailure())
            return false;
        failed = true;
        for (auto& context : contexts) {
            context->failed = true;
            context->recovery_abandoned = recovery_abandoned;
        }
    }
    for (auto& context : contexts)
        context->destruction_drained = true;
    destruction_drained = true;
    return true;
}
void CommandRuntime::StopAfterFailure() {
    auto* owner = coordinator ? coordinator : this;
    std::scoped_lock lock{owner->mutex};
    owner->failed = true;
    for (auto& context : owner->contexts)
        context->failed = true;
}
CommandRuntime::RecoveryCheckpoint CommandRuntime::CreateRecoveryCheckpoint() {
    std::scoped_lock lock{mutex};
    if (coordinator)
        throw std::runtime_error("D3D12 recovery requires coordinator access");
    if (image_mapping_count.load())
        return {};
    Flush();
    RecoveryCheckpoint checkpoint{};
    checkpoint.owner = this;
    checkpoint.identity = recovery_identity;
    checkpoint.device = device.Device();
    checkpoint.submitted_lists = device.SubmittedLists();
    checkpoint.gds = gds;
    checkpoint.strmout_filled = StrmoutFilledSize();
    checkpoint.occlusion_total = occlusion_total;
    checkpoint.occlusion_enabled = occlusion_enabled;
    return checkpoint;
}
bool CommandRuntime::CanRecover(const RecoveryCheckpoint& checkpoint) {
    std::scoped_lock lock{mutex};
    return !coordinator && !image_mapping_count.load() && checkpoint.owner == this &&
           checkpoint.identity == recovery_identity && checkpoint.device == device.Device() &&
           checkpoint.submitted_lists == device.SubmittedLists();
}
void CommandRuntime::AbandonForRecovery(const RecoveryCheckpoint& checkpoint) {
    std::scoped_lock lock{mutex};
    if (!CanRecover(checkpoint))
        throw std::runtime_error("D3D12 recovery cannot replay submitted guest commands");
    failed = recovery_abandoned = true;
    for (auto& context : contexts)
        context->failed = context->recovery_abandoned = true;
}
void CommandRuntime::RestoreRecoveryCheckpoint(const RecoveryCheckpoint& checkpoint) {
    std::scoped_lock lock{mutex};
    if (!checkpoint.owner || !checkpoint.device || !device.Device() || failed || coordinator ||
        device.SubmittedLists() || !contexts.empty())
        throw std::runtime_error("D3D12 recovery requires a fresh command runtime");
    gds = checkpoint.gds;
    strmout_filled = checkpoint.strmout_filled;
    occlusion_total = checkpoint.occlusion_total;
    occlusion_enabled = checkpoint.occlusion_enabled;
}
const CommandRuntime::GpuTimingStatistics& CommandRuntime::GpuTimings() {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    ReadGpuTiming();
    if (!contexts.empty()) {
        gpu_timing = {};
        for (auto& context : contexts) {
            const auto& timing = context->GpuTimings();
            gpu_timing.submissions += timing.submissions;
            gpu_timing.ticks += timing.ticks;
            gpu_timing.frequency = timing.frequency;
        }
    }
    return gpu_timing;
}
void CommandRuntime::ReadGpuTiming() {
    if (!timestamp_fence || device.CompletedValue() < timestamp_fence)
        return;
    void* data{};
    const D3D12_RANGE range{0, 2 * sizeof(u64)};
    winrt::check_hresult(timestamp_readback->Map(0, &range, &data));
    std::array<u64, 2> ticks{};
    std::memcpy(ticks.data(), data, sizeof(ticks));
    const D3D12_RANGE empty{0, 0};
    timestamp_readback->Unmap(0, &empty);
    gpu_timing.ticks += ticks[1] - ticks[0];
    ++gpu_timing.submissions;
    timestamp_fence = 0;
    if (gpu_timing.submissions % 128 == 0)
        std::fprintf(stderr, "NATIVE_GPU average_us=%.3f submissions=%llu\n",
                     double(gpu_timing.ticks) * 1000000.0 / double(gpu_timing.frequency) /
                         double(gpu_timing.submissions),
                     static_cast<unsigned long long>(gpu_timing.submissions));
}
void CommandRuntime::BeginGpuTiming() {
    ReadGpuTiming();
    timestamp_recording = timestamp_heap && !timestamp_fence;
    timestamp_recorded = false;
    if (timestamp_recording)
        commands->EndQuery(timestamp_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
}
void CommandRuntime::EndGpuTiming() {
    if (!timestamp_recording)
        return;
    commands->EndQuery(timestamp_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    commands->ResolveQueryData(timestamp_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                               timestamp_readback.Get(), 0);
    timestamp_recording = false;
    timestamp_recorded = true;
}

std::shared_ptr<VideoCore::ResidentFrame>
CommandRuntime::CapturePresentation(const VideoCore::ImageInfo& info) {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    ProfileScope capture{runtime_profile, "capture_resident"};
    if (failed || image_mapping_count.load() || !info.guest_address || !info.guest_size ||
        info.guest_address > UINT64_MAX - info.guest_size)
        return {};
    MaintainMemory();
    // VideoOut interprets these byte layouts directly. A tiled or converted frame
    // needs image handling, even if a raw buffer overlaps its guest allocation.
    const auto& guest_layout = info.mips_layout[0];
    const u64 visible_row_bytes = u64(info.size.width) * (info.num_bits / 8);
    const u64 guest_row_pitch = u64(guest_layout.pitch) * (info.num_bits / 8);
    u64 raw_span{};
    if (!info.props.is_tiled && !info.props.is_depth && !info.props.is_block &&
        !info.props.is_volume && !info.alt_tile && !info.bank_swizzle &&
        info.tile_mode == AmdGpu::TileMode::DisplayLinearAligned &&
        info.array_mode == AmdGpu::ArrayMode::ArrayLinearAligned &&
        info.type == AmdGpu::ImageType::Color2D && info.num_samples == 1 &&
        info.resources.levels == 1 && info.resources.layers == 1 && info.size.depth == 1 &&
        info.size.width && info.size.height && info.size.width <= 8192 &&
        info.size.height <= 8192 && guest_layout.offset == 0 &&
        guest_layout.height >= info.size.height && guest_layout.size == info.guest_size &&
        guest_row_pitch >= visible_row_bytes &&
        ((info.num_bits == 32 && (info.pixel_format == vk::Format::eR8G8B8A8Srgb ||
                                  info.pixel_format == vk::Format::eA2B10G10R10UnormPack32)) ||
         (info.num_bits == 64 && info.pixel_format == vk::Format::eR16G16B16A16Sfloat))) {
        const u64 span = (info.size.height - 1) * guest_row_pitch + visible_row_bytes;
        if (span <= guest_layout.size)
            raw_span = span;
    }
    struct CaptureSource {
        ImageCache::PresentationView texture;
        ResourceCache::PresentationWrite raw;
        bool HasWrittenImage() const { return texture.image && texture.image->written; }
        bool Dirty() const { return raw.buffer || HasWrittenImage(); }
        bool Conflicts() const {
            return texture.conflicting_write || raw.conflicting_write ||
                   (raw.buffer && HasWrittenImage());
        }
        bool Present() const { return raw.buffer || texture.image; }
    };
    const auto find_source = [&](CommandRuntime& owner, u64 copy_size) {
        return CaptureSource{
            owner.images.FindPresentation(info),
            owner.resources.FindPresentationWrite(info.guest_address, info.guest_size, copy_size)};
    };
    if (!contexts.empty()) {
        const ResourceCache::Range requested{info.guest_address, info.guest_size};
        DrainContexts({&requested, 1}, false);
        const auto coordinator_source = find_source(*this, 0);
        if (coordinator_source.Conflicts() || coordinator_source.Dirty())
            return {};
        CommandRuntime* owner{};
        bool dirty_owner{};
        for (auto& context : contexts) {
            const auto candidate = find_source(*context, raw_span);
            if (candidate.Conflicts() || (dirty_owner && candidate.Dirty()))
                return {}; // No unambiguous GPU owner; use the guest-memory path.
            if (candidate.Present() && (!owner || candidate.Dirty())) {
                owner = context.get();
                dirty_owner = candidate.Dirty();
            }
        }
        if (!owner)
            return {};
        owner->CompleteContext();
        return owner->CapturePresentation(info);
    }
    BeginImages();
    const auto view = find_source(*this, raw_span);
    if (!view.Present() || view.Conflicts())
        return {};
    auto* raw = view.raw.buffer;
    D3D12_RESOURCE_DESC description{};
    if (raw) {
        // Get the same footprint the texture-backed path would expose to the
        // presenter without creating an intermediate texture.
        description.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        description.Width = info.size.width;
        description.Height = info.size.height;
        description.DepthOrArraySize = description.MipLevels = 1;
        description.Format = ConvertImageFormat(info.pixel_format);
        description.SampleDesc.Count = 1;
        description.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    } else {
        description = view.texture.image->Native()->GetDesc();
    }
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    u64 bytes{}, row_bytes{};
    device.Device()->GetCopyableFootprints(&description, raw ? 0 : view.texture.subresource, 1, 0,
                                           &footprint, nullptr, &row_bytes, &bytes);
    const u32 row_pitch = footprint.Footprint.RowPitch;
    if (!bytes || bytes > 128ULL * 1024 * 1024 || footprint.Offset != 0 ||
        footprint.Footprint.Width != info.size.width ||
        footprint.Footprint.Height != info.size.height || footprint.Footprint.Depth != 1 ||
        row_bytes != visible_row_bytes || row_bytes > row_pitch ||
        (info.size.height - 1) * u64(row_pitch) + row_bytes > bytes)
        return {};
    D3D12_RESOURCE_DESC buffer{};
    buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer.Width = bytes;
    buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = 1;
    buffer.SampleDesc.Count = 1;
    buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    Microsoft::WRL::ComPtr<ID3D12Resource> snapshot;
    winrt::check_hresult(Core::Uwp::AllocateMemory([&] {
        return device.Device()->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &buffer,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                        IID_PPV_ARGS(&snapshot));
    }));
    auto frame = std::make_shared<VideoCore::ResidentFrame>();
    HANDLE handle{};
    winrt::check_hresult(device.Device()->CreateSharedHandle(snapshot.Get(), nullptr, GENERIC_ALL,
                                                             nullptr, &handle));
    frame->handle = std::shared_ptr<void>(handle, [](void* value) { CloseHandle(value); });
    frame->bytes = bytes;
    frame->row_pitch = footprint.Footprint.RowPitch;
    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
    BeginGpuTiming();
    RecordingGuard recording{*this};
    if (runtime_profile.enabled)
        runtime_profile.Record("capture_copy_bytes", 128, 0, bytes);
    if (raw) {
        const auto previous = raw->state;
        resources.Barrier(*raw, commands.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
        if (row_pitch == row_bytes && guest_row_pitch == row_bytes) {
            commands->CopyBufferRegion(snapshot.Get(), 0, raw->native.Get(), view.raw.offset,
                                       raw_span);
        } else {
            for (u32 y = 0; y < info.size.height; ++y) {
                commands->CopyBufferRegion(snapshot.Get(), u64(y) * row_pitch, raw->native.Get(),
                                           view.raw.offset + y * guest_row_pitch, row_bytes);
            }
        }
        resources.Barrier(*raw, commands.Get(), previous);
    } else {
        auto& image = *view.texture.image;
        const u32 subresource = view.texture.subresource;
        const auto previous = image.state;
        D3D12_RESOURCE_BARRIER source_barrier{};
        source_barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        source_barrier.Transition = {image.Native(), subresource, previous,
                                     D3D12_RESOURCE_STATE_COPY_SOURCE};
        if (previous != D3D12_RESOURCE_STATE_COPY_SOURCE)
            commands->ResourceBarrier(1, &source_barrier);
        D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
        source.pResource = image.Native();
        source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        source.SubresourceIndex = subresource;
        destination.pResource = snapshot.Get();
        destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        destination.PlacedFootprint = footprint;
        commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        if (previous != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            source_barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            source_barrier.Transition.StateAfter = previous;
            commands->ResourceBarrier(1, &source_barrier);
        }
    }
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {snapshot.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                          D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON};
    commands->ResourceBarrier(1, &barrier);
    EndGpuTiming();
    winrt::check_hresult(commands->Close());
    ProfileSample(runtime_profile, "runtime_submit_wait", 128,
                  [&] { device.Wait(SubmitCommands()); });
    recording.completed = true;
    return frame;
}
u32 CommandRuntime::StrmoutFilledSize() {
    std::scoped_lock lock{mutex};
    if (last_context) {
        last_context->CompleteContext();
        return last_context->strmout_filled;
    }
    return strmout_filled;
}
u64 CommandRuntime::SubmitPending() {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    if (failed)
        throw std::runtime_error("D3D12 cannot submit commands after failure");
    if (!image_watches || contexts.empty() || image_mapping_count.load())
        return Flush(false);
    SubmitReady();
    return device.LastSignaledValue();
}
u64 CommandRuntime::Flush(bool synchronize_guest) {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    DrainContexts();
    for (auto& context : contexts)
        if (!context->failed && (synchronize_guest || !context->image_watches))
            context->Flush(synchronize_guest);
    if (synchronize_guest || !image_watches) {
        SynchronizeBuffers({}, false, true);
        SynchronizeImages({}, false, true);
    } else {
        UpdateImageWatches();
    }
    device.WaitForGpu();
    return device.LastSignaledValue();
}
void CommandRuntime::Initialize(ResourceCache::Read read, ResourceCache::Write write,
                                ResourceCache::Resolve resolve, ResourceCache::Overlaps overlaps) {
    if (!device.Device())
        device.Initialize();
    if (coordinator) {
        output_merger_logic_op_supported = coordinator->output_merger_logic_op_supported;
        uint4_render_target_supported = coordinator->uint4_render_target_supported;
    } else {
        D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
        const HRESULT options_result = device.Device()->CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options));
        output_merger_logic_op_supported = SUCCEEDED(options_result) && options.OutputMergerLogicOp;
        D3D12_FEATURE_DATA_FORMAT_SUPPORT uint4_format{DXGI_FORMAT_R32G32B32A32_UINT};
        const HRESULT format_result = device.Device()->CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT, &uint4_format, sizeof(uint4_format));
        uint4_render_target_supported =
            SUCCEEDED(format_result) &&
            (uint4_format.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0;
    }
    if (!coordinator)
        memory_budget.Initialize(device.Device());
    transfer_pool = std::make_shared<TransferPool>();
    transfer_pool->Initialize(device);
    persistent_pipelines.Initialize("pipelines", device.Device());
    LOG_INFO(Core, "[UWP stage] native driver pipeline disk cache: {}",
             persistent_pipelines.Enabled() ? "enabled" : "disabled");
    NativeTemporalJitter().Reset();
    shaders.Initialize(device.Device(), &resources, D3D_SHADER_MODEL_6_6,
                       device.AnisoFilterWithPointMipSupported());
    this->read = read;
    this->write = write;
    resources.Initialize(device, read, write, std::move(resolve), std::move(overlaps),
                         transfer_pool);
    inputs.Initialize(
        device, read, write, {},
        [this](VAddr a, u64 an, VAddr b, u64 bn) { return resources.Aliases(a, an, b, bn); },
        transfer_pool);
    images.Initialize(
        device, std::move(read), std::move(write),
        [this](VAddr address, u64 size) { return resources.Canonicalize(address, size); }, &shaders,
        transfer_pool, &resources);
    resource_descriptors.Initialize(device.Device(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                                    MaxResourceDescriptorCount, true);
    sampler_descriptors.Initialize(device.Device(), D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                                   MaxSamplerDescriptorCount, true);
    color_descriptors.Initialize(device.Device(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 8, false);
    depth_descriptors.Initialize(device.Device(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 3, false);
    static_cast<void>(resource_descriptors.Allocate(MaxResourceDescriptorCount));
    static_cast<void>(sampler_descriptors.Allocate(MaxSamplerDescriptorCount));
    static_cast<void>(color_descriptors.Allocate(8));
    static_cast<void>(depth_descriptors.Allocate(3));
    if (std::getenv("GAME_PROFILE") &&
        SUCCEEDED(device.DirectQueue()->GetTimestampFrequency(&gpu_timing.frequency)) &&
        gpu_timing.frequency) {
        D3D12_QUERY_HEAP_DESC query{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
        D3D12_RESOURCE_DESC readback{};
        readback.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        readback.Width = 2 * sizeof(u64);
        readback.Height = readback.DepthOrArraySize = readback.MipLevels = 1;
        readback.SampleDesc.Count = 1;
        readback.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_READBACK;
        if (FAILED(device.Device()->CreateQueryHeap(&query, IID_PPV_ARGS(&timestamp_heap))) ||
            FAILED(Core::Uwp::AllocateMemory([&] {
                return device.Device()->CreateCommittedResource(
                    &heap, D3D12_HEAP_FLAG_NONE, &readback, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                    IID_PPV_ARGS(&timestamp_readback));
            }))) {
            timestamp_heap.Reset();
            timestamp_readback.Reset();
            gpu_timing.frequency = 0;
            LOG_WARNING(Core, "Native D3D12 GPU timestamps unavailable");
        }
    }
    device.CreateDirectCommands(allocator, commands);
    EndGpuTiming();
    winrt::check_hresult(commands->Close());
}
struct CommandRuntime::CpuImageAccess {
    std::unique_lock<std::recursive_mutex> lock;
    explicit CpuImageAccess(CommandRuntime& runtime) : lock{runtime.mutex} {}
};
struct CommandRuntime::ImageMappingAccess {
    CommandRuntime& runtime;
    explicit ImageMappingAccess(CommandRuntime& runtime) : runtime{runtime} {
        std::scoped_lock transition{runtime.image_mapping_mutex};
        if (runtime.image_mapping_count.load() == 0)
            runtime.image_mapping_ready.store(false);
        if (runtime.image_mapping_count.fetch_add(1) == 0) {
            try {
                std::scoped_lock lock{runtime.mutex};
                runtime.SynchronizeImages({}, true, true);
                runtime.image_mapping_ready.store(true);
            } catch (...) {
                --runtime.image_mapping_count;
                throw;
            }
        }
    }
    ~ImageMappingAccess() { --runtime.image_mapping_count; }
};
void CommandRuntime::SetImageResidency(ImageWatches callback) {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    DrainContexts();
    for (auto& context : contexts)
        context->SetImageResidency(callback ? ImageWatches{[this](auto) { UpdateImageWatches(); }}
                                            : ImageWatches{});
    if (image_watches)
        SynchronizeImages({}, true, true);
    SynchronizeBuffers({}, true, true);
    inputs.ConfigureResidency(bool(callback) && coordinator);
    resources.ConfigureResidency(bool(callback) && coordinator, [this](VAddr address, u64 size) {
        const ResourceCache::Range range{address, size};
        SynchronizeBuffers({&range, 1}, true);
    });
    image_watches = std::move(callback);
    BeginImages();
    UpdateImageWatches();
}
std::vector<ImageCache::Watch> CommandRuntime::ResourceWatches() const {
    auto watches = images.Watches();
    for (const auto& watch : inputs.Watches())
        watches.push_back({watch.address, watch.size, false});
    for (const auto& watch : resources.Watches())
        watches.push_back({watch.address, watch.size, watch.dirty});
    return watches;
}
void CommandRuntime::SynchronizeBuffers(std::span<const ResourceCache::Range> ranges,
                                        bool invalidate, bool all) {
    if (!all && ranges.empty())
        return;
    bool changed = resources.RequestDownloads(ranges, all);
    if (changed) {
        if (buffer_commands_open)
            throw std::runtime_error("D3D12 buffer ownership must be resolved before recording");
        struct Scope {
            bool& value;
            ~Scope() { value = false; }
        } scope{synchronizing_images};
        synchronizing_images = true;
        std::vector<ResourceCache::Range> access;
        for (const auto& watch : resources.Watches())
            if (watch.dirty)
                access.push_back({watch.address, watch.size});
        const auto lease = acquire_memory ? acquire_memory(access) : nullptr;
        winrt::check_hresult(allocator->Reset());
        winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
        RecordingGuard recording{*this};
        resources.PrepareDownload(commands.Get());
        winrt::check_hresult(commands->Close());
        ProfileSample(runtime_profile, "runtime_submit_wait", 128,
                      [&] { device.Wait(SubmitCommands()); });
        resources.CommitDownloads(bool(lease));
        recording.completed = true;
    }
    if (invalidate) {
        changed |= resources.InvalidateCpu(ranges, all);
        changed |= inputs.InvalidateCpu(ranges, all);
    }
    if (changed)
        UpdateImageWatches();
}
void CommandRuntime::UpdateImageWatches() {
    if (coordinator) {
        coordinator->UpdateImageWatches();
        return;
    }
    if (!contexts.empty() && image_watches) {
        auto watches = ResourceWatches();
        for (auto& context : contexts) {
            auto next = context->ResourceWatches();
            watches.insert(watches.end(), next.begin(), next.end());
        }
        image_watches(watches);
        return;
    }
    if (image_watches)
        image_watches(ResourceWatches());
}
void CommandRuntime::BeginImages() {
    const bool enabled = bool(image_watches) && image_mapping_count.load() == 0;
    if (!enabled && image_watches)
        SynchronizeImages({}, true, true);
    const auto generation = resources.MappingGeneration();
    if (generation != image_mapping_generation) {
        if (images.HasDirtyImages())
            SynchronizeImages({}, true, true);
        images.InvalidateCpu({}, true);
        image_mapping_generation = generation;
    }
    images.ConfigureResidency(enabled, [this](VAddr address, u64 size) {
        const ResourceCache::Range range{address, size};
        SynchronizeImages({&range, 1}, false);
    });
    images.BeginBatch();
}
void CommandRuntime::SynchronizeImages(std::span<const ResourceCache::Range> ranges,
                                       bool invalidate, bool all) {
    if (synchronizing_images)
        throw std::runtime_error("Recursive D3D12 image synchronization");
    if (!all && ranges.empty())
        return;
    bool changed = images.RequestDownloads(ranges, all);
    if (changed) {
        struct Scope {
            bool& value;
            ~Scope() { value = false; }
        } scope{synchronizing_images};
        synchronizing_images = true;
        std::vector<ResourceCache::Range> access;
        for (const auto& watch : images.Watches())
            if (watch.dirty)
                access.push_back({watch.address, watch.size});
        const auto memory_access = acquire_memory ? acquire_memory(access) : nullptr;
        winrt::check_hresult(allocator->Reset());
        winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
        BeginGpuTiming();
        RecordingGuard recording{*this};
        images.PrepareDownloads(commands.Get());
        EndGpuTiming();
        winrt::check_hresult(commands->Close());
        ProfileSample(runtime_profile, "runtime_submit_wait", 128,
                      [&] { device.Wait(SubmitCommands()); });
        images.CommitDownloads();
        recording.completed = true;
    }
    if (invalidate)
        changed |= images.InvalidateCpu(ranges, all);
    if (changed)
        UpdateImageWatches();
}
std::shared_ptr<void> CommandRuntime::AcquireCpuAccess(VAddr address, u64 size, bool write) {
    std::unique_lock parent_lock{mutex};
    const ResourceCache::Range requested{address, size};
    DrainContexts({&requested, 1}, false);
    for (auto& context : contexts)
        if (!context->completing && !context->recording_context && !context->synchronizing_images) {
            if (context->completion &&
                (context->resources.HasPendingWrites(address, size) ||
                 context->images.HasPendingWrites(address, size)))
                context->CompleteContext();
            static_cast<void>(context->AcquireCpuAccess(address, size, write));
        }
    const bool internal_access =
        buffer_commands_open || recording_context || synchronizing_images || completing ||
        std::ranges::any_of(contexts, [](const auto& context) {
            return context->recording_context || context->buffer_commands_open ||
                   context->synchronizing_images || context->completing;
        });
    if (image_mapping_count.load() && image_mapping_ready.load() && !internal_access)
        return AcquireMemoryMappingAccess();
    auto access = std::make_shared<CpuImageAccess>(*this);
    if (failed)
        throw std::runtime_error("CPU access to failed D3D12 image owner");
    if (buffer_commands_open || recording_context || synchronizing_images || completing)
        return access;
    if (!write && !resources.HasPendingWrites(address, size) &&
        !images.HasPendingWrites(address, size))
        return access;
    const ResourceCache::Range range{address, size};
    SynchronizeBuffers({&range, 1}, write);
    SynchronizeImages({&range, 1}, write);
    return access;
}
std::shared_ptr<void> CommandRuntime::AcquireMemoryMappingAccess() {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    DrainContexts();
    for (auto& context : contexts) {
        context->SynchronizeBuffers({}, true, true);
        context->resources.InvalidateMappings();
        context->inputs.InvalidateMappings();
        context->SynchronizeImages({}, true, true);
    }
    SynchronizeBuffers({}, true, true);
    resources.InvalidateMappings();
    inputs.InvalidateMappings();
    return std::make_shared<ImageMappingAccess>(*this);
}
bool CommandRuntime::CanReadResidentColorMip(const ImageCache::Image& image) {
    if (failed || completion || buffer_commands_open || synchronizing_images || !acquire_memory ||
        image_mapping_count.load() || (coordinator && coordinator->image_mapping_count.load()))
        return false;
    const auto& info = image.info;
    const auto has_buffer_writer = [&](const CommandRuntime& runtime) {
        return runtime.resources.HasPendingWrites(info.guest_address, info.guest_size);
    };
    const auto external_conflict = [&](const CommandRuntime& runtime) {
        return has_buffer_writer(runtime) ||
               runtime.images.HasPendingWrites(info.guest_address, info.guest_size);
    };
    return !has_buffer_writer(*this) &&
           !resources.HasRepeatedBacking(info.guest_address, info.guest_size) &&
           (!coordinator || (!external_conflict(*coordinator) &&
                             std::ranges::none_of(coordinator->contexts, [&](const auto& peer) {
                                 return peer.get() != this && external_conflict(*peer);
                             })));
}

bool CommandRuntime::MigrateResidentImage(ImageCache::Image& source,
                                          ImageCache::Image& destination) {
    const bool copy_primary = source.written;
    const bool copy_stencil = source.stencil_written;
    const bool same_depth_storage = source.info.props.is_depth && destination.info.props.is_depth;
    if (failed || completion || buffer_commands_open || synchronizing_images || !acquire_memory ||
        image_mapping_count.load() || (coordinator && coordinator->image_mapping_count.load()) ||
        (!copy_primary && !copy_stencil) || (copy_stencil && !same_depth_storage) ||
        destination.written || destination.stencil_written ||
        source.Native() == destination.Native())
        return false;
    const ResourceCache::Range range{destination.info.guest_address, destination.info.guest_size};
    const ResourceCache::Range stencil_range{destination.info.stencil_addr,
                                             destination.info.stencil_size};
    const std::array destination_ranges{range, stencil_range};
    const auto active_ranges = std::span{destination_ranges}.first(destination.has_stencil ? 2 : 1);
    const auto dirty_buffer = [&](const CommandRuntime& runtime) {
        return std::ranges::any_of(active_ranges, [&](const auto& entry) {
            return runtime.resources.HasPendingWrites(entry.address, entry.size);
        });
    };
    const auto external_writer = [&](const CommandRuntime& runtime) {
        return dirty_buffer(runtime) || std::ranges::any_of(active_ranges, [&](const auto& entry) {
                   return runtime.images.HasPendingWrites(entry.address, entry.size);
               });
    };
    if (dirty_buffer(*this) ||
        std::ranges::any_of(active_ranges,
                            [&](const auto& entry) {
                                return resources.HasRepeatedBacking(entry.address, entry.size);
                            }) ||
        (source.info.guest_address != range.address &&
         resources.HasRepeatedBacking(source.info.guest_address, source.info.guest_size)) ||
        (source.has_stencil && source.info.stencil_addr != stencil_range.address &&
         resources.HasRepeatedBacking(source.info.stencil_addr, source.info.stencil_size)) ||
        (coordinator && (external_writer(*coordinator) ||
                         std::ranges::any_of(coordinator->contexts, [&](const auto& peer) {
                             return peer.get() != this && external_writer(*peer);
                         }))))
        return false;

    const auto a = source.Native()->GetDesc();
    const auto b = destination.Native()->GetDesc();
    const bool a_volume = a.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const bool b_volume = b.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const bool mixed = a_volume != b_volume;
    const bool same_color_storage =
        !mixed && !source.info.props.is_depth && !destination.info.props.is_depth;
    const bool color_to_msaa_depth = !source.info.props.is_depth &&
                                     destination.info.props.is_depth && a.SampleDesc.Count == 1 &&
                                     b.SampleDesc.Count > 1;
    const bool msaa_depth_to_color = source.info.props.is_depth &&
                                     !destination.info.props.is_depth && a.SampleDesc.Count > 1 &&
                                     b.SampleDesc.Count == 1;
    const bool shader_depth_alias = color_to_msaa_depth || msaa_depth_to_color;
    const auto color_mip =
        same_color_storage && b.MipLevels > 1
            ? images.FindColorMipTarget(source, destination.info, destination.base_layer,
                                        destination.native_layers)
            : std::nullopt;
    if ((!a_volume && a.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
        (!b_volume && b.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
        a.Format == DXGI_FORMAT_UNKNOWN || b.Format == DXGI_FORMAT_UNKNOWN ||
        (!color_mip && (a.Width != b.Width || a.Height != b.Height)) || !a.SampleDesc.Count ||
        (!shader_depth_alias && (a.Format != b.Format || a.SampleDesc.Count != b.SampleDesc.Count ||
                                 a.SampleDesc.Quality != b.SampleDesc.Quality)))
        return false;
    const bool multisampled = a.SampleDesc.Count > 1;
    if (multisampled && !msaa_depth_to_color &&
        ((!same_depth_storage && !same_color_storage) || !source.msaa || !destination.msaa ||
         source.info.num_samples != a.SampleDesc.Count ||
         destination.info.num_samples != b.SampleDesc.Count))
        return false;

    bool expand_color{};
    Microsoft::WRL::ComPtr<ID3D12Resource> scratch;
    u32 first_destination_layer{};
    if (color_mip) {
        const u32 mip = color_mip->mip;
        if (!a.MipLevels || !a.DepthOrArraySize || a.MipLevels != source.info.resources.levels ||
            b.MipLevels != destination.info.resources.levels || mip >= b.MipLevels ||
            a.MipLevels > b.MipLevels - mip ||
            (a_volume ? (color_mip->layer || a.DepthOrArraySize != source.info.size.depth ||
                         b.DepthOrArraySize != destination.info.size.depth ||
                         a.DepthOrArraySize != std::max(1u, u32(b.DepthOrArraySize) >> mip))
                      : (a.DepthOrArraySize != source.native_layers ||
                         b.DepthOrArraySize != destination.native_layers ||
                         color_mip->layer >= b.DepthOrArraySize ||
                         a.DepthOrArraySize > b.DepthOrArraySize - color_mip->layer)) ||
            a.SampleDesc.Count != 1 || (a.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            (b.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            a.Width != std::max<u64>(1, b.Width >> mip) ||
            a.Height != std::max(1u, b.Height >> mip))
            return false;
        D3D12_FEATURE_DATA_FORMAT_INFO format_info{a.Format};
        if (FAILED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &format_info,
                                                        sizeof(format_info))) ||
            format_info.PlaneCount != 1)
            return false;
    } else if (same_color_storage) {
        if (multisampled &&
            (a_volume || b_volume || a.MipLevels != 1 || b.MipLevels != 1 ||
             source.info.meta_info.cmask_addr || destination.info.meta_info.cmask_addr ||
             source.info.meta_info.fmask_addr || destination.info.meta_info.fmask_addr ||
             source.info.meta_info.htile_addr || destination.info.meta_info.htile_addr ||
             !(a.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
             !(b.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
             ((a.DepthOrArraySize != b.DepthOrArraySize) &&
              (!source.sample_positions.empty() || !destination.sample_positions.empty()))))
            return false;
        if (source.has_stencil || destination.has_stencil ||
            (a.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            (b.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || !a.MipLevels ||
            a.MipLevels != source.info.resources.levels ||
            b.MipLevels != destination.info.resources.levels || a.MipLevels > b.MipLevels ||
            (a_volume && a.DepthOrArraySize != b.DepthOrArraySize))
            return false;
        if (!a_volume) {
            if (a.DepthOrArraySize != source.native_layers ||
                b.DepthOrArraySize != destination.native_layers ||
                source.base_layer < destination.base_layer)
                return false;
            first_destination_layer = source.base_layer - destination.base_layer;
            if (u64(first_destination_layer) + a.DepthOrArraySize > b.DepthOrArraySize)
                return false;
        }
        D3D12_FEATURE_DATA_FORMAT_INFO format_info{a.Format};
        if (FAILED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &format_info,
                                                        sizeof(format_info))) ||
            format_info.PlaneCount != 1)
            return false;
        expand_color = a.MipLevels != b.MipLevels || a.DepthOrArraySize != b.DepthOrArraySize;
    } else if (same_depth_storage) {
        if (mixed || a_volume || !source.has_depth || !destination.has_depth ||
            source.has_stencil != destination.has_stencil ||
            (copy_stencil && !source.has_stencil) || a.MipLevels != 1 || b.MipLevels != 1 ||
            !(a.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            !(b.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            a.DepthOrArraySize != source.native_layers ||
            b.DepthOrArraySize != destination.native_layers ||
            source.base_layer < destination.base_layer)
            return false;
        first_destination_layer = source.base_layer - destination.base_layer;
        if (u64(first_destination_layer) + a.DepthOrArraySize > b.DepthOrArraySize ||
            (destination.has_stencil &&
             resources.Aliases(range.address, range.size, stencil_range.address,
                               stencil_range.size)))
            return false;
        // One sample pattern is tracked for the whole resource. Do not merge
        // depth layers with different or unknown custom patterns. Stencil
        // alone may migrate; it has no depth pattern.
        if (multisampled && copy_primary && a.DepthOrArraySize != b.DepthOrArraySize &&
            (!source.sample_positions.empty() || !destination.sample_positions.empty()))
            return false;
    } else if (shader_depth_alias) {
        const auto& depth = color_to_msaa_depth ? destination : source;
        const auto& color = color_to_msaa_depth ? source : destination;
        const auto& depth_desc = color_to_msaa_depth ? b : a;
        const auto& color_desc = color_to_msaa_depth ? a : b;
        const auto format = ConvertImageFormat(color.info.pixel_format);
        const u32 samples = depth_desc.SampleDesc.Count;
        if (mixed || a_volume || color.msaa || !depth.msaa || !depth.has_depth ||
            source.has_stencil || destination.has_stencil || depth.promoted_depth ||
            source.logic_op || destination.logic_op || !depth.sample_positions.empty() ||
            color.info.num_samples != 1 || samples != depth.info.num_samples ||
            a.SampleDesc.Quality || b.SampleDesc.Quality || a.MipLevels != 1 || b.MipLevels != 1 ||
            !a.DepthOrArraySize || a.DepthOrArraySize != source.native_layers ||
            b.DepthOrArraySize != destination.native_layers ||
            source.base_layer < destination.base_layer ||
            GetD16AliasEncoding(format, samples) == D16AliasEncoding::Unsupported ||
            depth_desc.Format != DXGI_FORMAT_R16_TYPELESS ||
            !(depth_desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            (color_desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            ((color_to_msaa_depth ? color_desc.Flags : depth_desc.Flags) &
             D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
            !CompatibleTypelessView(color_desc.Format, format))
            return false;
        first_destination_layer = source.base_layer - destination.base_layer;
        if (u64(first_destination_layer) + a.DepthOrArraySize > b.DepthOrArraySize)
            return false;
        D3D12_FEATURE_DATA_FORMAT_SUPPORT load{color_to_msaa_depth ? format
                                                                   : DXGI_FORMAT_R16_UNORM};
        const auto load_flags = color_to_msaa_depth ? D3D12_FORMAT_SUPPORT1_SHADER_LOAD
                                                    : D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                                                          D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD;
        if (FAILED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &load,
                                                        sizeof(load))) ||
            (load.Support1 & load_flags) != load_flags)
            return false;
        if (msaa_depth_to_color) {
            D3D12_FEATURE_DATA_FORMAT_SUPPORT rtv{format};
            if (FAILED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &rtv,
                                                            sizeof(rtv))) ||
                !(rtv.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET))
                return false;
            if (!(b.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) {
                // Keep pure SRV/UAV images in their original native allocation class.
                auto temp = b;
                temp.DepthOrArraySize = a.DepthOrArraySize;
                temp.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
                constexpr u64 max_scratch = 64ULL * 1024 * 1024;
                const auto allocation = device.Device()->GetResourceAllocationInfo(0, 1, &temp);
                if (!allocation.SizeInBytes || allocation.SizeInBytes > max_scratch)
                    return false;
                D3D12_HEAP_PROPERTIES heap{};
                heap.Type = D3D12_HEAP_TYPE_DEFAULT;
                if (FAILED(device.Device()->CreateCommittedResource(
                        &heap, D3D12_HEAP_FLAG_NONE, &temp, D3D12_RESOURCE_STATE_RENDER_TARGET,
                        nullptr, IID_PPV_ARGS(&scratch))))
                    return false;
            }
        }
    } else if (!mixed &&
               (a_volume || source.info.props.is_depth == destination.info.props.is_depth ||
                a.MipLevels != 1 || b.MipLevels != 1 || a.DepthOrArraySize != b.DepthOrArraySize)) {
        return false;
    }

    const auto mip_slices = [](const D3D12_RESOURCE_DESC& desc, u32 mip) {
        const u32 depth_or_layers = desc.DepthOrArraySize;
        return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
                   ? std::max(depth_or_layers >> mip, 1u)
                   : depth_or_layers;
    };
    bool direct_mixed{}, initialize_mixed{};
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> footprints;
    if (mixed) {
        const auto& array_desc = a_volume ? b : a;
        const bool block = source.info.props.is_block;
        if (source.info.props.is_depth || destination.info.props.is_depth || source.has_stencil ||
            destination.has_stencil || source.info.props.is_volume != a_volume ||
            destination.info.props.is_volume != b_volume ||
            block != destination.info.props.is_block || source.base_layer ||
            destination.base_layer || !a.DepthOrArraySize || !b.DepthOrArraySize || !a.MipLevels ||
            a.MipLevels > b.MipLevels || a.MipLevels != source.info.resources.levels ||
            b.MipLevels != destination.info.resources.levels || b.MipLevels > VideoCore::MAX_MIPS)
            return false;
        if ((a_volume && a.DepthOrArraySize != source.info.size.depth) ||
            (b_volume && b.DepthOrArraySize != destination.info.size.depth) ||
            (!a_volume && (a.DepthOrArraySize != source.native_layers ||
                           a.DepthOrArraySize != source.info.resources.layers)) ||
            (!b_volume && (b.DepthOrArraySize != destination.native_layers ||
                           b.DepthOrArraySize != destination.info.resources.layers)))
            return false;
        initialize_mixed = a.MipLevels != b.MipLevels;
        u32 slice_count{};
        for (u32 mip = 0; mip < a.MipLevels; ++mip) {
            const u32 slices = mip_slices(a, mip);
            const u32 dest_slices = mip_slices(b, mip);
            // A volume-to-array copy selects one Z slice with an explicit
            // source box. Keep every copied BC mip aligned to whole blocks.
            if (slices > dest_slices ||
                (block &&
                 ((std::max<u64>(1, a.Width >> mip) | std::max(1u, a.Height >> mip)) & 3u)))
                return false;
            slice_count += slices;
            initialize_mixed |= slices != dest_slices;
        }
        const auto native_texel_bytes = [](const VideoCore::ImageInfo& info) -> u32 {
            if (IsRgb96(info.pixel_format))
                return 16;
            const auto packed = ColorCarrierBytes(GpuColorTransferPacking(info));
            return packed ? packed : info.num_bits / 8;
        };
        const u32 unit_bytes = block ? BcBlockBytes(a.Format) : native_texel_bytes(source.info);
        const u32 dest_unit_bytes =
            block ? BcBlockBytes(b.Format) : native_texel_bytes(destination.info);
        if (!unit_bytes || unit_bytes != dest_unit_bytes ||
            (block && (unit_bytes * 8 != source.info.num_bits ||
                       unit_bytes * 8 != destination.info.num_bits || a.SampleDesc.Count != 1 ||
                       b.SampleDesc.Count != 1)) ||
            (a.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            (b.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            return false;
        D3D12_FEATURE_DATA_FORMAT_INFO info{a.Format};
        if (FAILED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &info,
                                                        sizeof(info))) ||
            info.PlaneCount != 1)
            return false;
        D3D12_FEATURE_DATA_D3D12_OPTIONS13 options{};
        direct_mixed = SUCCEEDED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13,
                                                                      &options, sizeof(options))) &&
                       options.TextureCopyBetweenDimensionsSupported;
        if (!direct_mixed) {
            if (slice_count > 256)
                return false;
            constexpr u64 max_bytes = 64ULL * 1024 * 1024;
            constexpr u64 offset_mask = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1;
            footprints.reserve(slice_count);
            u64 bytes{};
            for (u32 mip = 0; mip < a.MipLevels; ++mip) {
                // Every array layer uses the first layer's layout for this mip.
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
                u32 rows{};
                u64 row_bytes{};
                device.Device()->GetCopyableFootprints(&array_desc, mip, 1, 0, &layout, &rows,
                                                       &row_bytes, nullptr);
                const auto& fp = layout.Footprint;
                const u64 width = std::max<u64>(array_desc.Width >> mip, 1);
                const u32 height = std::max(array_desc.Height >> mip, 1u);
                const u32 expected_rows = block ? height / 4 : height;
                const u64 units_per_row = block ? width / 4 : width;
                if (layout.Offset || fp.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT ||
                    rows != expected_rows || fp.Width != width || fp.Height != height ||
                    fp.Depth != 1 || !CompatibleTypelessView(array_desc.Format, fp.Format) ||
                    row_bytes != units_per_row * unit_bytes || row_bytes > fp.RowPitch)
                    return false;
                const u64 extent = u64(rows - 1) * fp.RowPitch + row_bytes;
                for (u32 z = 0; z < mip_slices(a, mip); ++z) {
                    layout.Offset = (bytes + offset_mask) & ~offset_mask;
                    if (layout.Offset > max_bytes || extent > max_bytes - layout.Offset)
                        return false;
                    footprints.push_back(layout);
                    bytes = layout.Offset + extent;
                }
            }
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = bytes;
            desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
            desc.SampleDesc.Count = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (FAILED(device.Device()->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                                D3D12_RESOURCE_STATE_COPY_DEST,
                                                                nullptr, IID_PPV_ARGS(&scratch))))
                return false;
        }
    }

    std::array<ResourceCache::Range, 4> aliases{};
    u32 alias_count{};
    for (const auto& entry : active_ranges)
        aliases[alias_count++] = entry;
    if (source.info.guest_address != range.address)
        aliases[alias_count++] = {source.info.guest_address, source.info.guest_size};
    if (source.has_stencil && source.info.stencil_addr != stencil_range.address)
        aliases[alias_count++] = {source.info.stencil_addr, source.info.stencil_size};
    const auto lease = acquire_memory(std::span{aliases}.first(alias_count));
    if (!lease)
        return false;
    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
    RecordingGuard recording{*this};
    const bool initialize_depth =
        same_depth_storage && (a.DepthOrArraySize != b.DepthOrArraySize || !copy_primary ||
                               (destination.has_stencil && !copy_stencil));
    const bool initialize_alias = shader_depth_alias && a.DepthOrArraySize < b.DepthOrArraySize;
    if (color_mip || expand_color || initialize_mixed || initialize_depth || initialize_alias) {
        // Destination-only slices/mips/planes still belong to guest memory.
        // Load them before replacing the authoritative GPU subresources.
        destination.resident = false;
        destination.cpu_dirty = true;
        destination.guest.clear();
        destination.stencil_guest.clear();
        images.Upload(destination, commands.Get());
    }
    const auto transition = [&](ImageCache::Image& image, D3D12_RESOURCE_STATES state) {
        if (same_depth_storage && image.has_stencil) {
            images.BarrierDepthStencilPlanes(image, commands.Get(),
                                             copy_primary ? state : image.state,
                                             copy_stencil ? state : image.stencil_state);
        } else {
            images.Barrier(image, commands.Get(), state);
        }
    };
    if (!shader_depth_alias) {
        transition(source, D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(destination, D3D12_RESOURCE_STATE_COPY_DEST);
    }
    if (shader_depth_alias) {
        if (msaa_depth_to_color)
            image_migration_scratch = std::move(scratch);
        auto* intermediate = msaa_depth_to_color ? image_migration_scratch.Get() : nullptr;
        images.RecordColorMsaaDepthAlias(source, destination, commands.Get(),
                                         first_destination_layer, intermediate);
        if (intermediate) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {intermediate, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_RENDER_TARGET,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE};
            commands->ResourceBarrier(1, &barrier);
            images.Barrier(destination, commands.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
            if (!initialize_alias) {
                commands->CopyResource(destination.Native(), intermediate);
            } else {
                D3D12_TEXTURE_COPY_LOCATION from{}, to{};
                from.pResource = intermediate;
                from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                to.pResource = destination.Native();
                to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                for (u32 layer = 0; layer < a.DepthOrArraySize; ++layer) {
                    from.SubresourceIndex = layer;
                    to.SubresourceIndex = first_destination_layer + layer;
                    commands->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
                }
            }
        }
    } else if (same_depth_storage) {
        if (multisampled) {
            // The destination transition may have selected a different
            // pattern. The full subresource copies use the source pattern.
            SetSamplePositions(commands.Get(), source.info.num_samples, source.sample_positions);
        }
        ImageCache::RecordDepthStencilCopies(source, destination, commands.Get(), 0,
                                             first_destination_layer, source.native_layers,
                                             copy_primary, copy_stencil);
        if (multisampled && copy_primary)
            destination.sample_positions = source.sample_positions;
    } else if (color_mip) {
        D3D12_TEXTURE_COPY_LOCATION from{}, to{};
        from.pResource = source.Native();
        from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        to.pResource = destination.Native();
        to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        const u32 layers = a_volume ? 1u : a.DepthOrArraySize;
        for (u32 layer = 0; layer < layers; ++layer)
            for (u32 mip = 0; mip < a.MipLevels; ++mip) {
                from.SubresourceIndex = mip + layer * a.MipLevels;
                to.SubresourceIndex =
                    (color_mip->mip + mip) + (color_mip->layer + layer) * b.MipLevels;
                commands->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            }
    } else if (expand_color) {
        D3D12_TEXTURE_COPY_LOCATION from{}, to{};
        from.pResource = source.Native();
        from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        to.pResource = destination.Native();
        to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        const u32 layers = a_volume ? 1 : a.DepthOrArraySize;
        for (u32 slice = 0; slice < layers; ++slice) {
            for (u32 mip = 0; mip < a.MipLevels; ++mip) {
                from.SubresourceIndex = mip + slice * a.MipLevels;
                to.SubresourceIndex = mip + (first_destination_layer + slice) * b.MipLevels;
                commands->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            }
        }
    } else if (!mixed) {
        commands->CopyResource(destination.Native(), source.Native());
    } else {
        D3D12_TEXTURE_COPY_LOCATION from{}, to{};
        from.pResource = source.Native();
        from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        to.pResource = destination.Native();
        to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        const auto for_each_slice = [&](auto&& copy) {
            u32 index{};
            for (u32 mip = 0; mip < a.MipLevels; ++mip) {
                const u32 width = std::max(static_cast<u32>(a.Width) >> mip, 1u);
                const u32 height = std::max(a.Height >> mip, 1u);
                for (u32 z = 0; z < mip_slices(a, mip); ++z) {
                    from.SubresourceIndex = mip + (a_volume ? 0 : z * a.MipLevels);
                    to.SubresourceIndex = mip + (b_volume ? 0 : z * b.MipLevels);
                    const u32 source_z = a_volume ? z : 0;
                    const D3D12_BOX slice{0, 0, source_z, width, height, source_z + 1};
                    copy(index++, a_volume ? &slice : nullptr, b_volume ? z : 0);
                }
            }
        };
        if (direct_mixed) {
            for_each_slice([&](u32, const D3D12_BOX* slice, u32 z) {
                commands->CopyTextureRegion(&to, 0, 0, z, &from, slice);
            });
        } else {
            // Keep the intermediate alive through submission and failure recovery.
            image_migration_scratch = std::move(scratch);
            D3D12_TEXTURE_COPY_LOCATION staged{};
            staged.pResource = image_migration_scratch.Get();
            staged.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            for_each_slice([&](u32 index, const D3D12_BOX* slice, u32) {
                staged.PlacedFootprint = footprints[index];
                commands->CopyTextureRegion(&staged, 0, 0, 0, &from, slice);
            });
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {staged.pResource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
            commands->ResourceBarrier(1, &barrier);
            for_each_slice([&](u32 index, const D3D12_BOX*, u32 z) {
                staged.PlacedFootprint = footprints[index];
                commands->CopyTextureRegion(&to, 0, 0, z, &staged, nullptr);
            });
        }
    }
    if (multisampled && same_color_storage)
        destination.sample_positions = source.sample_positions;
    images.Barrier(source, commands.Get(), D3D12_RESOURCE_STATE_COMMON);
    images.Barrier(destination, commands.Get(), D3D12_RESOURCE_STATE_COMMON);
    winrt::check_hresult(commands->Close());
    ProfileSample(runtime_profile, "runtime_submit_wait", 128,
                  [&] { device.Wait(SubmitCommands()); });

    image_migration_scratch.Reset();
    // No guest writeback is needed: only move ownership after the complete copy.
    source.written = false;
    source.stencil_written = false;
    source.cpu_dirty = true;
    source.resident = false;
    source.guest.clear();
    source.stencil_guest.clear();
    destination.guest.clear();
    destination.stencil_guest.clear();
    destination.resident = true;
    destination.cpu_dirty = false;
    destination.written = copy_primary;
    destination.stencil_written = copy_stencil;
    resources.InvalidateCpu(active_ranges);
    inputs.InvalidateCpu(active_ranges);
    UpdateImageWatches();
    recording.completed = true;
    return true;
}

void CommandRuntime::CompleteImages(std::span<const ResourceCache::Range> cpu_ranges) {
    images.CommitDownloads();
    images.InvalidateCpu(cpu_ranges);
    inputs.InvalidateCpu(cpu_ranges);
    for (const auto& watch : images.Watches())
        if (watch.dirty) {
            const ResourceCache::Range range{watch.address, watch.size};
            inputs.InvalidateCpu({&range, 1});
        }
    UpdateImageWatches();
}
u64 CommandRuntime::SubmitCommands(u64 fence) {
    if (!fence)
        fence = device.Submit(commands.Get());
    gpu_commands.ResetDecayableBufferStatesAfterSubmit();
    resources.ResetDecayableBufferStatesAfterSubmit();
    inputs.ResetDecayableBufferStatesAfterSubmit();
    if (timestamp_recorded) {
        timestamp_fence = fence;
        timestamp_recorded = false;
    }
    resources.RetireUploads(fence);
    inputs.RetireUploads(fence);
    images.RetireUploads(fence);
    for (auto& input : input_resources)
        transfer_pool->Retire(std::move(input), fence);
    input_resources.clear();
    return fence;
}
void CommandRuntime::MaterializeColorClear(const AmdGpu::ColorBuffer& buffer,
                                           const VideoCore::ImageInfo& info, bool decompress_fmask,
                                           bool allow_eqaa_resolve) {
    if (!decompress_fmask && (!buffer.info.fast_clear || !buffer.cmask_base_address))
        return;
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    const auto fmask =
        decompress_fmask ? std::optional{FmaskResolveLayout(buffer, info, false)} : std::nullopt;
    constexpr u64 budget = 64ULL * 1024 * 1024;
    const u64 cmask_size = CmaskBytes(buffer);
    if (info.guest_size > budget ||
        (fmask && info.guest_size + cmask_size + fmask->guest_size > budget))
        throw std::runtime_error("D3D12 color metadata exceeds the staging budget");
    if (fmask && (!buffer.cmask_base_address || fmask->guest_address != buffer.FmaskAddress()))
        throw std::runtime_error("D3D12 FMASK requires explicit, unambiguous metadata addresses");
    const std::array<ResourceCache::Range, 3> ranges{{
        {info.guest_address, info.guest_size},
        {buffer.CmaskAddress(), cmask_size},
        {fmask ? fmask->guest_address : 0, fmask ? fmask->guest_size : 0},
    }};
    const auto active_ranges = std::span{ranges}.first(fmask ? 3 : 2);
    MaintainMemory();
    if (!contexts.empty()) {
        auto& context = NextContext(active_ranges);
        struct Scope {
            bool& active;
            ~Scope() { active = false; }
        } scope{context.recording_context};
        context.recording_context = true;
        context.MaterializeColorClear(buffer, info, decompress_fmask, allow_eqaa_resolve);
        return;
    }
    DrainContexts();
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    if (fmask) {
        for (u32 i = 0; i < ranges.size(); ++i) {
            const auto& a = ranges[i];
            if (!a.address || !a.size || a.address > UINT64_MAX - a.size ||
                resources.HasRepeatedBacking(a.address, a.size))
                throw std::runtime_error("Invalid D3D12 FMASK decompression backing");
            for (u32 j = 0; j < i; ++j) {
                const auto& b = ranges[j];
                if (resources.Aliases(a.address, a.size, b.address, b.size))
                    throw std::runtime_error("D3D12 FMASK decompression planes overlap");
            }
        }
    }
    device.WaitForGpu();
    SynchronizeImages(active_ranges, true);
    if (fmask)
        SynchronizeBuffers(active_ranges, true);
    const auto memory_access = acquire_memory ? acquire_memory(active_ranges) : nullptr;
    if (fmask && !memory_access)
        throw std::runtime_error("D3D12 FMASK decompression requires stable guest mappings");
    MaterializeColorClearImpl(buffer, info, fmask ? &*fmask : nullptr, allow_eqaa_resolve);
}
void CommandRuntime::MaterializeColorClearImpl(const AmdGpu::ColorBuffer& buffer,
                                               const VideoCore::ImageInfo& info,
                                               const VideoCore::ImageInfo* fmask,
                                               bool allow_eqaa_resolve) {
    if (!fmask && (!buffer.info.fast_clear || !buffer.cmask_base_address))
        return;
    const u64 slice_bytes = (u64(buffer.cmask_slice.tile_max) + 1) * 128;
    const u64 metadata_bytes = CmaskBytes(buffer);
    if (!info.guest_address || !info.guest_size || info.guest_size > 64 * 1024 * 1024 ||
        metadata_bytes > 64 * 1024 * 1024 || !info.size.width || !info.size.height ||
        info.size.width > info.pitch || info.size.height > info.mips_layout[0].height ||
        buffer.BaseSlice() >= buffer.NumSlices() ||
        info.guest_address > UINT64_MAX - info.guest_size ||
        buffer.CmaskAddress() > UINT64_MAX - metadata_bytes)
        throw std::runtime_error("Invalid D3D12 CMASK storage or view");
    if (buffer.info.dcc_enable || buffer.info.cmask_addr_type)
        throw std::runtime_error("D3D12 CMASK requires non-DCC non-TC-compatible color");
    std::vector<u8> metadata(metadata_bytes);
    read(buffer.CmaskAddress(), metadata);
    const auto original_metadata = metadata;
    struct Tile {
        u32 layer, x, y;
    };
    std::vector<Tile> tiles;
    std::vector<Tile> fmask_zero_tiles;
    std::optional<CmaskAddress> address;
    const u32 coverage_log2 = buffer.attrib.num_samples_log2;
    const bool eqaa = buffer.info.compression && buffer.attrib.num_fragments_log2 != coverage_log2;
    if (buffer.info.compression && (!coverage_log2 || coverage_log2 > (eqaa ? 4u : 3u)))
        throw std::runtime_error("Unsupported D3D12 CMASK sample/fragment configuration");
    if (eqaa) {
        if (!allow_eqaa_resolve || fmask)
            throw std::runtime_error("Unsupported D3D12 CMASK sample/fragment configuration");
        // Only the documented implicit map is accepted with EQAA CMASK.
        static_cast<void>(FmaskResolveLayout(buffer, info, true));
    }
    const u32 expanded_code = eqaa                      ? CmaskColorWithZeroFmask
                              : buffer.info.compression ? CmaskColorWithExplicitFmask(coverage_log2)
                                                        : CmaskColorUncompressed;
    // Eliminating a color clear alone does not write FMASK. Keep its logical zero
    // in CMASK rather than exposing stale per-pixel data as an explicit map.
    const bool keep_implicit_map = buffer.info.compression && buffer.FmaskAddress() && !fmask;
    const u32 materialized_code = keep_implicit_map ? CmaskColorWithZeroFmask : expanded_code;
    const u32 width = fmask ? buffer.Pitch() : info.size.width;
    const u32 height = fmask ? buffer.Height() : info.size.height;
    if (fmask) {
        const auto& color_layout = info.mips_layout[0];
        const auto& map_layout = fmask->mips_layout[0];
        const u64 color_bytes = u64(color_layout.pitch) * color_layout.height * info.num_samples *
                                info.resources.layers * (info.num_bits / 8);
        if (!width || !height || (width & 7u) || (height & 7u) || !info.props.is_tiled ||
            width > color_layout.pitch || height > color_layout.height ||
            width > map_layout.pitch || height > map_layout.height || info.resources.levels != 1 ||
            color_layout.offset || color_layout.size != color_bytes ||
            color_bytes != info.guest_size || buffer.NumSlices() != info.resources.layers ||
            buffer.NumSlices() != fmask->resources.layers)
            throw std::runtime_error("D3D12 FMASK decompression tile extent is unsupported");
    }
    for (u32 layer = buffer.BaseSlice(); layer < buffer.NumSlices(); ++layer) {
        const auto slice = std::span{metadata}.subspan(layer * slice_bytes, slice_bytes);
        if (std::ranges::all_of(slice, [expanded_code, materialized_code](u8 value) {
                return value == (expanded_code | (expanded_code << 4)) ||
                       value == (materialized_code | (materialized_code << 4));
            }))
            continue;
        if (!address) {
            address.emplace(buffer.Pitch(), buffer.Height(),
                            info.alt_tile ? AmdGpu::GetAltPipeConfig(buffer.GetTileMode())
                                          : AmdGpu::GetPipeConfig(buffer.GetTileMode()),
                            buffer.info.cmask_is_linear);
            if (address->slice_bytes != slice_bytes)
                throw std::runtime_error("D3D12 CMASK slice does not match descriptor");
        }
        for (u32 y = 0; y < height; y += 8)
            for (u32 x = 0; x < width; x += 8) {
                const auto [byte, shift] = address->At(layer, x, y);
                const u32 code = (metadata.at(byte) >> shift) & 15;
                if (code == expanded_code || (keep_implicit_map && code == materialized_code))
                    continue;
                if (code == CmaskColorClear && buffer.info.fast_clear)
                    tiles.push_back({layer, x, y});
                else if (!(fmask && code == CmaskColorWithZeroFmask))
                    throw std::runtime_error("Unsupported D3D12 CMASK color/FMASK tile state");
                if (fmask)
                    fmask_zero_tiles.push_back({layer, x, y});
                metadata[byte] = (metadata[byte] & ~(15u << shift)) | (materialized_code << shift);
            }
    }
    if (tiles.empty() && fmask_zero_tiles.empty())
        return;
    if (!tiles.empty() && VideoCore::IsPresentationTraceActive()) {
        nlohmann::json event{{"kind", "native_cmask_clear"},
                             {"address", info.guest_address},
                             {"cmask_address", buffer.CmaskAddress()},
                             {"tile_count", tiles.size()},
                             {"width", info.size.width},
                             {"height", info.size.height},
                             {"clear_word0", buffer.clear_word0},
                             {"clear_word1", buffer.clear_word1}};
        VideoCore::RecordPresentationEvent(event.dump());
    }
    std::vector<u8> color, original_color;
    if (!tiles.empty()) {
        const auto clear = DecodeColorClear(buffer);
        if (!clear || clear->pixel_bytes * 8 != info.num_bits ||
            clear->data_format != u32(buffer.GetDataFmt()) ||
            clear->number_format != u32(buffer.GetNumberFmt()))
            throw std::runtime_error("Unsupported D3D12 CMASK clear format");
        if (resources.Aliases(info.guest_address, info.guest_size, buffer.CmaskAddress(),
                              metadata_bytes))
            throw std::runtime_error("D3D12 CMASK metadata overlaps color storage");
        color.resize(info.guest_size);
        read(info.guest_address, color);
        original_color = color;
        std::vector<u8> linear(info.guest_size);
        VideoCore::ConvertTiling(color, linear, info, false);
        const auto& layout = info.mips_layout[0];
        for (const auto& tile : tiles)
            for (u32 sample = 0; sample < info.num_samples; ++sample)
                for (u32 y = tile.y; y < std::min(tile.y + 8, height); ++y)
                    for (u32 x = tile.x; x < std::min(tile.x + 8, width); ++x) {
                        const u64 offset =
                            (((u64(tile.layer) * info.num_samples + sample) * layout.height + y) *
                                 layout.pitch +
                             x) *
                            clear->pixel_bytes;
                        if (offset + clear->pixel_bytes > linear.size())
                            throw std::runtime_error("D3D12 CMASK texel exceeds color storage");
                        std::memcpy(linear.data() + offset, clear->pixel.data(),
                                    clear->pixel_bytes);
                    }
        VideoCore::ConvertTiling(linear, color, info, true);
    }
    std::vector<u8> maps, original_maps;
    if (fmask && !fmask_zero_tiles.empty()) {
        maps.resize(fmask->guest_size);
        read(fmask->guest_address, maps);
        original_maps = maps;
        std::vector<u8> linear(fmask->guest_size);
        VideoCore::ConvertTiling(maps, linear, *fmask, false);
        const auto& layout = fmask->mips_layout[0];
        const u32 bytes = fmask->num_bits / 8;
        for (const auto& tile : fmask_zero_tiles)
            for (u32 y = tile.y; y < tile.y + 8; ++y) {
                const u64 offset =
                    ((u64(tile.layer) * layout.height + y) * layout.pitch + tile.x) * bytes;
                if (offset + 8u * bytes > linear.size())
                    throw std::runtime_error("D3D12 FMASK tile exceeds map storage");
                // All logical samples still select fragment zero. This is not identity expansion.
                std::memset(linear.data() + offset, 0, 8u * bytes);
            }
        VideoCore::ConvertTiling(linear, maps, *fmask, true);
    }
    const auto commit = [&](VAddr base, const std::vector<u8>& before,
                            const std::vector<u8>& after) {
        for (size_t offset = 0; offset < after.size();) {
            if (before[offset] == after[offset]) {
                ++offset;
                continue;
            }
            const size_t start = offset++;
            while (offset < after.size() && before[offset] != after[offset])
                ++offset;
            write(base + start, std::span{after}.subspan(start, offset - start));
        }
    };
    commit(info.guest_address, original_color, color);
    if (fmask)
        commit(fmask->guest_address, original_maps, maps);
    // Publish the CMASK state only after its explicit color and map data are in place.
    commit(buffer.CmaskAddress(), original_metadata, metadata);
}
void CommandRuntime::Dispatch(Shader::ShaderParams params, Shader::RuntimeInfo runtime,
                              std::array<u32, 3> groups, VAddr border_colors,
                              VAddr indirect_address) {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    MaintainMemory();
    if (!contexts.empty()) {
        const auto shader = shaders.Compile(params, runtime);
        std::vector<ResourceCache::Range> writes, reads;
        if (indirect_address)
            reads.push_back({indirect_address, 12});
        for (const auto& image : shader.info.images) {
            const auto info = ShaderImageLayout(image.GetSharp(shader.info), image);
            reads.push_back({info.guest_address, info.guest_size});
        }
        for (const auto& buffer : shader.info.buffers) {
            if (buffer.buffer_type != Shader::BufferType::Guest)
                continue;
            const auto sharp = buffer.GetSharp(shader.info);
            reads.push_back(
                {sharp.base_address, u64(sharp.num_records) * std::max<u32>(1, sharp.stride)});
            if (!buffer.is_written)
                continue;
            writes.push_back(
                {sharp.base_address, u64(sharp.num_records) * std::max<u32>(1, sharp.stride)});
        }
        for (const auto& image : shader.info.images) {
            if (!image.is_written)
                continue;
            const auto info = ShaderImageLayout(image.GetSharp(shader.info), image);
            writes.push_back({info.guest_address, info.guest_size});
        }
        auto& context = NextContext(writes, reads);
        struct Scope {
            bool& active;
            ~Scope() { active = false; }
        } scope{context.recording_context};
        context.recording_context = true;
        context.Dispatch(params, runtime, groups, border_colors, indirect_address);
        return;
    }
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    if (runtime.sw_stage != Shader::SwStage::Compute)
        throw std::runtime_error("D3D12 dispatch requires a compute shader");
    const auto& local = runtime.hw.cs.workgroup_size;
    if (!local[0] || !local[1] || !local[2] || local[0] > 1024 || local[1] > 1024 ||
        local[2] > 64 || u64(local[0]) * local[1] * local[2] > 1024)
        throw std::runtime_error("Guest compute local size exceeds D3D12 limits");
    for (const auto count : groups) {
        if (!count)
            return;
        if (count > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION)
            throw std::runtime_error("Guest dispatch exceeds D3D12 workgroup limits");
    }
    auto shader = shaders.Compile(params, runtime);
    if (indirect_address && std::ranges::any_of(shader.info.buffers, [](const auto& buffer) {
            return buffer.buffer_type == Shader::BufferType::SharedMemory;
        }))
        throw GpuDrawFallback{};
    std::array<CompiledShader*, 1> stages{&shader};
    PrepareContext(stages);
    ResourceBindings bindings{device,
                              resources,
                              images,
                              stages,
                              {},
                              &resource_descriptors,
                              &sampler_descriptors,
                              coordinator != nullptr,
                              shaders.DescriptorTier(),
                              shaders.FeatureLevel11_1OrHigher()};
    std::vector<D3D12_ROOT_PARAMETER> parameters(2);
    parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    parameters[0].Constants = {0, 0, sizeof(Shader::PushData) / sizeof(u32)};
    parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    parameters[1].Constants = {2, 0, 3};
    const auto add_table = [&](const auto& ranges) {
        const u32 slot = parameters.size();
        if (!ranges.empty()) {
            D3D12_ROOT_PARAMETER parameter{};
            parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            parameter.DescriptorTable = {static_cast<UINT>(ranges.size()), ranges.data()};
            parameters.push_back(parameter);
        }
        return slot;
    };
    const u32 resource_slot = add_table(bindings.ResourceRanges());
    const u32 sampler_slot = add_table(bindings.SamplerRanges());
    D3D12_ROOT_SIGNATURE_DESC root_description{};
    root_description.NumParameters = parameters.size();
    root_description.pParameters = parameters.data();
    const auto root_blob = SerializeRootSignature(root_description);
    std::vector<u8> pipeline_key{0};
    pipeline_key.insert(pipeline_key.end(), shader.binary->dxil.begin(), shader.binary->dxil.end());
    const auto* root_bytes = static_cast<const u8*>(root_blob->GetBufferPointer());
    pipeline_key.insert(pipeline_key.end(), root_bytes, root_bytes + root_blob->GetBufferSize());
    auto& cached = GetPipeline(
        std::move(pipeline_key), root_blob.Get(),
        [&](auto* root, auto** state, D3D12_CACHED_PIPELINE_STATE cached) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC description{};
            description.pRootSignature = root;
            description.CachedPSO = cached;
            description.CS = {shader.binary->dxil.data(), shader.binary->dxil.size()};
            return device.Device()->CreateComputePipelineState(
                &description, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(state));
        });
    auto& root = cached.root;
    auto& pipeline = cached.state;
    std::vector<Pipeline> submission_pipelines{cached};
    resources.BeginBatch();
    BeginImages();
    const auto cpu_ranges = bindings.CpuRanges(border_colors);
    SynchronizeImages(cpu_ranges, true);
    const auto image_ranges = bindings.ImageRanges();
    const bool raw_conflict =
        images.HasDirtyImages() && std::ranges::any_of(image_ranges, [&](const auto& range) {
            return resources.HasPendingWrites(range.address, range.size);
        });
    SynchronizeBuffers(image_ranges, true);
    const auto exclusive_image = [&](const ImageCache::Image& image) {
        const auto& info = image.info;
        if (raw_conflict || info.props.is_depth ||
            (indirect_address &&
             resources.Aliases(info.guest_address, info.guest_size, indirect_address, 12)))
            return false;
        const auto overlaps = [&](const auto& range) {
            return resources.Aliases(info.guest_address, info.guest_size, range.address,
                                     range.size);
        };
        return std::ranges::count_if(image_ranges, overlaps) == 1 &&
               std::ranges::none_of(cpu_ranges, overlaps);
    };
    bindings.PrepareImages(
        [&](ImageCache::Image& source, ImageCache::Image& destination) {
            return (!source.info.props.is_depth || source.msaa) && exclusive_image(destination) &&
                   MigrateResidentImage(source, destination);
        },
        [&](const ImageCache::Image& source) {
            return exclusive_image(source) && CanReadResidentColorMip(source);
        });
    auto access_ranges = bindings.AccessRanges(border_colors);
    if (indirect_address)
        access_ranges.push_back({indirect_address, 12});
    const auto memory_access = acquire_memory ? acquire_memory(access_ranges) : nullptr;
    if (!memory_access && bindings.HasResidentColorMips())
        bindings.PrepareImages();
    bindings.PrepareBuffers();
    resources.PrepareViews(bindings.BufferRanges());
    ResourceCache::View indirect_view{};
    if (indirect_address) {
        const ResourceCache::Range range{indirect_address, 12};
        SynchronizeImages({&range, 1}, true);
        resources.PrepareViews({&range, 1});
        indirect_view = resources.GetViews({&range, 1}).front();
        if (!indirect_view.buffer ||
            std::ranges::any_of(indirect_view.segments, [&](const auto& part) {
                return part.offset != indirect_view.offset + part.address - indirect_address;
            }))
            throw GpuDrawFallback{};
        gpu_commands.Initialize(device, shaders);
        gpu_commands.Prepare(1, 0);
    }
    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
    buffer_commands_open = true;
    struct BufferScope {
        bool& open;
        ~BufferScope() { open = false; }
    } buffer_scope{buffer_commands_open};
    BeginGpuTiming();
    RecordingGuard recording{*this};
    if (indirect_address) {
        resources.Upload(*indirect_view.buffer, commands.Get());
        gpu_commands.RecordDispatch(commands.Get(), indirect_view);
    }
    Shader::PushData push{};
    const std::array<float, 24> planes{};
    std::vector<u8> shared_memory;
    if (std::ranges::any_of(shader.info.buffers, [](const auto& buffer) {
            return buffer.buffer_type == Shader::BufferType::SharedMemory;
        })) {
        const u64 group_count = u64(groups[0]) * groups[1] * groups[2];
        if (!runtime.hw.cs.shared_memory_size ||
            group_count > (16 * 1024 * 1024) / runtime.hw.cs.shared_memory_size)
            throw std::runtime_error("Guest shared memory storage exceeds D3D12 budget");
        shared_memory.resize(group_count * runtime.hw.cs.shared_memory_size);
    }
    bindings.Upload(commands.Get(), push, planes, border_colors, read, gds, shared_memory);
    std::array<u32, sizeof(Shader::PushData) / sizeof(u32)> constants{};
    commands->SetComputeRootSignature(root.Get());
    commands->SetPipelineState(pipeline.Get());
    static_assert(sizeof(push) <= sizeof(constants));
    std::memcpy(constants.data(), &push, sizeof(push));
    commands->SetComputeRoot32BitConstants(0, constants.size(), constants.data(), 0);
    commands->SetComputeRoot32BitConstants(1, groups.size(), groups.data(), 0);
    bindings.Bind(commands.Get(), false, resource_slot, sampler_slot);
    if (indirect_address) {
        gpu_commands.ExecuteDispatch(commands.Get(), root.Get());
        ++(coordinator ? coordinator : this)->async_statistics.gpu_dispatches;
    } else
        commands->Dispatch(groups[0], groups[1], groups[2]);
    resources.PrepareDownload(commands.Get());
    images.PrepareDownloads(commands.Get());
    EndGpuTiming();
    winrt::check_hresult(commands->Close());
    struct SubmissionLease {
        std::shared_ptr<void> memory;
        std::vector<Pipeline> pipelines;
    };
    std::shared_ptr<void> submission_lease = std::make_shared<SubmissionLease>(
        SubmissionLease{memory_access, std::move(submission_pipelines)});
    const bool mapping_stable = bool(memory_access);
    FinishRecording(std::move(submission_lease), bindings.GdsBuffer(), bindings.CpuRanges(0, true),
                    nullptr, mapping_stable);
    recording.completed = true;
}
bool CommandRuntime::TryCopyResidentBuffer(VAddr destination, VAddr source, u32 size) {
    return TryResidentBufferTransfer(destination, source, size, std::nullopt);
}
bool CommandRuntime::TryFillResidentBuffer(VAddr destination, u32 size, u32 value) {
    return TryResidentBufferTransfer(destination, destination, size, value);
}
bool CommandRuntime::PrepareBufferFill() {
    if (fill_cpu_descriptor.Heap() && fill_gpu_descriptor.Heap())
        return true;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{DXGI_FORMAT_R32_UINT};
    if (FAILED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support,
                                                    sizeof(support))) ||
        !(support.Support1 & D3D12_FORMAT_SUPPORT1_BUFFER) ||
        !(support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) ||
        !(support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE))
        return false;
    fill_cpu_descriptor.Initialize(device.Device(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1,
                                   false);
    fill_gpu_descriptor.Initialize(device.Device(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1,
                                   true);
    return true;
}
void CommandRuntime::RecordBufferFill(const ResourceCache::PresentationWrite& target, u32 size,
                                      u32 value) {
    auto& buffer = *target.buffer;
    D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
    view.Format = DXGI_FORMAT_R32_UINT;
    view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    view.Buffer.FirstElement = target.offset / sizeof(u32);
    view.Buffer.NumElements = size / sizeof(u32);
    // D3D12 requires the same view in two different heaps. These descriptors are
    // private to this context and are only replaced after its fence completes.
    const auto cpu = fill_cpu_descriptor.Cpu(0);
    const auto gpu_slot = fill_gpu_descriptor.Cpu(0);
    device.Device()->CreateUnorderedAccessView(buffer.native.Get(), nullptr, &view, cpu);
    device.Device()->CopyDescriptorsSimple(1, gpu_slot, cpu,
                                           D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    ID3D12DescriptorHeap* heaps[]{fill_gpu_descriptor.Heap()};
    commands->SetDescriptorHeaps(1, heaps);
    resources.Barrier(buffer, commands.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const UINT values[]{value, 0, 0, 0};
    commands->ClearUnorderedAccessViewUint(fill_gpu_descriptor.Gpu(0), cpu, buffer.native.Get(),
                                           values, 0, nullptr);
    // Keep the existing readback targets: the validated view is already covered
    // by one of them, and the rest of the original dirty buffer is unmodified.
    resources.Barrier(buffer, commands.Get(), D3D12_RESOURCE_STATE_COMMON);
}
bool CommandRuntime::TryResidentBufferTransfer(VAddr destination, VAddr source, u32 size,
                                               std::optional<u32> fill) {
    // Use whole guest pages so invalidating the destination cannot also
    // invalidate unrelated bytes from the source or the same allocation.
    constexpr u64 page_mask = 4095;
    if (!destination || !source || !size || size > 16 * 1024 * 1024 ||
        destination > UINT64_MAX - size || source > UINT64_MAX - size ||
        ((destination | source | size) & page_mask))
        return false;
    std::scoped_lock lock{mutex};
    if (contexts.empty() || !image_watches || failed || image_mapping_count.load() ||
        (!fill && resources.Aliases(source, size, destination, size)))
        return false;
    const auto dst_backing = resources.Canonicalize(destination, size);
    const auto src_backing = fill ? dst_backing : resources.Canonicalize(source, size);
    if (!src_backing.physical || !dst_backing.physical ||
        ((src_backing.address | dst_backing.address) & page_mask) ||
        src_backing.address > UINT64_MAX - size || dst_backing.address > UINT64_MAX - size ||
        (!fill && src_backing.address < dst_backing.address + size &&
         dst_backing.address < src_backing.address + size))
        return false;
    const std::array<ResourceCache::Range, 2> ranges{{{source, size}, {destination, size}}};
    const auto active_ranges = std::span{ranges}.subspan(fill ? 1 : 0);
    DrainContexts(active_ranges, false);
    if (images.HasPendingWrites(source, size) || images.HasPendingWrites(destination, size) ||
        resources.HasPendingWrites(source, size) || resources.HasPendingWrites(destination, size))
        return false;
    CommandRuntime* owner{};
    CommandRuntime* destination_owner{};
    bool image_owner{}, image_at_destination{};
    for (const auto& context : contexts) {
        if (context->failed)
            return false;
        const bool owns_raw = context->resources.HasPendingWrites(source, size);
        const bool owns_image = context->images.HasPendingWrites(source, size);
        const bool writes_raw =
            fill ? owns_raw : context->resources.HasPendingWrites(destination, size);
        const bool writes_image =
            fill ? owns_image : context->images.HasPendingWrites(destination, size);
        if ((owns_raw && owns_image) || (writes_raw && writes_image) || (fill && owns_image))
            return false;
        if (writes_raw || writes_image) {
            if (destination_owner)
                return false;
            destination_owner = context.get();
            image_at_destination = writes_image;
        }
        const bool owns_input = owns_raw || owns_image;
        if (owns_input) {
            if (owner || context->completion || context->recording_context)
                return false;
            owner = context.get();
            image_owner = owns_image;
        }
    }
    if (!owner || !owner->acquire_memory || (destination_owner && destination_owner != owner))
        return false;
    // Check again under the same mapping lease used by native draws/dispatches.
    owner->pending_ranges.clear();
    struct Scope {
        CommandRuntime& owner;
        ~Scope() {
            owner.recording_context = false;
            if (!owner.completion)
                owner.pending_ranges.clear();
        }
    } scope{*owner};
    owner->recording_context = true;
    auto lease = owner->acquire_memory(active_ranges);
    if (!lease || image_mapping_count.load())
        return false;
    const auto current_dst = resources.Canonicalize(destination, size);
    const auto current_src = fill ? current_dst : resources.Canonicalize(source, size);
    if (!current_src.physical || !current_dst.physical ||
        current_src.address != src_backing.address || current_dst.address != dst_backing.address)
        return false;
    const auto resident = image_owner ? ResourceCache::PresentationWrite{}
                                      : owner->resources.FindPresentationWrite(source, size, size);
    auto* source_image = image_owner ? owner->images.FindDmaImage(source, size, true) : nullptr;
    if ((!source_image && !resident.buffer) || resident.conflicting_write)
        return false;
    auto* destination_image =
        image_at_destination ? owner->images.FindDmaImage(destination, size, true) : nullptr;
    if (image_at_destination && !destination_image)
        return false;
    // An exact full overwrite may promote an already cached clean texture.
    // This is optional: if unusable, keep the preexisting raw destination path.
    if (!fill && !destination_owner) {
        const bool allow_micro =
            resident.buffer || (source_image && source_image->info.props.is_tiled);
        destination_image = owner->images.FindDmaImage(destination, size, allow_micro, true);
    }
    if (source_image && destination_image) {
        const auto& from = source_image->info;
        const auto& to = destination_image->info;
        // Both selections proved each mip/slice to be tight. Equal geometry and
        // tile modes therefore also prove equal guest byte order.
        if (source_image->Native() == destination_image->Native() ||
            from.pixel_format != to.pixel_format || from.num_bits != to.num_bits ||
            from.type != to.type || from.size != to.size ||
            from.resources.levels != to.resources.levels ||
            from.resources.layers != to.resources.layers || from.tile_mode != to.tile_mode ||
            from.array_mode != to.array_mode ||
            source_image->Native()->GetDesc().Format !=
                destination_image->Native()->GetDesc().Format) {
            if (image_at_destination)
                return false;
            destination_image = nullptr;
        }
    }

    const auto destination_range = std::span{ranges}.last(1);
    owner->resources.BeginBatch();
    ResourceCache::View output{};
    ResourceCache::PresentationWrite resident_output{};
    Microsoft::WRL::ComPtr<ID3D12Resource> copy_scratch;
    const auto allocate_scratch = [&](u64 bytes) {
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        return SUCCEEDED(device.Device()->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
            IID_PPV_ARGS(&copy_scratch)));
    };
    const auto prepare_image_scratch = [&](const ImageCache::Image& image, u64 offset) {
        const auto bytes = owner->images.DmaImageScratchSize(image, offset);
        return bytes && (!*bytes || allocate_scratch(*bytes));
    };
    std::vector<TilingEntry> detile_entries;
    std::vector<TilingEntry> retile_entries;
    if (destination_image && !source_image) {
        bool prepared{};
        if (destination_image->info.props.is_tiled) {
            detile_entries = owner->images.PrepareDmaDetile(
                *destination_image, resident.buffer->native.Get(), resident.offset);
            prepared = !detile_entries.empty();
        } else {
            prepared = prepare_image_scratch(*destination_image, resident.offset);
        }
        if (!prepared) {
            if (image_at_destination)
                return false;
            copy_scratch.Reset();
            destination_image = nullptr;
        }
    }
    const auto prepare_raw_output = [&](u64 offset) {
        if (!source_image)
            return true;
        if (!source_image->info.props.is_tiled)
            return prepare_image_scratch(*source_image, offset);
        retile_entries = owner->images.PrepareDmaRetile(*source_image);
        return !retile_entries.empty();
    };
    if (fill) {
        if (resident.offset % sizeof(u32) || !owner->PrepareBufferFill())
            return false;
        owner->resources.InvalidateRawAlternates(ranges[1], *resident.buffer);
    } else if (destination_image) {
        // Replace the full guest range, preserving the image allocation while
        // discarding old representations, including CPU-backed input views.
        owner->images.InvalidateCpu(destination_range, false, destination_image);
        owner->resources.InvalidateCpu(destination_range);
        owner->inputs.InvalidateCpu(destination_range);
    } else if (destination_owner) {
        resident_output = owner->resources.FindPresentationWrite(destination, size, size);
        if (!resident_output.buffer || resident_output.conflicting_write)
            return false;
        if (!prepare_raw_output(resident_output.offset))
            return false;
        if (resident.buffer &&
            resident.buffer->native.Get() == resident_output.buffer->native.Get()) {
            constexpr u32 max_copy_scratch = 2 * 1024 * 1024;
            if (size > max_copy_scratch ||
                (resident.offset < resident_output.offset + size &&
                 resident_output.offset < resident.offset + size) ||
                !allocate_scratch(size))
                return false;
        }
        owner->resources.InvalidateRawAlternates(ranges[1], *resident_output.buffer);
    } else {
        // A newly prepared whole-buffer view starts at zero.
        if (!prepare_raw_output(0))
            return false;
        output = owner->resources.PrepareCopyDestination(ranges[1], resident.buffer);
        if (!output.buffer)
            return false;
    }

    owner->write_ranges.assign(1, ranges[1]);
    owner->context_order = ++next_order;
    // DMA does not replace the last graphics/compute context for stream-out queries.
    winrt::check_hresult(owner->allocator->Reset());
    winrt::check_hresult(owner->commands->Reset(owner->allocator.Get(), nullptr));
    RecordingGuard recording{*owner};
    if (destination_image) {
        if (!detile_entries.empty()) {
            owner->resources.Barrier(*resident.buffer, owner->commands.Get(),
                                     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            owner->images.RecordDmaDetile(*destination_image, detile_entries,
                                          resident.buffer->native->GetGPUVirtualAddress() +
                                              resident.offset,
                                          owner->commands.Get());
        } else {
            if (resident.buffer)
                owner->resources.Barrier(*resident.buffer, owner->commands.Get(),
                                         D3D12_RESOURCE_STATE_COPY_SOURCE);
            owner->images.RecordDmaImageCopy(
                source_image, destination_image,
                resident.buffer ? resident.buffer->native.Get() : nullptr, resident.offset,
                owner->commands.Get(), copy_scratch.Get());
        }
        destination_image->written = true;
    } else if (source_image) {
        auto& buffer = *(resident_output.buffer ? resident_output.buffer : output.buffer);
        const auto offset = resident_output.buffer ? resident_output.offset : output.offset;
        owner->resources.Barrier(buffer, owner->commands.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
        if (!retile_entries.empty())
            owner->images.RecordDmaRetile(*source_image, retile_entries, buffer.native.Get(),
                                          offset, owner->commands.Get());
        else
            owner->images.RecordDmaImageCopy(source_image, nullptr, buffer.native.Get(), offset,
                                             owner->commands.Get(), copy_scratch.Get());
        if (output.buffer)
            owner->resources.MarkFullOverwrite(output);
    } else if (fill) {
        owner->RecordBufferFill(resident, size, *fill);
    } else if (resident_output.buffer) {
        owner->resources.RecordCopyRange(resident, resident_output, size, owner->commands.Get(),
                                         copy_scratch.Get());
    } else {
        owner->resources.RecordFullCopy(resident, output, owner->commands.Get());
    }
    owner->resources.PrepareDownload(owner->commands.Get());
    winrt::check_hresult(owner->commands->Close());
    images.InvalidateCpu(destination_range);
    inputs.InvalidateCpu(destination_range);
    // Publish the GPU owner before releasing the range lease. CPU readers or a
    // different recording context will use the usual fenced writeback path.
    UpdateImageWatches();
    if (copy_scratch) {
        struct TransferLease {
            std::shared_ptr<void> mapping;
            Microsoft::WRL::ComPtr<ID3D12Resource> scratch;
        };
        lease = std::make_shared<TransferLease>(
            TransferLease{std::move(lease), std::move(copy_scratch)});
    }
    // CPU-range invalidation at completion is for raw writers. An image writer
    // retains its cached image and is already advertised by the image watches.
    std::vector<ResourceCache::Range> raw_writes;
    if (!destination_image)
        raw_writes.push_back(ranges[1]);
    owner->FinishRecording(std::move(lease), nullptr, std::move(raw_writes), nullptr, true);
    recording.completed = true;
    return true;
}
void CommandRuntime::CopyDepthStencil(const VideoCore::ImageInfo& source,
                                      const VideoCore::ImageInfo& destination, u32 base_layer,
                                      u32 layers, bool copy_depth, bool copy_stencil) {
    if (!copy_depth && !copy_stencil)
        return;
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    MaintainMemory();

    const auto append_range = [](std::vector<ResourceCache::Range>& ranges, VAddr address,
                                 u64 size) {
        if (address && size)
            ranges.push_back({address, size});
    };
    std::vector<ResourceCache::Range> reads;
    std::vector<ResourceCache::Range> writes;
    const auto append_image_reads = [&](const VideoCore::ImageInfo& info) {
        append_range(reads, info.guest_address, info.guest_size);
        append_range(reads, info.stencil_addr, info.stencil_size);
    };
    append_image_reads(source);
    const u32 source_range_count = reads.size();
    append_image_reads(destination);
    if (copy_depth)
        append_range(writes, destination.guest_address, destination.guest_size);
    if (copy_stencil)
        append_range(writes, destination.stencil_addr, destination.stencil_size);

    if (!contexts.empty()) {
        auto& context = NextContext(writes, reads);
        struct Scope {
            bool& active;
            ~Scope() { active = false; }
        } scope{context.recording_context};
        context.recording_context = true;
        context.CopyDepthStencil(source, destination, base_layer, layers, copy_depth, copy_stencil);
        return;
    }
    DrainContexts();
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    BeginImages();
    const std::span<const ResourceCache::Range> source_ranges =
        std::span{reads}.first(source_range_count);
    const std::span<const ResourceCache::Range> destination_ranges =
        std::span{reads}.subspan(source_range_count);
    const auto alias = [&](const auto& a, const auto& b) {
        return resources.Aliases(a.address, a.size, b.address, b.size);
    };
    const auto distinct_planes = [&](auto ranges) {
        return ranges.size() < 2 || !alias(ranges.front(), ranges.back());
    };
    const auto has_source_buffer = [&](const CommandRuntime& owner) {
        return std::ranges::any_of(source_ranges, [&](const auto& range) {
            return owner.resources.HasPendingWrites(range.address, range.size);
        });
    };
    const auto has_external_source = [&](const CommandRuntime& owner) {
        return has_source_buffer(owner) ||
               std::ranges::any_of(source_ranges, [&](const auto& range) {
                   return owner.images.HasPendingWrites(range.address, range.size);
               });
    };
    ImageCache::Image* input{};
    const auto repeated_backing = [&](const auto& range) {
        return resources.HasRepeatedBacking(range.address, range.size);
    };
    if (acquire_memory && source.num_samples == destination.num_samples && layers &&
        u64(base_layer) + layers <= destination.resources.layers && destination.props.is_depth &&
        source.size == destination.size && source.pixel_format == destination.pixel_format &&
        source.num_bits == destination.num_bits &&
        source.props.has_stencil == destination.props.has_stencil &&
        source.resources.levels == destination.resources.levels && distinct_planes(source_ranges) &&
        distinct_planes(destination_ranges) &&
        std::ranges::none_of(source_ranges, repeated_backing) &&
        std::ranges::none_of(destination_ranges, repeated_backing) &&
        std::ranges::none_of(source_ranges,
                             [&](const auto& src) {
                                 return std::ranges::any_of(
                                     destination_ranges,
                                     [&](const auto& dst) { return alias(src, dst); });
                             }) &&
        !has_source_buffer(*this) &&
        (!coordinator || (!has_external_source(*coordinator) &&
                          std::ranges::none_of(coordinator->contexts, [&](const auto& peer) {
                              return peer.get() != this && has_external_source(*peer);
                          })))) {
        input =
            images.FindDepthStencilCopySource(source, base_layer, layers, copy_depth, copy_stencil);
    }
    const std::span<const ResourceCache::Range> flush_ranges =
        input ? destination_ranges : std::span<const ResourceCache::Range>{reads};
    SynchronizeImages(flush_ranges, true);
    SynchronizeBuffers(reads, true);
    auto memory_access = acquire_memory ? acquire_memory(reads) : nullptr;
    if (input && !memory_access) {
        // If there is no stable mapping lease, go back through the guest copy.
        input = nullptr;
        SynchronizeImages(source_ranges, true);
        memory_access = acquire_memory ? acquire_memory(reads) : nullptr;
    }
    const bool resident_input = input != nullptr;
    if (!input)
        input = &images.GetImage(source, ConvertImageFormat(source.pixel_format),
                                 D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, base_layer, layers);
    auto& output = images.GetImage(destination, ConvertImageFormat(destination.pixel_format),
                                   D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, base_layer, layers);
    if (!resident_input && input->native_layers != output.native_layers)
        throw std::runtime_error("D3D12 depth/stencil override copy layer counts differ");

    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
    BeginGpuTiming();
    RecordingGuard recording{*this};
    images.CopyDepthStencil(*input, output, commands.Get(), copy_depth, copy_stencil,
                            base_layer - input->base_layer);
    images.PrepareDownloads(commands.Get());
    EndGpuTiming();
    winrt::check_hresult(commands->Close());
    ProfileSample(runtime_profile, "runtime_submit_wait", 128,
                  [&] { device.Wait(SubmitCommands()); });
    CompleteImages();
    recording.completed = true;
}
void CommandRuntime::Resolve(const VideoCore::ImageInfo& source,
                             const VideoCore::ImageInfo& destination, u32 source_layer,
                             u32 destination_layer, u32 layers, const AmdGpu::ColorBuffer* fmask) {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    const auto selected_layers = VideoCore::ResolveLayerPolicy::SelectCommonLayerCount(
        source.resources.layers, source_layer, layers, destination.resources.layers,
        destination_layer, layers);
    if (!selected_layers)
        throw std::runtime_error("Invalid D3D12 color resolve layer selection");
    const u32 resolved_layers = *selected_layers;
    const bool staged_copy = !fmask && CanStageColorByteCopy(source, destination);
    if (!source.size.width || !source.size.height ||
        (!staged_copy && (source.size.width > destination.size.width ||
                          source.size.height > destination.size.height)))
        throw std::runtime_error("D3D12 color resolve region exceeds the destination");
    const bool same_format = source.pixel_format == destination.pixel_format;
    const bool block_copy = source.props.is_block || destination.props.is_block;
    if (source.props.is_depth || destination.props.is_depth || source.props.is_volume ||
        destination.props.is_volume || destination.num_samples != 1 ||
        (!staged_copy && (source.props.is_block != destination.props.is_block ||
                          !MatchesColorEncoding(source, destination))) ||
        (!same_format && (source.num_samples != 1 || fmask)) ||
        (block_copy && (source.num_samples != 1 || fmask ||
                        (!staged_copy &&
                         (source.size.width != destination.size.width ||
                          source.size.height != destination.size.height) &&
                         ((source.size.width | source.size.height) & 3u)))))
        throw std::runtime_error("Incompatible D3D12 color copy or resolve layouts");
    if (!same_format && resources.Aliases(source.guest_address, source.guest_size,
                                          destination.guest_address, destination.guest_size))
        throw std::runtime_error("D3D12 color copy between formats requires disjoint backing");
    const u32 common_layers = std::min(source.resources.layers - source_layer,
                                       destination.resources.layers - destination_layer);
    if (layers > common_layers)
        throw std::runtime_error("D3D12 color resolve exceeds the common layer range");
    // Materialize equally sized native ranges even when the guest color views start at
    // different slices or have different allocation sizes. Keep guest indices for FMASK.
    MaintainMemory();
    const auto metadata =
        fmask ? std::optional{FmaskResolveLayout(*fmask, source, true)} : std::nullopt;
    const u32 coverage_samples =
        metadata ? 1u << fmask->attrib.num_samples_log2 : source.num_samples;
    if (metadata && metadata->guest_address != fmask->FmaskAddress())
        throw std::runtime_error("D3D12 FMASK resolve requires an unambiguous metadata address");
    const ResourceCache::Range metadata_range{metadata ? metadata->guest_address : 0,
                                              metadata ? metadata->guest_size : 0};
    const bool has_cmask = metadata && fmask->CmaskAddress();
    const ResourceCache::Range cmask_range{has_cmask ? fmask->CmaskAddress() : 0,
                                           has_cmask ? CmaskBytes(*fmask) : 0};
    const std::array<ResourceCache::Range, 4> access_ranges{{
        {source.guest_address, source.guest_size},
        {destination.guest_address, destination.guest_size},
        metadata_range,
        cmask_range,
    }};
    const auto active_ranges = std::span{access_ranges}.first(has_cmask ? 4 : metadata ? 3 : 2);
    if (!contexts.empty()) {
        const std::array<ResourceCache::Range, 3> inputs{
            {access_ranges[0], metadata_range, cmask_range}};
        auto& context = NextContext(active_ranges.subspan(1, 1),
                                    std::span{inputs}.first(active_ranges.size() - 1));
        struct Scope {
            bool& active;
            ~Scope() { active = false; }
        } scope{context.recording_context};
        context.recording_context = true;
        context.Resolve(source, destination, source_layer, destination_layer, resolved_layers,
                        fmask);
        return;
    }
    DrainContexts();
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    BeginImages();
    const auto color_ranges = active_ranges.first(2);
    const auto metadata_ranges = active_ranges.subspan(2);
    const auto aliases = [&](const auto& a, const auto& b) {
        return resources.Aliases(a.address, a.size, b.address, b.size);
    };
    for (const auto& range : metadata_ranges) {
        if (range.address > UINT64_MAX - range.size ||
            std::ranges::any_of(color_ranges,
                                [&](const auto& color) { return aliases(range, color); }))
            throw std::runtime_error("Invalid D3D12 FMASK resolve metadata range");
    }
    if (has_cmask && aliases(cmask_range, metadata_range))
        throw std::runtime_error("D3D12 resolve CMASK overlaps FMASK");
    // Reuse only the local GPU writer of a disjoint source. Partial, stale and
    // multiply-owned ranges still go through the original writeback path.
    const auto has_source_buffer = [&](const CommandRuntime& owner) {
        return owner.resources.HasPendingWrites(source.guest_address, source.guest_size);
    };
    const auto has_external_source = [&](const CommandRuntime& owner) {
        return has_source_buffer(owner) ||
               owner.images.HasPendingWrites(source.guest_address, source.guest_size);
    };
    ImageCache::Image* resident_input{};
    if (!resources.Aliases(source.guest_address, source.guest_size, destination.guest_address,
                           destination.guest_size) &&
        !has_source_buffer(*this) &&
        (!coordinator || (!has_external_source(*coordinator) &&
                          std::ranges::none_of(coordinator->contexts, [&](const auto& peer) {
                              return peer.get() != this && has_external_source(*peer);
                          })))) {
        const bool partial_destination = source.size.width != destination.size.width ||
                                         source.size.height != destination.size.height;
        resident_input =
            images.FindResolveSource(source, source_layer, resolved_layers,
                                     partial_destination && !staged_copy, fmask != nullptr);
    }
    SynchronizeImages(resident_input ? color_ranges.subspan(1) : color_ranges, true);
    SynchronizeBuffers(color_ranges, true);
    if (!metadata_ranges.empty()) {
        SynchronizeImages(metadata_ranges, false);
        SynchronizeBuffers(metadata_ranges, false);
    }
    const auto memory_access = acquire_memory ? acquire_memory(active_ranges) : nullptr;
    if (has_cmask && !memory_access)
        throw std::runtime_error("D3D12 FMASK resolve requires stable CMASK and FMASK mappings");
    // A byte copy does not need an RTV for non-renderable formats. Retain
    // RT-capable allocations for normal color targets and shader resolves.
    const auto color_flags = [&](DXGI_FORMAT format) {
        if (source.num_samples > 1)
            return D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        if (BcBlockBytes(format))
            return D3D12_RESOURCE_FLAG_NONE;
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
        return SUCCEEDED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                              &support, sizeof(support))) &&
                       (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET)
                   ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                   : D3D12_RESOURCE_FLAG_NONE;
    };
    const auto src_format = ConvertImageFormat(source.pixel_format);
    const auto dst_format = ConvertImageFormat(destination.pixel_format);
    auto& input = resident_input ? *resident_input
                                 : images.GetImage(source, src_format, color_flags(src_format),
                                                   source_layer, resolved_layers);
    const u32 first_source_layer = source_layer - input.base_layer;
    auto& output = images.GetImage(destination, dst_format, color_flags(dst_format),
                                   destination_layer, resolved_layers);
    if (metadata) {
        if (source_layer > metadata->resources.layers ||
            resolved_layers > metadata->resources.layers - source_layer)
            throw std::runtime_error("D3D12 FMASK resolve resolved_layers exceed guest metadata");
    }
    D3D12Resource fmask_upload;
    if (metadata) {
        const u32 width = source.size.width, height = source.size.height;
        const u64 entries = u64(width) * height * resolved_layers;
        const u32 fragment_count = source.num_samples;
        const u32 words = coverage_samples > 8 ? 2u : 1u;
        // Even the one-fragment copy validates the map before ignoring it.
        if (entries > (64ULL * 1024 * 1024) / (sizeof(u32) * words))
            throw std::runtime_error("D3D12 FMASK resolve exceeds the map processing budget");
        const bool eqaa = coverage_samples != fragment_count;
        const auto encoding = GetFmaskResolveEncoding(fmask->attrib.num_samples_log2,
                                                      fmask->attrib.num_fragments_log2);
        if (!encoding)
            throw std::runtime_error("Unsupported D3D12 FMASK resolve encoding");
        const u32 tiles_x = (width + 7) / 8, tiles_y = (height + 7) / 8;
        std::vector<u8> zero_tiles;
        bool needs_explicit_maps = true;
        const auto tile_index = [tiles_x, tiles_y](u32 layer, u32 x, u32 y) {
            return (u64(layer) * tiles_y + y / 8) * tiles_x + x / 8;
        };
        if (has_cmask) {
            if (width > fmask->Pitch() || height > fmask->Height() ||
                fmask->NumSlices() != source.resources.layers)
                throw std::runtime_error("D3D12 resolve region exceeds CMASK geometry");
            const u64 slice_bytes = cmask_range.size / fmask->NumSlices();
            std::optional<CmaskAddress> address;
            std::vector<u8> cmask(cmask_range.size);
            read(cmask_range.address, cmask);
            zero_tiles.resize(u64(resolved_layers) * tiles_x * tiles_y);
            const u32 explicit_code = CmaskColorWithExplicitFmask(fmask->attrib.num_samples_log2);
            needs_explicit_maps = false;
            const u64 tiles_per_slice = u64(tiles_x) * tiles_y;
            for (u32 layer = 0; layer < resolved_layers; ++layer) {
                const auto slice =
                    std::span{cmask}.subspan(u64(source_layer + layer) * slice_bytes, slice_bytes);
                if (!eqaa && std::ranges::all_of(slice, [explicit_code](u8 value) {
                        return value == (explicit_code | (explicit_code << 4));
                    })) {
                    needs_explicit_maps = true;
                    continue;
                }
                if (std::ranges::all_of(slice, [](u8 value) {
                        return value == (CmaskColorWithZeroFmask | (CmaskColorWithZeroFmask << 4));
                    })) {
                    std::ranges::fill(std::span{zero_tiles}.subspan(u64(layer) * tiles_per_slice,
                                                                    tiles_per_slice),
                                      u8{1});
                    continue;
                }
                if (!address) {
                    address.emplace(fmask->Pitch(), fmask->Height(),
                                    source.alt_tile ? AmdGpu::GetAltPipeConfig(fmask->GetTileMode())
                                                    : AmdGpu::GetPipeConfig(fmask->GetTileMode()),
                                    fmask->info.cmask_is_linear);
                    if (address->slice_bytes != slice_bytes)
                        throw std::runtime_error(
                            "D3D12 resolve CMASK slice does not match descriptor");
                }
                for (u32 y = 0; y < height; y += 8)
                    for (u32 x = 0; x < width; x += 8) {
                        const auto [byte, shift] = address->At(source_layer + layer, x, y);
                        const u32 code = (cmask.at(byte) >> shift) & 15;
                        if (code == CmaskColorWithZeroFmask)
                            zero_tiles[tile_index(layer, x, y)] = 1;
                        else if (!eqaa && code == explicit_code)
                            needs_explicit_maps = true;
                        else
                            throw std::runtime_error("D3D12 resolve found unsupported CMASK state");
                    }
            }
        }
        std::vector<u8> linear;
        if (needs_explicit_maps) {
            std::vector<u8> tiled(metadata->guest_size);
            linear.resize(metadata->guest_size);
            read(metadata_range.address, tiled);
            VideoCore::ConvertTiling(tiled, linear, *metadata, false);
        }
        const u32 sample_bits = encoding->bits_per_sample;
        const auto& mip = metadata->mips_layout[0];
        const u32 metadata_bytes_per_pixel = metadata->num_bits / 8;
        if (metadata_bytes_per_pixel != 1 && metadata_bytes_per_pixel != 2 &&
            metadata_bytes_per_pixel != 4 && metadata_bytes_per_pixel != 8)
            throw std::runtime_error("Unsupported D3D12 FMASK metadata element size");
        if (sample_bits * coverage_samples > metadata_bytes_per_pixel * 8)
            throw std::runtime_error("D3D12 FMASK sample map exceeds its element");
        std::vector<u32> maps;
        if (fragment_count > 1)
            maps.reserve(entries * words);
        const auto append_map = [&](u64 map) {
            if (fragment_count == 1)
                return;
            maps.push_back(u32(map));
            if (words == 2)
                maps.push_back(u32(map >> 32));
        };
        for (u32 layer = 0; layer < resolved_layers; ++layer)
            for (u32 y = 0; y < height; ++y)
                for (u32 x = 0; x < width; ++x) {
                    if (!zero_tiles.empty() && zero_tiles[tile_index(layer, x, y)]) {
                        append_map(0);
                        continue;
                    }
                    const u64 metadata_layer = u64(source_layer) + layer;
                    const u64 pixel = (metadata_layer * mip.height + y) * mip.pitch + x;
                    const u64 offset = pixel * metadata_bytes_per_pixel;
                    if (offset > linear.size() || metadata_bytes_per_pixel > linear.size() - offset)
                        throw std::runtime_error("D3D12 FMASK sample map exceeds guest metadata");
                    u64 raw{};
                    std::memcpy(&raw, linear.data() + offset, metadata_bytes_per_pixel);
                    u64 map{};
                    for (u32 sample = 0; sample < coverage_samples; ++sample) {
                        const u32 fragment =
                            u32((raw >> (sample * sample_bits)) & ((1u << sample_bits) - 1));
                        if (fragment >= fragment_count)
                            throw std::runtime_error(
                                "D3D12 FMASK resolve found an undefined or invalid fragment");
                        map |= u64(fragment) << (sample * 4);
                    }
                    append_map(map);
                }
        // With one stored fragment a validated map can only select zero.
        // The ordinary single-sample copy already produces that result.
        if (!maps.empty()) {
            const u64 bytes = maps.size() * sizeof(u32);
            fmask_upload = transfer_pool->Acquire(bytes, D3D12_HEAP_TYPE_UPLOAD);
            void* mapped{};
            const D3D12_RANGE empty{};
            winrt::check_hresult(fmask_upload->Map(0, &empty, &mapped));
            std::memcpy(mapped, maps.data(), bytes);
            const D3D12_RANGE written{0, SIZE_T(bytes)};
            fmask_upload->Unmap(0, &written);
        }
    }
    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
    BeginGpuTiming();
    RecordingGuard recording{*this};
    auto* fmask_resource = fmask_upload.Get();
    if (fmask_resource)
        input_resources.push_back(std::move(fmask_upload));
    images.Resolve(input, output, commands.Get(), first_source_layer, fmask_resource,
                   coverage_samples, color_copy_scratch);
    images.PrepareDownloads(commands.Get());
    EndGpuTiming();
    winrt::check_hresult(commands->Close());
    ProfileSample(runtime_profile, "runtime_submit_wait", 128,
                  [&] { device.Wait(SubmitCommands()); });
    color_copy_scratch.Reset();
    CompleteImages();
    recording.completed = true;
}
} // namespace D3D12
