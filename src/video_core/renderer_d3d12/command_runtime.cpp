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

VideoCore::ImageInfo FmaskResolveLayout(const AmdGpu::ColorBuffer& buffer,
                                        const VideoCore::ImageInfo& source) {
    const u32 samples = source.num_samples;
    const u32 coverage_log2 = buffer.attrib.num_samples_log2;
    const u32 fragments_log2 = buffer.attrib.num_fragments_log2;
    if (!buffer.info.compression || !buffer.FmaskAddress() || coverage_log2 < 1 ||
        coverage_log2 > 3 || fragments_log2 != coverage_log2 || samples != (1u << fragments_log2) ||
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
    descriptor.data_format =
        u64(samples == 8 ? AmdGpu::DataFormat::Format32 : AmdGpu::DataFormat::Format8);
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
u64 CommandRuntime::Flush(bool synchronize_guest) {
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    DrainContexts();
    for (auto& context : contexts)
        if (!context->failed)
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
    if (resources.RequestDownloads(ranges, all)) {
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
        resources.InvalidateCpu(ranges, all);
        inputs.InvalidateCpu(ranges, all);
    }
    UpdateImageWatches();
}
void CommandRuntime::UpdateImageWatches() {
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
    if (images.RequestDownloads(ranges, all)) {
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
        images.InvalidateCpu(ranges, all);
    UpdateImageWatches();
}
std::shared_ptr<void> CommandRuntime::AcquireCpuAccess(VAddr address, u64 size, bool write) {
    std::unique_lock parent_lock{mutex};
    const ResourceCache::Range requested{address, size};
    DrainContexts({&requested, 1}, false);
    for (auto& context : contexts)
        if (!context->completing && !context->recording_context && !context->synchronizing_images) {
            const auto watches = context->ResourceWatches();
            if (context->completion && std::ranges::any_of(watches, [&](const auto& watch) {
                    return watch.dirty &&
                           resources.Aliases(address, size, watch.address, watch.size);
                }))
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
    if ((!a_volume && a.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
        (!b_volume && b.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
        a.Format == DXGI_FORMAT_UNKNOWN || b.Format == DXGI_FORMAT_UNKNOWN || a.Width != b.Width ||
        a.Height != b.Height || !a.SampleDesc.Count ||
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
    if (same_color_storage) {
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
            a.DepthOrArraySize != b.DepthOrArraySize ||
            a.DepthOrArraySize != source.native_layers ||
            b.DepthOrArraySize != destination.native_layers ||
            source.base_layer != destination.base_layer || (samples != 2 && samples != 4) ||
            format != (samples == 2 ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R16G16B16A16_UNORM) ||
            depth_desc.Format != DXGI_FORMAT_R16_TYPELESS ||
            !(depth_desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            (color_desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            ((color_to_msaa_depth ? color_desc.Flags : depth_desc.Flags) &
             D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
            !CompatibleTypelessView(color_desc.Format, format))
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
        if (source.info.props.is_depth || destination.info.props.is_depth || source.has_stencil ||
            destination.has_stencil || source.info.props.is_volume != a_volume ||
            destination.info.props.is_volume != b_volume || source.info.props.is_block ||
            destination.info.props.is_block || source.base_layer || destination.base_layer ||
            !a.DepthOrArraySize || !b.DepthOrArraySize || !a.MipLevels ||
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
            if (slices > dest_slices)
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
        const u32 texel_bytes = native_texel_bytes(source.info);
        if (!texel_bytes || texel_bytes != native_texel_bytes(destination.info) ||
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
                if (layout.Offset || fp.RowPitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT ||
                    rows != height || fp.Width != width || fp.Height != height || fp.Depth != 1 ||
                    !CompatibleTypelessView(array_desc.Format, fp.Format) ||
                    row_bytes != width * texel_bytes || row_bytes > fp.RowPitch)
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
    if (expand_color || initialize_mixed || initialize_depth) {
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
        images.RecordColorMsaaDepthAlias(source, destination, commands.Get(), intermediate);
        if (intermediate) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {intermediate, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_RENDER_TARGET,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE};
            commands->ResourceBarrier(1, &barrier);
            images.Barrier(destination, commands.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
            commands->CopyResource(destination.Native(), intermediate);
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
                                           const VideoCore::ImageInfo& info,
                                           bool decompress_fmask) {
    if (!decompress_fmask && (!buffer.info.fast_clear || !buffer.cmask_base_address))
        return;
    auto lock = ProfileSample(runtime_profile, "runtime_lock", 512,
                              [&] { return std::unique_lock{mutex}; });
    const auto fmask =
        decompress_fmask ? std::optional{FmaskResolveLayout(buffer, info)} : std::nullopt;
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
        context.MaterializeColorClear(buffer, info, decompress_fmask);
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
    MaterializeColorClearImpl(buffer, info, fmask ? &*fmask : nullptr);
}
void CommandRuntime::MaterializeColorClearImpl(const AmdGpu::ColorBuffer& buffer,
                                               const VideoCore::ImageInfo& info,
                                               const VideoCore::ImageInfo* fmask) {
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
    if (buffer.info.compression &&
        (!coverage_log2 || coverage_log2 > 3 || buffer.attrib.num_fragments_log2 != coverage_log2))
        throw std::runtime_error("Unsupported D3D12 CMASK sample/fragment configuration");
    const u32 expanded_code = buffer.info.compression ? CmaskColorWithExplicitFmask(coverage_log2)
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
    Microsoft::WRL::ComPtr<ID3DBlob> root_blob, errors;
    winrt::check_hresult(D3D12SerializeRootSignature(
        &root_description, D3D_ROOT_SIGNATURE_VERSION_1, &root_blob, &errors));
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
    bindings.PrepareImages([&](ImageCache::Image& source, ImageCache::Image& destination) {
        const auto& info = destination.info;
        if (raw_conflict || (source.info.props.is_depth && !source.msaa) || info.props.is_depth ||
            (indirect_address &&
             resources.Aliases(info.guest_address, info.guest_size, indirect_address, 12)))
            return false;
        const auto overlaps = [&](const auto& range) {
            return resources.Aliases(info.guest_address, info.guest_size, range.address,
                                     range.size);
        };
        return std::ranges::count_if(image_ranges, overlaps) == 1 &&
               std::ranges::none_of(cpu_ranges, overlaps) &&
               MigrateResidentImage(source, destination);
    });
    auto access_ranges = bindings.AccessRanges(border_colors);
    if (indirect_address)
        access_ranges.push_back({indirect_address, 12});
    const auto memory_access = acquire_memory ? acquire_memory(access_ranges) : nullptr;
    resources.PrepareViews(bindings.GuestRanges());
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
    if (!source.size.width || !source.size.height || source.size.width > destination.size.width ||
        source.size.height > destination.size.height)
        throw std::runtime_error("D3D12 color resolve region exceeds the destination");
    const u32 common_layers = std::min(source.resources.layers - source_layer,
                                       destination.resources.layers - destination_layer);
    if (layers > common_layers)
        throw std::runtime_error("D3D12 color resolve exceeds the common layer range");
    // Materialize equally sized native ranges even when the guest color views start at
    // different slices or have different allocation sizes. Keep guest indices for FMASK.
    MaintainMemory();
    const auto metadata = fmask ? std::optional{FmaskResolveLayout(*fmask, source)} : std::nullopt;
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
        resident_input = images.FindResolveSource(source, source_layer, resolved_layers,
                                                  destination.resources.levels);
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
    auto& input = resident_input ? *resident_input
                                 : images.GetImage(source, ConvertImageFormat(source.pixel_format),
                                                   D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                                                   source_layer, resolved_layers);
    const u32 first_source_layer = source_layer - input.base_layer;
    auto& output = images.GetImage(destination, ConvertImageFormat(destination.pixel_format),
                                   D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, destination_layer,
                                   resolved_layers);
    if (metadata) {
        if (source_layer > metadata->resources.layers ||
            resolved_layers > metadata->resources.layers - source_layer)
            throw std::runtime_error("D3D12 FMASK resolve layers exceed guest metadata");
    }
    D3D12Resource fmask_upload;
    if (metadata) {
        const u32 width = source.size.width, height = source.size.height;
        const u64 entries = u64(width) * height * resolved_layers;
        if (entries > (64ULL * 1024 * 1024) / sizeof(u32))
            throw std::runtime_error("D3D12 FMASK resolve upload exceeds budget");
        const u32 coverage_samples = source.num_samples;
        const u32 fragment_count = source.num_samples;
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
                if (std::ranges::all_of(slice, [explicit_code](u8 value) {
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
                        else if (code == explicit_code)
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
        const u32 sample_bits = coverage_samples == 8 ? 4 : coverage_samples == 4 ? 2 : 1;
        const auto& mip = metadata->mips_layout[0];
        const u32 metadata_bytes_per_pixel = metadata->num_bits / 8;
        if (metadata_bytes_per_pixel != 1 && metadata_bytes_per_pixel != 4)
            throw std::runtime_error("Unsupported D3D12 FMASK metadata element size");
        std::vector<u32> maps;
        maps.reserve(entries);
        for (u32 layer = 0; layer < resolved_layers; ++layer)
            for (u32 y = 0; y < height; ++y)
                for (u32 x = 0; x < width; ++x) {
                    if (!zero_tiles.empty() && zero_tiles[tile_index(layer, x, y)]) {
                        maps.push_back(0);
                        continue;
                    }
                    const u64 metadata_layer = u64(source_layer) + layer;
                    const u64 pixel = (metadata_layer * mip.height + y) * mip.pitch + x;
                    const u64 offset = pixel * metadata_bytes_per_pixel;
                    if (offset > linear.size() || metadata_bytes_per_pixel > linear.size() - offset)
                        throw std::runtime_error("D3D12 FMASK sample map exceeds guest metadata");
                    u32 raw{};
                    std::memcpy(&raw, linear.data() + offset, metadata_bytes_per_pixel);
                    u32 map{};
                    for (u32 sample = 0; sample < coverage_samples; ++sample) {
                        const u32 fragment =
                            (raw >> (sample * sample_bits)) & ((1u << sample_bits) - 1);
                        if (fragment >= fragment_count)
                            throw std::runtime_error(
                                "D3D12 FMASK resolve found an invalid fragment");
                        map |= fragment << (sample * 4);
                    }
                    maps.push_back(map);
                }
        const u64 bytes = maps.size() * sizeof(u32);
        fmask_upload = transfer_pool->Acquire(bytes, D3D12_HEAP_TYPE_UPLOAD);
        void* mapped{};
        const D3D12_RANGE empty{};
        winrt::check_hresult(fmask_upload->Map(0, &empty, &mapped));
        std::memcpy(mapped, maps.data(), bytes);
        const D3D12_RANGE written{0, SIZE_T(bytes)};
        fmask_upload->Unmap(0, &written);
    }
    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
    BeginGpuTiming();
    RecordingGuard recording{*this};
    auto* fmask_resource = fmask_upload.Get();
    if (fmask_resource)
        input_resources.push_back(std::move(fmask_upload));
    images.Resolve(input, output, commands.Get(), first_source_layer, fmask_resource);
    images.PrepareDownloads(commands.Get());
    EndGpuTiming();
    winrt::check_hresult(commands->Close());
    ProfileSample(runtime_profile, "runtime_submit_wait", 128,
                  [&] { device.Wait(SubmitCommands()); });
    CompleteImages();
    recording.completed = true;
}
} // namespace D3D12
