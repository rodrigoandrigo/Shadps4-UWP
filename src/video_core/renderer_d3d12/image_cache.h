#pragma once

#include "video_core/renderer_d3d12/transfer_pool.h"

#include <map>
#include <memory>
#include <optional>
#include <utility>
#include "video_core/amdgpu/resource.h"
#include "video_core/renderer_d3d12/descriptor_limits.h"
#include "video_core/renderer_d3d12/msaa_transfer.h"
#include "video_core/renderer_d3d12/resource_cache.h"
#include "video_core/renderer_d3d12/tiling_runtime.h"
#include "video_core/texture_cache/image_info.h"

namespace D3D12 {
constexpr bool IsImage2D(AmdGpu::ImageType type) {
    return type == AmdGpu::ImageType::Color2D || type == AmdGpu::ImageType::Color2DArray ||
           type == AmdGpu::ImageType::Color2DMsaa || type == AmdGpu::ImageType::Color2DMsaaArray ||
           type == AmdGpu::ImageType::Cube;
}
class ImageCache {
  public:
    void SetAsyncRecording(bool enabled, u32 limit = 64) {
        async_recording = enabled;
        image_limit = limit;
    }
    struct Image {
        VideoCore::ImageInfo info;
        D3D12Resource upload, readback;
        D3D12Resource stencil_upload, stencil_readback;
        Microsoft::WRL::ComPtr<ID3D12Resource> native;
        u64 allocation_bytes{};
        u64 staging_bytes{};
        u64 stencil_staging_bytes{};
        std::unique_ptr<MsaaTransfer::Resources> msaa;
        std::vector<D3D12_SAMPLE_POSITION> sample_positions;
        ID3D12Resource* Native() const { return native.Get(); }
        // Primary plane (or sole plane). Stencil state is tracked separately for planar DSVs.
        D3D12_RESOURCE_STATES state{D3D12_RESOURCE_STATE_COMMON};
        D3D12_RESOURCE_STATES stencil_state{D3D12_RESOURCE_STATE_COMMON};
        std::vector<u8> guest, linear;
        std::vector<u8> stencil_guest, stencil_linear;
        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> footprints;
        bool logic_op{};
        bool packed_a2_snorm_output{};
        u32 logic_mask{};
        bool gpu_tiled{};
        ID3D12Resource* tiled_readback{};
        std::vector<UINT> rows;
        std::vector<UINT64> row_bytes;
        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> stencil_footprints;
        std::vector<UINT> stencil_rows;
        std::vector<UINT64> stencil_row_bytes;
        u64 age{};
        u64 batch{};
        u32 base_layer{}, native_layers{};
        bool cpu_dirty{true};
        bool resident{};
        bool download_requested{};
        bool invalidate_after_download{};
        bool written{};
        bool stencil_written{};
        bool has_stencil{};
        bool has_depth{true};
        bool promoted_depth{};
        DXGI_FORMAT dsv_format{DXGI_FORMAT_UNKNOWN};
    };
    void Initialize(D3D12DeviceContext& device, ResourceCache::Read read,
                    ResourceCache::Write write,
                    std::function<ResourceCache::Identity(VAddr, u64)> canonicalize = {},
                    class ShaderCache* shader_cache = nullptr,
                    std::shared_ptr<TransferPool> transfer_pool = {},
                    const ResourceCache* alias_cache = nullptr);
    struct Watch {
        VAddr address;
        u64 size;
        bool dirty;
    };
    struct Statistics {
        u64 uploads{}, resident_hits{}, downloads{}, cpu_invalidations{};
    };
    void ConfigureResidency(bool enabled, std::function<void(VAddr, u64)> synchronize = {});
    std::vector<Watch> Watches() const;
    bool RequestDownloads(std::span<const ResourceCache::Range> ranges, bool all);
    bool InvalidateCpu(std::span<const ResourceCache::Range> ranges, bool all = false,
                       const Image* preserve = nullptr);
    bool HasDirtyImages() const;
    bool HasPendingWrites(VAddr address, u64 size) const;
    // Each texel must be represented; migration cannot reproduce guest padding.
    // Micro layouts are accepted only for matching image pairs or a planned
    // conversion. All other endpoints must be tightly packed linear images.
    Image* FindDmaImage(VAddr address, u64 size, bool allow_micro, bool clean_target = false);
    std::vector<TilingEntry> PrepareDmaDetile(const Image& image, ID3D12Resource* source,
                                              u64 offset) const;
    void RecordDmaDetile(Image& image, std::span<const TilingEntry> entries,
                         D3D12_GPU_VIRTUAL_ADDRESS source, ID3D12GraphicsCommandList* commands);
    std::vector<TilingEntry> PrepareDmaRetile(const Image& image) const;
    void RecordDmaRetile(Image& image, std::span<const TilingEntry> entries,
                         ID3D12Resource* destination, u64 offset,
                         ID3D12GraphicsCommandList* commands);
    // Returns zero for a direct copy, nullopt when outside the scratch/command budget.
    std::optional<u64> DmaImageScratchSize(const Image& image, u64 buffer_offset) const;
    // The caller transitions the raw buffer. If repacking is required, scratch is
    // a distinct D3D12 default-heap buffer in COPY_DEST with a full native footprint.
    void RecordDmaImageCopy(Image* source, Image* destination, ID3D12Resource* buffer, u64 offset,
                            ID3D12GraphicsCommandList* commands, ID3D12Resource* scratch = nullptr);
    Image* FindResolveSource(const VideoCore::ImageInfo& requested, u32 first_layer, u32 layers,
                             bool partial_destination, bool uses_fmask);
    Image* FindDepthStencilCopySource(const VideoCore::ImageInfo& requested, u32 first_layer,
                                      u32 layers, bool copy_depth, bool copy_stencil);
    const Statistics& ResidencyStatistics() const { return statistics; }
    struct PresentationView {
        Image* image{};
        u32 subresource{};
        bool conflicting_write{};
    };
    PresentationView FindPresentation(const VideoCore::ImageInfo& info);
    u64 MemoryBytes() const;
    void TrimMemory(u64 target, bool writeback);
    void BeginBatch();
    struct ColorMipTarget {
        u32 mip;
        u32 layer;
    };
    std::optional<ColorMipTarget> FindColorMipTarget(const Image& source,
                                                     const VideoCore::ImageInfo& destination,
                                                     u32 destination_base_layer,
                                                     u32 destination_layers,
                                                     bool allow_single_mip_array = false) const;
    struct ResidentColorMip {
        Image* image{};
        u32 mip{};
        u32 first_layer{};
    };
    ResidentColorMip FindResidentColorMip(const VideoCore::ImageInfo& requested,
                                          DXGI_FORMAT view_format, bool array_view, bool writable,
                                          bool require_typed_load,
                                          const std::function<bool(const Image&)>& can_bind);
    using ImageMigration = std::function<bool(Image&, Image&)>;
    Image& GetImage(const VideoCore::ImageInfo& info, DXGI_FORMAT format,
                    D3D12_RESOURCE_FLAGS flags, u32 base_layer = 0, u32 layer_count = 0,
                    bool logic_op = false, u32 logic_mask = 15, bool blending_enabled = false,
                    bool depth_stencil_enabled = false, bool alpha_to_coverage_enabled = false,
                    bool packed_a2_snorm_output = false, const ImageMigration& migrate_image = {});
    void Upload(Image& image, ID3D12GraphicsCommandList* commands, VAddr read_address = 0,
                VAddr stencil_read_address = 0);
    void Barrier(Image& image, ID3D12GraphicsCommandList* commands, D3D12_RESOURCE_STATES state);
    void BarrierDepthStencilPlanes(Image& image, ID3D12GraphicsCommandList* commands,
                                   D3D12_RESOURCE_STATES depth_state,
                                   D3D12_RESOURCE_STATES stencil_state);
    void PrepareDownloads(ID3D12GraphicsCommandList* commands);
    void CommitDownloads();
    void RetireUploads(u64 fence);
    // The caller validates the alias layout, pattern and ownership.
    void RecordColorMsaaDepthAlias(Image& source, Image& destination,
                                   ID3D12GraphicsCommandList* commands, u32 first_destination_layer,
                                   ID3D12Resource* color_intermediate);
    void Resolve(Image& source, Image& destination, ID3D12GraphicsCommandList* commands,
                 u32 first_source_layer, ID3D12Resource* fmask, u32 coverage_samples,
                 Microsoft::WRL::ComPtr<ID3D12Resource>& copy_scratch);
    void CopyDepthStencil(Image& source, Image& destination, ID3D12GraphicsCommandList* commands,
                          bool copy_depth, bool copy_stencil, u32 first_source_layer = 0);
    // Record only. The caller validates compatible layouts and owns the plane states.
    static void RecordDepthStencilCopies(const Image& source, const Image& destination,
                                         ID3D12GraphicsCommandList* commands,
                                         u32 first_source_layer, u32 first_destination_layer,
                                         u32 layers, bool copy_depth, bool copy_stencil);
    const std::vector<u8>& MaskShader() const { return transfers.MaskShader(); }

  private:
      void CopyColorBytes(Image& source, Image& destination, ID3D12GraphicsCommandList* commands,
                          u32 first_source_layer,
                          Microsoft::WRL::ComPtr<ID3D12Resource>& copy_scratch);
      bool async_recording{};
      bool unrestricted_copy_pitch{};
      u32 image_limit{64};
      bool Overlaps(const Image& image, VAddr address, u64 size) const;
      void Synchronize(Image& image);
      bool persistent{};
      Statistics statistics{};
      std::function<void(VAddr, u64)> synchronize;
      const ResourceCache* alias_cache{};
      void ReclaimResolveScratch();
      void EnsureSpace(u64 required, u64 cpu_required = 0, bool inserting = false);
      std::vector<TilingEntry> PrepareDmaTiling(const Image& image, bool retile) const;
      void EnsureStaging(Image& image, bool download);
      void CopyRows(Image& image, void* data, bool upload);
      void UploadStencil(Image& image, ID3D12GraphicsCommandList* commands, VAddr read_address,
                         VAddr stencil_read_address);
      void UploadMsaaStencil(Image& image, ID3D12GraphicsCommandList* commands, VAddr read_address,
                             VAddr stencil_read_address);
      void PrepareStencilDownloads(Image& image, ID3D12GraphicsCommandList* commands);
      void PrepareMsaaStencilDownloads(Image& image, ID3D12GraphicsCommandList* commands);
      void CommitStencilDownloads(Image& image);
      void CommitMsaaStencilDownloads(Image& image);
      D3D12DeviceContext* device{};
      D3D12ResourceAllocator allocator;
      std::vector<u8> upload_scratch;
      std::vector<D3D12Resource> pending_resolve_scratch;
      std::vector<std::pair<u64, D3D12Resource>> retired_resolve_scratch;
      std::shared_ptr<TransferPool> transfer_pool;
      u64 transfer_fence{};
      MsaaTransfer transfers;
      std::unique_ptr<TilingRuntime> tilizer;
      ResourceCache::Read read;
      ResourceCache::Write write;
      std::function<ResourceCache::Identity(VAddr, u64)> canonicalize;
      std::map<std::vector<u64>, std::unique_ptr<Image>> images;
      std::map<std::pair<DXGI_FORMAT, u32>, bool> depth_stencil_support;
      u64 batch{}, age{};
      u64 cpu_bytes{}, native_bytes{};
};
constexpr u32 NarrowSrgbChannels(vk::Format format) {
    if (format == vk::Format::eR8Srgb)
        return 1;
    if (format == vk::Format::eR8G8Srgb)
        return 2;
    return 0;
}
// Values are also used by the shader's COLOR_PACKING specialization.
enum class ColorTransferPacking : u32 { None, AlphaLow1555, Signed1010102, SrgbR, SrgbRg };

constexpr ColorTransferPacking GpuColorTransferPacking(const VideoCore::ImageInfo& info) {
    if (info.num_samples != 1 || info.props.is_depth || info.props.is_block)
        return ColorTransferPacking::None;
    if (info.pixel_format == vk::Format::eR5G5B5A1UnormPack16 && info.num_bits == 16)
        return ColorTransferPacking::AlphaLow1555;
    if ((info.pixel_format == vk::Format::eA2B10G10R10SintPack32) && info.num_bits == 32)
        return ColorTransferPacking::Signed1010102;
    const auto channels = NarrowSrgbChannels(info.pixel_format);
    if (channels && info.num_bits == channels * 8)
        return channels == 1 ? ColorTransferPacking::SrgbR : ColorTransferPacking::SrgbRg;
    return ColorTransferPacking::None;
}

constexpr u32 ColorCarrierBytes(ColorTransferPacking packing) {
    switch (packing) {
    case ColorTransferPacking::AlphaLow1555:
        return 2;
    case ColorTransferPacking::Signed1010102:
        return 16;
    case ColorTransferPacking::SrgbR:
    case ColorTransferPacking::SrgbRg:
        return 4;
    default:
        return 0;
    }
}

bool IsExpandedSrgbFormat(vk::Format format);
constexpr bool IsRgb96(vk::Format format) {
    return format == vk::Format::eR32G32B32Sfloat || format == vk::Format::eR32G32B32Uint ||
           format == vk::Format::eR32G32B32Sint;
}
constexpr u32 Rgb96CarrierAlpha(vk::Format format) {
    return format == vk::Format::eR32G32B32Sfloat ? 0x3f800000u : 1u;
}
constexpr u32 PaddedColorChannels(vk::Format format) {
    return IsRgb96(format) ? 3 : NarrowSrgbChannels(format);
}
// Checks guest color encoding, not layout or the native resource's view permissions.
bool MatchesColorEncoding(const VideoCore::ImageInfo& a, const VideoCore::ImageInfo& b);
bool CanStageColorByteCopy(const VideoCore::ImageInfo& a, const VideoCore::ImageInfo& b);
// Keep the guest's native DXGI mapping for vertex-input element layout.
DXGI_FORMAT ConvertFormat(vk::Format format);
// Texture views can use a different physical representation than the guest layout.
DXGI_FORMAT ConvertImageFormat(vk::Format format);
constexpr bool IsPackedColorStorage(DXGI_FORMAT format) {
    return format == DXGI_FORMAT_R11G11B10_FLOAT || format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP ||
           format == DXGI_FORMAT_R10G10B10A2_UNORM || format == DXGI_FORMAT_R10G10B10A2_UINT;
}
bool SupportsPackedColorStorage(ID3D12Device* device, DXGI_FORMAT format, bool volume,
                                bool requires_load);
} // namespace D3D12
