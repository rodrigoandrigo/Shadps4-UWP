#pragma once

#include <array>
#include <exception>

#include "d3d12_device_context.h"
#include "d3d12_resource_allocator.h"
#include "video_core/amdgpu/regs_vertex.h"
#include "video_core/renderer_d3d12/indirect_batch_policy.h"
#include "video_core/renderer_d3d12/resource_cache.h"
#include "video_core/renderer_d3d12/shader_cache.h"

namespace D3D12 {
class GpuDrawFallback final : public std::exception {};
class GpuCommands {
  public:
    struct Arguments {
        VAddr address{}, count_address{};
        u32 stride{}, count{};
        bool indexed{};
        bool quad_strip{};
        bool quad_strip_windows{};
        u32 custom_restart16{UINT32_MAX};
    };
    static constexpr u32 IndirectQuadStripIndexCount(u32 capacity) {
        // One complete group for each legal starting index, across both parities.
        return capacity >= 4 && capacity - 3 <= 1024 * 1024 ? (capacity - 3) * 4 : 0;
    }
    // Raw UAV loads/stores operate on full DWORDs; only the logical R16
    // interval is exposed to the input assembler or used for argument bounds.
    static constexpr ResourceCache::Range HalfwordIndexWordRange(VAddr address,
                                                                 u32 count) noexcept {
        if (!address || (address & 1u) || !count)
            return {};
        const VAddr base = address & ~u64{3};
        const u64 size = ((address - base) + u64(count) * 2 + 3u) & ~u64{3};
        constexpr u64 max_size = 16 * 1024 * 1024;
        return base && size <= max_size && base <= UINT64_MAX - size
                   ? ResourceCache::Range{base, size}
                   : ResourceCache::Range{};
    }
    static constexpr bool IndexSwapCrossesHalfwords(AmdGpu::IndexSwapMode swap) noexcept {
        return swap == AmdGpu::IndexSwapMode::Swap32 || swap == AmdGpu::IndexSwapMode::SwapWord;
    }
    static constexpr ResourceCache::Range CustomRestart16ReadRange(
        VAddr address, u32 count, AmdGpu::IndexSwapMode swap) noexcept {
        // WORD/DWORD permutations are relative to an aligned anchor. The
        // final logical index may reside in the other half of the last word.
        if (IndexSwapCrossesHalfwords(swap) && (address & 3u))
            return {};
        return HalfwordIndexWordRange(address, count);
    }
    static constexpr ResourceCache::Range IndirectQuadStripReadRange(
        VAddr address, u32 capacity, u32 bytes, AmdGpu::IndexSwapMode swap) noexcept {
        if (!address || !IndirectQuadStripIndexCount(capacity) || (bytes != 2 && bytes != 4) ||
            (address & (bytes - 1)))
            return {};
        const u64 length = u64(capacity) * bytes;
        // No swap and per-halfword byte swap do not move an element across
        // a halfword boundary. DWORD swaps still require whole guest words.
        const bool halfword = bytes == 2 && (swap == AmdGpu::IndexSwapMode::None ||
                                             swap == AmdGpu::IndexSwapMode::Swap16);
        if (halfword)
            return HalfwordIndexWordRange(address, capacity);
        if ((address | length) & 3u)
            return {};
        const VAddr base = address & ~u64{3};
        const u64 size = ((address - base) + length + 3u) & ~u64{3};
        return base && base <= UINT64_MAX - size ? ResourceCache::Range{base, size}
                                                 : ResourceCache::Range{};
    }
    struct Expansion {
        static constexpr u32 QuadStripAdjacency = 15;
        u32 mode{}, input_count{}, output_count{};
        bool provoking_last{};
    };
    void Initialize(D3D12DeviceContext& device, ShaderCache& shaders);
    void Prepare(u32 commands, u32 indices);
    u64 MemoryBytes() const { return allocator.Stats().live_bytes; }
    void TrimMemory() {
        arguments.Reset();
        indices.Reset();
        geometry_vertices.Reset();
        geometry_counter.Reset();
        geometry_arguments.Reset();
        stencil_snapshot.Reset();
        stencil_values.Reset();
        count_snapshot.Reset();
        stencil_capacity = 0;
        geometry_capacity = geometry_argument_capacity = 0;
        argument_capacity = index_capacity = 0;
        count_snapshot_state = D3D12_RESOURCE_STATE_COMMON;
    }
    void ResetDecayableBufferStatesAfterSubmit() noexcept;
    void RecordArguments(ID3D12GraphicsCommandList* list, const Arguments& description,
                         const ResourceCache::View& arguments, const ResourceCache::View& count,
                         u32 first_command, u32 command_count, bool count_is_snapshot);
    void CaptureCount(ID3D12GraphicsCommandList* list, ID3D12Resource* source, u64 source_offset);
    void RecordArguments(ID3D12GraphicsCommandList* list, const Arguments& description,
                         const ResourceCache::View& arguments, const ResourceCache::View& count,
                         u32 group_vertices, u32 index_capacity,
                         const ResourceCache::View* index_input, u32 swap_mode, u32 index_bytes,
                         u32 index_byte_prefix, u32 first_command = 0,
                         u32 command_count = UINT32_MAX, bool count_is_snapshot = false);
    void RecordCustomRestart16(ID3D12GraphicsCommandList* list, const ResourceCache::View& input,
                               u32 count, u32 input_byte_prefix, u32 swap_mode, u32 marker);
    void RecordPackedIndexSwap(ID3D12GraphicsCommandList* list, const ResourceCache::View& input,
                               u32 swap_mode);
    void RecordDispatch(ID3D12GraphicsCommandList* list, const ResourceCache::View& input);
    void ExecuteDispatch(ID3D12GraphicsCommandList* list, ID3D12RootSignature* compute);
    void RecordIndices(ID3D12GraphicsCommandList* list, const Expansion& description,
                       const ResourceCache::View& input, u32 index_bytes, u32 swap,
                       u32 readable_count = UINT32_MAX, u32 read_count = UINT32_MAX);
    void PrepareGeometry(u64 bytes, u32 batches);
    D3D12_STREAM_OUTPUT_BUFFER_VIEW BeginGeometry(ID3D12GraphicsCommandList* list);
    void EndGeometry(ID3D12GraphicsCommandList* list, u32 stride, u32 batches,
                     u32 primitive_vertices = 0);
    void ExecuteGeometry(ID3D12GraphicsCommandList* list, ID3D12RootSignature* graphics, u32 slot,
                         u32 batches, u32 first = 0);
    void ExecuteGeometryPrimitive(ID3D12GraphicsCommandList* list, u32 slot, u32 primitive,
                                  u32 batch);
    void CopyGeometryCounter(ID3D12GraphicsCommandList* list, ID3D12Resource* destination);
    void PrepareStencil(const D3D12_RESOURCE_DESC& description, u64 bytes);
    void BeginStencil(ID3D12GraphicsCommandList* list, ID3D12Resource* source, u32 plane,
                      const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint);
    void EndStencil(ID3D12GraphicsCommandList* list, ID3D12Resource* destination, u32 plane,
                    const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint);
    ID3D12Resource* StencilSnapshot() const { return stencil_snapshot.Get(); }
    ID3D12Resource* StencilValues() const { return stencil_values.Get(); }
    ID3D12Resource* GeometryVertices() const { return geometry_vertices.Get(); }
    ID3D12Resource* Indices() const { return indices.Get(); }
    void Execute(ID3D12GraphicsCommandList* list, ID3D12RootSignature* graphics, bool indexed,
                 u32 count);

  private:
    Microsoft::WRL::ComPtr<ID3D12CommandSignature> geometry_primitive_draw;
    void Transition(ID3D12GraphicsCommandList* list, D3D12Resource& resource,
                    D3D12_RESOURCE_STATES& state, D3D12_RESOURCE_STATES next);
    void BindCustomRestart16(ID3D12GraphicsCommandList* list, const ResourceCache::View& input,
                             u32 count, u32 input_byte_prefix, u32 swap_mode, u32 marker);
    void BindPackedIndexSwap(ID3D12GraphicsCommandList* list, const ResourceCache::View& input,
                             u32 swap_mode);
    void Bind(ID3D12GraphicsCommandList* list, const std::array<u32, 13>& constants,
              const ResourceCache::View& input, const ResourceCache::View& count,
              bool count_is_snapshot = false);
    D3D12DeviceContext* device{};
    D3D12ResourceAllocator allocator;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> signature_root;
    Microsoft::WRL::ComPtr<ID3D12CommandSignature> draw, indexed_draw, dispatch;
    D3D12Resource arguments, indices, geometry_vertices, geometry_counter, geometry_arguments;
    D3D12Resource stencil_snapshot, stencil_values, count_snapshot;
    u64 stencil_capacity{};
    D3D12_RESOURCE_DESC stencil_description{};
    D3D12_RESOURCE_STATES stencil_snapshot_state{D3D12_RESOURCE_STATE_COMMON};
    D3D12_RESOURCE_STATES stencil_values_state{D3D12_RESOURCE_STATE_COMMON};
    D3D12_RESOURCE_STATES count_snapshot_state{D3D12_RESOURCE_STATE_COMMON};
    u64 geometry_capacity{}, geometry_argument_capacity{};
    Microsoft::WRL::ComPtr<ID3D12RootSignature> geometry_signature_root;
    D3D12_RESOURCE_STATES geometry_state{D3D12_RESOURCE_STATE_COMMON};
    D3D12_RESOURCE_STATES geometry_counter_state{D3D12_RESOURCE_STATE_COMMON};
    D3D12_RESOURCE_STATES geometry_argument_state{D3D12_RESOURCE_STATE_COMMON};
    Microsoft::WRL::ComPtr<ID3D12CommandSignature> geometry_draw;
    u64 argument_capacity{}, index_capacity{};
    D3D12_RESOURCE_STATES argument_state{D3D12_RESOURCE_STATE_COMMON};
    D3D12_RESOURCE_STATES index_state{D3D12_RESOURCE_STATE_COMMON};
};
} // namespace D3D12
