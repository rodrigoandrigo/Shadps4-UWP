// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <map>
#include <span>
#include <string_view>
#include <tuple>
#include <vector>
#include <d3d12.h>
#include <dxcapi.h>
#include "common/types.h"
#include "d3d12_device_context.h"
#include "d3d12_pipeline_cache.h"

namespace D3D12 {
struct MsaaFormat {
    DXGI_FORMAT resource, transfer;
    bool integer{};
};
MsaaFormat GetMsaaFormat(DXGI_FORMAT format, bool depth);
bool SupportsColorMsaaTransfer(ID3D12Device* device, DXGI_FORMAT format, DXGI_FORMAT transfer,
                               u32 samples);
bool IsIntegerResolveFormat(DXGI_FORMAT format);
enum class D16AliasEncoding { Unsupported, Unorm16, Uint16, PackedUint32 };
D16AliasEncoding GetD16AliasEncoding(DXGI_FORMAT color_format, u32 samples);
void SetSamplePositions(ID3D12GraphicsCommandList* commands, u32 samples,
                        std::span<const D3D12_SAMPLE_POSITION> positions);

class MsaaTransfer {
  public:
    struct Resources {
        Microsoft::WRL::ComPtr<ID3D12Resource> planes;
        Microsoft::WRL::ComPtr<ID3D12Resource> stencil_planes;
        D3D12_RESOURCE_STATES state{D3D12_RESOURCE_STATE_COMMON};
        D3D12_RESOURCE_STATES stencil_state{D3D12_RESOURCE_STATE_COMMON};
        D3D12DescriptorArena descriptors, targets, depth_targets;
        D3D12DescriptorArena stencil_descriptors;
        D3D12DescriptorArena resolve_descriptors, resolve_targets;
        D3D12DescriptorArena depth_alias_descriptors;
    };
    void Initialize(ID3D12Device* device);
    u64 MemoryBytes() const {
        return pipelines.size() * 65536 + vertex.capacity() + mask_shader.capacity();
    }
    void TrimMemory() { pipelines.clear(); }
    const std::vector<u8>& MaskShader() const { return mask_shader; }
    static void Barrier(Resources& resources, ID3D12GraphicsCommandList* commands,
                        D3D12_RESOURCE_STATES state);
    static void StencilBarrier(Resources& resources, ID3D12GraphicsCommandList* commands,
                               D3D12_RESOURCE_STATES state);
    void Record(ID3D12GraphicsCommandList* commands, ID3D12Resource* image, Resources& resources,
                DXGI_FORMAT format, bool depth, bool upload);
    void RecordStencil(ID3D12GraphicsCommandList* commands, ID3D12Resource* image,
                       Resources& resources, DXGI_FORMAT dsv_format, bool upload);
    void RecordColorMsaaDepthAlias(ID3D12GraphicsCommandList* commands, ID3D12Resource* color,
                                   ID3D12Resource* depth, Resources& resources,
                                   DXGI_FORMAT color_format, bool to_depth,
                                   u32 first_destination_layer, u32 layers);
    void RecordResolve(ID3D12GraphicsCommandList* commands, ID3D12Resource* source,
                       ID3D12Resource* destination, Resources& resources, ID3D12Resource* fmask,
                       DXGI_FORMAT format, u32 width, u32 height, u32 first_source_layer,
                       u32 layers, u32 coverage_samples);
    void RecordSrgbResolve(ID3D12GraphicsCommandList* commands, ID3D12Resource* source,
                           ID3D12Resource* destination, Resources& resources, DXGI_FORMAT format,
                           u32 width, u32 height, u32 first_source_layer, u32 layers);

  private:
    enum class ResolveMode : u8 {
        None,
        Fmask,
        SrgbAverage,
    };
    struct Pipeline {
        Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
        Microsoft::WRL::ComPtr<ID3D12PipelineState> state;
    };
    enum class DepthAlias { None, ColorToDepth, DepthToColor };
    static constexpr u32 AllStencilBits = 8;
    void RecordResolvePass(ID3D12GraphicsCommandList* commands, ID3D12Resource* source,
                           ID3D12Resource* destination, Resources& resources, ID3D12Resource* fmask,
                           DXGI_FORMAT format, u32 width, u32 height, u32 first_source_layer,
                           u32 layers, ResolveMode mode, u32 coverage_samples);
    Pipeline& GetPipeline(DXGI_FORMAT format, u32 samples, bool integer, bool depth, bool upload,
                          bool stencil, DXGI_FORMAT dsv_format,
                          ResolveMode resolve = ResolveMode::None, u32 stencil_bit = AllStencilBits,
                          DepthAlias alias = DepthAlias::None);
    std::vector<u8> Compile(std::string_view source, const wchar_t* target);
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    Microsoft::WRL::ComPtr<IDxcCompiler3> compiler;
    std::vector<u8> vertex, mask_shader;
    std::map<std::tuple<DXGI_FORMAT, u32, bool, bool, bool, bool, DXGI_FORMAT, ResolveMode, u32,
                        DepthAlias>,
             Pipeline>
        pipelines;
};
} // namespace D3D12
