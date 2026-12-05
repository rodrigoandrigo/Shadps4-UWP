#include "video_core/renderer_d3d12/command_runtime.h"
#include "video_core/renderer_d3d12/image_buffer_alias.h"

#include <bit>

#include "common/logging/log.h"
#include "d3d12_pipeline_cache.h"
#include "shader_recompiler/frontend/fetch_shader.h"
#include "shader_recompiler/frontend/tessellation.h"
#include "video_core/renderdoc.h"
#include "video_core/renderer_d3d12/blend_output_remap_policy.h"
#include "video_core/renderer_d3d12/cmask_address.h"
#include "video_core/renderer_d3d12/depth_bounds.h"
#include "video_core/renderer_d3d12/depth_clamp_policy.h"
#include "video_core/renderer_d3d12/depth_gate.h"
#include "video_core/renderer_d3d12/expanded_raster_bias.h"
#include "video_core/renderer_d3d12/indirect_batch_policy.h"
#include "video_core/renderer_d3d12/logic_op_format.h"
#include "video_core/renderer_d3d12/logic_op_policy.h"
#include "video_core/renderer_d3d12/manual_stencil.h"
#include "video_core/renderer_d3d12/packed_image_capabilities.h"
#include "video_core/renderer_d3d12/primitive_conversion.h"
#include "video_core/renderer_d3d12/primitive_rasterization.h"
#include "video_core/renderer_d3d12/profile.h"
#include "video_core/renderer_d3d12/rasterizer_discard_policy.h"
#include "video_core/renderer_d3d12/render_area_policy.h"
#include "video_core/renderer_d3d12/resource_bindings.h"
#include "video_core/renderer_d3d12/temporal_jitter.h"
#include "video_core/renderer_d3d12/viewport_index_policy.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
#include <stdexcept>
#include <unordered_set>
#include <winrt/base.h>

namespace D3D12 {
namespace {
Profile profile;

D3D12_DEPTH_STENCIL_VIEW_DESC MakeDepthView(const ImageCache::Image& image, DXGI_FORMAT format,
                                            D3D12_DSV_FLAGS flags, u32 layers = 0) {
    D3D12_DEPTH_STENCIL_VIEW_DESC view{};
    view.Format = format;
    view.Flags = flags;
    const u32 view_layers = layers ? std::min(layers, image.native_layers) : image.native_layers;
    if (image.msaa) {
        view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
        view.Texture2DMSArray = {0, view_layers};
    } else {
        view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        view.Texture2DArray = {0, 0, view_layers};
    }
    return view;
}

void RecordDepthStencilClear(ImageCache& images, ImageCache::Image& image, ID3D12Device* device,
                             ID3D12GraphicsCommandList* commands,
                             D3D12_CPU_DESCRIPTOR_HANDLE handle, DXGI_FORMAT format,
                             bool clear_depth, bool clear_stencil, float depth_value,
                             UINT8 stencil_value, const RenderAreaPolicy::Extent& area) {
    if (!clear_depth && !clear_stencil)
        return;
    D3D12_DSV_FLAGS view_flags = D3D12_DSV_FLAG_NONE;
    if (image.has_stencil) {
        if (!clear_depth)
            view_flags |= D3D12_DSV_FLAG_READ_ONLY_DEPTH;
        if (!clear_stencil)
            view_flags |= D3D12_DSV_FLAG_READ_ONLY_STENCIL;
        images.BarrierDepthStencilPlanes(
            image, commands, clear_depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : image.state,
            clear_stencil ? D3D12_RESOURCE_STATE_DEPTH_WRITE : image.stencil_state);
    } else {
        images.Barrier(image, commands, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    }
    const auto view = MakeDepthView(image, format, view_flags, area.layers);
    device->CreateDepthStencilView(image.Native(), &view, handle);
    const auto flags = (clear_depth ? D3D12_CLEAR_FLAG_DEPTH : D3D12_CLEAR_FLAGS(0)) |
                       (clear_stencil ? D3D12_CLEAR_FLAG_STENCIL : D3D12_CLEAR_FLAGS(0));
    const auto rect = RenderAreaPolicy::FullRect(area);
    const D3D12_RECT native_rect{rect.left, rect.top, rect.right, rect.bottom};
    commands->ClearDepthStencilView(handle, flags, depth_value, stencil_value, 1, &native_rect);
}

bool IsPackedRgb16DxgiFormat(DXGI_FORMAT format) {
    return format == DXGI_FORMAT_B5G6R5_UNORM || format == DXGI_FORMAT_B5G5R5A1_UNORM ||
           format == DXGI_FORMAT_B4G4R4A4_UNORM;
}
RenderAreaPolicy::Extent GetRenderArea(const std::array<ImageCache::Image*, 8>& colors,
                                       const ImageCache::Image* depth) {
    RenderAreaPolicy::Extent area{};
    for (const auto* color : colors) {
        if (color) {
            area.Include(color->info.size.width, color->info.size.height, color->native_layers);
        }
    }
    if (depth) {
        area.Include(depth->info.size.width, depth->info.size.height, depth->native_layers);
    }
    return area;
}
D3D12_RECT ToD3D12Rect(RenderAreaPolicy::Rect rect) {
    return {rect.left, rect.top, rect.right, rect.bottom};
}
std::array<D3D12_RECT, AmdGpu::NUM_VIEWPORTS>
ClipScissors(const std::array<D3D12_RECT, AmdGpu::NUM_VIEWPORTS>& scissors, u32 viewport_count,
             const RenderAreaPolicy::Extent& area) {
    auto clipped = scissors;
    const u32 count = std::min(viewport_count, static_cast<u32>(clipped.size()));
    for (u32 viewport = 0; viewport < count; ++viewport) {
        const auto& source = scissors[viewport];
        const auto rect = RenderAreaPolicy::ClipToExtent(
            {source.left, source.top, source.right, source.bottom}, area);
        clipped[viewport] = ToD3D12Rect(rect);
    }
    return clipped;
}
bool HasExclusiveAttachmentRanges(const ResourceCache& resources, const ImageCache::Image& image,
                                  std::span<const ResourceCache::Range> image_ranges,
                                  std::span<const ResourceCache::Range> cpu_ranges,
                                  std::span<const ResourceCache::Range> gpu_ranges = {}) {
    const auto exclusive = [&](VAddr address, u64 size) {
        const auto overlaps = [&](const auto& range) {
            return resources.Aliases(address, size, range.address, range.size);
        };
        return std::ranges::count_if(image_ranges, overlaps) == 1 &&
               std::ranges::none_of(cpu_ranges, overlaps) &&
               std::ranges::none_of(gpu_ranges, overlaps);
    };
    return exclusive(image.info.guest_address, image.info.guest_size) &&
           (!image.has_stencil || exclusive(image.info.stencil_addr, image.info.stencil_size));
}

constexpr char StencilShader[] = R"(
RWByteAddressBuffer Values : register(u0,space101);
cbuffer StencilConfig : register(b0,space101) { uint pitch, operation, refs, write_mask; };
uint Apply(uint old) {
    uint operand = refs >> 8;
    switch (operation) {
    case 0: return old;
    case 1: return 0;
    case 2: return 255;
    case 3: return refs & 255;
    case 4: return operand;
    case 5: return min(old + operand,255u);
    case 6: return old > operand ? old - operand : 0;
    case 7: return ~old;
    case 8: return old + operand;
    case 9: return old - operand;
    case 10: return old & operand;
    case 11: return old | operand;
    case 12: return old ^ operand;
    case 13: return ~(old & operand);
    case 14: return ~(old | operand);
    default: return ~(old ^ operand);
    }
}
[earlydepthstencil]
void main(float4 position : SV_Position) {
    uint offset = uint(position.y) * pitch + uint(position.x);
    uint address = offset & ~3u, shift = (offset & 3u) * 8u;
    uint expected, observed;
    Values.InterlockedOr(address,0,expected);
    for (;;) {
        uint old = (expected >> shift) & 255u;
        uint value = (old & ~write_mask) | (Apply(old) & write_mask);
        uint desired = (expected & ~(255u << shift)) | (value << shift);
        Values.InterlockedCompareExchange(address,expected,desired,observed);
        if (observed == expected) break;
        expected = observed;
    }
}
)";
template <typename T, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE Type> struct alignas(void*) PipelinePart {
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type{Type};
    T value;
    PipelinePart(const T& data) : value{data} {}
};
HRESULT CreateGraphicsPipeline(ID3D12Device* device, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc,
                               bool depth_bounds, ID3D12PipelineState** state) {
    if (!depth_bounds)
        return device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(state));
    Microsoft::WRL::ComPtr<ID3D12Device2> extended;
    const HRESULT result = device->QueryInterface(IID_PPV_ARGS(&extended));
    if (FAILED(result))
        return result;
    const auto& original = desc.DepthStencilState;
    const D3D12_DEPTH_STENCIL_DESC1 depth{
        original.DepthEnable,   original.DepthWriteMask,  original.DepthFunc,
        original.StencilEnable, original.StencilReadMask, original.StencilWriteMask,
        original.FrontFace,     original.BackFace,        TRUE};
    D3D12_RT_FORMAT_ARRAY formats{};
    formats.NumRenderTargets = desc.NumRenderTargets;
    std::copy_n(desc.RTVFormats, 8, formats.RTFormats);
    struct {
        PipelinePart<ID3D12RootSignature*, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE> root;
        PipelinePart<D3D12_SHADER_BYTECODE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS> vs;
        PipelinePart<D3D12_SHADER_BYTECODE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS> ps;
        PipelinePart<D3D12_SHADER_BYTECODE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS> ds;
        PipelinePart<D3D12_SHADER_BYTECODE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS> hs;
        PipelinePart<D3D12_SHADER_BYTECODE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS> gs;
        PipelinePart<D3D12_STREAM_OUTPUT_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT>
            so;
        PipelinePart<D3D12_BLEND_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND> blend;
        PipelinePart<UINT, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK> mask;
        PipelinePart<D3D12_RASTERIZER_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER> raster;
        PipelinePart<D3D12_DEPTH_STENCIL_DESC1, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1>
            depth;
        PipelinePart<D3D12_INPUT_LAYOUT_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT>
            inputs;
        PipelinePart<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
                     D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE>
            cut;
        PipelinePart<D3D12_PRIMITIVE_TOPOLOGY_TYPE,
                     D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY>
            topology;
        PipelinePart<D3D12_RT_FORMAT_ARRAY,
                     D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS>
            formats;
        PipelinePart<DXGI_FORMAT, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT> dsv;
        PipelinePart<DXGI_SAMPLE_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC> samples;
        PipelinePart<UINT, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK> node;
        PipelinePart<D3D12_CACHED_PIPELINE_STATE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO>
            cache;
        PipelinePart<D3D12_PIPELINE_STATE_FLAGS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS> flags;
    } stream{desc.pRootSignature,
             desc.VS,
             desc.PS,
             desc.DS,
             desc.HS,
             desc.GS,
             desc.StreamOutput,
             desc.BlendState,
             desc.SampleMask,
             desc.RasterizerState,
             depth,
             desc.InputLayout,
             desc.IBStripCutValue,
             desc.PrimitiveTopologyType,
             formats,
             desc.DSVFormat,
             desc.SampleDesc,
             desc.NodeMask,
             desc.CachedPSO,
             desc.Flags};
    const D3D12_PIPELINE_STATE_STREAM_DESC description{sizeof(stream), &stream};
    return extended->CreatePipelineState(&description, IID_PPV_ARGS(state));
}
std::vector<u8> PipelineKey(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc, ID3DBlob* root,
                            bool depth_bounds = false) {
    std::vector<u8> key{2, u8(depth_bounds)};
    const auto integer = [&](u64 value) {
        for (u32 i = 0; i < 8; ++i)
            key.push_back(static_cast<u8>(value >> (i * 8)));
    };
    const auto bytes = [&](const void* data, size_t size) {
        integer(size);
        if (!size)
            return;
        const auto* begin = static_cast<const u8*>(data);
        key.insert(key.end(), begin, begin + size);
    };
    const auto real = [&](float value) { integer(std::bit_cast<u32>(value)); };
    bytes(root->GetBufferPointer(), root->GetBufferSize());
    bytes(desc.VS.pShaderBytecode, desc.VS.BytecodeLength);
    bytes(desc.PS.pShaderBytecode, desc.PS.BytecodeLength);
    bytes(desc.GS.pShaderBytecode, desc.GS.BytecodeLength);
    bytes(desc.HS.pShaderBytecode, desc.HS.BytecodeLength);
    bytes(desc.DS.pShaderBytecode, desc.DS.BytecodeLength);
    integer(desc.BlendState.AlphaToCoverageEnable);
    integer(desc.BlendState.IndependentBlendEnable);
    for (const auto& blend : desc.BlendState.RenderTarget) {
        integer(blend.BlendEnable);
        integer(blend.LogicOpEnable);
        integer(blend.SrcBlend);
        integer(blend.DestBlend);
        integer(blend.BlendOp);
        integer(blend.SrcBlendAlpha);
        integer(blend.DestBlendAlpha);
        integer(blend.BlendOpAlpha);
        integer(blend.LogicOp);
        integer(blend.RenderTargetWriteMask);
    }
    const auto& raster = desc.RasterizerState;
    integer(raster.FillMode);
    integer(raster.CullMode);
    integer(raster.FrontCounterClockwise);
    integer(raster.DepthBias);
    real(raster.DepthBiasClamp);
    real(raster.SlopeScaledDepthBias);
    integer(raster.DepthClipEnable);
    integer(raster.MultisampleEnable);
    integer(raster.AntialiasedLineEnable);
    integer(raster.ForcedSampleCount);
    integer(raster.ConservativeRaster);
    const auto& depth = desc.DepthStencilState;
    integer(depth.DepthEnable);
    integer(depth.DepthWriteMask);
    integer(depth.DepthFunc);
    integer(depth.StencilEnable);
    integer(depth.StencilReadMask);
    integer(depth.StencilWriteMask);
    for (const auto& face : {depth.FrontFace, depth.BackFace}) {
        integer(face.StencilFailOp);
        integer(face.StencilDepthFailOp);
        integer(face.StencilPassOp);
        integer(face.StencilFunc);
    }
    integer(desc.StreamOutput.NumEntries);
    for (u32 i = 0; i < desc.StreamOutput.NumEntries; ++i) {
        const auto& entry = desc.StreamOutput.pSODeclaration[i];
        integer(entry.Stream);
        bytes(entry.SemanticName, entry.SemanticName ? std::strlen(entry.SemanticName) : 0);
        integer(entry.SemanticIndex);
        integer(entry.StartComponent);
        integer(entry.ComponentCount);
        integer(entry.OutputSlot);
    }
    integer(desc.StreamOutput.NumStrides);
    for (u32 i = 0; i < desc.StreamOutput.NumStrides; ++i)
        integer(desc.StreamOutput.pBufferStrides[i]);
    integer(desc.StreamOutput.RasterizedStream);
    integer(desc.InputLayout.NumElements);
    for (u32 i = 0; i < desc.InputLayout.NumElements; ++i) {
        const auto& element = desc.InputLayout.pInputElementDescs[i];
        bytes(element.SemanticName, std::strlen(element.SemanticName));
        integer(element.SemanticIndex);
        integer(element.Format);
        integer(element.InputSlot);
        integer(element.AlignedByteOffset);
        integer(element.InputSlotClass);
        integer(element.InstanceDataStepRate);
    }
    integer(desc.SampleMask);
    integer(desc.IBStripCutValue);
    integer(desc.PrimitiveTopologyType);
    integer(desc.NumRenderTargets);
    for (const auto format : desc.RTVFormats)
        integer(format);
    integer(desc.DSVFormat);
    integer(desc.SampleDesc.Count);
    integer(desc.SampleDesc.Quality);
    integer(desc.NodeMask);
    integer(desc.Flags);
    return key;
}
} // namespace
u64 CommandRuntime::GsInvocations(D3D_PRIMITIVE_TOPOLOGY topology, u64 count) {
    if (!count)
        return 0;
    switch (topology) {
    case D3D_PRIMITIVE_TOPOLOGY_POINTLIST:
        return count;
    case D3D_PRIMITIVE_TOPOLOGY_LINELIST:
        return count / 2;
    case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
        return count - 1;
    case D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ:
        return count / 4;
    case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:
        return count > 3 ? count - 3 : 0;
    case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST:
        return count / 3;
    case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
        return count > 2 ? count - 2 : 0;
    case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ:
        return count / 6;
    case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ:
        return count >= 6 ? (count - 4) / 2 : 0;
    default:
        throw std::runtime_error("Unsupported D3D12 topology for geometry invocation count");
    }
}
void CommandRuntime::Draw(const DrawRequest& request) {
    if (request.count && request.instances) {
        const bool depth_observable = RasterizerLogic::DepthTestCanObserveFragmentDepth(
            request.depth.DepthEnable != FALSE && request.depth_image.has_value(),
            request.depth.DepthFunc == D3D12_COMPARISON_FUNC_ALWAYS,
            request.depth.DepthFunc == D3D12_COMPARISON_FUNC_NEVER,
            request.depth.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ZERO);
        const bool depth_clip_enabled = request.rasterizer.DepthClipEnable != FALSE;
        const bool depth_bias_enabled = request.rasterizer.DepthBias != 0 ||
                                        request.rasterizer.DepthBiasClamp != 0.0f ||
                                        request.rasterizer.SlopeScaledDepthBias != 0.0f;
        bool fragment_writes_depth{};
        if (!request.rasterizer_discard && !request.guest_depth_clamp_enabled && depth_observable &&
            depth_clip_enabled && !depth_bias_enabled && !request.fragment.code.empty()) {
            const auto fragment = shaders.Translate(request.fragment, request.fragment_runtime);
            fragment_writes_depth = fragment->shader.info.stores.Get(Shader::IR::Attribute::Depth);
        }
        if (RasterizerLogic::RequiresDepthClampFailClosedGuard(
                request.guest_depth_clamp_enabled, depth_clip_enabled, depth_observable,
                fragment_writes_depth, depth_bias_enabled, request.rasterizer_discard))
            throw std::runtime_error(
                "Guest disables depth clamp for a D3D12 draw whose depth test can observe "
                "out-of-range fragment depth; D3D12 cannot disable Output Merger depth clamping");
    }
    ProfileSample(profile, "runtime_draw", 128, [&] { DrawImpl(request); });
}
void CommandRuntime::DrawDepthGated(const DrawRequest& request) {
    std::scoped_lock lock{mutex};
    if (!request.count || !request.instances)
        return;
    if (request.point_fill || request.point_expand || request.line_expand ||
        std::ranges::any_of(request.faces,
                            [](const auto& face) { return face.point_fill || face.line_expand; }))
        throw std::runtime_error("Depth-result color gating requires unexpanded rasterization");
    const auto writes_memory = [](const Shader::Info& info) {
        return info.uses_dma || info.has_storage_images ||
               std::ranges::any_of(info.buffers,
                                   [](const auto& buffer) { return buffer.is_written; }) ||
               std::ranges::any_of(info.images, [](const auto& image) {
                   return image.is_written || image.is_atomic;
               });
    };
    const auto fragment = request.fragment.code.empty()
                              ? nullptr
                              : shaders.Translate(request.fragment, request.fragment_runtime);
    const Shader::Info* const info = fragment ? &fragment->shader.info : nullptr;
    const bool exports_depth = info && info->stores.Get(Shader::IR::Attribute::Depth);
    const bool fragment_memory_side_effects = info && writes_memory(*info);
    bool depth_stencil_feedback = false;
    if (info && request.depth_image) {
        for (const auto& range : GetShaderResourceRanges(*info)) {
            const auto aliases = [&](VAddr address, u64 size) {
                return resources.Aliases(address, size, range.address, range.size);
            };
            if (aliases(request.depth_image->guest_address, request.depth_image->guest_size) ||
                aliases(request.depth_image->stencil_addr, request.depth_image->stencil_size) ||
                aliases(request.depth_read_address, request.depth_image->guest_size) ||
                aliases(request.stencil_read_address, request.depth_image->stencil_size)) {
                depth_stencil_feedback = true;
                break;
            }
        }
    }
    const bool coverage_output =
        info && (info->has_discard || info->stores.Get(Shader::IR::Attribute::SampleMask) ||
                 info->stores.Get(Shader::IR::Attribute::StencilRef));
    const bool invocation_sensitive =
        info && (info->uses_shader_clock || info->uses_lane_id || info->uses_group_quad ||
                 info->uses_group_shuffle || info->uses_group_ballot ||
                 info->loads.Get(Shader::IR::Attribute::IsHelperInvocation));
    const DepthGate::ReplayFeatures replay_features{
        .exports_depth = exports_depth,
        .writes_guest_memory = fragment_memory_side_effects,
        .depth_stencil_feedback = depth_stencil_feedback,
        .has_discard = info && info->has_discard,
        .writes_sample_mask = info && info->stores.Get(Shader::IR::Attribute::SampleMask),
        .writes_stencil_ref = info && info->stores.Get(Shader::IR::Attribute::StencilRef),
        .multisampled = info && request.samples != 1,
        .alpha_to_coverage = info && request.alpha_to_coverage,
        .sample_shading = info && (request.sample_shading || request.sample_iterations > 1),
        .invocation_sensitive = invocation_sensitive,
    };
    if (!DepthGate::CanReplayFragment(replay_features)) {
        if (exports_depth)
            throw std::runtime_error(
                "Depth-result gating cannot replay a pixel shader that exports guest depth");
        if (fragment_memory_side_effects)
            throw std::runtime_error(
                "Depth-result gating cannot preserve guest fragment storage side-effect order");
        if (depth_stencil_feedback)
            throw std::runtime_error(
                "Depth-result gating cannot preserve guest depth/stencil feedback order");
        if (coverage_output)
            throw std::runtime_error(
                "Depth-result gating cannot capture fragment discard/coverage/stencil outputs");
        if (replay_features.multisampled || replay_features.alpha_to_coverage ||
            replay_features.sample_shading)
            throw std::runtime_error(
                "Depth-result gating requires single-sample fragment semantics");
        throw std::runtime_error(
            "Depth-result gating cannot preserve invocation-sensitive fragment semantics");
    }
    const auto inverse = [](D3D12_COMPARISON_FUNC value) {
        if (value < D3D12_COMPARISON_FUNC_NEVER || value > D3D12_COMPARISON_FUNC_ALWAYS)
            throw std::runtime_error("Invalid guest comparison function");
        return D3D12_COMPARISON_FUNC(9 - u32(value));
    };
    const auto keep_stencil = [](D3D12_DEPTH_STENCILOP_DESC& face) {
        face.StencilFailOp = face.StencilDepthFailOp = face.StencilPassOp = D3D12_STENCIL_OP_KEEP;
    };
    auto replay = request;
    replay.depth_gated = false;
    replay.faces.clear();
    auto original = request.faces;
    if (original.empty())
        original.push_back(
            {request.rasterizer, request.depth, request.stencil_ref, false, false, true});
    for (u32 target = 0; target < 8; ++target) {
        if (!request.blend.IndependentBlendEnable)
            replay.blend.RenderTarget[target] = request.blend.RenderTarget[0];
        replay.blend.RenderTarget[target].RenderTargetWriteMask |= request.depth_fail_masks[target];
    }
    replay.blend.IndependentBlendEnable = TRUE;
    for (auto face : original) {
        if (!face.color_masks) {
            std::array<u8, 8> masks{};
            for (u32 target = 0; target < 8; ++target)
                masks[target] =
                    request.blend.RenderTarget[request.blend.IndependentBlendEnable ? target : 0]
                        .RenderTargetWriteMask;
            face.color_masks = masks;
        }
        auto fail = face;
        fail.stencil.reset();
        fail.count_occlusion = false;
        fail.depth.DepthFunc = inverse(face.depth.DepthFunc);
        fail.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        keep_stencil(fail.depth.FrontFace);
        keep_stencil(fail.depth.BackFace);
        fail.color_masks = request.depth_fail_masks;
        replay.faces.push_back(fail);
        replay.faces.push_back(face);
    }
    const bool has_logic_op = std::ranges::any_of(replay.color_slots, [&](u32 slot) {
        return slot < 8 && replay.blend.RenderTarget[slot].LogicOpEnable != FALSE;
    });
    if (has_logic_op) {
        for (const auto& face : replay.faces) {
            if (!face.color_masks)
                throw std::runtime_error("F13 logic-op replay is missing its outcome color mask");
            std::array<LogicOpPolicy::PackedMaskTarget, 8> targets{};
            for (u32 bound = 0; bound < replay.colors.size(); ++bound) {
                const u32 slot = replay.color_slots[bound];
                if (slot >= 8 || !replay.blend.RenderTarget[slot].LogicOpEnable)
                    throw std::runtime_error(
                        "D3D12 logic operation must be shared by all F13 color targets");
                const auto format =
                    GetLogicOpFormat(ConvertFormat(replay.colors[bound].pixel_format),
                                     GetLogicOpPackedFormat(replay.colors[bound].pixel_format));
                u8 components{};
                for (u32 component = 0; component < 4; ++component)
                    if (format.bits[component])
                        components |= u8(1u << component);
                targets[slot] = {true, components,
                                 u8(replay.blend.RenderTarget[slot].RenderTargetWriteMask),
                                 (*face.color_masks)[slot]};
            }
            u8 shared_mask{};
            if (!LogicOpPolicy::SharedPackedWriteMask(targets, shared_mask))
                throw std::runtime_error(
                    "Ordered logic operations require matching packed target masks");
        }
    }
    DrawImpl(replay);
}
void CommandRuntime::DrawClearOnly(const DrawRequest& request) {
    if (request.count || request.instances || !request.clear_only ||
        !std::has_single_bit(request.samples) || request.samples > 16 ||
        request.colors.size() > 8 || request.color_slots.size() != request.colors.size() ||
        request.color_base_slice.size() != request.colors.size() ||
        (!request.color_clear_buffers.empty() &&
         request.color_clear_buffers.size() != request.colors.size()) ||
        ((request.clear_depth || request.clear_stencil) && !request.depth_image))
        throw std::runtime_error("Invalid D3D12 clear-only request");
    for (u32 bound = 0; bound < request.colors.size(); ++bound) {
        if (request.colors[bound].num_samples != request.samples || request.color_slots[bound] >= 8)
            throw std::runtime_error("Invalid D3D12 clear-only color attachment");
        const auto& info = request.colors[bound];
        if (info.pixel_format == vk::Format::eA2B10G10R10SintPack32 && request.samples > 1) {
            const PackedImageCapabilities::A2SintRenderTargetUse usage{
                .format_is_a2_sint = true,
                .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                .samples = request.samples,
                .depth_enabled =
                    bool(request.depth_image) || request.clear_depth || request.clear_stencil,
                .alpha_to_coverage_enabled = request.alpha_to_coverage,
            };
            if (!PackedImageCapabilities::CanUseA2SintRenderTarget(usage))
                throw std::runtime_error(
                    "D3D12 A2 SINT multisample clears require a standalone 2D color target "
                    "without depth/stencil or alpha-to-coverage");
        }
    }
    if (request.depth_image && request.depth_image->num_samples != request.samples)
        throw std::runtime_error("D3D12 clear-only depth sample counts do not match");

    resources.BeginBatch();
    BeginImages();
    std::vector<ResourceCache::Range> access_ranges;
    std::vector<ResourceCache::Range> cpu_ranges;
    for (const auto& color : request.colors)
        access_ranges.push_back({color.guest_address, color.guest_size});
    for (u32 i = 0; i < request.color_clear_buffers.size(); ++i) {
        const auto& buffer = request.color_clear_buffers[i];
        if (!buffer.info.fast_clear || !buffer.cmask_base_address)
            continue;
        const u64 cmask_size = CmaskBytes(buffer);
        access_ranges.push_back({buffer.CmaskAddress(), cmask_size});
        cpu_ranges.push_back({request.colors[i].guest_address, request.colors[i].guest_size});
    }
    if (request.depth_image) {
        const auto& depth = *request.depth_image;
        access_ranges.push_back({depth.guest_address, depth.guest_size});
        access_ranges.push_back({depth.stencil_addr, depth.stencil_size});
        access_ranges.push_back({request.depth_read_address, depth.guest_size});
        access_ranges.push_back({request.stencil_read_address, depth.stencil_size});
        if ((request.depth_read_address && request.depth_read_address != depth.guest_address) ||
            (request.stencil_read_address && request.stencil_read_address != depth.stencil_addr)) {
            cpu_ranges.push_back({depth.guest_address, depth.guest_size});
            cpu_ranges.push_back({depth.stencil_addr, depth.stencil_size});
            cpu_ranges.push_back({request.depth_read_address, depth.guest_size});
            cpu_ranges.push_back({request.stencil_read_address, depth.stencil_size});
        }
    }
    SynchronizeImages(cpu_ranges, true);
    std::vector<ResourceCache::Range> image_ranges;
    image_ranges.reserve(request.colors.size() + (request.depth_image ? 2 : 0));
    for (const auto& color : request.colors)
        image_ranges.push_back({color.guest_address, color.guest_size});
    if (request.depth_image) {
        image_ranges.push_back(
            {request.depth_image->guest_address, request.depth_image->guest_size});
        image_ranges.push_back(
            {request.depth_image->stencil_addr, request.depth_image->stencil_size});
    }
    for (const auto& buffer : request.color_clear_buffers)
        if (buffer.info.fast_clear && buffer.cmask_base_address)
            image_ranges.push_back({buffer.CmaskAddress(), CmaskBytes(buffer)});
    const bool raw_image_overlap =
        images.HasDirtyImages() && std::ranges::any_of(image_ranges, [&](const auto& range) {
            return resources.HasPendingWrites(range.address, range.size);
        });
    SynchronizeBuffers(image_ranges, true);
    const ImageCache::ImageMigration migrate_clear_attachment =
        [&](ImageCache::Image& source, ImageCache::Image& destination) {
            return source.info.props.is_depth == destination.info.props.is_depth &&
                   !raw_image_overlap &&
                   HasExclusiveAttachmentRanges(resources, destination, image_ranges, cpu_ranges) &&
                   MigrateResidentImage(source, destination);
        };

    std::array<ImageCache::Image*, 8> colors{};
    for (u32 bound = 0; bound < request.colors.size(); ++bound) {
        const auto& info = request.colors[bound];
        const u32 slot = request.color_slots[bound];
        colors[slot] = &images.GetImage(info, ConvertImageFormat(info.pixel_format),
                                        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                                        request.color_base_slice[bound], 0, false, 15, false, false,
                                        false, false, migrate_clear_attachment);
    }
    ImageCache::Image* depth{};
    if (request.depth_image) {
        depth = &images.GetImage(
            *request.depth_image, ConvertImageFormat(request.depth_image->pixel_format),
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, request.depth_base_layer, 0, false, 15, false,
            false, false, false, migrate_clear_attachment);
        if ((request.clear_stencil && !depth->has_stencil) ||
            (request.clear_depth && !depth->has_depth))
            throw std::runtime_error("D3D12 clear-only operation requires a missing depth plane");
    }
    const auto render_area = GetRenderArea(colors, depth);
    const auto synchronize_sample_positions = [&](ImageCache::Image* image) {
        if (!image || !image->msaa)
            return;
        const auto& previous = image->sample_positions;
        const auto& next = request.sample_positions;
        if (previous.size() == next.size() &&
            (previous.empty() || std::memcmp(previous.data(), next.data(),
                                             previous.size() * sizeof(D3D12_SAMPLE_POSITION)) == 0))
            return;
        const std::array<ResourceCache::Range, 2> ranges{
            {{image->info.guest_address, image->info.guest_size},
             {image->info.stencil_addr, image->info.stencil_size}}};
        SynchronizeImages(ranges, true);
    };
    for (auto* color : colors)
        synchronize_sample_positions(color);
    synchronize_sample_positions(depth);
    const auto memory_access = acquire_memory ? acquire_memory(access_ranges) : nullptr;
    for (u32 i = 0; i < request.color_clear_buffers.size(); ++i)
        MaterializeColorClearImpl(request.color_clear_buffers[i], request.colors[i]);

    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
    buffer_commands_open = true;
    struct BufferScope {
        bool& open;
        ~BufferScope() { open = false; }
    } buffer_scope{buffer_commands_open};
    RecordingGuard recording{*this};
    for (auto* color : colors) {
        if (!color)
            continue;
        color->sample_positions = request.sample_positions;
        images.Upload(*color, commands.Get());
        images.Barrier(*color, commands.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    if (depth) {
        depth->sample_positions = request.sample_positions;
        images.Upload(*depth, commands.Get(), request.depth_read_address,
                      request.stencil_read_address);
        const bool clear_depth = request.clear_depth && depth->has_depth;
        const bool clear_stencil = request.clear_stencil && depth->has_stencil;
        const auto format =
            depth->has_stencil ? depth->dsv_format : ConvertImageFormat(depth->info.pixel_format);
        RecordDepthStencilClear(images, *depth, device.Device(), commands.Get(),
                                depth_descriptors.Cpu(2), format, clear_depth, clear_stencil,
                                request.depth_clear, static_cast<UINT8>(request.stencil_clear),
                                render_area);
        depth->written |= clear_depth;
        depth->stencil_written |= clear_stencil;
    }
    if (VideoCore::IsPresentationTraceActive()) {
        nlohmann::json event{
            {"kind", "native_attachment_clear"},  {"context_order", context_order},
            {"depth_clear", request.clear_depth}, {"stencil_clear", request.clear_stencil},
            {"depth_value", request.depth_clear}, {"stencil_value", request.stencil_clear}};
        for (const auto& color : request.colors)
            event["targets"].push_back(
                {{"address", color.guest_address}, {"bytes", color.guest_size}});
        if (request.depth_image)
            event["depth_address"] = request.depth_image->guest_address;
        VideoCore::RecordPresentationEvent(event.dump());
    }
    images.PrepareDownloads(commands.Get());
    winrt::check_hresult(commands->Close());
    FinishRecording(memory_access, nullptr, {}, nullptr, bool(memory_access));
    recording.completed = true;
}
void CommandRuntime::DrawImpl(const DrawRequest& request) {
    std::optional<ProfileScope> timing;
    const auto phase = [&](const char* name) {
        timing.reset();
        if (profile.enabled)
            timing.emplace(profile, name, 128);
    };
    phase("runtime_preflight");
    const bool draw_enabled = request.count && request.instances;
    const bool has_color_clear =
        std::ranges::any_of(request.color_clear_buffers, [](const auto& color) {
            return color.info.fast_clear && color.cmask_base_address;
        });
    const bool has_attachment_clear =
        request.clear_depth || request.clear_stencil || has_color_clear;
    bool depth_bounds_supported{};
    if (draw_enabled && request.depth_bounds) {
        if (!std::isfinite(request.bounds_min) || !std::isfinite(request.bounds_max))
            throw std::runtime_error("Guest depth bounds require finite endpoints");
        D3D12_FEATURE_DATA_D3D12_OPTIONS2 options{};
        depth_bounds_supported = !FAILED(device.Device()->CheckFeatureSupport(
                                     D3D12_FEATURE_D3D12_OPTIONS2, &options, sizeof(options))) &&
                                 options.DepthBoundsTestSupported;
        if (!depth_bounds_supported)
            throw std::runtime_error("Guest depth bounds requires native stored-depth testing");
    }
    const bool native_depth_stencil_path =
        request.depth_image && request.depth_image->props.is_depth &&
        IsImage2D(request.depth_image->type) && !request.depth_image->props.is_volume &&
        request.depth_image->num_samples == request.samples &&
        (!request.depth_bounds || depth_bounds_supported) && !request.depth_gated &&
        request.faces.empty();
    if (draw_enabled) {
        if (request.colors.size() > 8 || request.color_slots.size() != request.colors.size())
            throw std::runtime_error("Invalid D3D12 color targets before logic-op preflight");
        std::optional<D3D12_LOGIC_OP> operation;
        bool has_logic_op{};
        bool has_non_logic_target{};
        for (const auto slot : request.color_slots) {
            if (slot >= 8)
                throw std::runtime_error("Invalid logic operation target slot");
            const auto blend_slot = PackedImageCapabilities::EffectiveColorTargetSlot(
                request.blend.IndependentBlendEnable != FALSE, slot);
            const auto& target = request.blend.RenderTarget[blend_slot];
            if (!target.LogicOpEnable) {
                has_non_logic_target = true;
                continue;
            }
            has_logic_op = true;
            if (target.BlendEnable)
                throw std::runtime_error(
                    "D3D12 logic operations cannot enable blending on the same target");
            if (operation && *operation != target.LogicOp)
                throw std::runtime_error(
                    "Guest logic operation must be shared by all color targets");
            operation = target.LogicOp;
        }
        if (has_logic_op) {
            if (has_non_logic_target)
                throw std::runtime_error(
                    "D3D12 logic operations cannot mix logic-op and non-logic MRT targets");
            if (!LogicOpPolicy::CanUseNativeLogicOps(output_merger_logic_op_supported,
                                                     uint4_render_target_supported))
                throw std::runtime_error("D3D12 logic ops require OutputMergerLogicOp and "
                                         "R32G32B32A32_UINT RTV support");
        }
    }
    if (draw_enabled) {
        const bool has_a2_snorm_output = [&] {
            for (u32 bound = 0; bound < request.colors.size(); ++bound) {
                const u32 slot = request.color_slots[bound];
                if (slot >= 8)
                    throw std::runtime_error("Invalid D3D12 A2 SNORM MRT target slot");
                const u32 blend_slot = PackedImageCapabilities::EffectiveColorTargetSlot(
                    request.blend.IndependentBlendEnable != FALSE, slot);
                if (request.colors[bound].pixel_format == vk::Format::eA2B10G10R10SnormPack32 &&
                    !request.blend.RenderTarget[blend_slot].LogicOpEnable)
                    return true;
            }
            return false;
        }();
        if (has_a2_snorm_output) {
            u32 active_slots{};
            u32 packed_slots{};
            bool packed_targets_valid = true;
            bool all_targets_sample_count_matches = true;
            bool all_targets_disable_blend = true;
            bool all_targets_disable_logic_op = true;
            bool no_target_aliases = true;
            const bool depth_enabled = bool(request.depth_image) || request.depth.DepthEnable ||
                                       request.depth.StencilEnable || request.depth_bounds ||
                                       request.clear_depth || request.clear_stencil ||
                                       request.dsv_flags != D3D12_DSV_FLAG_NONE;
            for (u32 bound = 0; bound < request.colors.size(); ++bound) {
                const auto& info = request.colors[bound];
                const u32 slot = request.color_slots[bound];
                const u32 blend_slot = PackedImageCapabilities::EffectiveColorTargetSlot(
                    request.blend.IndependentBlendEnable != FALSE, slot);
                const auto& target = request.blend.RenderTarget[blend_slot];
                active_slots |= 1u << slot;
                all_targets_sample_count_matches &= info.num_samples == request.samples;
                all_targets_disable_blend &= target.BlendEnable == FALSE;
                all_targets_disable_logic_op &= target.LogicOpEnable == FALSE;
                no_target_aliases &= info.guest_address != 0 && info.guest_size != 0;
                for (u32 previous = 0; previous < bound; ++previous) {
                    const auto& other = request.colors[previous];
                    if (resources.Aliases(info.guest_address, info.guest_size, other.guest_address,
                                          other.guest_size))
                        no_target_aliases = false;
                }
                if (request.depth_image) {
                    const auto aliases_depth_range = [&](VAddr address, u64 size) {
                        return address && size &&
                               resources.Aliases(info.guest_address, info.guest_size, address,
                                                 size);
                    };
                    const auto& depth_info = *request.depth_image;
                    if (aliases_depth_range(depth_info.guest_address, depth_info.guest_size) ||
                        aliases_depth_range(depth_info.stencil_addr, depth_info.stencil_size) ||
                        aliases_depth_range(request.depth_read_address, depth_info.guest_size) ||
                        aliases_depth_range(request.stencil_read_address, depth_info.stencil_size))
                        no_target_aliases = false;
                }
                if (info.pixel_format != vk::Format::eA2B10G10R10SnormPack32 ||
                    target.LogicOpEnable)
                    continue;
                packed_slots |= 1u << slot;
                const PackedImageCapabilities::A2SnormRenderTargetUse packed_use{
                    .format_is_a2_snorm = true,
                    .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                    .samples = info.num_samples,
                    .render_target_enabled = true,
                    .codec_available = true,
                    .blending_enabled = target.BlendEnable != FALSE,
                    .logic_op_enabled = target.LogicOpEnable != FALSE,
                    .depth_enabled = depth_enabled,
                    .native_depth_stencil_path = native_depth_stencil_path,
                    .depth_bounds_enabled = request.depth_bounds,
                    .depth_bounds_supported = depth_bounds_supported,
                    .unordered_access = false,
                    .alpha_to_coverage_enabled = request.alpha_to_coverage,
                    .has_color_writes = target.RenderTargetWriteMask != 0,
                };
                packed_targets_valid &=
                    PackedImageCapabilities::CanUseA2SnormRenderTarget(packed_use);
            }
            const PackedImageCapabilities::A2SnormMrtUse mrt_use{
                .color_count = static_cast<u32>(request.colors.size()),
                .active_slots = active_slots,
                .packed_slots = packed_slots,
                .samples = request.samples,
                .packed_targets_valid = packed_targets_valid,
                .all_targets_sample_count_matches = all_targets_sample_count_matches,
                .all_targets_disable_blend = all_targets_disable_blend,
                .all_targets_disable_logic_op = all_targets_disable_logic_op,
                .no_target_aliases = no_target_aliases,
                .depth_enabled = depth_enabled,
                .native_depth_stencil_path = native_depth_stencil_path,
                .depth_bounds_enabled = request.depth_bounds,
                .depth_bounds_supported = depth_bounds_supported,
                .unordered_access = false,
                .alpha_to_coverage_enabled = request.alpha_to_coverage,
                .supported_draw_path =
                    !request.depth_gated && request.faces.empty() &&
                    (request.color_clear_buffers.empty() ||
                     request.color_clear_buffers.size() == request.colors.size()),
            };
            if (!PackedImageCapabilities::CanUseA2SnormMrt(mrt_use))
                throw std::runtime_error(
                    "D3D12 packed A2 SNORM MRT requires dense unique slots, non-aliasing 2D "
                    "targets with matching supported sample counts, a nonzero packed write mask "
                    "and no blending, "
                    "logic-op, depth-gated/face replay, UAV or alpha-to-coverage; native DSV "
                    "sample count must match and its ranges must be disjoint from every color "
                    "target");
        }
    }
    const auto draw_clear_only = [&] {
        DrawRequest clear_request = request;
        clear_request.count = 0;
        clear_request.instances = 0;
        clear_request.depth_gated = false;
        clear_request.clear_only = true;
        clear_request.faces.clear();
        clear_request.flat_last = false;
        clear_request.viewport_transform = false;
        clear_request.depth_bounds = false;
        clear_request.sample_shading = false;
        clear_request.sample_iterations = 1;
        clear_request.alpha_to_coverage = false;
        clear_request.point_fill = false;
        clear_request.point_expand = false;
        clear_request.line_expand = false;
        clear_request.rectangles = false;
        clear_request.quad_expansion = false;
        clear_request.quad_strip = false;
        clear_request.rectangle_points = false;
        clear_request.flat_vertices.clear();
        clear_request.indirect.reset();
        clear_request.expansion.reset();
        clear_request.source_index_count = 0;
        clear_request.index_address = 0;
        clear_request.index_prefix = 0;
        clear_request.index_buffer_bound = false;
        clear_request.native_packed_index_swap = false;
        clear_request.converted_indices.clear();
        clear_request.converted_indices_are_ordinals = false;
        clear_request.converted_indices_require_static_restart = false;
        clear_request.converted_indices_use_programmable_fetch = false;
        clear_request.strmout = {};
        DrawImpl(clear_request);
    };
    if (request.depth_gated) {
        if (draw_enabled)
            DrawDepthGated(request);
        else if (has_attachment_clear)
            draw_clear_only();
        return;
    }
    if (!draw_enabled && has_attachment_clear && !request.clear_only) {
        draw_clear_only();
        return;
    }
    std::scoped_lock lock{mutex};
    if (failed)
        throw std::runtime_error(
            "D3D12 command runtime requires recreation after recording failure");
    if (!draw_enabled && !has_attachment_clear)
        return;
    const bool native_raster_index = shaders.SupportsViewportIndexFromAnyShaderWithoutGSEmulation();
    const bool tessellated_raster_input =
        request.hull && request.domain &&
        request.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    const bool raster_input_has_adjacency =
        request.topology == D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ ||
        request.topology == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ ||
        request.topology == D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ ||
        request.topology == D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ;
    const bool vertex_raster_input =
        !request.hull && !request.domain &&
        (request.topology == D3D_PRIMITIVE_TOPOLOGY_POINTLIST ||
         request.topology == D3D_PRIMITIVE_TOPOLOGY_LINELIST ||
         request.topology == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP ||
         request.topology == D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST ||
         request.topology == D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP || raster_input_has_adjacency);
    const bool reversed_viewport =
        request.viewport_transform && std::ranges::any_of(request.viewport_flags, [](u32 flags) {
            return (flags & RasterizerLogic::InvertViewportDepth) != 0;
        });
    const bool simple_expansion_viewport =
        request.viewport_transform &&
        (reversed_viewport || (request.viewport_count == 1 && !request.viewport_index_enabled)) &&
        !request.geometry && !request.hull && !request.domain && !request.flat_last &&
        request.faces.empty() && !request.point_fill && !request.point_expand &&
        !request.line_expand;
    // The adjacency topology is only an input carrier for each group of four
    // vertices. The quad GS still expands it directly, with no ordered capture.
    const bool direct_quad_viewport =
        request.quad_expansion && reversed_viewport && simple_expansion_viewport;
    const bool ordered_raster_replay =
        !request.faces.empty() || request.flat_last || request.viewport_transform;
    const bool expanded_face_replay = std::ranges::any_of(
        request.faces, [](const auto& face) { return face.point_fill || face.line_expand; });
    const bool route_point_expansion =
        request.point_expand && !ordered_raster_replay &&
        (request.topology == D3D_PRIMITIVE_TOPOLOGY_POINTLIST ||
         (tessellated_raster_input &&
          request.domain_runtime.sw.tes.tess_topology == AmdGpu::TessellationTopology::Point));
    const auto tessellated_output = tessellated_raster_input
                                        ? request.domain_runtime.sw.tes.tess_topology
                                        : AmdGpu::TessellationTopology::Point;
    // Do not use the edge's leading vertex for a polygon already decomposed to lines.
    const bool intact_raster_triangle =
        !request.line_primitive &&
        ((vertex_raster_input && request.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE) ||
         (tessellated_raster_input &&
          (tessellated_output == AmdGpu::TessellationTopology::TriangleCw ||
           tessellated_output == AmdGpu::TessellationTopology::TriangleCcw)));
    const bool input_is_line =
        request.line_primitive &&
        ((vertex_raster_input && request.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE) ||
         (tessellated_raster_input && tessellated_output == AmdGpu::TessellationTopology::Line));
    const bool route_line_expansion =
        request.line_expand && !ordered_raster_replay && (input_is_line || intact_raster_triangle);
    const bool route_polygon_points = request.point_fill && !ordered_raster_replay &&
                                      intact_raster_triangle && !raster_input_has_adjacency;
    const bool allow_raster_index_routing =
        (vertex_raster_input || tessellated_raster_input) && !request.geometry &&
        !request.rectangles && !request.quad_expansion &&
        (!request.point_fill || route_polygon_points) &&
        (!request.point_expand || route_point_expansion) &&
        (!request.line_expand || route_line_expansion) && !request.depth_gated &&
        !expanded_face_replay && (!ordered_raster_replay || !raster_input_has_adjacency);
    const bool rectangle_expansion = request.rectangles || request.quad_expansion;
    const bool allow_rectangle_index_routing =
        rectangle_expansion && vertex_raster_input && !request.geometry &&
        (!ordered_raster_replay || (reversed_viewport && simple_expansion_viewport)) &&
        !request.point_fill && !request.point_expand && !request.line_expand &&
        !request.depth_gated && std::ranges::none_of(request.strmout, [](const auto& slot) {
            return slot.address && slot.size;
        });
    if (draw_enabled && !allow_raster_index_routing && !allow_rectangle_index_routing &&
        !CanUseViewportIndexPath(request.viewport_index_enabled, request.geometry.has_value(),
                                 false, native_raster_index))
        throw std::runtime_error("Guest viewport index requires native D3D12 support for this "
                                 "expansion or replay configuration");
    if (ordered_raster_replay && !direct_quad_viewport && !request.geometry && !request.hull &&
        raster_input_has_adjacency)
        throw std::runtime_error(
            "Ordered raster capture requires adjacency index compaction without guest GS");
    const bool stencil_replay = std::ranges::any_of(request.faces, [](const auto& face) {
        return face.stencil && face.depth.StencilWriteMask != 0;
    });
    const bool expanded_stencil_replay =
        request.point_fill || request.point_expand || request.line_expand || expanded_face_replay;
    if (stencil_replay && !ManualStencil::SupportsSingleSampleRasterReplay(
                              request.samples, request.alpha_to_coverage, expanded_stencil_replay,
                              request.sample_shading || request.sample_iterations > 1))
        throw std::runtime_error(
            "Ordered stencil updates require single-sample per-pixel unexpanded rasterization");
    const bool tessellated_stencil_replay =
        request.hull || request.domain ||
        request.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    if (stencil_replay && !ManualStencil::SupportsOrderedPrimitiveReplay(
                              bool(request.geometry), tessellated_stencil_replay,
                              request.rectangles, expanded_stencil_replay))
        throw std::runtime_error(
            "Ordered stencil updates require one ordered capture record per submitted primitive");
    const bool stencil_tests_enabled = std::ranges::all_of(request.faces, [](const auto& face) {
        return !face.stencil || face.depth.StencilWriteMask == 0 ||
               face.depth.StencilEnable != FALSE;
    });
    if (stencil_replay && !stencil_tests_enabled)
        throw std::runtime_error("Ordered stencil state requires enabled stencil testing");
    if (RasterizerLogic::RequiresOriginalPrimitiveDepthBias(
            request.depth.DepthEnable != FALSE,
            request.point_fill || request.point_expand || request.line_expand,
            request.rasterizer.DepthBias, request.rasterizer.SlopeScaledDepthBias))
        throw std::runtime_error(
            "Expanded primitive bias requires original-primitive bias lowering");
    for (const auto& face : request.faces)
        if (RasterizerLogic::RequiresOriginalPrimitiveDepthBias(
                face.depth.DepthEnable != FALSE, face.point_fill || face.line_expand,
                face.rasterizer.DepthBias, face.rasterizer.SlopeScaledDepthBias))
            throw std::runtime_error(
                "Expanded primitive bias requires original-primitive bias lowering");
    const u32 sample_iterations = request.sample_iterations ? request.sample_iterations
                                  : request.sample_shading  ? request.samples
                                                            : 1u;
    if (!std::has_single_bit(request.samples) || request.samples > 16 ||
        !std::has_single_bit(sample_iterations) || sample_iterations > request.samples)
        throw std::runtime_error("Invalid guest coverage/shading sample counts");
    if (sample_iterations != 1 && sample_iterations != request.samples)
        throw std::runtime_error("Guest partial sample shading requires grouped execution; "
                                 "full-rate replay changes side effects");
    for (const auto& color : request.colors)
        if (color.num_samples != request.samples)
            throw std::runtime_error("Guest EQAA requires coverage-to-fragment mapping");
    if (request.depth_image && request.depth_image->num_samples != request.samples)
        throw std::runtime_error("Guest EQAA requires coverage-to-depth anchor mapping");
    const u32 index_bytes = request.index_format == DXGI_FORMAT_R16_UINT ? 2 : 4;
    const u32 index_unit = request.index_swap == AmdGpu::IndexSwapMode::None ? index_bytes
                           : request.index_swap == AmdGpu::IndexSwapMode::Swap16
                               ? std::max(2u, index_bytes)
                               : 4;
    const u32 index_source_count =
        std::min(request.source_index_count ? request.source_index_count : request.count,
                 request.index_capacity);
    if (request.index_prefix >= index_unit || request.index_prefix % index_bytes ||
        request.index_prefix > request.index_address)
        throw std::runtime_error("Invalid D3D12 guest index prefix");
    const u64 index_read_count = index_source_count
                                     ? std::min<u64>(((u64(index_source_count) * index_bytes +
                                                       request.index_prefix + index_unit - 1) &
                                                      ~u64(index_unit - 1)) /
                                                         index_bytes,
                                                     request.index_read_count)
                                     : 0;
    const ResourceCache::Range index_range{request.index_address - request.index_prefix,
                                           index_read_count * index_bytes};
    const bool gpu_quad_strip = request.indirect && request.indirect->quad_strip;
    const u32 custom_restart16 =
        request.indirect ? request.indirect->custom_restart16 : request.direct_custom_restart16;
    const bool gpu_custom_restart = custom_restart16 != UINT32_MAX;
    const bool wants_gpu_swap =
        request.native_packed_index_swap || (request.indirect && request.indirect->indexed);
    const bool gpu_halfword_swap = !gpu_quad_strip && wants_gpu_swap && index_bytes == 2 &&
                                   !request.index_prefix &&
                                   request.index_swap == AmdGpu::IndexSwapMode::Swap16 &&
                                   index_range.size == u64(request.index_capacity) * 2;
    const auto gpu_index_range =
        gpu_quad_strip
            ? GpuCommands::IndirectQuadStripReadRange(request.index_address, request.index_capacity,
                                                      index_bytes, request.index_swap)
        : gpu_custom_restart
            ? GpuCommands::CustomRestart16ReadRange(request.index_address, request.index_capacity,
                                                    request.index_swap)
        : gpu_halfword_swap
            ? GpuCommands::HalfwordIndexWordRange(request.index_address, request.index_capacity)
            : index_range;
    const u64 custom_restart_input_bytes =
        GpuCommands::IndexSwapCrossesHalfwords(request.index_swap)
            ? gpu_index_range.size
            : u64(request.index_capacity) * 2;
    if (((gpu_quad_strip || gpu_halfword_swap || gpu_custom_restart) && !gpu_index_range.size) ||
        (gpu_custom_restart &&
         (gpu_quad_strip || !request.index_buffer_bound || index_bytes != 2 ||
          request.index_prefix || index_range.size != custom_restart_input_bytes)))
        throw GpuDrawFallback{};
    phase("runtime_schedule");
    MaintainMemory();
    if (!contexts.empty()) {
        std::vector<ResourceCache::Range> writes, reads;
        if (request.indirect) {
            const auto& indirect = *request.indirect;
            reads.push_back({indirect.address, u64(indirect.count - 1) * indirect.stride +
                                                   (indirect.indexed ? 20 : 16)});
            reads.push_back({indirect.count_address, indirect.count_address ? 4u : 0u});
        }
        const auto collect = [&](const Shader::ShaderParams& params,
                                 const Shader::RuntimeInfo& state, bool vertex) {
            if (request.clear_only || params.code.empty())
                return;
            const auto translated = shaders.Translate(params, state);
            const auto& info = translated->shader.info;
            for (const auto& image : info.images) {
                const auto image_info = ShaderImageLayout(image.GetSharp(info), image);
                reads.push_back({image_info.guest_address, image_info.guest_size});
                if (image.is_written || image.is_atomic) {
                    writes.push_back({image_info.guest_address, image_info.guest_size});
                    if (image_info.stencil_addr && image_info.stencil_size)
                        writes.push_back({image_info.stencil_addr, image_info.stencil_size});
                }
            }
            for (const auto& buffer : info.buffers) {
                if (buffer.buffer_type != Shader::BufferType::Guest)
                    continue;
                const auto sharp = buffer.GetSharp(info);
                const ResourceCache::Range range{
                    sharp.base_address, u64(sharp.num_records) * std::max<u32>(1, sharp.stride)};
                reads.push_back(range);
                if (buffer.is_written)
                    writes.push_back(range);
            }
            if (vertex) {
                Shader::Gcn::FetchShaderData fetch;
                Shader::Gcn::ParseFetchShader(info, fetch);
                for (const auto& attribute : fetch.attributes) {
                    const auto sharp = attribute.GetSharp(info);
                    reads.push_back({sharp.base_address,
                                     u64(sharp.num_records) * std::max<u32>(1, sharp.stride)});
                }
            }
        };
        collect(request.fragment, request.fragment_runtime, false);
        if (!request.hull)
            collect(request.vertex, request.vertex_runtime, true);
        if (request.geometry)
            collect(*request.geometry, request.geometry_runtime, false);
        if (!request.clear_only && (request.index_address || request.index_buffer_bound))
            reads.push_back(gpu_index_range);
        for (const auto& color : request.colors)
            writes.push_back({color.guest_address, color.guest_size});
        for (const auto& buffer : request.color_clear_buffers)
            if (buffer.info.fast_clear && buffer.cmask_base_address)
                writes.push_back({buffer.CmaskAddress(), CmaskBytes(buffer)});
        for (const auto& slot : request.strmout)
            if (slot.address && slot.size)
                writes.push_back({slot.address, slot.size});
        if (request.depth_image) {
            const auto& depth = *request.depth_image;
            writes.push_back({depth.guest_address, depth.guest_size});
            writes.push_back({depth.stencil_addr, depth.stencil_size});
        }
        auto& context = NextContext(writes, reads);
        struct Scope {
            bool& active;
            ~Scope() { active = false; }
        } scope{context.recording_context};
        context.recording_context = true;
        context.DrawImpl(request);
        return;
    }
    strmout_filled = 0;
    if (request.clear_only) {
        DrawClearOnly(request);
        return;
    }
    if (!std::has_single_bit(request.samples) || request.samples > 16 ||
        request.colors.size() > 8 || request.color_slots.size() != request.colors.size() ||
        request.color_base_slice.size() != request.colors.size() ||
        (!request.color_clear_buffers.empty() &&
         request.color_clear_buffers.size() != request.colors.size()) ||
        ((request.depth.DepthEnable || request.depth.StencilEnable || request.depth_bounds) &&
         !request.depth_image) ||
        ((request.clear_depth || request.clear_stencil) && !request.depth_image) ||
        (!request.depth.DepthEnable && !request.depth.StencilEnable && !request.depth_bounds &&
         !request.clear_depth && !request.clear_stencil && request.depth_image) ||
        request.vertex_runtime.sw_stage != Shader::SwStage::Vertex ||
        request.fragment_runtime.sw_stage != Shader::SwStage::Fragment ||
        (request.geometry && request.geometry_runtime.sw_stage != Shader::SwStage::Geometry) ||
        (!request.converted_indices.empty() && request.count != request.converted_indices.size()) ||
        request.hull.has_value() != request.domain.has_value())
        throw std::runtime_error("Invalid or unsupported D3D12 guest graphics state");
    RasterizerLogic::DepthBoundsRange native_depth_bounds{};
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList1> depth_bounds_commands;
    if (request.depth_bounds) {
        // Only normalize to the representable domain of a true UNORM depth
        // target. The D16S8 emulation may have a floating-point DSV backing.
        const bool unorm = request.depth_image->pixel_format == vk::Format::eD16Unorm;
        const auto range =
            RasterizerLogic::NativeDepthBounds(request.bounds_min, request.bounds_max, unorm);
        if (!range)
            throw std::runtime_error("Guest depth bounds are not representable by this D3D12 path");
        native_depth_bounds = *range;
        D3D12_FEATURE_DATA_D3D12_OPTIONS2 options{};
        if (FAILED(device.Device()->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &options,
                                                        sizeof(options))) ||
            !options.DepthBoundsTestSupported)
            throw std::runtime_error("Guest depth bounds requires native stored-depth testing");
        winrt::check_hresult(commands.As(&depth_bounds_commands));
    }
    Shader::Backend::Bindings next_bindings{};
    auto vertex_runtime = request.vertex_runtime;
    auto domain_runtime = request.domain_runtime;
    auto geometry_runtime = request.geometry_runtime;
    geometry_runtime.hw.gs.export_vertex_order = request.flat_last;
    if (request.viewport_transform) {
        if (vertex_runtime.hw_stage == Shader::HwStage::Vertex)
            vertex_runtime.hw.vs.clip_disable = false;
        if (domain_runtime.hw_stage == Shader::HwStage::Vertex)
            domain_runtime.hw.vs.clip_disable = false;
    }
    phase("runtime_translate");
    std::optional<CompiledShader> hull, domain;
    std::vector<CompiledShader*> stages;
    std::unique_ptr<TranslatedShader> translated_hull, translated_domain;
    std::optional<TessellationLink> tessellation_link;
    if (request.hull) {
        if (request.hull_runtime.sw_stage != Shader::SwStage::TessellationControl ||
            domain_runtime.sw_stage != Shader::SwStage::TessellationEval ||
            request.hull_runtime.sw.tcs.tess_type != domain_runtime.sw.tes.tess_type ||
            vertex_runtime.hw_stage != Shader::HwStage::Local)
            throw std::runtime_error("Invalid native tessellation stage configuration");
        tessellation_link.emplace(TessellationLink{
            domain_runtime.sw.tes.tess_type, domain_runtime.sw.tes.tess_partitioning,
            domain_runtime.sw.tes.tess_topology,
            request.hull_runtime.sw.tcs.num_input_control_points, 0});
        tessellation_link->ValidateNativeTopology();
        translated_hull = shaders.Translate(*request.hull, request.hull_runtime);
        Shader::TessellationDataConstantBuffer constants{};
        translated_hull->shader.info.ReadTessConstantBuffer(constants);
        vertex_runtime.hw.ls.ls_stride = constants.ls_stride;
        domain_runtime.InitFromTessConstants(constants);
        tessellation_link->output_control_points =
            translated_hull->shader.runtime.sw.tcs.NumOutputControlPoints();
        translated_domain = shaders.Translate(*request.domain, domain_runtime);
    }
    auto translated_vertex = shaders.Translate(request.vertex, vertex_runtime);
    auto translated_geometry =
        request.geometry ? shaders.Translate(*request.geometry, geometry_runtime) : nullptr;
    auto translated_fragment = !request.fragment.code.empty()
                                   ? shaders.Translate(request.fragment, request.fragment_runtime)
                                   : nullptr;
    std::vector<ShaderResourceRange> stage_resources;
    for (const auto* translated :
         {translated_hull.get(), translated_domain.get(), translated_vertex.get(),
          translated_geometry.get(), translated_fragment.get()}) {
        if (!translated)
            continue;
        const auto ranges = GetShaderResourceRanges(translated->shader.info);
        stage_resources.insert(stage_resources.end(), ranges.begin(), ranges.end());
    }
    for (const auto* translated : {translated_vertex.get(), translated_domain.get()}) {
        if (!translated || !translated->shader.info.has_fetch_shader)
            continue;
        const auto& info = translated->shader.info;
        Shader::Gcn::FetchShaderData fetch;
        if (!Shader::Gcn::ParseFetchShader(info, fetch))
            throw std::runtime_error("Invalid D3D12 fetch shader metadata");
        const auto aliases_write = [&](VAddr address, u64 size) {
            return std::ranges::any_of(stage_resources, [&](const auto& range) {
                return range.written && resources.Aliases(address, size, range.address, range.size);
            });
        };
        const auto code = reinterpret_cast<VAddr>(
            Shader::Gcn::GetFetchShaderCode(info, info.fetch_shader_sgpr_base));
        if (aliases_write(code, fetch.size) ||
            std::ranges::any_of(fetch.attributes, [&](const auto& attribute) {
                return aliases_write(attribute.DescriptorAddress(info), sizeof(AmdGpu::Buffer));
            }))
            throw std::runtime_error("D3D12 fetch code or descriptor written by the same draw "
                                     "requires dynamic fetch lowering");
    }
    IndexFetch index_fetch;
    const auto& index_expansion = request.expansion;
    const bool ordinal_restart = request.converted_indices_use_programmable_fetch;
    if (ordinal_restart) {
        const bool adjacency_strip = request.topology == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ ||
                                     request.topology == D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ;
        if (!adjacency_strip || !request.index_address || !request.index_buffer_bound ||
            request.index_format != DXGI_FORMAT_R32_UINT || request.index_prefix ||
            index_range.size != u64(request.count) * sizeof(u32) ||
            request.strip_cut != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF ||
            !request.converted_indices_are_ordinals ||
            !request.converted_indices_require_static_restart ||
            request.converted_indices.size() != request.count || request.indirect ||
            index_expansion || request.hull)
            throw std::runtime_error("Invalid D3D12 ordinal adjacency-strip restart");
        // Preserve the CPU's restart boundaries: attachment writes or
        // metadata processing must not change the source under the shader.
        const auto aliases_attachment = [&](const VideoCore::ImageInfo& image) {
            return image.meta_info.cmask_addr || image.meta_info.fmask_addr ||
                   image.meta_info.htile_addr ||
                   resources.Aliases(index_range.address, index_range.size, image.guest_address,
                                     image.guest_size) ||
                   resources.Aliases(index_range.address, index_range.size, image.stencil_addr,
                                     image.stencil_size);
        };
        if (std::ranges::any_of(request.colors, aliases_attachment) ||
            (request.depth_image && aliases_attachment(*request.depth_image)))
            throw std::runtime_error(
                "D3D12 ordinal adjacency restart requires attachment-independent indices");
    }
    if (request.index_address || request.index_buffer_bound) {
        const u32 bytes = request.index_format == DXGI_FORMAT_R16_UINT ? 2 : 4;
        const u64 size = index_range.size;
        const bool feedback = std::ranges::any_of(stage_resources, [&](const auto& range) {
            return range.written && resources.Aliases(gpu_index_range.address, gpu_index_range.size,
                                                      range.address, range.size);
        });
        if (feedback && request.converted_indices_require_static_restart)
            throw std::runtime_error(
                "D3D12 adjacency restart conversion requires static index boundaries");
        if (feedback || ordinal_restart) {
            if (request.indirect || gpu_custom_restart)
                throw GpuDrawFallback{};
            if (!request.converted_indices.empty() && !request.converted_indices_are_ordinals)
                throw std::runtime_error("D3D12 coherent index conversion requires ordinals");
            if (!size || size > 16ULL * 1024 * 1024 ||
                (request.index_format != DXGI_FORMAT_R16_UINT &&
                 request.index_format != DXGI_FORMAT_R32_UINT))
                throw std::runtime_error("Invalid D3D12 coherent index range");
            const u32 byte_xor = request.index_swap == AmdGpu::IndexSwapMode::Swap16     ? 1
                                 : request.index_swap == AmdGpu::IndexSwapMode::Swap32   ? 3
                                 : request.index_swap == AmdGpu::IndexSwapMode::SwapWord ? 2
                                                                                         : 0;
            index_fetch = {index_range.address, u32(size),           bytes, byte_xor,
                           index_source_count,  request.index_prefix};
            stage_resources.push_back({index_range.address, size, Shader::SwStage::Vertex, false});
        }
    }
    const bool programmable_strip_cut =
        !ordinal_restart && index_fetch.address &&
        request.strip_cut != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
    // Same-draw feedback must remain a live shader fetch, not a snapshot.
    const bool quad_strip_windows = request.indirect && request.indirect->quad_strip_windows;
    const bool gpu_packed_swap = !gpu_quad_strip && !gpu_custom_restart && !index_fetch.address &&
                                 !index_expansion && request.index_buffer_bound && wants_gpu_swap &&
                                 request.index_swap != AmdGpu::IndexSwapMode::None &&
                                 !request.index_prefix && gpu_index_range.size &&
                                 ((gpu_index_range.address | gpu_index_range.size) & 3) == 0;
    if (translated_hull) {
        auto prepared_hull =
            shaders.Prepare(std::move(translated_hull), next_bindings, stage_resources);
        next_bindings = prepared_hull.shader.end_bindings;
        auto prepared_domain =
            shaders.Prepare(std::move(translated_domain), next_bindings, stage_resources);
        const auto& link = *tessellation_link;
        hull.emplace(
            shaders.Finalize(prepared_hull, false, false, false, &link, prepared_domain.words));
        domain.emplace(shaders.Finalize(
            prepared_domain, !request.viewport_transform && !request.geometry && request.flip_y,
            false, false, &link, prepared_hull.words, false,
            !request.viewport_transform && !request.geometry && request.flip_x));
        next_bindings = domain->end_bindings;
        stages.push_back(&*hull);
        stages.push_back(&*domain);
    }
    const auto compile_stage = [&](std::unique_ptr<TranslatedShader> translated,
                                   Shader::Backend::Bindings bindings, bool flip_y,
                                   bool sample_mask, bool sample_shading, bool depth_bounds,
                                   bool flip_x) {
        const auto indices = translated->shader.info.sw_stage == Shader::SwStage::Vertex
                                 ? index_fetch
                                 : IndexFetch{};
        auto prepared = shaders.Prepare(std::move(translated), bindings, stage_resources, indices);
        return shaders.Finalize(prepared, flip_y, sample_mask, sample_shading, nullptr, {},
                                depth_bounds, flip_x);
    };
    auto vertex = ProfileSample(profile, "pso_compile", 128, [&] {
        return compile_stage(
            std::move(translated_vertex), next_bindings,
            !request.viewport_transform && !request.geometry && !request.domain && request.flip_y,
            false, false, false,
            !request.viewport_transform && !request.geometry && !request.domain && request.flip_x);
    });
    std::array<DXGI_FORMAT, 8> logic_formats{};
    std::array<u32, 8> logic_masks{};
    std::array<LogicOpPackedFormat, 8> logic_packed_formats{};
    std::array<DXGI_FORMAT, 8> packed_output_formats{};
    std::array<u32, 8> packed_output_masks{};
    std::array<LogicOpPackedFormat, 8> packed_output_packed_formats{};
    std::array<bool, 8> packed_a2_snorm_outputs{};
    std::array<u8, 8> a2_snorm_mrt_guest_masks{};
    u32 a2_snorm_mrt_active_slots{};
    u32 a2_snorm_mrt_packed_slots{};
    for (u32 bound = 0; bound < request.colors.size(); ++bound) {
        const auto slot = request.color_slots[bound];
        if (slot >= 8)
            throw std::runtime_error("Invalid logic operation target slot");
        const auto format = ConvertImageFormat(request.colors[bound].pixel_format);
        const auto blend_slot = PackedImageCapabilities::EffectiveColorTargetSlot(
            request.blend.IndependentBlendEnable != FALSE, slot);
        const auto& blend_target = request.blend.RenderTarget[blend_slot];
        a2_snorm_mrt_active_slots |= 1u << slot;
        a2_snorm_mrt_guest_masks[slot] = static_cast<u8>(blend_target.RenderTargetWriteMask);
        if (request.colors[bound].pixel_format == vk::Format::eA2B10G10R10SnormPack32 &&
            !blend_target.LogicOpEnable)
            a2_snorm_mrt_packed_slots |= 1u << slot;
        if (blend_target.LogicOpEnable) {
            logic_formats[slot] = format;
            logic_masks[slot] = blend_target.RenderTargetWriteMask;
            packed_output_formats[slot] = format;
            packed_output_masks[slot] = logic_masks[slot];
            logic_packed_formats[slot] = GetLogicOpPackedFormat(request.colors[bound].pixel_format);
            packed_output_packed_formats[slot] = logic_packed_formats[slot];
        } else if (draw_enabled &&
                   request.colors[bound].pixel_format == vk::Format::eA2B10G10R10SnormPack32) {
            packed_a2_snorm_outputs[slot] = true;
            packed_output_formats[slot] = DXGI_FORMAT_R32G32B32A32_UINT;
            packed_output_masks[slot] = blend_target.RenderTargetWriteMask;
            packed_output_packed_formats[slot] = LogicOpPackedFormat::A2B10G10R10Snorm;
        }
    }
    std::optional<CompiledShader> fragment;
    std::optional<CompiledShader> geometry;
    std::shared_ptr<const ShaderBinary> rectangle;
    std::shared_ptr<const ShaderBinary> point_fill;
    std::shared_ptr<const ShaderBinary> point_expand;
    std::shared_ptr<const ShaderBinary> line_expand;
    stages.push_back(&vertex);
    auto end_bindings = vertex.end_bindings;
    const bool direct_rectangle_viewport =
        request.rectangles && simple_expansion_viewport &&
        (!request.rectangle_points || reversed_viewport) &&
        (!translated_fragment ||
         !translated_fragment->shader.info.loads.GetAny(Shader::IR::Attribute::PrimitiveId));
    const bool direct_expansion_viewport = direct_rectangle_viewport || direct_quad_viewport;
    // A quad's auxiliary GS already exports its input primitive ID for both
    // output triangles. RectList doesn't, so preserve its narrower eligibility.
    if (draw_enabled && rectangle_expansion && reversed_viewport && !direct_expansion_viewport)
        throw std::runtime_error(
            "D3D12 reversed rectangle/quad viewport requires direct expansion");
    const bool capture_geometry =
        draw_enabled && (!request.faces.empty() || request.flat_last ||
                         (request.viewport_transform && !direct_expansion_viewport) ||
                         (request.geometry || domain ||
                          (request.line_expand && request.line_pattern_scale > 0 &&
                           request.line_pattern != u16(0xffff))) &&
                             (request.point_fill || request.point_expand || request.line_expand));
    // Capture sizing and replay rely on a known draw count and instance count.
    // Don't feed GPU-generated counts to a replay allocated for a placeholder.
    if (request.indirect && capture_geometry)
        throw GpuDrawFallback{};
    if (request.geometry) {
        geometry.emplace(compile_stage(std::move(translated_geometry), end_bindings,
                                       !request.viewport_transform && request.flip_y, false, false,
                                       false, !request.viewport_transform && request.flip_x));
        end_bindings = geometry->end_bindings;
        stages.push_back(&*geometry);
    }
    const auto rectangle_primitive = [&] {
        if (request.rectangle_points)
            return AmdGpu::GsOutputPrimitiveType::PointList;
        return AmdGpu::GsOutputPrimitiveType::TriangleStrip;
    }();
    const auto output_primitive = [&] {
        if (geometry)
            return request.geometry_runtime.hw.gs.out_primitive[0];
        if (domain) {
            if (tessellation_link->topology == AmdGpu::TessellationTopology::Line)
                return AmdGpu::GsOutputPrimitiveType::LineStrip;
            if (tessellation_link->topology == AmdGpu::TessellationTopology::Point)
                return AmdGpu::GsOutputPrimitiveType::PointList;
            return AmdGpu::GsOutputPrimitiveType::TriangleStrip;
        }
        if (request.rectangles || request.quad_expansion)
            return rectangle_primitive;
        if (request.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT)
            return AmdGpu::GsOutputPrimitiveType::PointList;
        if (request.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE)
            return AmdGpu::GsOutputPrimitiveType::LineStrip;
        return AmdGpu::GsOutputPrimitiveType::TriangleStrip;
    }();
    const u32 replay_vertices = output_primitive == AmdGpu::GsOutputPrimitiveType::TriangleStrip ? 3
                                : output_primitive == AmdGpu::GsOutputPrimitiveType::LineStrip ? 2
                                                                                               : 1;
    ShaderCache::RasterIndexShaders raster_routing;
    const auto& raster_producer = domain ? *domain : vertex;
    if (draw_enabled && rectangle_expansion &&
        (request.viewport_index_enabled ||
         vertex.info.stores.Get(Shader::IR::Attribute::RenderTargetIndex))) {
        if (!allow_rectangle_index_routing || capture_geometry)
            throw std::runtime_error(
                "D3D12 rectangle/quad indexed rasterization requires direct expansion");
        // The expansion GS is already present. Route VS exports through ordinary
        // varyings and restore the system values there, on both capability tiers.
        raster_routing.producer =
            shaders.RemapRasterIndexProducer(*vertex.binary, vertex.info.sw_stage);
    }
    if (draw_enabled && !native_raster_index && allow_raster_index_routing &&
        (request.viewport_index_enabled ||
         raster_producer.info.stores.Get(Shader::IR::Attribute::RenderTargetIndex))) {
        // Only PSO bytecode changes; resource bindings still come from the original stages.
        if ((route_polygon_points || route_point_expansion || route_line_expansion) &&
            !capture_geometry) {
            raster_routing.producer = shaders.RemapRasterIndexProducer(
                *raster_producer.binary, raster_producer.info.sw_stage);
        } else {
            raster_routing = shaders.CompileRasterIndexRouting(
                *raster_producer.binary, raster_producer.info.sw_stage, output_primitive,
                raster_input_has_adjacency);
        }
    }
    auto last_stage = geometry ? geometry->binary : domain ? domain->binary : vertex.binary;
    std::shared_ptr<const ShaderBinary> face_capture_shader;
    const bool capture_primitive_id =
        (ordered_raster_replay || ((request.point_fill || request.point_expand) && domain)) &&
        !geometry && !request.rectangles && !request.quad_expansion;
    if (capture_primitive_id || (capture_geometry && raster_routing.geometry)) {
        // The routing GS already exports the original primitive ID and both
        // raster indices. Use it to capture once, not as an extra guest pass.
        face_capture_shader = raster_routing.geometry
                                  ? raster_routing.geometry
                                  : shaders.CompilePrimitiveCapture(*last_stage, output_primitive);
        last_stage = face_capture_shader;
    }
    if (request.rectangles || request.quad_expansion) {
        if (request.geometry)
            throw std::runtime_error("Guest geometry cannot precede rectangle expansion");
        if (request.rectangle_points && translated_fragment &&
            (translated_fragment->shader.info.loads.GetAny(Shader::IR::Attribute::PrimitiveId) ||
             translated_fragment->shader.info.loads.GetAny(Shader::IR::Attribute::IsFrontFace)))
            throw std::runtime_error(
                "D3D12 RectList point mode cannot preserve fragment primitive or face inputs");
        const auto mode = quad_strip_windows ? ShaderCache::RectangleMode::QuadStripWindows
                          : request.quad_expansion
                              ? (request.quad_strip ? ShaderCache::RectangleMode::QuadStripFill
                                                    : ShaderCache::RectangleMode::QuadFill)
                          : request.rectangle_points ? ShaderCache::RectangleMode::Points
                          : request.rasterizer.FillMode == D3D12_FILL_MODE_WIREFRAME
                              ? ShaderCache::RectangleMode::Wireframe
                              : ShaderCache::RectangleMode::Fill;
        rectangle = shaders.CompileRectangle(*vertex.binary, request.fragment_runtime.hw.fs,
                                             request.flat_last, mode, direct_expansion_viewport,
                                             bool(raster_routing.producer));
        if (!request.faces.empty()) {
            auto source = rectangle->hlsl;
            const auto maximum = source.find("maxvertexcount(4)");
            const std::string emit =
                "for(uint i=0;i<4;++i) stream.Append(v[i]); stream.RestartStrip();";
            const auto start = source.find(emit);
            if (maximum == std::string::npos || start == std::string::npos)
                throw std::runtime_error("Invalid rectangle capture helper");
            source.replace(maximum, 17, "maxvertexcount(6)");
            source.replace(start, emit.size(),
                           "stream.Append(v[0]); stream.Append(v[1]); stream.Append(v[2]); "
                           "stream.RestartStrip(); "
                           "stream.Append(v[1]); stream.Append(v[3]); stream.Append(v[2]); "
                           "stream.RestartStrip();");
            const auto input = shaders.OutputInterface(*vertex.binary);
            auto output = input;
            output.replace(output.find("SPIRV_Cross_Output"), 18, "Capture_Output");
            output.insert(output.find("};"), "uint capture_primitive : SV_PrimitiveID;\n");
            std::string convert = output + "Capture_Output ConvertRectangle(SPIRV_Cross_Output "
                                           "value, uint primitive) { Capture_Output result;\n";
            const auto fields = shaders.StageOutputs(*vertex.binary);
            const auto original =
                source.substr(source.find("struct SPIRV_Cross_Output"), source.find("};") + 2);
            for (u32 field = 0; field < fields.size(); ++field) {
                const auto& item = fields[field];
                const auto semantic =
                    item.semantic +
                    (item.semantic.starts_with("SV_") ? "" : std::to_string(item.index));
                const std::regex member{"(\\w+)\\s*:\\s*" + semantic + "\\s*;"};
                std::smatch match;
                if (!std::regex_search(original, match, member))
                    throw std::runtime_error("Missing rectangle output semantic");
                convert +=
                    "result.p" + std::to_string(field) + " = value." + match[1].str() + ";\n";
            }
            convert += "result.capture_primitive = primitive; return result; }\n";
            source.insert(source.find("};") + 2, "\n" + convert);
            const std::string stream = "inout TriangleStream<SPIRV_Cross_Output> stream";
            source.replace(
                source.find(stream), stream.size(),
                "uint primitive : SV_PrimitiveID, inout TriangleStream<Capture_Output> stream");
            for (u32 vertex_index = 0; vertex_index < 4; ++vertex_index) {
                const auto append = "stream.Append(v[" + std::to_string(vertex_index) + "])";
                const auto replacement = "stream.Append(ConvertRectangle(v[" +
                                         std::to_string(vertex_index) + "], primitive))";
                for (size_t offset = 0; (offset = source.find(append, offset)) != std::string::npos;
                     offset += replacement.size())
                    source.replace(offset, append.size(), replacement);
            }
            rectangle = shaders.CompileHelperHlsl(source, Shader::SwStage::Geometry);
        } else if (capture_geometry && mode != ShaderCache::RectangleMode::Points) {
            auto source = rectangle->hlsl;
            const auto maximum = source.find("maxvertexcount(4)");
            const std::string emit =
                "for(uint i=0;i<4;++i) stream.Append(v[i]); stream.RestartStrip();";
            const auto start = source.find(emit);
            if (maximum == std::string::npos || start == std::string::npos)
                throw std::runtime_error("Invalid rectangle capture helper");
            source.replace(maximum, 17, "maxvertexcount(6)");
            source.replace(start, emit.size(),
                           "stream.Append(v[0]); stream.Append(v[1]); stream.Append(v[2]); "
                           "stream.RestartStrip(); stream.Append(v[1]); stream.Append(v[3]); "
                           "stream.Append(v[2]); stream.RestartStrip();");
            rectangle = shaders.CompileHelperHlsl(source, Shader::SwStage::Geometry);
        }
    }
    if (capture_geometry && rectangle)
        last_stage = rectangle;
    ShaderBinary expansion_interface;
    if (capture_geometry) {
        expansion_interface.dxil = last_stage->dxil;
        expansion_interface.hlsl = shaders.OutputInterface(*last_stage);
    }
    const ShaderBinary& expansion_source = capture_geometry ? expansion_interface : *last_stage;
    u32 line_linear{}, line_flat{};
    if (translated_fragment)
        for (u32 input = 0; input < request.fragment_runtime.hw.fs.num_inputs; ++input) {
            const auto parameter = request.fragment_runtime.hw.fs.inputs[input].param_index;
            if (parameter < 32) {
                line_linear |= translated_fragment->shader.info.fs_interpolation[input].primary ==
                                       Shader::Qualifier::NoPerspective
                                   ? 1u << parameter
                                   : 0;
                line_flat |= translated_fragment->shader.info.fs_interpolation[input].primary ==
                                     Shader::Qualifier::Flat
                                 ? 1u << parameter
                                 : 0;
            }
        }
    if (request.point_fill) {
        point_fill =
            shaders.CompilePointFill(expansion_source, request.point_keep_front,
                                     request.rasterizer.FrontCounterClockwise != 0,
                                     request.point_cull, &request.fragment_runtime.hw.fs, false,
                                     capture_geometry, route_polygon_points && !capture_geometry,
                                     capture_geometry ? nullptr : raster_routing.producer.get());
    }
    if (request.point_expand) {
        std::array<f32, 32> viewport_dims{};
        for (u32 i = 0; i < request.viewports.size(); ++i) {
            viewport_dims[i * 2] = request.viewports[i].Width;
            viewport_dims[i * 2 + 1] = request.viewports[i].Height;
        }
        point_expand = shaders.CompilePointExpand(
            expansion_source, viewport_dims, request.rasterizer.DepthClipEnable != 0,
            capture_geometry, capture_geometry ? nullptr : raster_routing.producer.get());
    }
    if (request.line_expand) {
        const auto& source_binary = expansion_source;
        const bool adjacency =
            !capture_geometry && (request.topology == D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ ||
                                  request.topology == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ ||
                                  request.topology == D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ ||
                                  request.topology == D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ);
        const auto input_topology = [&]() {
            if (geometry)
                return request.geometry_runtime.hw.gs.out_primitive[0] ==
                               AmdGpu::GsOutputPrimitiveType::LineStrip
                           ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                           : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            if (request.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH)
                return tessellation_link->topology == AmdGpu::TessellationTopology::Line
                           ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                           : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            return request.topology_type;
        }();
        line_expand = shaders.CompileLineExpand(
            source_binary, request.fragment_runtime.hw.fs, request.line_keep_front,
            request.rasterizer.FrontCounterClockwise != 0, input_topology, adjacency,
            request.line_width, request.line_pattern, request.line_pattern_repeat,
            request.line_pattern_msb, request.line_pattern_scale, request.line_viewport_dims,
            request.line_cull, capture_geometry, false, line_linear, line_flat,
            request.rasterizer.DepthClipEnable != 0, capture_geometry,
            capture_geometry ? nullptr : raster_routing.producer.get());
    }
    auto blend = request.blend;
    const auto blend_state_slot = [&](u32 guest_slot) {
        return blend.IndependentBlendEnable ? guest_slot : 0;
    };
    if (request.colors.size() != request.color_slots.size())
        throw std::runtime_error("D3D12 color target metadata and slots do not match");
    for (u32 target_index = 0; target_index < request.color_slots.size(); ++target_index) {
        const u32 slot = request.color_slots[target_index];
        if (slot >= 8)
            throw std::runtime_error("D3D12 color target slot exceeds blend-state capacity");
        const auto format = ConvertImageFormat(request.colors[target_index].pixel_format);
        if (!IsPackedRgb16DxgiFormat(format) ||
            !blend.RenderTarget[blend_state_slot(slot)].BlendEnable)
            continue;
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
        const HRESULT result = device.Device()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                                    &support, sizeof(support));
        const PackedImageCapabilities::DeviceSupport capabilities{
            .render_target = (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) != 0,
            .blendable = (support.Support1 & D3D12_FORMAT_SUPPORT1_BLENDABLE) != 0,
        };
        if (FAILED(result) ||
            !PackedImageCapabilities::Supports(
                capabilities, PackedImageCapabilities::Usage::BlendableRenderTarget))
            throw std::runtime_error(
                "D3D12 packed RGB16 blending requires a blendable render-target format");
    }
    const auto is_alpha_factor = [](D3D12_BLEND factor) {
        return factor == D3D12_BLEND_ALPHA_FACTOR || factor == D3D12_BLEND_INV_ALPHA_FACTOR;
    };
    const auto uses_blend_factors = [](D3D12_BLEND_OP operation) {
        return operation != D3D12_BLEND_OP_MIN && operation != D3D12_BLEND_OP_MAX;
    };
    const bool constant_alpha_emulation =
        request.constant_alpha_blend_emulation &&
        std::ranges::any_of(request.color_slots, [&](u32 slot) {
            const auto& target = blend.RenderTarget[blend_state_slot(slot)];
            return target.BlendEnable && (target.RenderTargetWriteMask & 7) &&
                   uses_blend_factors(target.BlendOp) &&
                   (is_alpha_factor(target.SrcBlend) || is_alpha_factor(target.DestBlend));
        });
    if (request.constant_alpha_blend_emulation && !constant_alpha_emulation)
        for (const auto slot : request.color_slots)
            for (auto* factor : {&blend.RenderTarget[blend_state_slot(slot)].SrcBlend,
                                 &blend.RenderTarget[blend_state_slot(slot)].DestBlend}) {
                if (*factor == D3D12_BLEND_ALPHA_FACTOR)
                    *factor = D3D12_BLEND_BLEND_FACTOR;
                else if (*factor == D3D12_BLEND_INV_ALPHA_FACTOR)
                    *factor = D3D12_BLEND_INV_BLEND_FACTOR;
            }
    const bool multi_target_alpha_emulation =
        constant_alpha_emulation && request.color_slots.size() > 1;
    std::vector<D3D12_RENDER_TARGET_BLEND_DESC> alpha_output_blends;
    std::vector<bool> alpha_output_uses_secondary;
    std::vector<BlendOutputRemapPolicy::ActiveTarget> alpha_active_targets;
    std::vector<BlendOutputRemapPolicy::Plan> alpha_output_remaps;
    std::vector<std::shared_ptr<const ShaderBinary>> alpha_output_variants;
    std::array<bool, 8> zero_write_slots{};
    const auto aliases_depth_stencil = [&](VAddr address, u64 size) {
        if (!request.depth_image)
            return false;
        const auto& depth_info = *request.depth_image;
        return resources.Aliases(address, size, depth_info.guest_address, depth_info.guest_size) ||
               resources.Aliases(address, size, depth_info.stencil_addr, depth_info.stencil_size) ||
               resources.Aliases(address, size, request.depth_read_address,
                                 depth_info.guest_size) ||
               resources.Aliases(address, size, request.stencil_read_address,
                                 depth_info.stencil_size);
    };
    if (constant_alpha_emulation) {
        if (request.color_slots.empty() || request.colors.size() != request.color_slots.size() ||
            request.fragment.code.empty())
            throw std::runtime_error(
                "Constant-alpha fallback requires color targets and a fragment shader");
        const bool has_stream_output = std::ranges::any_of(
            request.strmout, [](const auto& slot) { return slot.address || slot.size; });
        const bool depth_stencil_replay_safe = BlendOutputRemapPolicy::CanReplayWithDepthStencil(
            request.depth_image.has_value(), request.depth.DepthEnable != FALSE,
            request.depth.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ZERO,
            request.depth.StencilEnable != FALSE, request.depth.StencilWriteMask != 0,
            request.clear_depth, request.clear_stencil);
        const bool sample_state_replay_safe = BlendOutputRemapPolicy::CanReplayWithSampleState(
            request.samples, request.alpha_to_coverage, request.sample_shading,
            request.sample_iterations);
        constexpr UINT replay_dsv_flag_mask = static_cast<UINT>(D3D12_DSV_FLAG_READ_ONLY_DEPTH) |
                                              static_cast<UINT>(D3D12_DSV_FLAG_READ_ONLY_STENCIL);
        const bool unsupported_dsv_flags =
            (static_cast<UINT>(request.dsv_flags) & ~replay_dsv_flag_mask) != 0;
        if (multi_target_alpha_emulation &&
            (!sample_state_replay_safe || !depth_stencil_replay_safe ||
             (request.depth_image && !native_depth_stencil_path) || request.depth_bounds ||
             request.depth_gated || unsupported_dsv_flags || request.geometry || request.hull ||
             request.domain || request.indirect || request.expansion ||
             !request.converted_indices.empty() ||
             request.index_swap != AmdGpu::IndexSwapMode::None || request.rectangles ||
             request.quad_expansion || request.quad_strip || request.rectangle_points ||
             request.point_fill || request.line_expand || !request.faces.empty() ||
             request.flat_last || request.viewport_transform || request.viewport_index_enabled ||
             request.viewport_count != 1 || !request.flat_vertices.empty() ||
             !request.face_masks.empty() || has_stream_output || programmable_strip_cut ||
             request.topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH))
            throw std::runtime_error(
                "Multi-target constant-alpha replay requires a direct draw with a supported "
                "uniform sample count, no depth/stencil writes or clears, and no sample-frequency, "
                "geometry, stream-output or expansion state");

        const auto secondary = [](D3D12_BLEND factor) {
            return factor == D3D12_BLEND_SRC1_COLOR || factor == D3D12_BLEND_INV_SRC1_COLOR ||
                   factor == D3D12_BLEND_SRC1_ALPHA || factor == D3D12_BLEND_INV_SRC1_ALPHA;
        };
        std::array<bool, 8> seen_slots{};
        for (u32 bound = 0; bound < request.color_slots.size(); ++bound) {
            const u32 slot = request.color_slots[bound];
            if (slot >= seen_slots.size() || seen_slots[slot])
                throw std::runtime_error(
                    "Constant-alpha fallback requires unique guest render-target slots");
            seen_slots[slot] = true;
            if (multi_target_alpha_emulation &&
                aliases_depth_stencil(request.colors[bound].guest_address,
                                      request.colors[bound].guest_size))
                throw std::runtime_error(
                    "Multi-target constant-alpha replay requires color attachments disjoint from "
                    "depth/stencil resources");
            if (multi_target_alpha_emulation)
                for (u32 previous = 0; previous < bound; ++previous)
                    if (resources.Aliases(request.colors[previous].guest_address,
                                          request.colors[previous].guest_size,
                                          request.colors[bound].guest_address,
                                          request.colors[bound].guest_size))
                        throw std::runtime_error("Multi-target constant-alpha replay requires "
                                                 "disjoint color attachments");

            const auto blend_slot = blend_state_slot(slot);
            auto target = blend.RenderTarget[blend_slot];
            if (target.RenderTargetWriteMask > static_cast<UINT8>(D3D12_COLOR_WRITE_ENABLE_ALL))
                throw std::runtime_error(
                    "Constant-alpha fallback requires a valid color write mask");
            zero_write_slots[slot] = target.RenderTargetWriteMask == 0;
            if (zero_write_slots[slot])
                continue;
            if (multi_target_alpha_emulation && target.LogicOpEnable)
                throw std::runtime_error("Multi-target constant-alpha replay requires active "
                                         "targets without logic operations");
            if (target.BlendEnable &&
                (secondary(target.SrcBlend) || secondary(target.DestBlend) ||
                 secondary(target.SrcBlendAlpha) || secondary(target.DestBlendAlpha)))
                throw std::runtime_error(
                    "Constant-alpha fallback conflicts with guest dual-source blend factors");
            if (target.BlendEnable &&
                !BlendOutputRemapPolicy::SupportsDualSourceBlendOperations(
                    static_cast<u32>(target.BlendOp), static_cast<u32>(target.BlendOpAlpha),
                    static_cast<u32>(D3D12_BLEND_OP_ADD), static_cast<u32>(D3D12_BLEND_OP_SUBTRACT),
                    static_cast<u32>(D3D12_BLEND_OP_REV_SUBTRACT)))
                throw std::runtime_error(
                    "D3D12 dual-source fallback supports only ADD/SUBTRACT/REV_SUBTRACT blend ops");

            const auto format = ConvertImageFormat(request.colors[bound].pixel_format);
            D3D12_FEATURE_DATA_FORMAT_SUPPORT format_support{format};
            const HRESULT format_query = device.Device()->CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT, &format_support, sizeof(format_support));
            const bool blendable = (format_support.Support1 & D3D12_FORMAT_SUPPORT1_BLENDABLE) != 0;
            const bool direct_integer_format =
                request.colors[bound].pixel_format == vk::Format::eR32G32B32A32Uint ||
                request.colors[bound].pixel_format == vk::Format::eR32G32B32A32Sint;
            if (FAILED(format_query) ||
                (format_support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) == 0 ||
                (target.BlendEnable && !blendable))
                throw std::runtime_error("Constant-alpha fallback requires RTV support and "
                                         "blendability for blended targets");
            alpha_active_targets.push_back(
                {slot, static_cast<u32>(format), static_cast<u8>(target.RenderTargetWriteMask),
                 blendable, target.BlendEnable != FALSE, direct_integer_format});

            bool uses_secondary{};
            if (target.BlendEnable) {
                for (auto* factor : {&target.SrcBlend, &target.DestBlend, &target.SrcBlendAlpha,
                                     &target.DestBlendAlpha}) {
                    if (*factor == D3D12_BLEND_ALPHA_FACTOR) {
                        *factor = D3D12_BLEND_SRC1_COLOR;
                        uses_secondary = true;
                    } else if (*factor == D3D12_BLEND_INV_ALPHA_FACTOR) {
                        *factor = D3D12_BLEND_INV_SRC1_COLOR;
                        uses_secondary = true;
                    }
                }
            } else {
                target.SrcBlend = target.SrcBlendAlpha = D3D12_BLEND_ONE;
                target.DestBlend = target.DestBlendAlpha = D3D12_BLEND_ZERO;
                target.BlendOp = target.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            }
            alpha_output_blends.push_back(target);
            alpha_output_uses_secondary.push_back(uses_secondary);
        }
        if (alpha_active_targets.empty())
            throw std::runtime_error("Constant-alpha fallback has no writable color targets");
        blend.RenderTarget[0] = alpha_output_blends.front();
        blend.IndependentBlendEnable = FALSE;
    }
    if (!request.fragment.code.empty()) {
        fragment.emplace(compile_stage(std::move(translated_fragment), end_bindings, false,
                                       request.samples > 1, sample_iterations > 1, false, false));
        if (std::any_of(packed_output_formats.begin(), packed_output_formats.end(),
                        [](auto format) { return format != DXGI_FORMAT_UNKNOWN; }))
            fragment->binary =
                shaders.CompilePackedColorOutput(*fragment->binary, packed_output_formats,
                                                 packed_output_masks, packed_output_packed_formats);
        if (constant_alpha_emulation) {
            const auto base_fragment = fragment->binary;
            const auto stage_outputs = shaders.StageOutputs(*base_fragment);
            std::vector<BlendOutputRemapPolicy::ShaderOutput> color_outputs;
            for (const auto& output : stage_outputs) {
                if (output.semantic != "SV_Target" ||
                    (output.index < zero_write_slots.size() && zero_write_slots[output.index]))
                    continue;
                color_outputs.push_back(
                    {output.index, output.component_mask, output.integer, output.signed_integer});
            }
            if (color_outputs.size() != alpha_active_targets.size())
                throw std::runtime_error(
                    "Constant-alpha fallback cannot remap additional or ambiguous fragment color "
                    "outputs");
            if (alpha_active_targets.size() == 1) {
                const auto plan = BlendOutputRemapPolicy::TryPlanSingleTargetToSlotZero(
                    alpha_active_targets, color_outputs, false);
                if (!plan.supported)
                    throw std::runtime_error("Constant-alpha fallback requires one matching, "
                                             "fully reflected float4 guest output");
                alpha_output_remaps.push_back(plan);
            } else {
                const auto plan = BlendOutputRemapPolicy::TryPlanMultipleTargetsToSlotZero(
                    alpha_active_targets, color_outputs, false,
                    static_cast<u32>(DXGI_FORMAT_R32G32B32A32_UINT),
                    static_cast<u32>(DXGI_FORMAT_R32G32B32A32_SINT));
                if (!plan.supported || plan.count != alpha_active_targets.size())
                    throw std::runtime_error(
                        "Multi-target constant-alpha fallback requires matching full float4 "
                        "outputs "
                        "or unblended type-matched int4 outputs for every active target");
                alpha_output_remaps.assign(plan.passes.begin(), plan.passes.begin() + plan.count);
            }
            for (u32 pass = 0; pass < alpha_output_remaps.size(); ++pass) {
                const auto& remap = alpha_output_remaps[pass];
                if (remap.format != alpha_active_targets[pass].format ||
                    remap.write_mask != alpha_active_targets[pass].write_mask)
                    throw std::runtime_error(
                        "Constant-alpha remap changed guest format or write mask");
                const auto primary_output =
                    std::ranges::find_if(stage_outputs, [&](const auto& output) {
                        return output.semantic == "SV_Target" && output.index == remap.guest_slot;
                    });
                if (primary_output == stage_outputs.end())
                    throw std::runtime_error("Constant-alpha fallback lost guest output metadata");
                std::optional<float> secondary_alpha;
                if (alpha_output_uses_secondary[pass])
                    secondary_alpha = request.blend_factor[3];
                alpha_output_variants.push_back(shaders.CompileBlendOutputRemap(
                    *base_fragment, *primary_output, secondary_alpha));
            }
            fragment->binary = alpha_output_variants.front();
        }
        stages.push_back(&*fragment);
    } else if (std::ranges::any_of(request.color_slots, [&](u32 slot) {
                   const u32 blend_slot = PackedImageCapabilities::EffectiveColorTargetSlot(
                       request.blend.IndependentBlendEnable != FALSE, slot);
                   return request.blend.RenderTarget[blend_slot].RenderTargetWriteMask != 0;
               }))
        throw std::runtime_error("D3D12 color rendering requires a fragment shader");
    if (multi_target_alpha_emulation) {
        for (const auto* stage : stages) {
            const auto& info = stage->info;
            const bool writes_guest_memory =
                info.uses_dma || info.has_storage_images || info.uses_buffer_atomic_float_min_max ||
                info.uses_image_atomic_float_min_max ||
                std::ranges::any_of(info.buffers,
                                    [](const auto& buffer) { return buffer.is_written; }) ||
                std::ranges::any_of(info.images, [](const auto& image) {
                    return image.is_written || image.is_atomic;
                });
            const bool invocation_sensitive =
                info.uses_shader_clock || info.uses_lane_id || info.uses_group_quad ||
                info.uses_group_shuffle || info.uses_group_ballot ||
                info.loads.GetAny(Shader::IR::Attribute::SubgroupLtMask) ||
                info.loads.Get(Shader::IR::Attribute::IsHelperInvocation);
            const bool coverage_outputs = info.has_discard ||
                                          info.stores.Get(Shader::IR::Attribute::Depth) ||
                                          info.stores.Get(Shader::IR::Attribute::SampleMask) ||
                                          info.stores.Get(Shader::IR::Attribute::StencilRef);
            const bool sample_semantics =
                info.loads.Get(Shader::IR::Attribute::SampleIndex) ||
                info.loads.GetAny(Shader::IR::Attribute::BaryCoordNoPerspSample) ||
                info.loads.GetAny(Shader::IR::Attribute::BaryCoordSmoothSample) ||
                info.loads.Get(Shader::IR::Attribute::PackedAncillary);
            const bool attachment_selection =
                info.stores.Get(Shader::IR::Attribute::RenderTargetIndex) ||
                info.stores.Get(Shader::IR::Attribute::ViewportIndex);
            if (writes_guest_memory || invocation_sensitive || coverage_outputs ||
                sample_semantics || attachment_selection)
                throw std::runtime_error(
                    "Multi-target constant-alpha replay cannot preserve shader side effects, "
                    "coverage, sample or invocation-dependent behavior");
        }
    }
    if (stencil_replay && fragment) {
        const auto& info = fragment->info;
        bool depth_stencil_feedback = false;
        if (request.depth_image) {
            for (const auto& range : GetShaderResourceRanges(info)) {
                const auto aliases = [&](VAddr address, u64 size) {
                    return resources.Aliases(address, size, range.address, range.size);
                };
                if (aliases(request.depth_image->guest_address, request.depth_image->guest_size) ||
                    aliases(request.depth_image->stencil_addr, request.depth_image->stencil_size) ||
                    aliases(request.depth_read_address, request.depth_image->guest_size) ||
                    aliases(request.stencil_read_address, request.depth_image->stencil_size)) {
                    depth_stencil_feedback = true;
                    break;
                }
            }
        }
        const bool invocation_sensitive =
            info.uses_shader_clock || info.uses_lane_id || info.uses_group_quad ||
            info.uses_group_shuffle || info.uses_group_ballot ||
            info.loads.GetAny(Shader::IR::Attribute::SubgroupLtMask) ||
            info.loads.Get(Shader::IR::Attribute::IsHelperInvocation);
        const bool writes_guest_memory =
            info.uses_dma || info.has_storage_images ||
            std::ranges::any_of(info.buffers,
                                [](const auto& buffer) { return buffer.is_written; }) ||
            std::ranges::any_of(
                info.images, [](const auto& image) { return image.is_written || image.is_atomic; });
        const bool sample_semantics =
            info.loads.Get(Shader::IR::Attribute::SampleIndex) ||
            info.loads.GetAny(Shader::IR::Attribute::BaryCoordNoPerspSample) ||
            info.loads.GetAny(Shader::IR::Attribute::BaryCoordSmoothSample) ||
            info.loads.Get(Shader::IR::Attribute::PackedAncillary);
        if (!ManualStencil::SupportsSingleSampleRasterReplay(
                request.samples, request.alpha_to_coverage, expanded_stencil_replay,
                request.sample_shading || request.sample_iterations > 1, sample_semantics))
            throw std::runtime_error(
                "Ordered stencil updates cannot preserve guest sample-frequency semantics");
        if (depth_stencil_feedback)
            throw std::runtime_error(
                "Ordered stencil updates cannot preserve guest depth/stencil feedback");
        if (writes_guest_memory)
            throw std::runtime_error(
                "Ordered stencil updates cannot preserve guest fragment storage side-effect order");
        if (invocation_sensitive)
            throw std::runtime_error(
                "Ordered stencil updates cannot preserve guest helper/wave/lane/clock semantics");
        if (!ManualStencil::SupportsFragmentReplay(
                {.has_discard = info.has_discard,
                 .writes_guest_memory = writes_guest_memory,
                 .writes_depth = info.stores.Get(Shader::IR::Attribute::Depth),
                 .writes_sample_mask = info.stores.Get(Shader::IR::Attribute::SampleMask),
                 .writes_stencil_ref = info.stores.Get(Shader::IR::Attribute::StencilRef),
                 .depth_stencil_feedback = depth_stencil_feedback,
                 .invocation_sensitive = invocation_sensitive}))
            throw std::runtime_error(
                "Ordered stencil updates require capture of fragment coverage/depth exports");
    }
    PrepareContext(stages);
    // Dropped windows only run the internal GS. Don't change observable
    // guest wave grouping, memory effects or atomics by selecting this variant.
    if (quad_strip_windows && std::ranges::any_of(stages, [](const auto* stage) {
            const auto& info = stage->info;
            return info.uses_dma || info.has_storage_images || info.uses_shader_clock ||
                   info.uses_lane_id || info.uses_group_quad || info.uses_group_shuffle ||
                   info.uses_group_ballot ||
                   info.loads.GetAny(Shader::IR::Attribute::SubgroupLtMask) ||
                   info.loads.Get(Shader::IR::Attribute::IsHelperInvocation) ||
                   std::ranges::any_of(info.images,
                                       [](const auto& image) { return image.is_atomic; });
        }))
        throw GpuDrawFallback{};
    if (request.indirect &&
        (request.geometry || request.hull ||
         (request.quad_strip && !gpu_quad_strip && !quad_strip_windows) || request.clear_depth ||
         request.clear_stencil || std::ranges::any_of(stages, [](const auto* stage) {
             return std::ranges::any_of(stage->info.buffers,
                                        [](const auto& buffer) { return buffer.is_written; }) ||
                    std::ranges::any_of(stage->info.images,
                                        [](const auto& image) { return image.is_written; });
         })))
        throw GpuDrawFallback{};
    phase("runtime_bindings");
    ResourceBindings bindings{device,
                              resources,
                              images,
                              stages,
                              request.strmout,
                              &resource_descriptors,
                              &sampler_descriptors,
                              coordinator != nullptr,
                              shaders.DescriptorTier(),
                              shaders.FeatureLevel11_1OrHigher()};
    Shader::Gcn::FetchShaderData fetch;
    if (!vertex.info.has_inline_fetch_shader)
        Shader::Gcn::ParseFetchShader(vertex.info, fetch);
    if (ordinal_restart && std::ranges::any_of(fetch.attributes, [](const auto& attribute) {
            return attribute.GetStepRate() == Shader::Gcn::VertexAttribute::None;
        }))
        throw std::runtime_error(
            "D3D12 ordinal adjacency restart requires shader-based per-vertex fetch");
    std::vector<AmdGpu::Buffer> vertex_sharps;
    const auto binding_ranges = bindings.AccessRanges(request.border_colors);
    auto access_ranges = binding_ranges;
    for (const auto& attribute : fetch.attributes) {
        const auto sharp = attribute.GetSharp(vertex.info);
        vertex_sharps.push_back(sharp);
        access_ranges.push_back(
            {sharp.base_address, u64(sharp.num_records) * std::max<u32>(1, sharp.stride)});
    }
    if (multi_target_alpha_emulation && request.depth_image) {
        const bool binding_alias = std::ranges::any_of(access_ranges, [&](const auto& range) {
            return aliases_depth_stencil(range.address, range.size);
        });
        const bool index_alias = (request.index_address || request.index_buffer_bound) &&
                                 aliases_depth_stencil(index_range.address, index_range.size);
        if (binding_alias || index_alias)
            throw std::runtime_error(
                "Multi-target constant-alpha replay rejects shader, vertex or index reads that "
                "alias depth/stencil");
    }
    if (request.index_address || request.index_buffer_bound)
        access_ranges.push_back(index_range);
    for (const auto& color : request.colors)
        access_ranges.push_back({color.guest_address, color.guest_size});
    if (request.depth_image) {
        const auto& depth = *request.depth_image;
        access_ranges.push_back({depth.guest_address, depth.guest_size});
        access_ranges.push_back({depth.stencil_addr, depth.stencil_size});
        access_ranges.push_back({request.depth_read_address, depth.guest_size});
        access_ranges.push_back({request.stencil_read_address, depth.stencil_size});
    }
    if (!request.color_clear_buffers.empty() &&
        request.color_clear_buffers.size() != request.colors.size())
        throw std::runtime_error("D3D12 CMASK descriptors do not match color targets");
    for (const auto& buffer : request.color_clear_buffers) {
        if (!buffer.info.fast_clear || !buffer.cmask_base_address)
            continue;
        const auto address = buffer.CmaskAddress();
        const auto size = CmaskBytes(buffer);
        if (multi_target_alpha_emulation && aliases_depth_stencil(address, size))
            throw std::runtime_error(
                "Multi-target constant-alpha replay rejects CMASK metadata that aliases "
                "depth/stencil");
        access_ranges.push_back({address, size});
    }
    std::vector<ResourceCache::Range> gpu_ranges;
    if (request.indirect) {
        const auto& indirect = *request.indirect;
        if (!indirect.count)
            throw std::runtime_error("Invalid D3D12 GPU indirect draw count");
        const u64 argument_bytes =
            u64(indirect.count - 1) * indirect.stride + (indirect.indexed ? 20 : 16);
        if (argument_bytes > 16ULL * 1024 * 1024)
            throw std::runtime_error("Invalid D3D12 GPU indirect draw count");
        gpu_ranges.push_back({indirect.address, argument_bytes});
        gpu_ranges.push_back({indirect.count_address, indirect.count_address ? 4u : 0u});
    }
    if (gpu_quad_strip || gpu_custom_restart || gpu_packed_swap ||
        (index_expansion && !index_fetch.address &&
         (request.index_address || request.index_buffer_bound)))
        gpu_ranges.push_back(gpu_index_range);
    access_ranges.insert(access_ranges.end(), gpu_ranges.begin(), gpu_ranges.end());
    resources.BeginBatch();
    BeginImages();
    phase("runtime_sync");
    auto cpu_ranges = bindings.CpuRanges(request.border_colors);
    for (const auto& sharp : vertex_sharps)
        cpu_ranges.push_back(
            {sharp.base_address, u64(sharp.num_records) * std::max<u32>(1, sharp.stride)});
    if (!gpu_packed_swap && !gpu_quad_strip && !gpu_custom_restart &&
        (!index_fetch.address || programmable_strip_cut) &&
        (request.index_address || request.index_buffer_bound))
        cpu_ranges.push_back(index_range);
    for (u32 i = 0; i < request.color_clear_buffers.size(); ++i) {
        const auto& buffer = request.color_clear_buffers[i];
        if (buffer.info.fast_clear && buffer.cmask_base_address)
            cpu_ranges.push_back({request.colors[i].guest_address, request.colors[i].guest_size});
    }
    if (request.depth_image &&
        ((request.depth_read_address &&
          request.depth_read_address != request.depth_image->guest_address) ||
         (request.stencil_read_address &&
          request.stencil_read_address != request.depth_image->stencil_addr))) {
        cpu_ranges.push_back({request.depth_image->guest_address, request.depth_image->guest_size});
        cpu_ranges.push_back(
            {request.depth_image->stencil_addr, request.depth_image->stencil_size});
        cpu_ranges.push_back({request.depth_read_address, request.depth_image->guest_size});
        cpu_ranges.push_back({request.stencil_read_address, request.depth_image->stencil_size});
    }
    SynchronizeImages(cpu_ranges, true);
    SynchronizeImages(gpu_ranges, true);
    auto image_ranges = bindings.ImageRanges();
    for (const auto& color : request.colors)
        image_ranges.push_back({color.guest_address, color.guest_size});
    if (request.depth_image) {
        image_ranges.push_back(
            {request.depth_image->guest_address, request.depth_image->guest_size});
        image_ranges.push_back(
            {request.depth_image->stencil_addr, request.depth_image->stencil_size});
    }
    for (const auto& buffer : request.color_clear_buffers)
        if (buffer.info.fast_clear && buffer.cmask_base_address)
            image_ranges.push_back({buffer.CmaskAddress(), CmaskBytes(buffer)});
    const bool raw_image_overlap =
        images.HasDirtyImages() && std::ranges::any_of(image_ranges, [&](const auto& range) {
            return resources.HasPendingWrites(range.address, range.size);
        });
    SynchronizeBuffers(image_ranges, true);
    const auto can_migrate = [&](const ImageCache::Image& destination) {
        // Don't switch backing underneath another attachment, shader view, or buffer
        // used by this draw, even if it is read-only.
        return !raw_image_overlap &&
               HasExclusiveAttachmentRanges(resources, destination, image_ranges, cpu_ranges,
                                            gpu_ranges);
    };
    phase("runtime_image_views");
    bindings.PrepareImages(
        [&](ImageCache::Image& source, ImageCache::Image& destination) {
            return (!source.info.props.is_depth || source.msaa) &&
                   !destination.info.props.is_depth && can_migrate(destination) &&
                   MigrateResidentImage(source, destination);
        },
        [&](const ImageCache::Image& source) {
            return can_migrate(source) && CanReadResidentColorMip(source);
        });

    const ImageCache::ImageMigration migrate_attachment = [&](ImageCache::Image& source,
                                                              ImageCache::Image& destination) {
        // Reinterpretation generates depth at the standard sample positions.
        // Fall back to guest memory if the draw needs a programmable pattern.
        const bool color_msaa_depth =
            !source.info.props.is_depth && destination.info.props.is_depth && destination.msaa;
        return (!color_msaa_depth || request.sample_positions.empty()) &&
               can_migrate(destination) && MigrateResidentImage(source, destination);
    };

    std::array<ImageCache::Image*, 8> colors{};
    std::array<DXGI_FORMAT, 8> color_view_formats{};
    u32 num_render_targets = 0;
    VAddr jitter_address{};
    for (u32 bound = 0; bound < request.colors.size(); ++bound) {
        const auto& info = request.colors[bound];
        const u32 slot = request.color_slots[bound];
        if (slot >= 8 || bound >= request.color_base_slice.size())
            throw std::runtime_error("Invalid D3D12 guest color slot mapping");
        const auto blend_slot = PackedImageCapabilities::EffectiveColorTargetSlot(
            request.blend.IndependentBlendEnable != FALSE, slot);
        const auto& blend_target = request.blend.RenderTarget[blend_slot];
        const bool depth_enabled =
            bool(request.depth_image) || request.depth.DepthEnable || request.depth.StencilEnable;
        if (draw_enabled && info.pixel_format == vk::Format::eA2B10G10R10SintPack32) {
            const PackedImageCapabilities::A2SintRenderTargetUse usage{
                .format_is_a2_sint = true,
                .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                .samples = request.samples,
                .blending_enabled = blend_target.BlendEnable != FALSE,
                .logic_op_enabled = blend_target.LogicOpEnable != FALSE,
                .logic_op_codec_available = true,
                .depth_enabled = depth_enabled,
                .alpha_to_coverage_enabled = request.alpha_to_coverage,
            };
            if (!PackedImageCapabilities::CanUseA2SintRenderTarget(usage))
                throw std::runtime_error(
                    "D3D12 A2B10G10R10 SINT draws require supported 2D output without "
                    "blending, depth/stencil or alpha-to-coverage; logic-op remains single-sample "
                    "and uses the packed A2 codec");
        }
        if (draw_enabled && info.pixel_format == vk::Format::eA2B10G10R10SnormPack32 &&
            blend_target.LogicOpEnable) {
            const PackedImageCapabilities::A2SnormLogicOpUse usage{
                .format_is_a2_snorm = true,
                .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                .samples = request.samples,
                .render_target_enabled = true,
                .logic_op_enabled = true,
                .logic_op_codec_available = true,
                .blending_enabled = blend_target.BlendEnable != FALSE,
                .depth_enabled = depth_enabled,
                .unordered_access = false,
                .alpha_to_coverage_enabled = request.alpha_to_coverage,
            };
            if (!PackedImageCapabilities::CanUseA2SnormLogicOp(usage))
                throw std::runtime_error(
                    "D3D12 A2 SNORM logic-op requires a 2D RTV, codec support and a valid sample "
                    "count; blending, depth/stencil, UAV and alpha-to-coverage are unsupported");
        }
        if (draw_enabled && packed_a2_snorm_outputs[slot]) {
            const PackedImageCapabilities::A2SnormRenderTargetUse usage{
                .format_is_a2_snorm = true,
                .texture_2d = IsImage2D(info.type) && !info.props.is_volume,
                .samples = request.samples,
                .render_target_enabled = true,
                .codec_available = true,
                .blending_enabled = blend_target.BlendEnable != FALSE,
                .logic_op_enabled = blend_target.LogicOpEnable != FALSE,
                .depth_enabled = depth_enabled,
                .native_depth_stencil_path = native_depth_stencil_path,
                .unordered_access = false,
                .alpha_to_coverage_enabled = request.alpha_to_coverage,
                .has_color_writes = packed_output_masks[slot] != 0,
            };
            if (!PackedImageCapabilities::CanUseA2SnormRenderTarget(usage))
                throw std::runtime_error(
                    "D3D12 A2 SNORM packed output requires a 2D color target with a supported "
                    "sample count "
                    "with a nonzero write mask and a compatible native DSV path, without "
                    "blending, logic-op, depth-bounds/replay, UAV or alpha-to-coverage");
        }
        bindings.ValidateTargetRange(info.guest_address, info.guest_size,
                                     draw_enabled && blend_target.RenderTargetWriteMask != 0, true);
        colors[slot] = &images.GetImage(
            info, ConvertImageFormat(info.pixel_format), D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            request.color_base_slice[bound], 0, logic_formats[slot] != DXGI_FORMAT_UNKNOWN,
            packed_a2_snorm_outputs[slot] ? packed_output_masks[slot] : logic_masks[slot],
            blend_target.BlendEnable != FALSE, depth_enabled, request.alpha_to_coverage,
            packed_a2_snorm_outputs[slot], migrate_attachment);
        color_view_formats[slot] =
            logic_formats[slot] != DXGI_FORMAT_UNKNOWN ? DXGI_FORMAT_R32G32B32A32_UINT
            : packed_a2_snorm_outputs[slot]            ? DXGI_FORMAT_R32G32B32A32_UINT
                                                       : ConvertImageFormat(info.pixel_format);
        num_render_targets = std::max(num_render_targets, slot + 1);
        if (!jitter_address) {
            jitter_address = info.guest_address;
        }
    }
    if (multi_target_alpha_emulation)
        for (const auto& remap : alpha_output_remaps)
            if (color_view_formats[remap.guest_slot] != static_cast<DXGI_FORMAT>(remap.format))
                throw std::runtime_error(
                    "Multi-target constant-alpha replay requires an unchanged native RTV format");
    const u32 native_num_render_targets = alpha_output_remaps.empty() ? num_render_targets : 1;
    ImageCache::Image* depth{};
    const bool depth_draw_written = draw_enabled && request.depth.DepthEnable &&
                                    request.depth.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL;
    const bool depth_written = depth_draw_written || request.clear_depth;
    const auto keeps_stencil = [](const D3D12_DEPTH_STENCILOP_DESC& face) {
        return face.StencilFailOp == D3D12_STENCIL_OP_KEEP &&
               face.StencilDepthFailOp == D3D12_STENCIL_OP_KEEP &&
               face.StencilPassOp == D3D12_STENCIL_OP_KEEP;
    };
    const bool valid_keep_only = request.faces.empty() && keeps_stencil(request.depth.FrontFace) &&
                                 keeps_stencil(request.depth.BackFace);
    const bool stencil_draw_written = draw_enabled && request.depth.StencilEnable &&
                                      request.depth.StencilWriteMask != 0 && !valid_keep_only;
    const bool stencil_written = stencil_draw_written || request.clear_stencil;
    const bool depth_feedback_sample_pattern =
        request.samples == 1 || request.sample_positions.empty();
    const bool allow_depth_feedback =
        draw_enabled && request.depth_image && depth_feedback_sample_pattern &&
        !request.clear_depth &&
        (!depth_draw_written || !(request.dsv_flags & D3D12_DSV_FLAG_READ_ONLY_DEPTH)) &&
        !stencil_replay && request.faces.empty() &&
        (!stencil_draw_written || !(request.dsv_flags & D3D12_DSV_FLAG_READ_ONLY_STENCIL)) &&
        (!request.depth_read_address ||
         request.depth_read_address == request.depth_image->guest_address);
    if (request.depth_image) {
        if (request.depth_image->num_samples != request.samples)
            throw std::runtime_error("Guest raster and depth sample counts do not match");
        if (request.depth_image->guest_address) {
            bindings.ValidateTargetRange(request.depth_image->guest_address,
                                         request.depth_image->guest_size, depth_written,
                                         allow_depth_feedback);
        }
        if (request.depth_read_address) {
            bindings.ValidateTargetRange(request.depth_read_address,
                                         request.depth_image->guest_size, depth_written,
                                         allow_depth_feedback);
        }
        if (request.depth_image->stencil_addr) {
            bindings.ValidateTargetRange(request.depth_image->stencil_addr,
                                         request.depth_image->stencil_size, stencil_written);
        }
        if (request.stencil_read_address) {
            bindings.ValidateTargetRange(request.stencil_read_address,
                                         request.depth_image->stencil_size, stencil_written);
        }
        depth = &images.GetImage(*request.depth_image,
                                 ConvertImageFormat(request.depth_image->pixel_format),
                                 D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, request.depth_base_layer,
                                 0, false, 15, false, false, false, false, migrate_attachment);
        if (multi_target_alpha_emulation && request.depth.DepthEnable && !depth->has_depth)
            throw std::runtime_error(
                "Multi-target constant-alpha replay requires a depth plane for depth testing");
        if ((request.depth.StencilEnable || request.clear_stencil) && !depth->has_stencil)
            throw std::runtime_error("D3D12 stencil operation requires stencil plane");
        if (request.clear_depth && !depth->has_depth)
            throw std::runtime_error("D3D12 depth clear requires depth plane");
    }
    const auto render_area = GetRenderArea(colors, depth);
    auto scissors = ClipScissors(request.scissors, request.viewport_count, render_area);
    if (request.rasterizer_discard)
        for (auto& scissor : scissors)
            scissor = RasterizerDiscardPolicy::EmptyScissor(scissor);
    const bool single_layer_stencil_attachment =
        depth && ManualStencil::SupportsSingleLayerAttachment(
                     depth->has_stencil, depth->native_layers, depth->info.resources.levels);
    if (stencil_replay && !single_layer_stencil_attachment)
        throw std::runtime_error("Ordered stencil updates require a single stencil layer");
    const auto synchronize_sample_positions = [&](ImageCache::Image* image) {
        if (!image || !image->msaa)
            return;
        const auto& previous = image->sample_positions;
        const auto& next = request.sample_positions;
        if (previous.size() == next.size() &&
            (previous.empty() || std::memcmp(previous.data(), next.data(),
                                             previous.size() * sizeof(D3D12_SAMPLE_POSITION)) == 0))
            return;
        const std::array<ResourceCache::Range, 2> ranges{
            {{image->info.guest_address, image->info.guest_size},
             {image->info.stencil_addr, image->info.stencil_size}}};
        SynchronizeImages(ranges, true);
    };
    for (auto* color : colors)
        synchronize_sample_positions(color);
    synchronize_sample_positions(depth);
    // access_ranges was collected before the resident mip owners were selected.
    bindings.AppendResidentMipRanges(access_ranges);
    phase("runtime_ownership");
    const auto memory_access = acquire_memory ? acquire_memory(access_ranges) : nullptr;
    phase("runtime_buffer_views");
    if (!memory_access && bindings.HasResidentColorMips())
        bindings.PrepareImages();
    for (u32 i = 0; i < request.color_clear_buffers.size(); ++i)
        MaterializeColorClearImpl(request.color_clear_buffers[i], request.colors[i]);
    bindings.PrepareBuffers();
    resources.PrepareViews(bindings.BufferRanges());
    std::vector<ResourceCache::View> gpu_views;
    if (draw_enabled &&
        (request.indirect || index_expansion || gpu_packed_swap || gpu_custom_restart)) {
        resources.PrepareViews(gpu_ranges);
        gpu_views = resources.GetViews(gpu_ranges);
        for (const auto& view : gpu_views)
            if (view.buffer && std::ranges::any_of(view.segments, [&](const auto& segment) {
                    return segment.offset != view.offset + segment.address - view.guest_address;
                }))
                throw GpuDrawFallback{};
        const bool quad_gpu_read =
            index_expansion &&
            index_expansion->mode == GpuCommands::Expansion::QuadStripAdjacency &&
            request.index_buffer_bound && !index_fetch.address;
        if (gpu_packed_swap || gpu_quad_strip || gpu_custom_restart || quad_gpu_read) {
            if (gpu_views.empty())
                throw GpuDrawFallback{};
            const auto& index_view = gpu_views.back();
            if (!index_view.buffer || index_view.guest_address != gpu_index_range.address ||
                index_view.size != gpu_index_range.size || (index_view.offset & 3) ||
                index_view.offset > UINT32_MAX - gpu_index_range.size)
                throw GpuDrawFallback{};
        }
        gpu_commands.Initialize(device, shaders);
        const u32 index_elements =
            gpu_quad_strip       ? GpuCommands::IndirectQuadStripIndexCount(request.index_capacity)
            : gpu_custom_restart ? request.index_capacity
            : gpu_packed_swap    ? u32(gpu_index_range.size / 4)
            : index_expansion    ? index_expansion->output_count
                                 : 0;
        gpu_commands.Prepare(
            request.indirect ? IndirectBatchPolicy::At(request.indirect->count, 0).count : 0,
            index_elements);
    }
    u64 input_bytes{};
    const auto upload_contents = [&](std::span<const u8> contents) -> ID3D12Resource* {
        const u64 size = contents.size();
        if (!size || size > 16ULL * 1024 * 1024)
            throw std::runtime_error("D3D12 input buffer exceeds upload budget");
        if (input_bytes + ((size + 65535) & ~u64{65535}) > 64ULL * 1024 * 1024)
            throw std::runtime_error("D3D12 draw inputs exceed upload budget");
        auto resource = transfer_pool->Acquire(size, D3D12_HEAP_TYPE_UPLOAD);
        input_bytes += resource.AllocationBytes();
        void* mapped;
        const D3D12_RANGE empty{0, 0};
        winrt::check_hresult(resource->Map(0, &empty, &mapped));
        std::memcpy(mapped, contents.data(), contents.size());
        const D3D12_RANGE written{0, static_cast<SIZE_T>(size)};
        resource->Unmap(0, &written);
        auto* output = resource.Get();
        input_resources.push_back(std::move(resource));
        return output;
    };
    inputs.BeginBatch();
    struct InputUpload {
        ResourceCache::View view;
        bool copy;
    };
    std::vector<InputUpload> pending_inputs;
    const auto upload_input = [&](VAddr address, u64 size) -> D3D12_GPU_VIRTUAL_ADDRESS {
        if (!size || size > 16ULL * 1024 * 1024 || address > UINT64_MAX - size)
            throw std::runtime_error("Invalid D3D12 guest input buffer");
        bindings.ValidateInputRange(address, size);
        const ResourceCache::Range range{address, size};
        if (size <= 4096 && !resources.HasPendingWrites(address, size)) {
            std::vector<u8> contents(size);
            read(address, contents);
            return upload_contents(contents)->GetGPUVirtualAddress();
        }
        auto view = inputs.GetViews({&range, 1}).front();
        if (!view.buffer || view.offset % alignof(u32) != 0 ||
            std::ranges::any_of(view.segments, [&](const auto& part) {
                return part.offset != view.offset + part.address - address;
            })) {
            SynchronizeBuffers({&range, 1}, false);
            std::vector<u8> contents(size);
            read(address, contents);
            return upload_contents(contents)->GetGPUVirtualAddress();
        }
        const bool copy = resources.CopyResident(address, size, *view.buffer, view.offset, nullptr);
        if (!copy)
            SynchronizeBuffers({&range, 1}, false);
        const auto allocation = (size + 65535) & ~u64{65535};
        if (input_bytes + allocation > 64ULL * 1024 * 1024)
            throw std::runtime_error("D3D12 draw inputs exceed upload budget");
        input_bytes += allocation;
        pending_inputs.push_back({view, copy});
        return view.buffer->native->GetGPUVirtualAddress() + view.offset;
    };
    D3D12_GPU_VIRTUAL_ADDRESS empty_input_address{};
    const auto empty_input = [&] {
        if (!empty_input_address) {
            const std::array<u32, 1> zero{};
            empty_input_address =
                upload_contents({reinterpret_cast<const u8*>(zero.data()), sizeof(zero)})
                    ->GetGPUVirtualAddress();
        }
        return empty_input_address;
    };
    if (fetch.attributes.size() > D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT)
        throw std::runtime_error("Guest fetch shader exceeds D3D12 input slots");
    std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
    std::vector<D3D12_VERTEX_BUFFER_VIEW> vertices;
    for (u32 index = 0; index < fetch.attributes.size(); ++index) {
        const auto& attribute = fetch.attributes[index];
        const auto sharp = vertex_sharps[index];
        const u64 size = u64(sharp.num_records) * std::max<u32>(1, sharp.stride);
        const bool has_input = sharp.base_address && size;
        const auto buffer = has_input ? upload_input(sharp.base_address, size) : empty_input();
        const bool per_instance = attribute.GetStepRate() != Shader::Gcn::VertexAttribute::None;
        u32 step{};
        switch (attribute.GetStepRate()) {
        case Shader::Gcn::VertexAttribute::None:
            break;
        case Shader::Gcn::VertexAttribute::Plain:
            step = 1;
            break;
        case Shader::Gcn::VertexAttribute::OverStepRate0:
            step = request.vertex_runtime.sw.vs.step_rate_0;
            break;
        case Shader::Gcn::VertexAttribute::OverStepRate1:
            step = request.vertex_runtime.sw.vs.step_rate_1;
            break;
        default:
            step = 1;
            break;
        }
        elements.push_back({"TEXCOORD", index,
                            ConvertFormat(Vulkan::LiverpoolToVK::SurfaceFormat(
                                sharp.GetDataFmt(), sharp.GetNumberFmt())),
                            index, 0,
                            per_instance ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                                         : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                            step});
        vertices.push_back({buffer, static_cast<UINT>(has_input ? size : 0), sharp.stride});
    }
    const auto read_swapped_indices = [&](bool programmable = false) {
        const auto size = index_range.size;
        if (size > 16ULL * 1024 * 1024 || index_range.address > UINT64_MAX - size)
            throw std::runtime_error("Invalid D3D12 guest index source");
        std::vector<u8> contents((size + index_unit - 1) & ~u64(index_unit - 1));
        if (size) {
            if (!programmable)
                bindings.ValidateInputRange(index_range.address, size);
            SynchronizeBuffers({&index_range, 1}, false);
            read(index_range.address, {contents.data(), size});
            SwapIndexBytes(contents, request.index_swap);
        }
        return contents;
    };
    D3D12_INDEX_BUFFER_VIEW index_view{};
    const bool indexed = index_expansion || request.index_address || request.index_buffer_bound ||
                         !request.converted_indices.empty();
    if (gpu_quad_strip) {
        index_view = {gpu_commands.Indices()->GetGPUVirtualAddress(),
                      GpuCommands::IndirectQuadStripIndexCount(request.index_capacity) * 4,
                      DXGI_FORMAT_R32_UINT};
    } else if (gpu_custom_restart) {
        index_view = {gpu_commands.Indices()->GetGPUVirtualAddress(), request.index_capacity * 4,
                      DXGI_FORMAT_R32_UINT};
    } else if (gpu_packed_swap) {
        const u64 first_byte = index_range.address - gpu_index_range.address;
        index_view = {gpu_commands.Indices()->GetGPUVirtualAddress() + first_byte,
                      u32(index_range.size), request.index_format};
    } else if (index_expansion) {
        index_view = {gpu_commands.Indices()->GetGPUVirtualAddress(),
                      index_expansion->output_count * 4, DXGI_FORMAT_R32_UINT};
    } else if (programmable_strip_cut) {
        if (request.count > 4 * 1024 * 1024)
            throw std::runtime_error("D3D12 restart index stream exceeds upload budget");
        const auto contents = read_swapped_indices(true);
        const u32 cut = index_bytes == 2 ? UINT16_MAX : UINT32_MAX;
        std::vector<u32> ordinals(request.count);
        for (u32 i = 0; i < request.count; ++i) {
            u32 index{};
            if (i < index_source_count)
                std::memcpy(&index, contents.data() + u64(i) * index_bytes + request.index_prefix,
                            index_bytes);
            ordinals[i] = index == cut ? UINT32_MAX : i;
        }
        const auto size = ordinals.size() * sizeof(u32);
        auto* buffer = upload_contents({reinterpret_cast<const u8*>(ordinals.data()), size});
        index_view = {buffer->GetGPUVirtualAddress(), static_cast<UINT>(size),
                      DXGI_FORMAT_R32_UINT};
    } else if (!request.converted_indices.empty()) {
        std::span<const u32> indices = request.converted_indices;
        std::vector<u32> resolved;
        if (request.converted_indices_are_ordinals && !index_fetch.address) {
            const auto contents = read_swapped_indices();
            resolved.resize(indices.size());
            for (size_t i = 0; i < indices.size(); ++i) {
                const u32 ordinal = indices[i];
                const u64 offset = u64(ordinal) * index_bytes + request.index_prefix;
                if (ordinal < index_source_count && offset + index_bytes <= contents.size())
                    std::memcpy(&resolved[i], contents.data() + offset, index_bytes);
            }
            indices = resolved;
        }
        const auto size = indices.size_bytes();
        auto* buffer = upload_contents({reinterpret_cast<const u8*>(indices.data()), size});
        index_view = {buffer->GetGPUVirtualAddress(), static_cast<UINT>(size),
                      DXGI_FORMAT_R32_UINT};
    } else if ((request.index_address || request.index_buffer_bound) && !index_fetch.address) {
        if (request.index_format != DXGI_FORMAT_R16_UINT &&
            request.index_format != DXGI_FORMAT_R32_UINT)
            throw std::runtime_error("Invalid guest index format");
        const u64 size = index_range.size;
        const u64 padded_size = u64(request.count) * index_bytes;
        if (size > 16ULL * 1024 * 1024 || padded_size > 16ULL * 1024 * 1024 ||
            index_range.address > UINT64_MAX - size)
            throw std::runtime_error("Invalid D3D12 guest input buffer");
        if (request.index_capacity < request.count) {
            std::vector<u8> contents(static_cast<size_t>(padded_size));
            if (size) {
                const auto source = read_swapped_indices();
                const u64 valid_size =
                    u64(std::min(request.index_capacity, request.count)) * index_bytes;
                std::memcpy(contents.data(), source.data() + request.index_prefix, valid_size);
            }
            auto* buffer = upload_contents(contents);
            index_view = {buffer->GetGPUVirtualAddress(), static_cast<UINT>(padded_size),
                          request.index_format};
        } else if (!size) {
            std::array<u32, 1> zero{};
            auto* buffer =
                upload_contents({reinterpret_cast<const u8*>(zero.data()), sizeof(zero)});
            index_view = {buffer->GetGPUVirtualAddress(), 0, request.index_format};
        } else if (request.index_swap == AmdGpu::IndexSwapMode::None) {
            bindings.ValidateInputRange(request.index_address, size);
            index_view = {
                upload_input(request.index_address, size),
                static_cast<UINT>(std::min<u64>(size, u64(request.index_capacity) * index_bytes)),
                request.index_format};
        } else {
            const auto contents = read_swapped_indices();
            auto* buffer = upload_contents(contents);
            index_view = {
                buffer->GetGPUVirtualAddress() + request.index_prefix,
                static_cast<UINT>(std::min<u64>(size - request.index_prefix,
                                                u64(request.index_capacity) * index_bytes)),
                request.index_format};
        }
    }
    D3D12_GPU_VIRTUAL_ADDRESS viewport_data{}, flat_data{};
    if (request.viewport_transform) {
        struct ViewportData {
            std::array<std::array<float, 4>, 16> xy;
            std::array<u32, 16> flags;
        } config{request.viewport_xy, request.viewport_flags};
        viewport_data = upload_contents({reinterpret_cast<const u8*>(&config), sizeof(config)})
                            ->GetGPUVirtualAddress();
    }
    if (!request.flat_vertices.empty())
        flat_data = upload_contents({reinterpret_cast<const u8*>(request.flat_vertices.data()),
                                     request.flat_vertices.size() * sizeof(u32)})
                        ->GetGPUVirtualAddress();
    std::vector<D3D12_ROOT_PARAMETER> parameters(2);
    parameters[0].ParameterType = parameters[1].ParameterType =
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    parameters[0].Constants = {0, 0, sizeof(Shader::PushData) / sizeof(u32)};
    parameters[1].Constants = {1, 0, 4};
    if (request.samples > 1) {
        D3D12_ROOT_PARAMETER masks{};
        masks.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        masks.Constants = {3, 0, 4};
        parameters.push_back(masks);
    }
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
    const u32 capture_slot = parameters.size();
    if (capture_geometry) {
        D3D12_ROOT_PARAMETER parameter{};
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameter.Descriptor = {0, 100};
        parameters.push_back(parameter);
        parameter = {};
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameter.Constants = {0, 100,
                               request.faces.empty()           ? 1u
                               : request.flat_vertices.empty() ? 4u
                                                               : 5u};
        parameters.push_back(parameter);
    }
    const u32 stencil_slot = parameters.size();
    if (stencil_replay) {
        D3D12_ROOT_PARAMETER parameter{};
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        parameter.Descriptor = {0, 101};
        parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        parameters.push_back(parameter);
        parameter = {};
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameter.Constants = {0, 101, 4};
        parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        parameters.push_back(parameter);
    }
    const u32 viewport_slot = parameters.size();
    if (request.viewport_transform) {
        D3D12_ROOT_PARAMETER parameter{};
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        parameter.Descriptor = {0, 102};
        parameter.ShaderVisibility = direct_expansion_viewport ? D3D12_SHADER_VISIBILITY_GEOMETRY
                                                               : D3D12_SHADER_VISIBILITY_VERTEX;
        parameters.push_back(parameter);
    }
    const u32 flat_slot = parameters.size();
    if (flat_data) {
        D3D12_ROOT_PARAMETER parameter{};
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameter.Descriptor = {1, 100};
        parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
        parameters.push_back(parameter);
    }
    D3D12_ROOT_SIGNATURE_DESC root_desc{};
    root_desc.NumParameters = parameters.size();
    root_desc.pParameters = parameters.data();
    root_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    if (capture_geometry)
        root_desc.Flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT;
    Microsoft::WRL::ComPtr<ID3DBlob> blob, errors;
    winrt::check_hresult(
        D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors));
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    const auto& raster_vertex =
        !domain && raster_routing.producer ? raster_routing.producer : vertex.binary;
    desc.VS = {raster_vertex->dxil.data(), raster_vertex->dxil.size()};
    if (hull) {
        const auto& raster_domain =
            raster_routing.producer ? raster_routing.producer : domain->binary;
        desc.HS = {hull->binary->dxil.data(), hull->binary->dxil.size()};
        desc.DS = {raster_domain->dxil.data(), raster_domain->dxil.size()};
    }
    if (geometry)
        desc.GS = {geometry->binary->dxil.data(), geometry->binary->dxil.size()};
    else if (rectangle)
        desc.GS = {rectangle->dxil.data(), rectangle->dxil.size()};
    else if (point_fill)
        desc.GS = {point_fill->dxil.data(), point_fill->dxil.size()};
    else if (point_expand)
        desc.GS = {point_expand->dxil.data(), point_expand->dxil.size()};
    else if (line_expand)
        desc.GS = {line_expand->dxil.data(), line_expand->dxil.size()};
    else if (raster_routing.geometry)
        desc.GS = {raster_routing.geometry->dxil.data(), raster_routing.geometry->dxil.size()};
    if (fragment)
        desc.PS = {fragment->binary->dxil.data(), fragment->binary->dxil.size()};
    else if (request.samples > 1)
        desc.PS = {images.MaskShader().data(), images.MaskShader().size()};
    desc.BlendState = blend;
    const auto logic_target = std::ranges::find_if(request.colors, [&](const auto& info) {
        const auto bound = &info - request.colors.data();
        const u32 slot = PackedImageCapabilities::EffectiveColorTargetSlot(
            request.blend.IndependentBlendEnable != FALSE, request.color_slots[bound]);
        return request.blend.RenderTarget[slot].LogicOpEnable != FALSE;
    });
    if (logic_target != request.colors.end()) {
        const auto bound = std::distance(request.colors.begin(), logic_target);
        const u32 state_slot = PackedImageCapabilities::EffectiveColorTargetSlot(
            request.blend.IndependentBlendEnable != FALSE, request.color_slots[bound]);
        const auto state = request.blend.RenderTarget[state_slot];
        for (const auto guest_slot : request.color_slots) {
            const u32 slot = PackedImageCapabilities::EffectiveColorTargetSlot(
                request.blend.IndependentBlendEnable != FALSE, guest_slot);
            if (!request.blend.RenderTarget[slot].LogicOpEnable ||
                request.blend.RenderTarget[slot].LogicOp != state.LogicOp)
                throw std::runtime_error(
                    "Guest logic operation must be shared by all color targets");
        }
        desc.BlendState.IndependentBlendEnable = FALSE;
        for (auto& target : desc.BlendState.RenderTarget) {
            target = state;
            target.BlendEnable = FALSE;
            target.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        }
    }
    if (std::ranges::any_of(packed_a2_snorm_outputs, [](bool packed) { return packed; })) {
        const auto native_masks = PackedImageCapabilities::A2SnormMrtWriteMasks(
            a2_snorm_mrt_active_slots, a2_snorm_mrt_packed_slots, a2_snorm_mrt_guest_masks);
        desc.BlendState = {};
        desc.BlendState.IndependentBlendEnable = TRUE;
        for (u32 slot = 0; slot < 8; ++slot) {
            auto& target = desc.BlendState.RenderTarget[slot];
            target.BlendEnable = FALSE;
            target.LogicOpEnable = FALSE;
            target.SrcBlend = target.SrcBlendAlpha = D3D12_BLEND_ONE;
            target.DestBlend = target.DestBlendAlpha = D3D12_BLEND_ZERO;
            target.BlendOp = target.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            target.LogicOp = D3D12_LOGIC_OP_NOOP;
            target.RenderTargetWriteMask = native_masks[slot];
        }
    }
    const auto apply_padded_color_masks = [&](D3D12_BLEND_DESC& state) {
        for (u32 bound = 0; bound < request.colors.size(); ++bound) {
            const u32 guest_slot = request.color_slots[bound];
            const u32 channels = PaddedColorChannels(request.colors[bound].pixel_format);
            if (!channels || logic_formats[guest_slot] != DXGI_FORMAT_UNKNOWN)
                continue;
            const u32 slot = alpha_output_remaps.empty() ? guest_slot : 0;
            if (!state.IndependentBlendEnable && native_num_render_targets > 1) {
                const auto shared = state.RenderTarget[0];
                std::fill(std::begin(state.RenderTarget), std::end(state.RenderTarget), shared);
                state.IndependentBlendEnable = TRUE;
            }
            state.RenderTarget[state.IndependentBlendEnable ? slot : 0].RenderTargetWriteMask &=
                static_cast<u8>((1u << channels) - 1);
        }
    };
    if (logic_target == request.colors.end())
        apply_padded_color_masks(desc.BlendState);
    desc.BlendState.AlphaToCoverageEnable = request.alpha_to_coverage;
    desc.RasterizerState = request.rasterizer;
    if (point_expand || (line_expand && request.line_primitive))
        desc.RasterizerState = NonPolygonRasterizer(desc.RasterizerState);
    desc.DepthStencilState = request.depth;
    if (valid_keep_only || !desc.DepthStencilState.StencilEnable)
        desc.DepthStencilState.StencilWriteMask = 0;
    if (!desc.DepthStencilState.DepthEnable)
        desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    if (multi_target_alpha_emulation) {
        desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        desc.DepthStencilState.StencilWriteMask = 0;
    }
    desc.SampleMask = UINT_MAX;
    desc.SampleDesc.Count = request.samples;
    desc.RasterizerState.MultisampleEnable = request.samples > 1;
    desc.InputLayout = {elements.data(), static_cast<UINT>(elements.size())};
    desc.PrimitiveTopologyType = request.topology_type;
    desc.IBStripCutValue =
        programmable_strip_cut ? D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF : request.strip_cut;
    desc.NumRenderTargets = native_num_render_targets;
    for (u32 i = 0; i < native_num_render_targets; ++i) {
        const u32 guest_slot =
            alpha_output_remaps.empty() ? i : alpha_output_remaps.front().guest_slot;
        desc.RTVFormats[i] = alpha_output_remaps.empty()
                                 ? color_view_formats[guest_slot]
                                 : static_cast<DXGI_FORMAT>(alpha_output_remaps.front().format);
    }
    desc.DSVFormat = depth ? (depth->has_stencil ? depth->dsv_format
                                                 : ConvertImageFormat(depth->info.pixel_format))
                           : DXGI_FORMAT_UNKNOWN;
    std::vector<ShaderCache::StageOutput> capture_outputs;
    std::vector<D3D12_SO_DECLARATION_ENTRY> capture_declarations;
    u32 capture_stride{}, capture_batches{1}, capture_records{1}, capture_primitive_vertices{};
    std::vector<D3D12_GRAPHICS_PIPELINE_STATE_DESC> face_descriptions;
    std::vector<std::shared_ptr<const ShaderBinary>> face_expansions, face_fragments;
    std::vector<Microsoft::WRL::ComPtr<ID3D12PipelineState>> face_pipelines;
    std::vector<Microsoft::WRL::ComPtr<ID3D12RootSignature>> face_roots;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC capture_desc{};
    std::shared_ptr<const ShaderBinary> capture_vertex, capture_expansion;
    D3D_PRIMITIVE_TOPOLOGY capture_topology{};
    if (capture_geometry) {
        capture_desc = desc;
        if (!geometry) {
            const auto& shader = face_capture_shader ? face_capture_shader : rectangle;
            capture_desc.GS = shader
                                  ? D3D12_SHADER_BYTECODE{shader->dxil.data(), shader->dxil.size()}
                                  : D3D12_SHADER_BYTECODE{};
        }
        capture_outputs = shaders.StageOutputs(*last_stage);
        auto capture_interface = shaders.OutputInterface(*last_stage);
        for (const auto& output : capture_outputs) {
            capture_declarations.push_back({0, output.semantic.c_str(), output.index, 0,
                                            static_cast<BYTE>(output.components), 0});
            capture_stride += output.components * 4;
        }
        auto replay_interface = shaders.GeometryReplayInterface(*last_stage);
        std::string replay =
            replay_interface + "ByteAddressBuffer Captured : register(t0,space100);\n";
        if (!request.faces.empty())
            replay += "cbuffer CaptureDraw : register(b0,space100) { uint capture_batch; uint "
                      "polygon_mask; uint first_vertex; uint logical_id; " +
                      std::string(flat_data ? "uint flat_count; " : "") + "};\n";
        if (flat_data)
            replay += "ByteAddressBuffer FlatIndices : register(t1,space100);\n";
        if (request.viewport_transform)
            replay += "cbuffer ViewportConfig : register(b0,space102) { float4 ViewportXY[16]; "
                      "uint4 ViewportFlags[4]; };\n";
        replay += "SPIRV_Cross_Output main(uint id : SV_VertexID) { SPIRV_Cross_Output value;\n";
        if (!request.faces.empty())
            replay += "id += first_vertex;\n";
        if (request.flat_last) {
            replay += "uint group = id / " + std::to_string(replay_vertices) +
                      "; uint flat_id = group * " + std::to_string(replay_vertices) + " + " +
                      std::to_string(replay_vertices - 1) + ";\n";
            if (flat_data) {
                replay += "flat_id = FlatIndices.Load((group % flat_count) * 4) + (group / "
                          "flat_count) * flat_count * 3;\n";
            } else if (geometry) {
                u32 order_offset{};
                for (const auto& field : capture_outputs) {
                    if (field.semantic == "TEXCOORD" && field.index == 31)
                        break;
                    order_offset += field.components * 4;
                }
                if (order_offset == capture_stride)
                    throw std::runtime_error(
                        "Missing geometry emission order for flat-last replay");
                replay += "uint best_order = 0; for(uint lane=0;lane<" +
                          std::to_string(replay_vertices) + ";++lane) { uint candidate = group * " +
                          std::to_string(replay_vertices) +
                          " + lane; uint order = Captured.Load(candidate * " +
                          std::to_string(capture_stride) + " + " + std::to_string(order_offset) +
                          "); if(lane==0 || order > best_order) { best_order=order; "
                          "flat_id=candidate; } }\n";
            }
        }
        const bool reverse_depth_replay =
            request.viewport_transform &&
            std::ranges::any_of(request.viewport_flags, [](u32 flags) {
                return (flags & RasterizerLogic::InvertViewportDepth) != 0;
            });
        const auto leading_vertex = "(id / " + std::to_string(replay_vertices) + " * " +
                                    std::to_string(replay_vertices) + ")";
        u32 offset{};
        for (u32 i = 0; i < capture_outputs.size(); ++i) {
            const auto& output = capture_outputs[i];
            const bool flat =
                request.flat_last && output.semantic == "TEXCOORD" &&
                std::ranges::any_of(std::span{request.fragment_runtime.hw.fs.inputs.data(),
                                              request.fragment_runtime.hw.fs.num_inputs},
                                    [&](const auto& input) {
                                        return input.is_flat && input.param_index == output.index;
                                    });
            const bool raster_index =
                reverse_depth_replay && (output.semantic == "SV_ViewportArrayIndex" ||
                                         output.semantic == "SV_RenderTargetArrayIndex");
            const auto& captured_vertex =
                raster_index ? leading_vertex : std::string(flat ? "flat_id" : "id");
            const auto load = std::string("Captured.Load") +
                              (output.components > 1 ? std::to_string(output.components) : "") +
                              "(" + captured_vertex + " * " + std::to_string(capture_stride) +
                              " + " + std::to_string(offset) + ")";
            replay += "value.p" + std::to_string(i) + " = " +
                      (output.integer ? output.signed_integer ? "asint(" : "(" : "asfloat(") +
                      load + ");\n";
            if (capture_primitive_id && !domain && !request.face_masks.empty() &&
                output.semantic == "SV_PrimitiveID")
                replay += "value.p" + std::to_string(i) + " = logical_id;\n";
            offset += output.components * 4;
        }
        if (request.viewport_transform) {
            const auto field = [&](std::string_view semantic) {
                for (u32 i = 0; i < capture_outputs.size(); ++i)
                    if (capture_outputs[i].semantic == semantic)
                        return std::string("value.p") + std::to_string(i);
                return std::string{};
            };
            const auto position = field("SV_Position");
            const auto viewport = field("SV_ViewportArrayIndex");
            if (position.empty())
                throw std::runtime_error("Viewport replay requires a position export");
            replay += "uint viewport = " + (viewport.empty() ? std::string("0") : viewport) + ";\n";
            replay += "if(viewport < 16) { uint flags = ViewportFlags[viewport/4][viewport%4];\n";
            replay += "if ((flags & 4) != 0) { float2 window = " + position +
                      ".xy * ViewportXY[viewport].xy + ViewportXY[viewport].zw; " + position +
                      ".xy = float2(window.x/8192.0-1.0,1.0-window.y/8192.0); } else { "
                      "if((flags&1)!=0) " +
                      position + ".x = -" + position + ".x; if((flags&2)!=0) " + position +
                      ".y = -" + position + ".y; } ";
            if (reverse_depth_replay)
                replay += "if((flags&" + std::to_string(RasterizerLogic::InvertViewportDepth) +
                          ")!=0) " + position + ".z = " + position + ".w - " + position + ".z; ";
            replay += "}\n";
        }
        replay += "return value; }\n";
        capture_vertex = shaders.CompileHelperHlsl(replay, Shader::SwStage::Vertex);
        capture_expansion = point_fill ? point_fill : point_expand ? point_expand : line_expand;
        if (!capture_expansion && replay_interface != capture_interface)
            capture_expansion = shaders.CompileGeometryReplay(*last_stage, output_primitive);
        const auto primitive = output_primitive;
        const u32 vertices_per_primitive =
            primitive == AmdGpu::GsOutputPrimitiveType::TriangleStrip ? 3
            : primitive == AmdGpu::GsOutputPrimitiveType::LineStrip   ? 2
                                                                      : 1;
        capture_topology = vertices_per_primitive == 3   ? D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
                           : vertices_per_primitive == 2 ? D3D_PRIMITIVE_TOPOLOGY_LINELIST
                                                         : D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
        u64 invocations = request.hull ? u64(request.count) * 8192
                                       : GsInvocations(request.topology, request.count);
        u64 bytes = std::max<u64>(invocations, 1);
        u64 vertices_per_invocation = vertices_per_primitive;
        if (geometry)
            vertices_per_invocation *= request.geometry_runtime.hw.gs.output_vertices;
        if (rectangle)
            vertices_per_invocation = 6;
        for (const u64 factor : {u64(request.instances),
                                 u64(geometry ? request.geometry_runtime.hw.gs.num_invocations : 1),
                                 vertices_per_invocation, u64(capture_stride)}) {
            if (factor && bytes > (32ULL * 1024 * 1024) / factor)
                throw std::runtime_error("D3D12 geometry capture exceeds memory budget");
            bytes *= factor;
        }
        gpu_commands.Initialize(device, shaders);
        if (!request.indirect && !index_expansion && !gpu_packed_swap && !gpu_custom_restart)
            gpu_commands.Prepare(1, 0);
        if ((request.line_expand ||
             std::ranges::any_of(request.faces,
                                 [](const auto& face) { return face.line_expand; })) &&
            request.line_pattern_scale > 0 && request.line_pattern != u16(0xffff)) {
            const u32 windows = std::max(1u, std::min(128u, 1024u / capture_stride));
            const u32 groups = 32 / (vertices_per_primitive == 3 ? 3 : 1);
            double max_length{};
            for (u32 index = 0; index < request.line_viewport_dims.size(); index += 2)
                max_length =
                    std::max(max_length, std::hypot(double(request.line_viewport_dims[index]),
                                                    double(request.line_viewport_dims[index + 1])));
            const double bit_length =
                double(request.line_pattern_scale) * (u32(request.line_pattern_repeat) + 1);
            const double window_count = std::ceil(max_length / bit_length) + 1;
            if (!std::isfinite(window_count) || window_count > UINT32_MAX - groups * windows)
                throw std::runtime_error(
                    "Line stipple subdivision exceeds the addressable draw range");
            capture_batches =
                std::max(1u, (u32(window_count) + groups * windows - 1) / (groups * windows));
        }
        capture_records = capture_batches;
        if (!request.faces.empty()) {
            if (request.faces.size() > 6)
                throw std::runtime_error("Ordered raster replay exceeds the pass limit");
            capture_primitive_vertices = vertices_per_primitive;
            capture_records =
                u32(std::max<u64>(1, bytes / (u64(capture_stride) * vertices_per_primitive)));
        }
        gpu_commands.PrepareGeometry(std::max<u64>(bytes, capture_stride), capture_records);
        capture_desc.StreamOutput = {capture_declarations.data(), u32(capture_declarations.size()),
                                     &capture_stride, 1, D3D12_SO_NO_RASTERIZED_STREAM};
        capture_desc.PS = {};
        capture_desc.NumRenderTargets = 0;
        std::fill(std::begin(capture_desc.RTVFormats), std::end(capture_desc.RTVFormats),
                  DXGI_FORMAT_UNKNOWN);
        capture_desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
        capture_desc.DepthStencilState.DepthEnable = FALSE;
        capture_desc.DepthStencilState.StencilEnable = FALSE;
        capture_desc.SampleDesc.Count = 1;
        capture_desc.RasterizerState.MultisampleEnable = FALSE;
        desc.VS = {capture_vertex->dxil.data(), capture_vertex->dxil.size()};
        desc.HS = desc.DS = {};
        desc.GS = capture_expansion ? D3D12_SHADER_BYTECODE{capture_expansion->dxil.data(),
                                                            capture_expansion->dxil.size()}
                                    : D3D12_SHADER_BYTECODE{};
        desc.InputLayout = {};
        desc.PrimitiveTopologyType =
            vertices_per_primitive == 3   ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
            : vertices_per_primitive == 2 ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                                          : D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
        desc.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
        for (const auto& face : request.faces) {
            auto face_desc = desc;
            auto face_fragment = fragment ? fragment->binary : nullptr;
            face_desc.RasterizerState = face.rasterizer;
            if (request.line_primitive && face.line_expand)
                face_desc.RasterizerState = NonPolygonRasterizer(face_desc.RasterizerState);
            face_desc.DepthStencilState = face.depth;
            if (face.stencil) {
                for (auto* state : {&face_desc.DepthStencilState.FrontFace,
                                    &face_desc.DepthStencilState.BackFace})
                    state->StencilFailOp = state->StencilDepthFailOp = state->StencilPassOp =
                        D3D12_STENCIL_OP_KEEP;
            }
            if (face.color_masks)
                for (u32 target = 0; target < 8; ++target)
                    face_desc.BlendState.RenderTarget[target].RenderTargetWriteMask =
                        (*face.color_masks)[target];
            if (face.color_masks && logic_target == request.colors.end())
                apply_padded_color_masks(face_desc.BlendState);
            if (face.color_masks && logic_target != request.colors.end()) {
                std::array<LogicOpPolicy::PackedMaskTarget, 8> targets{};
                for (const auto slot : request.color_slots) {
                    const auto format =
                        GetLogicOpFormat(logic_formats[slot], logic_packed_formats[slot]);
                    u8 components{};
                    for (u32 component = 0; component < 4; ++component)
                        if (format.bits[component])
                            components |= u8(1u << component);
                    targets[slot] = {true, components, u8(logic_masks[slot]),
                                     (*face.color_masks)[slot]};
                }
                u8 shared_mask{};
                if (!LogicOpPolicy::SharedPackedWriteMask(targets, shared_mask))
                    throw std::runtime_error(
                        "Ordered logic operations require matching packed target masks");
                for (auto& target : face_desc.BlendState.RenderTarget)
                    target.RenderTargetWriteMask = shared_mask;
            }
            if ((face.point_fill || face.line_expand) && fragment &&
                fragment->info.loads.Get(Shader::IR::Attribute::IsFrontFace)) {
                auto shader = shaders.CompileFaceFragment(*fragment->binary, face.keep_front);
                face_desc.PS = {shader->dxil.data(), shader->dxil.size()};
                face_fragment = std::move(shader);
            }
            std::shared_ptr<const ShaderBinary> helper;
            if (face.point_fill)
                helper = shaders.CompilePointFill(expansion_source, face.keep_front,
                                                  face.rasterizer.FrontCounterClockwise != 0, true,
                                                  &request.fragment_runtime.hw.fs, true, true);
            else if (face.line_expand)
                helper = shaders.CompileLineExpand(
                    expansion_source, request.fragment_runtime.hw.fs, face.keep_front,
                    face.rasterizer.FrontCounterClockwise != 0,
                    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, false, request.line_width,
                    request.line_pattern, request.line_pattern_repeat, request.line_pattern_msb,
                    request.line_pattern_scale, request.line_viewport_dims, true, true, true,
                    line_linear, line_flat, face.rasterizer.DepthClipEnable != 0, true);
            if (!helper && replay_interface != capture_interface) {
                helper = shaders.CompileGeometryReplay(*last_stage, output_primitive);
            }
            face_desc.GS = helper ? D3D12_SHADER_BYTECODE{helper->dxil.data(), helper->dxil.size()}
                                  : D3D12_SHADER_BYTECODE{};
            if (face_fragment) {
                face_fragment = shaders.CompileFragmentInterface(
                    std::move(face_fragment), helper ? *helper : *capture_vertex);
                face_desc.PS = {face_fragment->dxil.data(), face_fragment->dxil.size()};
                face_fragments.push_back(std::move(face_fragment));
            }
            face_expansions.push_back(helper);
            face_descriptions.push_back(face_desc);
        }
    }
    if (const char* dump = std::getenv("GAME_SHADER_DUMP"); dump) {
        std::ofstream vs{std::string(dump) + "\\draw-vs.hlsl", std::ios::binary};
        vs << raster_vertex->hlsl;
        if (fragment) {
            std::ofstream ps{std::string(dump) + "\\draw-ps.hlsl", std::ios::binary};
            ps << fragment->binary->hlsl;
        }
        if (geometry) {
            std::ofstream gs{std::string(dump) + "\\draw-gs.hlsl", std::ios::binary};
            gs << geometry->binary->hlsl;
        } else if (raster_routing.geometry || point_fill || point_expand || line_expand) {
            std::ofstream gs{std::string(dump) + "\\draw-gs.hlsl", std::ios::binary};
            const auto& helper = raster_routing.geometry ? raster_routing.geometry
                                 : point_fill            ? point_fill
                                 : point_expand          ? point_expand
                                                         : line_expand;
            gs << helper->hlsl;
        }
        if (hull) {
            std::ofstream hs{std::string(dump) + "\\draw-hull.hlsl", std::ios::binary};
            hs << hull->binary->hlsl;
            std::ofstream ds{std::string(dump) + "\\draw-domain.hlsl", std::ios::binary};
            ds << (raster_routing.producer ? raster_routing.producer : domain->binary)->hlsl;
        }
    }
    std::vector<Pipeline> submission_pipelines;
    if (fragment) {
        const auto& producer = capture_geometry
                                   ? (capture_expansion ? capture_expansion : capture_vertex)
                               : geometry                ? geometry->binary
                               : rectangle               ? rectangle
                               : point_fill              ? point_fill
                               : point_expand            ? point_expand
                               : line_expand             ? line_expand
                               : raster_routing.geometry ? raster_routing.geometry
                               : domain                  ? domain->binary
                                                         : vertex.binary;
        fragment->binary = shaders.CompileFragmentInterface(fragment->binary, *producer);
        desc.PS = {fragment->binary->dxil.data(), fragment->binary->dxil.size()};
    }
    phase("runtime_pipeline");
    const bool first_pipeline = pipelines.lower_bound(std::vector<u8>{1}) == pipelines.end();
    if (first_pipeline)
        LOG_INFO(Core, "[UWP stage] first graphics pipeline creation begin");
    auto& cached = GetPipeline(
        PipelineKey(desc, blob.Get(), request.depth_bounds), blob.Get(),
        [&](auto* root, auto** state, D3D12_CACHED_PIPELINE_STATE cached) {
            desc.pRootSignature = root;
            desc.CachedPSO = cached;
            const HRESULT created = ProfileSample(profile, "pso_create", 128, [&] {
                return CreateGraphicsPipeline(device.Device(), desc, request.depth_bounds, state);
            });
            return created;
        });
    submission_pipelines.push_back(cached);
    if (first_pipeline)
        LOG_INFO(Core, "[UWP stage] first graphics pipeline creation completed");
    auto pipeline = cached.state;
    auto root = cached.root;
    std::vector<Microsoft::WRL::ComPtr<ID3D12PipelineState>> alpha_replay_pipelines;
    if (multi_target_alpha_emulation) {
        alpha_replay_pipelines.reserve(alpha_output_remaps.size());
        alpha_replay_pipelines.push_back(pipeline);
        for (u32 pass = 1; pass < alpha_output_remaps.size(); ++pass) {
            auto pass_desc = desc;
            pass_desc.PS = {alpha_output_variants[pass]->dxil.data(),
                            alpha_output_variants[pass]->dxil.size()};
            pass_desc.RTVFormats[0] = static_cast<DXGI_FORMAT>(alpha_output_remaps[pass].format);
            pass_desc.BlendState.RenderTarget[0] = alpha_output_blends[pass];
            auto& pass_pipeline =
                GetPipeline(PipelineKey(pass_desc, blob.Get(), request.depth_bounds), blob.Get(),
                            [&](auto* signature, auto** state, D3D12_CACHED_PIPELINE_STATE saved) {
                                pass_desc.pRootSignature = signature;
                                pass_desc.CachedPSO = saved;
                                return CreateGraphicsPipeline(device.Device(), pass_desc,
                                                              request.depth_bounds, state);
                            });
            alpha_replay_pipelines.push_back(pass_pipeline.state);
            submission_pipelines.push_back(pass_pipeline);
        }
    }
    for (auto& face_desc : face_descriptions) {
        auto& face =
            GetPipeline(PipelineKey(face_desc, blob.Get(), request.depth_bounds), blob.Get(),
                        [&](auto* signature, auto** state, D3D12_CACHED_PIPELINE_STATE saved) {
                            face_desc.pRootSignature = signature;
                            face_desc.CachedPSO = saved;
                            return CreateGraphicsPipeline(device.Device(), face_desc,
                                                          request.depth_bounds, state);
                        });
        face_pipelines.push_back(face.state);
        face_roots.push_back(face.root);
        submission_pipelines.push_back(face);
    }

    std::vector<std::array<Microsoft::WRL::ComPtr<ID3D12PipelineState>, 3>> stencil_pipelines(
        request.faces.size());
    D3D12_CPU_DESCRIPTOR_HANDLE stencil_view{};
    if (stencil_replay) {
        gpu_commands.PrepareStencil(depth->Native()->GetDesc(), depth->stencil_staging_bytes);
        const auto shader = shaders.CompileHelperHlsl(StencilShader, Shader::SwStage::Fragment);
        for (u32 face = 0; face < request.faces.size(); ++face) {
            if (!request.faces[face].stencil || !request.faces[face].depth.StencilWriteMask)
                continue;
            const auto& state = *request.faces[face].stencil;
            if (state.fail > 15 || state.depth_fail > 15 || state.pass > 15)
                throw std::runtime_error("Invalid guest stencil operation");
            for (u32 outcome = 0; outcome < 3; ++outcome) {
                auto helper = face_descriptions[face];
                helper.PS = {shader->dxil.data(), shader->dxil.size()};
                helper.BlendState = {};
                for (auto& target : helper.BlendState.RenderTarget)
                    target = {FALSE,
                              FALSE,
                              D3D12_BLEND_ONE,
                              D3D12_BLEND_ZERO,
                              D3D12_BLEND_OP_ADD,
                              D3D12_BLEND_ONE,
                              D3D12_BLEND_ZERO,
                              D3D12_BLEND_OP_ADD,
                              D3D12_LOGIC_OP_NOOP,
                              0};
                helper.DepthStencilState = request.faces[face].depth;
                auto& test = helper.DepthStencilState;
                test.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
                test.StencilWriteMask = 0;
                for (auto* side : {&test.FrontFace, &test.BackFace}) {
                    side->StencilFailOp = side->StencilDepthFailOp = side->StencilPassOp =
                        D3D12_STENCIL_OP_KEEP;
                    if (outcome == 0)
                        side->StencilFunc = D3D12_COMPARISON_FUNC(9 - u32(side->StencilFunc));
                }
                if (outcome == 0)
                    test.DepthEnable = FALSE;
                else if (outcome == 1)
                    test.DepthFunc = D3D12_COMPARISON_FUNC(9 - u32(test.DepthFunc));
                auto& saved = GetPipeline(
                    PipelineKey(helper, blob.Get(), request.depth_bounds), blob.Get(),
                    [&](auto* signature, auto** native, D3D12_CACHED_PIPELINE_STATE cache) {
                        helper.pRootSignature = signature;
                        helper.CachedPSO = cache;
                        return CreateGraphicsPipeline(device.Device(), helper, request.depth_bounds,
                                                      native);
                    });
                stencil_pipelines[face][outcome] = saved.state;
                face_pipelines.push_back(saved.state);
                face_roots.push_back(saved.root);
                submission_pipelines.push_back(saved);
            }
        }
    }
    Microsoft::WRL::ComPtr<ID3D12RootSignature> capture_root;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> capture_pipeline;
    if (capture_geometry) {
        auto& captured = GetPipeline(
            PipelineKey(capture_desc, blob.Get()), blob.Get(),
            [&](auto* capture_root, auto** state, D3D12_CACHED_PIPELINE_STATE saved) {
                capture_desc.pRootSignature = capture_root;
                capture_desc.CachedPSO = saved;
                return device.Device()->CreateGraphicsPipelineState(
                    &capture_desc, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(state));
            });
        capture_pipeline = captured.state;
        capture_root = captured.root;
        submission_pipelines.push_back(captured);
    }
    auto& rtv = color_descriptors;
    auto& dsv = depth_descriptors;
    device.CheckResult(allocator->Reset(), L"Native graphics allocator Reset");
    if (first_pipeline)
        LOG_INFO(Core, "[UWP stage] first graphics allocator reset completed");
    device.CheckResult(commands->Reset(allocator.Get(), nullptr),
                       L"Native graphics command list Reset");
    phase("runtime_uploads");
    buffer_commands_open = true;
    struct BufferScope {
        bool& open;
        ~BufferScope() { open = false; }
    } buffer_scope{buffer_commands_open};
    for (const auto& input : pending_inputs) {
        auto& buffer = *input.view.buffer;
        if (!buffer.resident || !buffer.dirty.empty()) {
            if (input.copy && resources.CopyResident(input.view.guest_address, input.view.size,
                                                     buffer, input.view.offset, commands.Get())) {
                buffer.resident = true;
                buffer.dirty.clear();
                buffer.snapshot.clear();
            } else {
                inputs.Upload(buffer, commands.Get());
            }
        }
        inputs.Barrier(buffer, commands.Get(), D3D12_RESOURCE_STATE_GENERIC_READ);
    }
    if (draw_enabled &&
        (request.indirect || index_expansion || gpu_packed_swap || gpu_custom_restart)) {
        for (const auto& view : gpu_views)
            if (view.buffer)
                resources.Upload(*view.buffer, commands.Get());
        if (request.indirect) {
            if (request.indirect->count > IndirectBatchPolicy::MaxCommands) {
                if (request.indirect->count_address) {
                    if (gpu_views.size() < 2 || !gpu_views[1].buffer)
                        throw GpuDrawFallback{};
                    auto& count = *gpu_views[1].buffer;
                    resources.Barrier(count, commands.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
                    gpu_commands.CaptureCount(commands.Get(), count.native.Get(),
                                              gpu_views[1].offset);
                    resources.Barrier(count, commands.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                }
            } else {
                const u32 group_vertices = request.quad_expansion ? 4u
                                           : request.rectangles   ? 3u
                                                                  : 0u;
                gpu_commands.RecordArguments(
                    commands.Get(), *request.indirect, gpu_views[0], gpu_views[1], group_vertices,
                    request.index_capacity,
                    gpu_quad_strip || gpu_custom_restart || gpu_packed_swap ? &gpu_views.back()
                                                                            : nullptr,
                    u32(request.index_swap), index_bytes,
                    (gpu_quad_strip || gpu_custom_restart)
                        ? u32(request.index_address - gpu_index_range.address)
                        : 0);
            }
        } else if (gpu_custom_restart) {
            gpu_commands.RecordCustomRestart16(commands.Get(), gpu_views.back(),
                                               request.index_capacity,
                                               u32(request.index_address - gpu_index_range.address),
                                               u32(request.index_swap), custom_restart16);
        } else if (gpu_packed_swap) {
            gpu_commands.RecordPackedIndexSwap(commands.Get(), gpu_views.back(),
                                               u32(request.index_swap));
        } else if (index_expansion) {
            const bool read_indices =
                !index_fetch.address && (request.index_address || request.index_buffer_bound);
            gpu_commands.RecordIndices(commands.Get(), *index_expansion,
                                       read_indices ? gpu_views[0] : ResourceCache::View{},
                                       read_indices ? index_bytes : 0, u32(request.index_swap),
                                       request.index_capacity, u32(index_read_count));
        }
    }
    BeginGpuTiming();
    if (first_pipeline)
        LOG_INFO(Core, "[UWP stage] first graphics command list reset completed");
    RecordingGuard recording{*this};
    for (auto* color : colors) {
        if (!color)
            continue;
        color->sample_positions = request.sample_positions;
        ProfileSample(profile, "color_upload", 128, [&] { images.Upload(*color, commands.Get()); });
    }
    // Depth snapshots must come from the uploaded attachment, never stale storage.
    // Depth clears are excluded from feedback; a stencil-only clear leaves its source intact.
    const auto upload_depth = [&] {
        depth->sample_positions = request.sample_positions;
        images.Upload(*depth, commands.Get(), request.depth_read_address,
                      request.stencil_read_address);
    };
    const bool depth_uploaded_for_feedback = depth && allow_depth_feedback;
    if (depth_uploaded_for_feedback)
        upload_depth();

    bool depth_feedback_bound{};
    if (draw_enabled) {
        std::array<bool, 8> attachment_writes{};
        for (u32 slot = 0; slot < colors.size(); ++slot)
            attachment_writes[slot] =
                colors[slot] &&
                request.blend.RenderTarget[request.blend.IndependentBlendEnable ? slot : 0]
                        .RenderTargetWriteMask != 0;
        const bool writes_only_first_layer =
            !geometry && !domain && !request.geometry && !request.hull && !request.domain &&
            !request.rectangles && !request.quad_expansion && !request.point_fill &&
            !request.point_expand && !request.line_expand && !request.flat_last &&
            !request.viewport_transform && request.faces.empty() && !request.depth_gated &&
            !vertex.info.stores.Get(Shader::IR::Attribute::RenderTargetIndex);
        depth_feedback_bound = bindings.PrepareAttachmentFeedback(
            colors, attachment_writes, writes_only_first_layer,
            allow_depth_feedback ? depth : nullptr, depth_draw_written, commands.Get());
    }
    std::array<D3D12_CPU_DESCRIPTOR_HANDLE, 8> color_handles{};
    for (u32 i = 0; i < num_render_targets; ++i) {
        if (!colors[i]) {
            D3D12_RENDER_TARGET_VIEW_DESC view{};
            view.Format = DXGI_FORMAT_R32G32B32A32_UINT;
            view.ViewDimension = request.samples > 1 ? D3D12_RTV_DIMENSION_TEXTURE2DMS
                                                     : D3D12_RTV_DIMENSION_TEXTURE2D;
            color_handles[i] = rtv.Cpu(i);
            device.Device()->CreateRenderTargetView(nullptr, &view, color_handles[i]);
            continue;
        }
        images.Barrier(*colors[i], commands.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET);
        color_handles[i] = rtv.Cpu(i);
        D3D12_RENDER_TARGET_VIEW_DESC view{};
        view.Format = color_view_formats[i];
        const u32 view_layers = std::min(colors[i]->native_layers, render_area.layers);
        if (request.samples > 1) {
            view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
            view.Texture2DMSArray = {0, view_layers};
        } else {
            view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            view.Texture2DArray = {0, 0, view_layers, 0};
        }
        device.Device()->CreateRenderTargetView(colors[i]->Native(), &view, color_handles[i]);
    }
    std::array<D3D12_CPU_DESCRIPTOR_HANDLE, 8> native_color_handles{};
    if (!alpha_output_remaps.empty())
        native_color_handles[0] = color_handles[alpha_output_remaps.front().guest_slot];
    else
        native_color_handles = color_handles;
    D3D12_CPU_DESCRIPTOR_HANDLE depth_view{};
    if (depth) {
        if (!depth_uploaded_for_feedback)
            upload_depth();
        RecordDepthStencilClear(images, *depth, device.Device(), commands.Get(), dsv.Cpu(2),
                                desc.DSVFormat, request.clear_depth && depth->has_depth,
                                request.clear_stencil && depth->has_stencil, request.depth_clear,
                                static_cast<UINT8>(request.stencil_clear), render_area);

        D3D12_DSV_FLAGS flags = request.dsv_flags;
        if (multi_target_alpha_emulation)
            flags |= D3D12_DSV_FLAG_READ_ONLY_DEPTH | D3D12_DSV_FLAG_READ_ONLY_STENCIL;
        if (!depth->has_stencil)
            flags &= ~D3D12_DSV_FLAG_READ_ONLY_STENCIL;
        if (depth_feedback_bound)
            flags |= D3D12_DSV_FLAG_READ_ONLY_DEPTH;
        if (depth_feedback_bound && depth->has_stencil && !stencil_draw_written)
            flags |= D3D12_DSV_FLAG_READ_ONLY_STENCIL;

        if (stencil_replay) {
            // Replay manages the attachment and its saved stencil in its own copy/draw sequence.
            images.Barrier(*depth, commands.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE);
        } else {
            auto depth_state = flags & D3D12_DSV_FLAG_READ_ONLY_DEPTH
                                   ? D3D12_RESOURCE_STATE_DEPTH_READ
                                   : D3D12_RESOURCE_STATE_DEPTH_WRITE;
            if (depth_feedback_bound)
                depth_state |= D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            if (depth->has_stencil) {
                const auto stencil_state = flags & D3D12_DSV_FLAG_READ_ONLY_STENCIL
                                               ? D3D12_RESOURCE_STATE_DEPTH_READ
                                               : D3D12_RESOURCE_STATE_DEPTH_WRITE;
                images.BarrierDepthStencilPlanes(*depth, commands.Get(), depth_state,
                                                 stencil_state);
            } else {
                images.Barrier(*depth, commands.Get(), depth_state);
            }
        }
        depth_view = dsv.Cpu(0);
        const auto view = MakeDepthView(*depth, desc.DSVFormat, flags, render_area.layers);
        device.Device()->CreateDepthStencilView(depth->Native(), &view, depth_view);
    }
    if (stencil_replay) {
        D3D12_DEPTH_STENCIL_VIEW_DESC view{};
        view.Format = depth->dsv_format;
        view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        view.Texture2DArray = {0, 0, 1};
        view.Flags = D3D12_DSV_FLAG_READ_ONLY_DEPTH | D3D12_DSV_FLAG_READ_ONLY_STENCIL;
        stencil_view = dsv.Cpu(1);
        device.Device()->CreateDepthStencilView(gpu_commands.StencilSnapshot(), &view,
                                                stencil_view);
    }
    Shader::PushData push = request.push;
    phase("runtime_descriptor_upload");
    bindings.Upload(commands.Get(), push, request.clip_planes, request.border_colors, read, gds);
    phase("runtime_issue");
    if (capture_geometry) {
        const auto output = gpu_commands.BeginGeometry(commands.Get());
        commands->SOSetTargets(0, 1, &output);
    }
    commands->SetGraphicsRootSignature(root.Get());
    ID3D12PipelineState* active_draw_pipeline =
        capture_geometry ? capture_pipeline.Get() : pipeline.Get();
    commands->SetPipelineState(active_draw_pipeline);
    if (!capture_geometry)
        SetSamplePositions(commands.Get(), request.samples, request.sample_positions);
    std::array<u32, sizeof(Shader::PushData) / sizeof(u32)> constants{};
    std::memcpy(constants.data(), &push, sizeof(push));
    commands->SetGraphicsRoot32BitConstants(0, constants.size(), constants.data(), 0);
    const std::array<u32, 4> base{
        static_cast<u32>(indexed ? request.base_vertex : request.first_vertex),
        request.first_instance, 0, 0};
    commands->SetGraphicsRoot32BitConstants(1, base.size(), base.data(), 0);
    if (request.samples > 1)
        commands->SetGraphicsRoot32BitConstants(2, request.sample_masks.size(),
                                                request.sample_masks.data(), 0);
    if (depth_bounds_commands)
        depth_bounds_commands->OMSetDepthBounds(native_depth_bounds.min, native_depth_bounds.max);
    bindings.Bind(commands.Get(), true, resource_slot, sampler_slot);
    if (direct_expansion_viewport)
        commands->SetGraphicsRootConstantBufferView(viewport_slot, viewport_data);
    commands->IASetPrimitiveTopology(request.topology);
    commands->IASetVertexBuffers(0, vertices.size(), vertices.data());
    std::array<D3D12_VIEWPORT, AmdGpu::NUM_VIEWPORTS> viewports = request.viewports;
    for (u32 index = 0; index < request.viewport_count; ++index)
        viewports[index] = NativeTemporalJitter().Apply(jitter_address, viewports[index]);
    commands->RSSetViewports(request.viewport_count, viewports.data());
    commands->RSSetScissorRects(request.viewport_count, scissors.data());
    commands->OMSetRenderTargets(native_num_render_targets,
                                 native_num_render_targets ? native_color_handles.data() : nullptr,
                                 FALSE, depth ? &depth_view : nullptr);
    if (capture_geometry)
        commands->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
    commands->OMSetBlendFactor(request.blend_factor.data());
    commands->OMSetStencilRef(request.stencil_ref);
    const auto execute_indirect = [&](bool indexed_draw) {
        if (request.indirect->count > IndirectBatchPolicy::MaxCommands) {
            for (u32 first = 0; first < request.indirect->count;) {
                const auto batch = IndirectBatchPolicy::At(request.indirect->count, first);
                const bool count_is_snapshot = request.indirect->count_address != 0;
                gpu_commands.RecordArguments(
                    commands.Get(), *request.indirect, gpu_views[0], gpu_views[1],
                    request.quad_expansion ? 4u
                    : request.rectangles   ? 3u
                                           : 0u,
                    request.index_capacity,
                    (gpu_quad_strip || gpu_custom_restart || gpu_packed_swap) ? &gpu_views.back()
                                                                              : nullptr,
                    u32(request.index_swap), index_bytes,
                    (gpu_quad_strip || gpu_custom_restart)
                        ? u32(request.index_address - gpu_index_range.address)
                        : 0,
                    batch.first, batch.count, count_is_snapshot);
                commands->SetPipelineState(active_draw_pipeline);
                gpu_commands.Execute(commands.Get(), root.Get(), indexed_draw, batch.count);
                first += batch.count;
            }
        } else {
            gpu_commands.Execute(commands.Get(), root.Get(), indexed_draw, request.indirect->count);
        }
    };
    const auto issue_draw = [&] {
        if (index_fetch.address && !index_expansion && !request.converted_indices_are_ordinals &&
            !programmable_strip_cut) {
            commands->DrawInstanced(request.count, request.instances, 0, request.first_instance);
        } else if (indexed) {
            commands->IASetIndexBuffer(&index_view);
            if (request.indirect)
                execute_indirect(true);
            else
                commands->DrawIndexedInstanced(request.count, request.instances, 0,
                                               index_fetch.address ? 0 : request.base_vertex,
                                               request.first_instance);
        } else if (request.indirect) {
            execute_indirect(false);
        } else {
            commands->DrawInstanced(request.count, request.instances, request.first_vertex,
                                    request.first_instance);
        }
    };
    if (multi_target_alpha_emulation && draw_enabled) {
        for (u32 pass = 0; pass < alpha_output_remaps.size(); ++pass) {
            active_draw_pipeline = alpha_replay_pipelines[pass].Get();
            commands->SetPipelineState(active_draw_pipeline);
            const auto target = color_handles[alpha_output_remaps[pass].guest_slot];
            commands->OMSetRenderTargets(1, &target, FALSE, depth ? &depth_view : nullptr);
            if (pass == 0)
                BeginOcclusion();
            issue_draw();
            if (pass == 0)
                EndOcclusion();
        }
    } else {
        if (draw_enabled && !capture_geometry)
            BeginOcclusion();
        if (draw_enabled)
            issue_draw();
        if (draw_enabled && !capture_geometry)
            EndOcclusion();
    }
    if (capture_geometry) {
        gpu_commands.EndGeometry(commands.Get(), capture_stride, capture_records,
                                 capture_primitive_vertices);
        if (!request.faces.empty()) {
            auto readback = transfer_pool->Acquire(sizeof(u32), D3D12_HEAP_TYPE_READBACK);
            gpu_commands.CopyGeometryCounter(commands.Get(), readback.Get());
            winrt::check_hresult(commands->Close());
            if (coordinator)
                coordinator->SubmitReady();
            const u64 capture_fence = device.Submit(commands.Get());
            ProfileSample(profile, "face_capture_wait", 128, [&] { device.Wait(capture_fence); });
            void* mapped{};
            D3D12_RANGE range{0, sizeof(u32)};
            winrt::check_hresult(readback->Map(0, &range, &mapped));
            u32 bytes{};
            std::memcpy(&bytes, mapped, sizeof(bytes));
            D3D12_RANGE empty{};
            readback->Unmap(0, &empty);
            transfer_pool->Retire(std::move(readback), capture_fence);
            capture_records =
                std::min(capture_records, bytes / (capture_stride * capture_primitive_vertices));
            winrt::check_hresult(allocator->Reset());
            winrt::check_hresult(commands->Reset(allocator.Get(), nullptr));
            commands->SetGraphicsRootSignature(root.Get());
            commands->SetGraphicsRoot32BitConstants(0, constants.size(), constants.data(), 0);
            commands->SetGraphicsRoot32BitConstants(1, base.size(), base.data(), 0);
            if (request.samples > 1)
                commands->SetGraphicsRoot32BitConstants(2, request.sample_masks.size(),
                                                        request.sample_masks.data(), 0);
            if (depth_bounds_commands)
                depth_bounds_commands->OMSetDepthBounds(native_depth_bounds.min,
                                                        native_depth_bounds.max);
            bindings.Bind(commands.Get(), true, resource_slot, sampler_slot);
            commands->RSSetViewports(request.viewport_count, viewports.data());
            commands->RSSetScissorRects(request.viewport_count, scissors.data());
            commands->OMSetBlendFactor(request.blend_factor.data());
        }
        SetSamplePositions(commands.Get(), request.samples, request.sample_positions);
        commands->OMSetRenderTargets(native_num_render_targets,
                                     native_num_render_targets ? native_color_handles.data()
                                                               : nullptr,
                                     FALSE, depth ? &depth_view : nullptr);
        commands->SetGraphicsRootSignature(root.Get());
        commands->SetPipelineState(pipeline.Get());
        commands->SetGraphicsRootShaderResourceView(
            capture_slot, gpu_commands.GeometryVertices()->GetGPUVirtualAddress());
        if (viewport_data)
            commands->SetGraphicsRootConstantBufferView(viewport_slot, viewport_data);
        if (flat_data) {
            commands->SetGraphicsRootShaderResourceView(flat_slot, flat_data);
            commands->SetGraphicsRoot32BitConstant(capture_slot + 1,
                                                   u32(request.flat_vertices.size()), 4);
        }
        commands->IASetPrimitiveTopology(capture_topology);
        commands->IASetVertexBuffers(0, 0, nullptr);
        if (request.faces.empty()) {
            BeginOcclusion();
            gpu_commands.ExecuteGeometry(commands.Get(), root.Get(), capture_slot + 1,
                                         capture_batches);
            EndOcclusion();
        } else {
            std::vector<u32> logical_ids;
            u32 logical{};
            for (u32 index = 0; index < request.face_masks.size(); ++index) {
                if (index && (request.face_masks[index] >> 3) == 7)
                    ++logical;
                logical_ids.push_back(logical);
            }
            for (u32 primitive = 0; primitive < capture_records; ++primitive)
                for (u32 face = 0; face < request.faces.size(); ++face) {
                    commands->SetPipelineState(face_pipelines[face].Get());
                    commands->OMSetStencilRef(request.faces[face].stencil_ref);
                    const u32 mask =
                        request.face_masks.empty()
                            ? (request.rectangles ? (primitive % 2 ? 19u : 61u) : 0x3f)
                            : request.face_masks[primitive % request.face_masks.size()];
                    commands->SetGraphicsRoot32BitConstant(capture_slot + 1, mask, 1);
                    commands->SetGraphicsRoot32BitConstant(
                        capture_slot + 1, primitive * capture_primitive_vertices, 2);
                    commands->SetGraphicsRoot32BitConstant(
                        capture_slot + 1,
                        logical_ids.empty() ? primitive
                                            : logical_ids[primitive % logical_ids.size()],
                        3);
                    const bool update_stencil = stencil_replay && request.faces[face].stencil &&
                                                request.faces[face].depth.StencilWriteMask;
                    if (update_stencil) {
                        images.Barrier(*depth, commands.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
                        gpu_commands.BeginStencil(commands.Get(), depth->Native(), 1,
                                                  depth->stencil_footprints[0]);
                        images.Barrier(*depth, commands.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE);
                    }
                    const u32 batches = request.faces[face].line_expand ? capture_batches : 1;
                    BeginOcclusion(request.faces[face].count_occlusion);
                    for (u32 batch = 0; batch < batches; ++batch) {
                        gpu_commands.ExecuteGeometryPrimitive(commands.Get(), capture_slot + 1,
                                                              primitive, batch);
                        D3D12_RESOURCE_BARRIER ordered{};
                        ordered.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                        commands->ResourceBarrier(1, &ordered);
                    }
                    EndOcclusion();
                    if (update_stencil) {
                        commands->OMSetRenderTargets(
                            native_num_render_targets,
                            native_num_render_targets ? native_color_handles.data() : nullptr,
                            FALSE, &stencil_view);
                        commands->SetGraphicsRootUnorderedAccessView(
                            stencil_slot, gpu_commands.StencilValues()->GetGPUVirtualAddress());
                        const auto& guest = *request.faces[face].stencil;
                        const std::array<u32, 3> operations{guest.fail, guest.depth_fail,
                                                            guest.pass};
                        for (u32 outcome = 0; outcome < 3; ++outcome) {
                            if (!operations[outcome] ||
                                (outcome == 1 && !request.faces[face].depth.DepthEnable))
                                continue;
                            commands->SetPipelineState(stencil_pipelines[face][outcome].Get());
                            const std::array<u32, 4> config{
                                depth->stencil_footprints[0].Footprint.RowPitch,
                                operations[outcome], u32(guest.test_ref) | (u32(guest.op_ref) << 8),
                                request.faces[face].depth.StencilWriteMask};
                            commands->SetGraphicsRoot32BitConstants(stencil_slot + 1, config.size(),
                                                                    config.data(), 0);
                            gpu_commands.ExecuteGeometryPrimitive(commands.Get(), capture_slot + 1,
                                                                  primitive, 0);
                            D3D12_RESOURCE_BARRIER barrier{};
                            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                            barrier.UAV.pResource = gpu_commands.StencilValues();
                            commands->ResourceBarrier(1, &barrier);
                        }
                        images.Barrier(*depth, commands.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
                        gpu_commands.EndStencil(commands.Get(), depth->Native(), 1,
                                                depth->stencil_footprints[0]);
                        images.Barrier(*depth, commands.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE);
                        commands->OMSetRenderTargets(
                            native_num_render_targets,
                            native_num_render_targets ? native_color_handles.data() : nullptr,
                            FALSE, &depth_view);
                    }
                }
        }
    }
    if (draw_enabled && request.indirect)
        ++(coordinator ? coordinator : this)->async_statistics.gpu_draw_batches;
    if (draw_enabled &&
        (index_expansion || gpu_packed_swap || gpu_quad_strip || gpu_custom_restart))
        ++(coordinator ? coordinator : this)->async_statistics.gpu_index_expansions;
    if (draw_enabled)
        for (u32 slot = 0; slot < colors.size(); ++slot)
            if (colors[slot])
                colors[slot]->written |=
                    request.blend.RenderTarget[request.blend.IndependentBlendEnable ? slot : 0]
                        .RenderTargetWriteMask != 0;
    if (depth) {
        depth->written |= depth_written && depth->has_depth;
        depth->stencil_written |= stencil_written && depth->has_stencil;
    }
    static thread_local std::unordered_set<size_t> traced_programs;
    const bool trace_active = VideoCore::IsPresentationTraceActive();
    if (!trace_active && !traced_programs.empty())
        traced_programs.clear();
    if (trace_active) {
        try {
            nlohmann::json event{{"kind", "native_draw"},
                                 {"result", "recorded"},
                                 {"context_order", context_order},
                                 {"count", request.count},
                                 {"source_index_count", request.source_index_count},
                                 {"instances", request.instances},
                                 {"topology", u32(request.topology)},
                                 {"rectangle_gs", request.rectangles},
                                 {"quad_gs", request.quad_expansion},
                                 {"samples", request.samples},
                                 {"shader_model", u32(shaders.ShaderModel())},
                                 {"constant_alpha_fallback", constant_alpha_emulation},
                                 {"depth_clear", request.clear_depth},
                                 {"stencil_clear", request.clear_stencil},
                                 {"depth_clear_value", request.depth_clear},
                                 {"depth_enabled", bool(desc.DepthStencilState.DepthEnable)},
                                 {"depth_write", u32(desc.DepthStencilState.DepthWriteMask)},
                                 {"depth_function", u32(desc.DepthStencilState.DepthFunc)},
                                 {"blend_constant", request.blend_factor}};
            event["direct_rectangle_viewport"] = direct_rectangle_viewport;
            event["direct_quad_viewport"] = direct_quad_viewport;
            event["geometry_capture"] = capture_geometry;
            event["rasterizer"] = {{"cull", u32(desc.RasterizerState.CullMode)},
                                   {"fill", u32(desc.RasterizerState.FillMode)},
                                   {"front_ccw", bool(desc.RasterizerState.FrontCounterClockwise)},
                                   {"depth_clip", bool(desc.RasterizerState.DepthClipEnable)}};
            const auto record_program = [&](const ShaderBinary& binary, u32 stage) {
                const auto id = std::hash<std::string>{}(binary.hlsl);
                if (binary.hlsl.size() <= (1u << 20) && traced_programs.insert(id).second)
                    event["programs"].push_back(
                        {{"id", id}, {"stage", stage}, {"hlsl", binary.hlsl}});
                return id;
            };
            const auto helper = rectangle      ? rectangle
                                : point_fill   ? point_fill
                                : point_expand ? point_expand
                                               : line_expand;
            if (helper)
                event["geometry_helper"] = record_program(*helper, u32(Shader::SwStage::Geometry));
            for (u32 bound = 0; bound < request.colors.size(); ++bound) {
                const auto slot = request.color_slots[bound];
                const auto& info = request.colors[bound];
                const auto& blend_target =
                    desc.BlendState.RenderTarget[desc.BlendState.IndependentBlendEnable ? slot : 0];
                nlohmann::json target{
                    {"slot", slot},
                    {"address", info.guest_address},
                    {"bytes", info.guest_size},
                    {"width", info.size.width},
                    {"height", info.size.height},
                    {"pitch", info.pitch},
                    {"guest_format", u32(info.pixel_format)},
                    {"native_format", u32(color_view_formats[slot])},
                    {"resource", reinterpret_cast<uintptr_t>(colors[slot]->Native())},
                    {"blend_enabled", bool(blend_target.BlendEnable)},
                    {"rgb_source", u32(blend_target.SrcBlend)},
                    {"rgb_destination", u32(blend_target.DestBlend)},
                    {"rgb_operation", u32(blend_target.BlendOp)},
                    {"alpha_source", u32(blend_target.SrcBlendAlpha)},
                    {"alpha_destination", u32(blend_target.DestBlendAlpha)},
                    {"alpha_operation", u32(blend_target.BlendOpAlpha)},
                    {"write_mask", u32(blend_target.RenderTargetWriteMask)}};
                if (bound < request.color_clear_buffers.size()) {
                    const auto& clear = request.color_clear_buffers[bound];
                    target["clear"] = {{"fast_clear", bool(clear.info.fast_clear)},
                                       {"cmask_address", clear.CmaskAddress()},
                                       {"word0", clear.clear_word0},
                                       {"word1", clear.clear_word1}};
                }
                event["targets"].push_back(std::move(target));
            }
            for (u32 viewport = 0; viewport < request.viewport_count; ++viewport) {
                const auto& v = request.viewports[viewport];
                const auto& r = scissors[viewport];
                event["viewports"].push_back(
                    {v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth});
                event["scissors"].push_back({r.left, r.top, r.right, r.bottom});
            }
            for (const auto* shader : stages) {
                const auto& info = shader->info;
                nlohmann::json stage{
                    {"stage", u32(info.sw_stage)},
                    {"hash", info.pgm_hash},
                    {"address", info.pgm_base},
                    {"user_data", std::vector<u32>(info.user_data.begin(), info.user_data.end())}};
                stage["program"] = record_program(*shader->binary, u32(info.sw_stage));
                for (u32 target = 0; target < 8; ++target) {
                    const auto attribute = Shader::IR::Attribute::RenderTarget0 + target;
                    u32 mask{};
                    for (u32 component = 0; component < 4; ++component)
                        mask |= u32(info.stores.Get(attribute, component)) << component;
                    stage["color_exports"].push_back(mask);
                }
                for (const auto& buffer : info.buffers) {
                    nlohmann::json resource{{"type", u32(buffer.buffer_type)},
                                            {"written", buffer.is_written}};
                    if (buffer.buffer_type == Shader::BufferType::Guest) {
                        const auto sharp = buffer.GetSharp(info);
                        resource["address"] = u64(sharp.base_address);
                        resource["records"] = u32(sharp.num_records);
                        resource["stride"] = u32(sharp.stride);
                    }
                    stage["buffers"].push_back(std::move(resource));
                }
                for (const auto& image : info.images) {
                    const auto sharp = image.GetSharp(info);
                    stage["images"].push_back({{"address", sharp.Address()},
                                               {"data_format", u32(sharp.GetDataFmt())},
                                               {"number_format", u32(sharp.GetNumberFmt())},
                                               {"width", u32(sharp.width) + 1},
                                               {"height", u32(sharp.height) + 1},
                                               {"base_level", u32(sharp.base_level)},
                                               {"written", image.is_written},
                                               {"atomic", image.is_atomic}});
                }
                event["shaders"].push_back(std::move(stage));
            }
            VideoCore::RecordPresentationEvent(event.dump());
        } catch (const std::exception& error) {
            LOG_ERROR(Render, "Native draw trace failed: {}", error.what());
        }
    }
    phase("runtime_publish");
    resources.PrepareDownload(commands.Get());
    images.PrepareDownloads(commands.Get());
    EndGpuTiming();
    winrt::check_hresult(commands->Close());
    if (first_pipeline)
        LOG_INFO(Core, "[UWP stage] first graphics submission begin");
    struct SubmissionLease {
        std::shared_ptr<void> memory;
        std::vector<Pipeline> pipelines;
        std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> feedback_snapshots;
    };
    std::shared_ptr<void> submission_lease = std::make_shared<SubmissionLease>(SubmissionLease{
        memory_access, std::move(submission_pipelines), bindings.FeedbackSnapshots()});
    const bool mapping_stable = bool(memory_access);
    FinishRecording(std::move(submission_lease), bindings.GdsBuffer(), bindings.CpuRanges(0, true),
                    bindings.StreamOutCounter(), mapping_stable);
    recording.completed = true;
}
} // namespace D3D12
