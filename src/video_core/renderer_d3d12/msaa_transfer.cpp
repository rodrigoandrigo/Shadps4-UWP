// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "video_core/renderer_d3d12/msaa_transfer.h"

#include "video_core/renderer_d3d12/format_views.h"

#include <stdexcept>
#include <fmt/format.h>
#include <winrt/base.h>

namespace D3D12 {
MsaaFormat GetMsaaFormat(DXGI_FORMAT format, bool depth) {
    if (depth) {
        if (format == DXGI_FORMAT_D16_UNORM)
            return {DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM};
        if (format == DXGI_FORMAT_D32_FLOAT)
            return {DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT};
        if (PlanarDepthStencilViews(format).depth != DXGI_FORMAT_UNKNOWN)
            return {TypelessFormat(format), DXGI_FORMAT_R32_FLOAT};
        throw std::runtime_error("Unsupported D3D12 multisample depth format");
    }
    switch (format) {
#define MSAA_FAMILY(prefix)                                                                        \
    case DXGI_FORMAT_##prefix##_TYPELESS:                                                          \
    case DXGI_FORMAT_##prefix##_FLOAT:                                                             \
    case DXGI_FORMAT_##prefix##_UINT:                                                              \
    case DXGI_FORMAT_##prefix##_SINT:                                                              \
        return {DXGI_FORMAT_##prefix##_TYPELESS, DXGI_FORMAT_##prefix##_UINT, true}
        MSAA_FAMILY(R32);
        MSAA_FAMILY(R32G32);
        MSAA_FAMILY(R32G32B32A32);
#undef MSAA_FAMILY
#define MSAA_FAMILY(prefix)                                                                        \
    case DXGI_FORMAT_##prefix##_TYPELESS:                                                          \
    case DXGI_FORMAT_##prefix##_UNORM:                                                             \
    case DXGI_FORMAT_##prefix##_SNORM:                                                             \
    case DXGI_FORMAT_##prefix##_UINT:                                                              \
    case DXGI_FORMAT_##prefix##_SINT:                                                              \
        return {DXGI_FORMAT_##prefix##_TYPELESS, DXGI_FORMAT_##prefix##_UINT, true}
        MSAA_FAMILY(R8);
        MSAA_FAMILY(R8G8);
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        MSAA_FAMILY(R8G8B8A8);
#undef MSAA_FAMILY
#define MSAA_FAMILY_16(prefix)                                                                     \
    case DXGI_FORMAT_##prefix##_TYPELESS:                                                          \
    case DXGI_FORMAT_##prefix##_UNORM:                                                             \
    case DXGI_FORMAT_##prefix##_SNORM:                                                             \
    case DXGI_FORMAT_##prefix##_FLOAT:                                                             \
    case DXGI_FORMAT_##prefix##_UINT:                                                              \
    case DXGI_FORMAT_##prefix##_SINT:                                                              \
        return {DXGI_FORMAT_##prefix##_TYPELESS, DXGI_FORMAT_##prefix##_UINT, true}
        MSAA_FAMILY_16(R16);
        MSAA_FAMILY_16(R16G16);
        MSAA_FAMILY_16(R16G16B16A16);
#undef MSAA_FAMILY_16
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R10G10B10A2_UINT:
        return {DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UINT, true};
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return {DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM};
    case DXGI_FORMAT_B5G6R5_UNORM:
    case DXGI_FORMAT_B5G5R5A1_UNORM:
    case DXGI_FORMAT_B4G4R4A4_UNORM:
    case DXGI_FORMAT_R11G11B10_FLOAT:
        return {format, format};
    default:
        throw std::runtime_error("Unsupported D3D12 multisample color format");
    }
}
bool SupportsColorMsaaTransfer(ID3D12Device* device, DXGI_FORMAT format, DXGI_FORMAT transfer,
                               u32 samples) {
    const auto supports = [&](DXGI_FORMAT view, D3D12_FORMAT_SUPPORT1 usage) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{view};
        return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support,
                                                     sizeof(support))) &&
               (support.Support1 & usage) == usage;
    };
    const auto quality = [&](DXGI_FORMAT view) {
        D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS levels{view, samples};
        return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                     &levels, sizeof(levels))) &&
               levels.NumQualityLevels > 0;
    };
    constexpr auto target = D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_RENDER_TARGET |
                            D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET;
    return supports(format, target) && quality(format) &&
           supports(transfer, target | D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                                  D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD) &&
           (transfer == format || quality(transfer));
}

static std::string_view ResolveElementType(DXGI_FORMAT format) {
    switch (format) {
    case DXGI_FORMAT_R8_SINT:
    case DXGI_FORMAT_R8G8_SINT:
    case DXGI_FORMAT_R8G8B8A8_SINT:
    case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R32G32_SINT:
    case DXGI_FORMAT_R32G32B32A32_SINT:
        return "int4";
    case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R10G10B10A2_UINT:
        return "uint4";
    default:
        return "float4";
    }
}

bool IsIntegerResolveFormat(DXGI_FORMAT format) { return ResolveElementType(format) != "float4"; }

D16AliasEncoding GetD16AliasEncoding(DXGI_FORMAT format, u32 samples) {
    if ((samples == 2 && format == DXGI_FORMAT_R16G16_UNORM) ||
        (samples == 4 && format == DXGI_FORMAT_R16G16B16A16_UNORM))
        return D16AliasEncoding::Unorm16;
    if ((samples == 2 && format == DXGI_FORMAT_R16G16_UINT) ||
        (samples == 4 && format == DXGI_FORMAT_R16G16B16A16_UINT))
        return D16AliasEncoding::Uint16;
    if ((samples == 2 && format == DXGI_FORMAT_R32_UINT) ||
        (samples == 4 && format == DXGI_FORMAT_R32G32_UINT) ||
        (samples == 8 && format == DXGI_FORMAT_R32G32B32A32_UINT))
        return D16AliasEncoding::PackedUint32;
    return D16AliasEncoding::Unsupported;
}

void SetSamplePositions(ID3D12GraphicsCommandList* commands, u32 samples,
                        std::span<const D3D12_SAMPLE_POSITION> positions) {
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList1> extended;
    if (positions.empty()) {
        // Supporting CommandList1 does not imply programmable sample positions.
        // Tier 0 already uses the PSO defaults; even the reset call is not required.
        Microsoft::WRL::ComPtr<ID3D12Device> device;
        D3D12_FEATURE_DATA_D3D12_OPTIONS2 options{};
        if (SUCCEEDED(commands->QueryInterface(IID_PPV_ARGS(&extended))) &&
            SUCCEEDED(commands->GetDevice(IID_PPV_ARGS(&device))) &&
            SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &options,
                                                  sizeof(options))) &&
            options.ProgrammableSamplePositionsTier !=
                D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED)
            extended->SetSamplePositions(0, 0, nullptr);
        return;
    }
    const bool supported_sample_count =
        samples == 1 || samples == 2 || samples == 4 || samples == 8 || samples == 16;
    if (!supported_sample_count ||
        (positions.size() != samples && positions.size() != static_cast<size_t>(samples) * 4) ||
        positions.size() > 16)
        throw std::runtime_error("Invalid D3D12 sample position pattern");
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    winrt::check_hresult(commands->GetDevice(IID_PPV_ARGS(&device)));
    D3D12_FEATURE_DATA_D3D12_OPTIONS2 options{};
    winrt::check_hresult(
        device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, &options, sizeof(options)));
    const u32 pixels = positions.size() / samples;
    if (options.ProgrammableSamplePositionsTier ==
            D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED ||
        (pixels == 4 &&
         options.ProgrammableSamplePositionsTier < D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_2))
        throw std::runtime_error("Guest sample positions exceed D3D12 device capabilities");
    for (const auto& position : positions)
        if (position.X < -8 || position.X > 7 || position.Y < -8 || position.Y > 7)
            throw std::runtime_error("Guest sample position exceeds D3D12 coordinate bounds");
    winrt::check_hresult(commands->QueryInterface(IID_PPV_ARGS(&extended)));
    extended->SetSamplePositions(samples, pixels,
                                 const_cast<D3D12_SAMPLE_POSITION*>(positions.data()));
}
void MsaaTransfer::Initialize(ID3D12Device* native_device) {
    device = native_device;
    winrt::check_hresult(DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler)));
    vertex = Compile(R"(
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 p = float2((id << 1) & 2, id & 2);
    return float4(p * float2(2, -2) + float2(-1, 1), 0, 1);
})",
                     L"vs_6_4");
    mask_shader = Compile(R"(
cbuffer State : register(b3) { uint4 masks; };
uint main(float4 position : SV_Position) : SV_Coverage {
    uint2 pixel = uint2(position.xy);
    return masks[(pixel.x & 1) | ((pixel.y & 1) << 1)];
})",
                          L"ps_6_4");
}
std::vector<u8> MsaaTransfer::Compile(std::string_view source, const wchar_t* target) {
    const wchar_t* arguments[]{L"-E", L"main", L"-T", target, L"-HV", L"2021", L"-O3", L"-Gis"};
    const DxcBuffer input{source.data(), source.size(), DXC_CP_UTF8};
    Microsoft::WRL::ComPtr<IDxcResult> result;
    winrt::check_hresult(
        compiler->Compile(&input, arguments, std::size(arguments), nullptr, IID_PPV_ARGS(&result)));
    HRESULT status;
    winrt::check_hresult(result->GetStatus(&status));
    if (FAILED(status)) {
        Microsoft::WRL::ComPtr<IDxcBlobUtf8> errors;
        result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        throw std::runtime_error(errors ? errors->GetStringPointer()
                                        : "MSAA transfer shader compilation failed");
    }
    Microsoft::WRL::ComPtr<IDxcBlob> binary;
    winrt::check_hresult(result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&binary), nullptr));
    const auto* bytes = static_cast<const u8*>(binary->GetBufferPointer());
    return {bytes, bytes + binary->GetBufferSize()};
}
MsaaTransfer::Pipeline& MsaaTransfer::GetPipeline(DXGI_FORMAT format, u32 samples, bool integer,
                                                  bool depth, bool upload, bool stencil,
                                                  DXGI_FORMAT dsv_format, ResolveMode resolve,
                                                  u32 stencil_bit, DepthAlias alias) {
    const auto key = std::tuple{format,  samples,    integer, depth,       upload,
                                stencil, dsv_format, resolve, stencil_bit, alias};
    if (const auto found = pipelines.find(key); found != pipelines.end())
        return found->second;
    if (pipelines.size() >= 256)
        throw std::runtime_error("MSAA transfer pipeline budget exhausted");
    const std::string type = (integer || stencil) ? "uint4" : "float4";
    std::string source = fmt::format(
        "Texture2DArray<{}> planes : register(t0);\nTexture2DMSArray<{}> image : register(t1);\n",
        type, type);
    source += "cbuffer State : register(b0) { uint layer; uint samples; uint selectedSample; uint "
              "unused; };\n";
    const auto alias_encoding = GetD16AliasEncoding(format, samples);
    const bool uint_alias = alias_encoding == D16AliasEncoding::Uint16 ||
                            alias_encoding == D16AliasEncoding::PackedUint32;
    if (alias != DepthAlias::None && alias_encoding == D16AliasEncoding::Unsupported)
        throw std::runtime_error("Invalid D3D12 D16 color alias format");
    if (alias == DepthAlias::ColorToDepth && uint_alias) {
        source = R"(
Texture2DArray<uint4> color : register(t0);
cbuffer State : register(b0) { uint layer; };
float main(float4 p : SV_Position, uint sample_id : SV_SampleIndex) : SV_Depth {
    uint4 value = color.Load(int4(int2(p.xy), layer, 0));
)";
        source +=
            alias_encoding == D16AliasEncoding::PackedUint32
                ? "uint raw = (value[sample_id >> 1] >> ((sample_id & 1u) * 16u)) & 0xffffu;\n"
                : "uint raw = value[sample_id];\n";
        source += "return float(raw) / 65535.0f; }";
    } else if (alias == DepthAlias::ColorToDepth) {
        source = R"(
Texture2DArray<float4> color : register(t0);
cbuffer State : register(b0) { uint layer; };
float main(float4 p : SV_Position, uint sample_id : SV_SampleIndex) : SV_Depth {
    return color.Load(int4(int2(p.xy), layer, 0))[sample_id];
})";
    } else if (alias == DepthAlias::DepthToColor && uint_alias) {
        source = R"(
Texture2DMSArray<float> depthImage : register(t0);
cbuffer State : register(b0) { uint layer; };
uint LoadWord(int3 location, uint sample_id) {
    return uint(floor(saturate(depthImage.Load(location, sample_id)) * 65535.0f + 0.5f));
}
uint4 main(float4 p : SV_Position) : SV_Target0 {
    int3 location = int3(int2(p.xy), layer);
    uint4 value = 0;
)";
        const bool packed = alias_encoding == D16AliasEncoding::PackedUint32;
        const u32 lanes = packed ? samples / 2 : samples;
        for (u32 lane = 0; lane < lanes; ++lane) {
            if (packed)
                source += fmt::format(
                    "value[{}] = LoadWord(location, {}) | (LoadWord(location, {}) << 16u);\n", lane,
                    lane * 2, lane * 2 + 1);
            else
                source += fmt::format("value[{}] = LoadWord(location, {});\n", lane, lane);
        }
        source += "return value; }";
    } else if (alias == DepthAlias::DepthToColor) {
        source = R"(
Texture2DMSArray<float> depthImage : register(t0);
cbuffer State : register(b0) { uint layer; };
float4 main(float4 p : SV_Position) : SV_Target0 {
    int3 location = int3(int2(p.xy), layer);
    float4 value = float4(depthImage.Load(location, 0), depthImage.Load(location, 1), 0, 1);
)";
        if (samples == 4)
            source += "value.z = depthImage.Load(location, 2); "
                      "value.w = depthImage.Load(location, 3);\n";
        source += "return value; }";
    } else if (resolve == ResolveMode::Fmask) {
        const auto element = ResolveElementType(format);
        source = fmt::format(R"(
Buffer<uint> fmask : register(t0);
Texture2DMSArray<{0}> image : register(t1);
cbuffer State : register(b0) {{
    uint layer; uint coverageSamples; uint width; uint height; uint hasFmask;
}};
{0} main(float4 p : SV_Position) : SV_Target0 {{
    uint2 xy = uint2(p.xy);
    uint2 map = 0;
    if (hasFmask) {{
        uint pixel = (layer * height + xy.y) * width + xy.x;
        if (coverageSamples > 8) {{
            map.x = fmask[pixel * 2];
            map.y = fmask[pixel * 2 + 1];
        }} else {{
            map.x = fmask[pixel];
        }}
    }}
    {1}
}})",
                             element,
                             IsIntegerResolveFormat(format) ? R"(
    return image.Load(int3(xy, layer), map.x & 15);
)"
                                                            : R"(
    float4 color = 0;
    const float weight = rcp(float(coverageSamples));
    for (uint i = 0; i < coverageSamples; ++i) {
        const uint packed = i < 8 ? map.x : map.y;
        const uint fragment = hasFmask ? ((packed >> ((i & 7u) * 4u)) & 15u) : i;
        color += weight * image.Load(int3(xy, layer), fragment);
    }
    return color;
)");
    } else if (resolve == ResolveMode::SrgbAverage)
        source = R"(
Texture2DMSArray<float4> image : register(t0);
cbuffer State : register(b0) { uint layer; uint samples; uint width; uint height; };
float4 main(float4 p : SV_Position) : SV_Target0 {
    uint2 xy = uint2(p.xy);
    float4 color = 0;
    for (uint i = 0; i < samples; ++i)
        color += image.Load(int3(xy, layer), i);
    return color / samples;
})";
    else if (stencil && upload && stencil_bit < AllStencilBits) {
        // The shader executes per sample. Do not force early stencil: killed samples
        // must not update the selected bit.
        source += fmt::format(
            "void main(float4 p : SV_Position, uint sample : SV_SampleIndex) {{ "
            "uint value = planes.Load(int4(int2(p.xy), layer * samples + sample, 0)).x; "
            "if ((value & {}u) == 0) discard; }}",
            1u << stencil_bit);
    } else if (stencil && upload) {
        source += "uint main(float4 p : SV_Position, uint sample : SV_SampleIndex) : "
                  "SV_StencilRef { return planes.Load(int4(int2(p.xy), layer * samples + sample, "
                  "0)).x; }";
    } else if (stencil)
        source +=
            "uint main(float4 p : SV_Position) : SV_Target0 { return image.Load(int3(int2(p.xy), "
            "layer), selectedSample).y; }";
    else if (upload)
        source += fmt::format(
            "{} main(float4 p : SV_Position, uint sample : SV_SampleIndex) : {} {{ return "
            "planes.Load(int4(int2(p.xy), layer * samples + sample, 0)){}; }}",
            depth ? "float" : type, depth ? "SV_Depth" : "SV_Target0", depth ? ".x" : "");
    else
        source += fmt::format("{} main(float4 p : SV_Position) : SV_Target0 {{ return "
                              "image.Load(int3(int2(p.xy), layer), selectedSample); }}",
                              type);
    const auto pixel = Compile(source, L"ps_6_4");
    const bool alias_pass = alias != DepthAlias::None;
    D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                                 (alias_pass || resolve == ResolveMode::SrgbAverage) ? 1u : 2u, 0,
                                 0, 0};
    D3D12_ROOT_PARAMETER parameters[2]{};
    parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    parameters[0].Constants = {0, 0, alias_pass ? 1u : (resolve == ResolveMode::Fmask ? 5u : 4u)};
    parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[1].DescriptorTable = {1, &range};
    D3D12_ROOT_SIGNATURE_DESC root_description{2, parameters};
    Microsoft::WRL::ComPtr<ID3DBlob> blob, errors;
    winrt::check_hresult(D3D12SerializeRootSignature(&root_description,
                                                     D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors));
    Pipeline pipeline;
    winrt::check_hresult(device->CreateRootSignature(
        0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&pipeline.root)));
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = pipeline.root.Get();
    desc.VS = {vertex.data(), vertex.size()};
    desc.PS = {pixel.data(), pixel.size()};
    desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    desc.RasterizerState.DepthClipEnable = TRUE;
    desc.RasterizerState.MultisampleEnable = upload;
    auto& blend = desc.BlendState.RenderTarget[0];
    blend.SrcBlend = blend.SrcBlendAlpha = D3D12_BLEND_ONE;
    blend.DestBlend = blend.DestBlendAlpha = D3D12_BLEND_ZERO;
    blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    blend.LogicOp = D3D12_LOGIC_OP_NOOP;
    blend.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    desc.DepthStencilState.DepthEnable = depth && upload;
    desc.DepthStencilState.DepthWriteMask =
        depth && upload ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    desc.DepthStencilState.StencilEnable = stencil && upload;
    desc.DepthStencilState.StencilReadMask = D3D12_DEFAULT_STENCIL_READ_MASK;
    if (stencil && upload) {
        desc.DepthStencilState.StencilWriteMask = stencil_bit < AllStencilBits
                                                      ? static_cast<UINT8>(1u << stencil_bit)
                                                      : D3D12_DEFAULT_STENCIL_WRITE_MASK;
    }
    if (stencil && upload) {
        desc.DepthStencilState.FrontFace = {D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_REPLACE,
                                            D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS};
        desc.DepthStencilState.BackFace = desc.DepthStencilState.FrontFace;
    } else {
        desc.DepthStencilState.FrontFace = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
                                            D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_ALWAYS};
        desc.DepthStencilState.BackFace = desc.DepthStencilState.FrontFace;
    }
    desc.SampleMask = UINT_MAX;
    desc.SampleDesc.Count = upload ? samples : 1;
    desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    if ((depth || stencil) && upload)
        desc.DSVFormat = dsv_format;
    else {
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = format;
    }
    winrt::check_hresult(device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pipeline.state)));
    return pipelines.emplace(key, std::move(pipeline)).first->second;
}
void MsaaTransfer::RecordColorMsaaDepthAlias(ID3D12GraphicsCommandList* commands,
                                             ID3D12Resource* color, ID3D12Resource* depth,
                                             Resources& resources, DXGI_FORMAT color_format,
                                             bool to_depth, u32 first_destination_layer,
                                             u32 layers) {
    const auto desc = depth->GetDesc();
    const auto color_desc = color->GetDesc();
    const u32 input_layers = to_depth ? color_desc.DepthOrArraySize : desc.DepthOrArraySize;
    const u32 output_layers = to_depth ? desc.DepthOrArraySize : color_desc.DepthOrArraySize;
    if (!layers || layers > input_layers || first_destination_layer >= output_layers ||
        layers > output_layers - first_destination_layer)
        throw std::runtime_error("Invalid D3D12 color-depth alias layer window");
    // Uploading untouched destination layers and the alias pass can be recorded
    // together. The source SRV must not overwrite any generic upload descriptor.
    if (!resources.depth_alias_descriptors.Heap())
        resources.depth_alias_descriptors.Initialize(
            device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true);
    constexpr auto depth_format = DXGI_FORMAT_D16_UNORM;
    auto& pipeline = GetPipeline(color_format, desc.SampleDesc.Count, false, to_depth, to_depth,
                                 false, depth_format, ResolveMode::None, AllStencilBits,
                                 to_depth ? DepthAlias::ColorToDepth : DepthAlias::DepthToColor);
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (to_depth) {
        srv.Format = color_format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        srv.Texture2DArray = {0, 1, 0, layers, 0, 0};
    } else {
        srv.Format = DXGI_FORMAT_R16_UNORM;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
        srv.Texture2DMSArray = {0, layers};
    }
    device->CreateShaderResourceView(to_depth ? color : depth, &srv,
                                     resources.depth_alias_descriptors.Cpu(0));
    commands->SetPipelineState(pipeline.state.Get());
    commands->SetGraphicsRootSignature(pipeline.root.Get());
    ID3D12DescriptorHeap* heaps[]{resources.depth_alias_descriptors.Heap()};
    commands->SetDescriptorHeaps(1, heaps);
    commands->SetGraphicsRootDescriptorTable(1, resources.depth_alias_descriptors.Gpu(0));
    commands->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D12_VIEWPORT viewport{0, 0, float(desc.Width), float(desc.Height), 0, 1};
    const D3D12_RECT scissor{0, 0, LONG(desc.Width), LONG(desc.Height)};
    commands->RSSetViewports(1, &viewport);
    commands->RSSetScissorRects(1, &scissor);
    for (u32 layer = 0; layer < layers; ++layer) {
        const u32 output_layer = first_destination_layer + layer;
        if (to_depth) {
            D3D12_DEPTH_STENCIL_VIEW_DESC view{};
            view.Format = depth_format;
            view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
            view.Texture2DMSArray = {output_layer, 1};
            const auto target = resources.depth_targets.Cpu(layer);
            device->CreateDepthStencilView(depth, &view, target);
            commands->ClearDepthStencilView(target, D3D12_CLEAR_FLAG_DEPTH, 1.f, 0, 0, nullptr);
            commands->OMSetRenderTargets(0, nullptr, FALSE, &target);
        } else {
            D3D12_RENDER_TARGET_VIEW_DESC view{};
            view.Format = color_format;
            view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            view.Texture2DArray = {0, output_layer, 1, 0};
            const auto target = resources.targets.Cpu(layer);
            device->CreateRenderTargetView(color, &view, target);
            commands->OMSetRenderTargets(1, &target, FALSE, nullptr);
        }
        commands->SetGraphicsRoot32BitConstant(0, layer, 0);
        commands->DrawInstanced(3, 1, 0, 0);
    }
}

void MsaaTransfer::RecordResolve(ID3D12GraphicsCommandList* commands, ID3D12Resource* source,
                                 ID3D12Resource* destination, Resources& resources,
                                 ID3D12Resource* fmask, DXGI_FORMAT format, u32 width, u32 height,
                                 u32 first_source_layer, u32 layers, u32 coverage_samples) {
    RecordResolvePass(commands, source, destination, resources, fmask, format, width, height,
                      first_source_layer, layers, ResolveMode::Fmask, coverage_samples);
}
void MsaaTransfer::RecordSrgbResolve(ID3D12GraphicsCommandList* commands, ID3D12Resource* source,
                                     ID3D12Resource* destination, Resources& resources,
                                     DXGI_FORMAT format, u32 width, u32 height,
                                     u32 first_source_layer, u32 layers) {
    RecordResolvePass(commands, source, destination, resources, nullptr, format, width, height,
                      first_source_layer, layers, ResolveMode::SrgbAverage,
                      source->GetDesc().SampleDesc.Count);
}
void MsaaTransfer::RecordResolvePass(ID3D12GraphicsCommandList* commands, ID3D12Resource* source,
                                     ID3D12Resource* destination, Resources& resources,
                                     ID3D12Resource* fmask, DXGI_FORMAT format, u32 width,
                                     u32 height, u32 first_source_layer, u32 layers,
                                     ResolveMode mode, u32 coverage_samples) {
    if ((mode != ResolveMode::Fmask && fmask) || mode == ResolveMode::None)
        throw std::invalid_argument("Invalid D3D12 MSAA resolve mode or FMASK resource");
    const auto source_desc = source->GetDesc();
    const u32 samples = source_desc.SampleDesc.Count;
    const auto destination_desc = destination->GetDesc();
    if (source_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
        destination_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || samples <= 1 ||
        destination_desc.SampleDesc.Count != 1 || !width || !height ||
        (fmask ? coverage_samples < samples || coverage_samples > 16
               : coverage_samples != samples) ||
        width != source_desc.Width || height != source_desc.Height ||
        width > destination_desc.Width || height > destination_desc.Height || !layers ||
        first_source_layer >= source_desc.DepthOrArraySize ||
        layers > u32(source_desc.DepthOrArraySize) - first_source_layer ||
        layers > destination_desc.DepthOrArraySize)
        throw std::runtime_error("Invalid native views for D3D12 shader color resolve");
    auto& pipeline =
        GetPipeline(format, samples, false, false, false, false, DXGI_FORMAT_UNKNOWN, mode);
    if (!resources.resolve_descriptors.Heap()) {
        resources.resolve_descriptors.Initialize(device.Get(),
                                                 D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, true);
        resources.resolve_targets.Initialize(device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                                             source_desc.DepthOrArraySize, false);
        static_cast<void>(resources.resolve_descriptors.Allocate(2));
        static_cast<void>(resources.resolve_targets.Allocate(source_desc.DepthOrArraySize));
    }
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (mode == ResolveMode::Fmask) {
        srv.Format = DXGI_FORMAT_R32_UINT;
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv.Buffer.NumElements =
            fmask ? width * height * layers * (coverage_samples > 8 ? 2u : 1u) : 1;
        device->CreateShaderResourceView(fmask, &srv, resources.resolve_descriptors.Cpu(0));
        srv.Format = format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
        srv.Texture2DMSArray = {first_source_layer, layers};
        device->CreateShaderResourceView(source, &srv, resources.resolve_descriptors.Cpu(1));
    } else {
        srv.Format = format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
        srv.Texture2DMSArray = {first_source_layer, layers};
        device->CreateShaderResourceView(source, &srv, resources.resolve_descriptors.Cpu(0));
    }
    commands->SetPipelineState(pipeline.state.Get());
    commands->SetGraphicsRootSignature(pipeline.root.Get());
    ID3D12DescriptorHeap* heaps[]{resources.resolve_descriptors.Heap()};
    commands->SetDescriptorHeaps(1, heaps);
    commands->SetGraphicsRootDescriptorTable(1, resources.resolve_descriptors.Gpu(0));
    commands->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D12_VIEWPORT viewport{0, 0, float(width), float(height), 0, 1};
    const D3D12_RECT scissor{0, 0, LONG(width), LONG(height)};
    commands->RSSetViewports(1, &viewport);
    commands->RSSetScissorRects(1, &scissor);
    for (u32 layer = 0; layer < layers; ++layer) {
        const std::array<u32, 5> constants{layer, coverage_samples, width, height, fmask ? 1u : 0u};
        commands->SetGraphicsRoot32BitConstants(0, mode == ResolveMode::Fmask ? 5 : 4,
                                                constants.data(), 0);
        D3D12_RENDER_TARGET_VIEW_DESC view{};
        view.Format = format;
        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        view.Texture2DArray = {0, layer, 1, 0};
        const auto target = resources.resolve_targets.Cpu(layer);
        device->CreateRenderTargetView(destination, &view, target);
        commands->OMSetRenderTargets(1, &target, FALSE, nullptr);
        commands->DrawInstanced(3, 1, 0, 0);
    }
}
void MsaaTransfer::Barrier(Resources& resources, ID3D12GraphicsCommandList* commands,
                           D3D12_RESOURCE_STATES state) {
    if (resources.state == state)
        return;
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {resources.planes.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                          resources.state, state};
    commands->ResourceBarrier(1, &barrier);
    resources.state = state;
}
void MsaaTransfer::StencilBarrier(Resources& resources, ID3D12GraphicsCommandList* commands,
                                  D3D12_RESOURCE_STATES state) {
    if (resources.stencil_state == state)
        return;
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {resources.stencil_planes.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                          resources.stencil_state, state};
    commands->ResourceBarrier(1, &barrier);
    resources.stencil_state = state;
}
void MsaaTransfer::Record(ID3D12GraphicsCommandList* commands, ID3D12Resource* image,
                          Resources& resources, DXGI_FORMAT format, bool depth, bool upload) {
    const auto desc = image->GetDesc();
    const auto formats = GetMsaaFormat(format, depth);
    const auto plane_views = PlanarDepthStencilViews(format);
    const bool stencil_res = depth && plane_views.stencil != DXGI_FORMAT_UNKNOWN;
    const DXGI_FORMAT upload_dsv =
        stencil_res ? format
                    : (formats.transfer == DXGI_FORMAT_R16_UNORM ? DXGI_FORMAT_D16_UNORM
                                                                 : DXGI_FORMAT_D32_FLOAT);
    auto& pipeline = GetPipeline(formats.transfer, desc.SampleDesc.Count, formats.integer, depth,
                                 upload, false, upload_dsv);
    Barrier(resources, commands,
            upload ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                   : D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = formats.transfer;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    srv.Texture2DArray = {0, 1, 0, u32(desc.DepthOrArraySize) * desc.SampleDesc.Count, 0, 0};
    device->CreateShaderResourceView(resources.planes.Get(), &srv, resources.descriptors.Cpu(0));
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
    srv.Texture2DMSArray = {0, desc.DepthOrArraySize};
    if (stencil_res) {
        srv.Format = plane_views.depth;
    }
    device->CreateShaderResourceView(image, &srv, resources.descriptors.Cpu(1));
    commands->SetPipelineState(pipeline.state.Get());
    commands->SetGraphicsRootSignature(pipeline.root.Get());
    ID3D12DescriptorHeap* heaps[]{resources.descriptors.Heap()};
    commands->SetDescriptorHeaps(1, heaps);
    commands->SetGraphicsRootDescriptorTable(1, resources.descriptors.Gpu(0));
    commands->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D12_VIEWPORT viewport{0, 0, float(desc.Width), float(desc.Height), 0, 1};
    const D3D12_RECT scissor{0, 0, LONG(desc.Width), LONG(desc.Height)};
    commands->RSSetViewports(1, &viewport);
    commands->RSSetScissorRects(1, &scissor);
    for (u32 layer = 0; layer < desc.DepthOrArraySize; ++layer) {
        const u32 count = upload ? 1 : desc.SampleDesc.Count;
        for (u32 sample = 0; sample < count; ++sample) {
            const u32 index = upload ? layer : layer * desc.SampleDesc.Count + sample;
            const std::array<u32, 4> constants{layer, desc.SampleDesc.Count, sample, 0};
            commands->SetGraphicsRoot32BitConstants(0, 4, constants.data(), 0);
            if (depth && upload) {
                D3D12_DEPTH_STENCIL_VIEW_DESC view{};
                view.Format = upload_dsv;
                if (stencil_res)
                    view.Flags = D3D12_DSV_FLAG_READ_ONLY_STENCIL;
                view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                view.Texture2DMSArray = {layer, 1};
                const auto target = resources.depth_targets.Cpu(index);
                device->CreateDepthStencilView(image, &view, target);
                commands->ClearDepthStencilView(target, D3D12_CLEAR_FLAG_DEPTH, 1.f, 0, 0, nullptr);
                commands->OMSetRenderTargets(0, nullptr, FALSE, &target);
            } else {
                D3D12_RENDER_TARGET_VIEW_DESC view{};
                view.Format = formats.transfer;
                if (upload) {
                    view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                    view.Texture2DMSArray = {layer, 1};
                } else {
                    view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                    view.Texture2DArray = {0, index, 1, 0};
                }
                const auto target = resources.targets.Cpu(index);
                device->CreateRenderTargetView(upload ? image : resources.planes.Get(), &view,
                                               target);
                commands->OMSetRenderTargets(1, &target, FALSE, nullptr);
            }
            commands->DrawInstanced(3, 1, 0, 0);
        }
    }
}
void MsaaTransfer::RecordStencil(ID3D12GraphicsCommandList* commands, ID3D12Resource* image,
                                 Resources& resources, DXGI_FORMAT dsv_format, bool upload) {
    const auto desc = image->GetDesc();
    D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
    const bool bit_upload =
        upload && (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options,
                                                      sizeof(options))) ||
                   !options.PSSpecifiedStencilRefSupported);
    const u32 pass_count = bit_upload ? AllStencilBits : 1u;
    std::array<Pipeline*, AllStencilBits> passes{};
    for (u32 pass = 0; pass < pass_count; ++pass) {
        passes[pass] = &GetPipeline(DXGI_FORMAT_R8_UINT, desc.SampleDesc.Count, true, false, upload,
                                    true, upload ? dsv_format : DXGI_FORMAT_UNKNOWN,
                                    ResolveMode::None, bit_upload ? pass : AllStencilBits);
    }
    if (upload)
        StencilBarrier(resources, commands, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    else
        StencilBarrier(resources, commands, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Format = DXGI_FORMAT_R8_UINT;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    srv.Texture2DArray = {0, 1, 0, u32(desc.DepthOrArraySize) * desc.SampleDesc.Count, 0, 0};
    device->CreateShaderResourceView(resources.stencil_planes.Get(), &srv,
                                     resources.stencil_descriptors.Cpu(0));
    srv.Format = PlanarDepthStencilViews(dsv_format).stencil;
    if (srv.Format == DXGI_FORMAT_UNKNOWN)
        throw std::runtime_error("Multisample stencil transfer requires a stencil plane");
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
    srv.Texture2DMSArray = {0, desc.DepthOrArraySize};
    device->CreateShaderResourceView(image, &srv, resources.stencil_descriptors.Cpu(1));
    ID3D12DescriptorHeap* heaps[]{resources.stencil_descriptors.Heap()};
    commands->SetDescriptorHeaps(1, heaps);
    const auto bind = [&](const Pipeline& pipeline) {
        commands->SetPipelineState(pipeline.state.Get());
        commands->SetGraphicsRootSignature(pipeline.root.Get());
        commands->SetGraphicsRootDescriptorTable(1, resources.stencil_descriptors.Gpu(0));
    };
    if (!bit_upload)
        bind(*passes.front());
    commands->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    const D3D12_VIEWPORT viewport{0, 0, float(desc.Width), float(desc.Height), 0, 1};
    const D3D12_RECT scissor{0, 0, LONG(desc.Width), LONG(desc.Height)};
    commands->RSSetViewports(1, &viewport);
    commands->RSSetScissorRects(1, &scissor);
    for (u32 layer = 0; layer < desc.DepthOrArraySize; ++layer) {
        const u32 count = upload ? 1 : desc.SampleDesc.Count;
        for (u32 sample = 0; sample < count; ++sample) {
            const u32 index = upload ? layer : layer * desc.SampleDesc.Count + sample;
            const std::array<u32, 4> constants{layer, desc.SampleDesc.Count, sample, 0};
            if (upload) {
                D3D12_DEPTH_STENCIL_VIEW_DESC view{};
                view.Format = dsv_format;
                view.Flags = D3D12_DSV_FLAG_READ_ONLY_DEPTH;
                view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                view.Texture2DMSArray = {layer, 1};
                const auto target = resources.depth_targets.Cpu(index);
                device->CreateDepthStencilView(image, &view, target);
                commands->ClearDepthStencilView(target, D3D12_CLEAR_FLAG_STENCIL, 1.f, 0, 0,
                                                nullptr);
                commands->OMSetRenderTargets(0, nullptr, FALSE, &target);
                if (bit_upload) {
                    commands->OMSetStencilRef(0xff);
                    for (u32 pass = 0; pass < pass_count; ++pass) {
                        bind(*passes[pass]);
                        commands->SetGraphicsRoot32BitConstants(0, 4, constants.data(), 0);
                        commands->DrawInstanced(3, 1, 0, 0);
                    }
                    continue;
                }
            } else {
                D3D12_RENDER_TARGET_VIEW_DESC view{};
                view.Format = DXGI_FORMAT_R8_UINT;
                view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                view.Texture2DArray = {0, index, 1, 0};
                const auto target = resources.targets.Cpu(index);
                device->CreateRenderTargetView(resources.stencil_planes.Get(), &view, target);
                commands->OMSetRenderTargets(1, &target, FALSE, nullptr);
            }
            commands->SetGraphicsRoot32BitConstants(0, 4, constants.data(), 0);
            commands->DrawInstanced(3, 1, 0, 0);
        }
    }
}
} // namespace D3D12
