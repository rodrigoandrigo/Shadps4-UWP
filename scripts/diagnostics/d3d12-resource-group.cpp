#include "video_core/texture_cache/tile.h"
#include "common/path_util.h"
#include "video_core/amdgpu/resource.h"
#include "video_core/renderer_d3d12/format_views.h"
#include "video_core/renderer_d3d12/command_runtime.h"
#include "video_core/renderer_d3d12/gpu_commands.h"
#include "video_core/renderer_d3d12/image_cache.h"
#include "video_core/renderer_d3d12/primitive_rasterization.h"
#include "video_core/renderer_d3d12/shader_cache.h"
#include "video_core/texture_cache/cpu_tiling.h"
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <d3d12sdklayers.h>
#include <fstream>
#include <iostream>
#include <roapi.h>
#include <stdexcept>
#include <vector>
#include <windows.h>

void Check(HRESULT result) {
  if (FAILED(result))
    throw std::runtime_error("HRESULT=" + std::to_string(uint32_t(result)));
}

void CheckGpuMessages(ID3D12Device *device) {
  Microsoft::WRL::ComPtr<ID3D12InfoQueue> messages;
  if (FAILED(device->QueryInterface(IID_PPV_ARGS(&messages))))
    return;
  for (UINT64 index = 0; index < messages->GetNumStoredMessages(); ++index) {
    SIZE_T size{};
    Check(messages->GetMessage(index, nullptr, &size));
    std::vector<uint8_t> storage(size);
    auto *message = reinterpret_cast<D3D12_MESSAGE *>(storage.data());
    Check(messages->GetMessage(index, message, &size));
    if (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
        message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION) {
      std::cerr << message->pDescription << '\n';
      throw std::runtime_error("Runtime D3D12 validation reported an error");
    }
  }
}

struct Case {
  vk::Format first, second;
  DXGI_FORMAT first_view, second_view;
  uint32_t components, component_bits;
  uint32_t block_bytes{};
  bool srgb{};
};
std::vector<u32> ReadSpirv(const char *path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file || file.tellg() <= 0 || file.tellg() % 4)
    throw std::runtime_error("Invalid diagnostic SPIR-V file");
  std::vector<u32> words(static_cast<size_t>(file.tellg()) / 4);
  file.seekg(0);
  if (!file.read(reinterpret_cast<char *>(words.data()), words.size() * 4))
    throw std::runtime_error("Cannot read diagnostic SPIR-V");
  return words;
}
struct ReplayProgram {
  std::shared_ptr<const D3D12::ShaderBinary> source, vertex, expand;
  std::vector<D3D12::ShaderCache::StageOutput> fields;
  std::vector<D3D12_SO_DECLARATION_ENTRY> declarations;
  u32 stride{};
};
ReplayProgram PrepareReplay(D3D12::ShaderCache &shaders,
                            std::shared_ptr<const D3D12::ShaderBinary> source,
                            const std::array<f32, 32> &viewports) {
  ReplayProgram result;
  result.source = source;
  result.expand = shaders.CompilePointExpand(*source, viewports, true, true);
  result.fields = shaders.StageOutputs(*source);
  auto replay = shaders.GeometryReplayInterface(*source) +
                "ByteAddressBuffer Captured : register(t0,space100);\n"
                "SPIRV_Cross_Output main(uint id : SV_VertexID) { "
                "SPIRV_Cross_Output value;\n";
  for (u32 field = 0; field < result.fields.size(); ++field) {
    const auto &item = result.fields[field];
    result.declarations.push_back({0, item.semantic.c_str(), item.index, 0,
                                   static_cast<BYTE>(item.components), 0});
    const auto load = "Captured.Load" +
                      (item.components == 1 ? std::string{}
                                            : std::to_string(item.components)) +
                      "(id * STRIDE + " + std::to_string(result.stride) + ")";
    replay +=
        "value.p" + std::to_string(field) + " = " +
        (item.integer ? item.signed_integer ? "asint(" : "(" : "asfloat(") +
        load + ");\n";
    result.stride += item.components * 4;
  }
  replay = "#define STRIDE " + std::to_string(result.stride) + "\n" + replay +
           "return value; }\n";
  result.vertex = shaders.CompileHelperHlsl(replay, Shader::SwStage::Vertex);
  return result;
}
void CheckRasterization(D3D12DeviceContext &context,
                        D3D12::ShaderCache &shaders) {
  const auto hs_words = ReadSpirv("tessellation-types.tesc.spv");
  const auto ds_words = ReadSpirv("tessellation-types.tese.spv");
  const D3D12::TessellationLink linkage{
      AmdGpu::TessellationType::Triangle,
      AmdGpu::TessellationPartitioning::Integer,
      AmdGpu::TessellationTopology::TriangleCcw, 3, 3};
  const auto hs =
      shaders.CompileSpirv(hs_words, Shader::SwStage::TessellationControl,
                           false, false, false, &linkage);
  const auto ds =
      shaders.CompileSpirv(ds_words, Shader::SwStage::TessellationEval, false,
                           false, false, &linkage, hs_words);
  const auto expect_rejection = [&](const char *path, Shader::SwStage stage,
                                    const char *diagnostic) {
    const auto words = ReadSpirv(path);
    try {
      shaders.CompileSpirv(words, stage, false, false, false, &linkage,
                           hs_words);
    } catch (const std::exception &error) {
      if (std::string(error.what()).find(diagnostic) != std::string::npos)
        return;
      throw;
    }
    throw std::runtime_error(
        "Unsupported tessellation contract was silently accepted");
  };
  expect_rejection("tessellation-mismatch.spv",
                   Shader::SwStage::TessellationEval,
                   "field shapes do not match");
  expect_rejection("tessellation-array-mismatch.spv",
                   Shader::SwStage::TessellationEval,
                   "array shapes do not match");
  expect_rejection("tessellation-MISMATCHED_BUILTIN.spv",
                   Shader::SwStage::TessellationEval,
                   "builtin array shapes do not match");
  expect_rejection("tessellation-barrier.spv",
                   Shader::SwStage::TessellationControl, "barrier-free");
  const auto vs_words = ReadSpirv("tessellation-types.vert.spv");
  const auto vs = shaders.CompileSpirv(vs_words, Shader::SwStage::Vertex);
  const auto ps = shaders.CompileHelperHlsl(
      "struct Input { float4 position : SV_Position; float4 color : TEXCOORD0; "
      "}; float4 main(Input input) : SV_Target0 { return input.color; }",
      Shader::SwStage::Fragment);
  D3D12_ROOT_SIGNATURE_DESC root_desc{};
  D3D12_ROOT_PARAMETER parameters[3]{};
  parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  parameters[0].Constants = {1, 0, 4};
  parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
  parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
  parameters[1].Descriptor = {0, 100};
  parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
  parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  parameters[2].Constants = {0, 100, 1};
  root_desc.NumParameters = 3;
  root_desc.pParameters = parameters;
  root_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT;
  Microsoft::WRL::ComPtr<ID3DBlob> blob, errors;
  Check(D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                    &blob, &errors));
  Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
  Check(context.Device()->CreateRootSignature(
      0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));
  std::vector<std::shared_ptr<const D3D12::ShaderBinary>> domains{ds};
  for (const char *path :
       {"tessellation-NEGATIVE_CLIP.spv", "tessellation-NEGATIVE_CULL.spv"})
    domains.push_back(
        shaders.CompileSpirv(ReadSpirv(path), Shader::SwStage::TessellationEval,
                             false, false, false, &linkage, hs_words));
  const auto point_vs = shaders.CompileSpirv(ReadSpirv("point-size.vert.spv"),
                                             Shader::SwStage::Vertex);
  std::array<f32, 32> point_viewports{};
  point_viewports[0] = 32;
  point_viewports[1] = 16;
  const auto point_gs =
      shaders.CompilePointExpand(*point_vs, point_viewports, true);
  const auto point_pass = shaders.CompileSpirv(ReadSpirv("point-pass.geom.spv"),
                                               Shader::SwStage::Geometry);
  auto point_link = linkage;
  point_link.topology = AmdGpu::TessellationTopology::Point;
  const auto point_hs =
      shaders.CompileSpirv(hs_words, Shader::SwStage::TessellationControl,
                           false, false, false, &point_link);
  const auto point_ds =
      shaders.CompileSpirv(ReadSpirv("tessellation-POINT_MODE.spv"),
                           Shader::SwStage::TessellationEval, false, false,
                           false, &point_link, hs_words);
  const auto domain_point_gs =
      shaders.CompilePointExpand(*point_ds, point_viewports, true);
  const auto geometry_replay =
      PrepareReplay(shaders, point_pass, point_viewports);
  const auto domain_capture = shaders.CompilePrimitiveCapture(
      *point_ds, AmdGpu::GsOutputPrimitiveType::PointList);
  const auto domain_replay =
      PrepareReplay(shaders, domain_capture, point_viewports);
  const auto capture_ps = shaders.CompileSpirv(
      ReadSpirv("point-matching.frag.spv"), Shader::SwStage::Fragment);
  const auto viewport_vs = shaders.CompileSpirv(
      ReadSpirv("point-viewport.vert.spv"), Shader::SwStage::Vertex);
  const auto layer_gs = shaders.CompileSpirv(ReadSpirv("point-layer.geom.spv"),
                                             Shader::SwStage::Geometry);
  auto layer_viewports = point_viewports;
  layer_viewports[0] = layer_viewports[2] = layer_viewports[3] = 16;
  const auto layer_replay = PrepareReplay(shaders, layer_gs, layer_viewports);
  const auto line_vs = shaders.CompileSpirv(ReadSpirv("line-size.vert.spv"),
                                            Shader::SwStage::Vertex);
  const auto line_pass = shaders.CompileSpirv(ReadSpirv("line-pass.geom.spv"),
                                              Shader::SwStage::Geometry);
  auto line_replay = PrepareReplay(shaders, line_pass, layer_viewports);
  auto line_interface = *line_pass;
  line_interface.hlsl = shaders.OutputInterface(*line_pass);
  Shader::HwFragmentRuntimeInfo line_fragment{};
  line_replay.expand = shaders.CompileLineExpand(
      line_interface, line_fragment, true, false,
      D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, false, 3.f, 0xffff, 0, false, 0.f,
      layer_viewports, false, true, false, 0, 0, true, true);
  auto stipple_replay = PrepareReplay(shaders, line_pass, layer_viewports);
  stipple_replay.expand = shaders.CompileLineExpand(
      line_interface, line_fragment, true, false,
      D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, false, 3.f, 0x5555, 0, false, 1.f,
      layer_viewports, false, true, false, 0, 0, true, true);
  const auto line_ps = shaders.CompileSpirv(ReadSpirv("line-matching.frag.spv"),
                                            Shader::SwStage::Fragment);
  auto layer_identity = PrepareReplay(shaders, layer_gs, layer_viewports);
  layer_identity.expand = shaders.CompileGeometryReplay(
      *layer_gs, AmdGpu::GsOutputPrimitiveType::PointList);
  for (const auto &field : shaders.StageOutputs(*layer_replay.vertex))
    if (field.semantic == "SV_ViewportArrayIndex" ||
        field.semantic == "SV_RenderTargetArrayIndex")
      throw std::runtime_error("Geometry replay must transport viewport and "
                               "layer without vertex-stage system exports");
  D3D12::GpuCommands gpu_commands;
  gpu_commands.Initialize(context, shaders);
  const auto domain_ps = shaders.CompileSpirv(
      ReadSpirv("point-identity.frag.spv"), Shader::SwStage::Fragment);
  gpu_commands.PrepareGeometry(
      std::max({geometry_replay.stride, domain_replay.stride,
                layer_replay.stride, line_replay.stride}) *
          64,
      1);
  std::vector<u8> domain_reference;
  const auto scenarios = domains.size() + 8;
  D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS quality{
      DXGI_FORMAT_R8G8B8A8_UNORM, 4};
  Check(context.Device()->CheckFeatureSupport(
      D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &quality, sizeof(quality)));
  if (!quality.NumQualityLevels)
    throw std::runtime_error(
        "The combined raster diagnostic requires RGBA8 MSAA4 support");
  for (size_t iteration = 0; iteration < scenarios * 4; ++iteration) {
    const auto scenario = iteration % scenarios;
    const bool front_ccw = (iteration / scenarios) % 2 != 0;
    const u32 samples = iteration >= scenarios * 2 ? 4 : 1;
    const bool non_polygon = scenario >= domains.size();
    const bool lines = scenario >= domains.size() + 6;
    const bool stipple = scenario == domains.size() + 7;
    const bool identity = scenario == domains.size() + 5;
    const bool layered = scenario >= domains.size() + 4;
    const u32 layers = layered ? 2 : 1;
    const bool domain_points = !layered && scenario >= domains.size() + 2;
    const bool captured = layered || scenario == domains.size() + 1 ||
                          scenario == domains.size() + 3;
    const auto &capture = stipple         ? stipple_replay
                          : lines         ? line_replay
                          : identity      ? layer_identity
                          : layered       ? layer_replay
                          : domain_points ? domain_replay
                                          : geometry_replay;
    const u32 capture_stride = capture.stride;
    const auto &domain = domains[non_polygon ? 0 : scenario];
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root.Get();
    const auto &active_vs = captured        ? capture.vertex
                            : domain_points ? vs
                            : non_polygon   ? point_vs
                                            : vs;
    desc.VS = {active_vs->dxil.data(), active_vs->dxil.size()};
    if (non_polygon) {
      const auto &expand = captured        ? capture.expand
                           : domain_points ? domain_point_gs
                                           : point_gs;
      desc.GS = {expand->dxil.data(), expand->dxil.size()};
    }
    if (!non_polygon || (domain_points && !captured)) {
      const auto &active_hs = domain_points ? point_hs : hs;
      const auto &active_ds = domain_points ? point_ds : domain;
      desc.HS = {active_hs->dxil.data(), active_hs->dxil.size()};
      desc.DS = {active_ds->dxil.data(), active_ds->dxil.size()};
    }
    auto active_ps = lines           ? line_ps
                     : domain_points ? domain_ps
                     : captured      ? capture_ps
                                     : ps;
    if (non_polygon) {
      const auto &producer = captured        ? capture.expand
                             : domain_points ? domain_point_gs
                                             : point_gs;
      active_ps = shaders.CompileFragmentInterface(active_ps, *producer);
    }
    desc.PS = {active_ps->dxil.data(), active_ps->dxil.size()};
    desc.SampleMask = UINT_MAX;
    desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    desc.RasterizerState.FrontCounterClockwise = front_ccw;
    if (non_polygon) {
      desc.RasterizerState.CullMode =
          front_ccw ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_FRONT;
      desc.RasterizerState.FillMode = D3D12_FILL_MODE_WIREFRAME;
      desc.RasterizerState = D3D12::NonPolygonRasterizer(desc.RasterizerState);
      desc.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
      desc.DepthStencilState.StencilEnable = TRUE;
      desc.DepthStencilState.StencilReadMask =
          desc.DepthStencilState.StencilWriteMask = 0xff;
      desc.DepthStencilState.FrontFace = {
          D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
          D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS};
      desc.DepthStencilState.BackFace = {
          D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
          D3D12_COMPARISON_FUNC_NEVER};
    }
    desc.RasterizerState.MultisampleEnable = samples > 1;
    desc.RasterizerState.DepthClipEnable = TRUE;
    desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
        D3D12_COLOR_WRITE_ENABLE_ALL;
    desc.PrimitiveTopologyType = non_polygon && (!domain_points || captured)
                                     ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
                                     : D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    if (lines)
      desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
    desc.NumRenderTargets = 1;
    desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = samples;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline;
    const auto pipeline_result = context.Device()->CreateGraphicsPipelineState(
        &desc, IID_PPV_ARGS(&pipeline));
    if (FAILED(pipeline_result)) {
      std::ofstream("tessellation-control.hlsl") << hs->hlsl;
      std::ofstream("tessellation-evaluation.hlsl") << domain->hlsl;
      std::ofstream("point-size.hlsl") << point_gs->hlsl;
      Microsoft::WRL::ComPtr<ID3D12InfoQueue> messages;
      if (SUCCEEDED(context.Device()->QueryInterface(IID_PPV_ARGS(&messages))))
        for (UINT64 i = 0; i < messages->GetNumStoredMessages(); ++i) {
          SIZE_T size{};
          messages->GetMessage(i, nullptr, &size);
          std::vector<u8> storage(size);
          auto *message = reinterpret_cast<D3D12_MESSAGE *>(storage.data());
          if (SUCCEEDED(messages->GetMessage(i, message, &size)))
            std::cerr << message->pDescription << '\n';
        }
    }
    Check(pipeline_result);
    Microsoft::WRL::ComPtr<ID3D12PipelineState> capture_pipeline;
    if (captured) {
      auto capture_desc = desc;
      const auto &capture_vs = lines           ? line_vs
                               : layered       ? viewport_vs
                               : domain_points ? vs
                                               : point_vs;
      capture_desc.VS = {capture_vs->dxil.data(), capture_vs->dxil.size()};
      capture_desc.GS = {capture.source->dxil.data(),
                         capture.source->dxil.size()};
      if (domain_points) {
        capture_desc.HS = {point_hs->dxil.data(), point_hs->dxil.size()};
        capture_desc.DS = {point_ds->dxil.data(), point_ds->dxil.size()};
        capture_desc.PrimitiveTopologyType =
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
      }
      capture_desc.PS = {};
      capture_desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
      capture_desc.DepthStencilState.StencilEnable = FALSE;
      capture_desc.SampleDesc.Count = 1;
      capture_desc.RasterizerState.MultisampleEnable = FALSE;
      capture_desc.NumRenderTargets = 0;
      capture_desc.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
      capture_desc.StreamOutput = {
          capture.declarations.data(),
          static_cast<UINT>(capture.declarations.size()), &capture_stride, 1,
          D3D12_SO_NO_RASTERIZED_STREAM};
      Check(context.Device()->CreateGraphicsPipelineState(
          &capture_desc, IID_PPV_ARGS(&capture_pipeline)));
    }
    D3D12_RESOURCE_DESC texture{};
    texture.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texture.Width = 32;
    texture.Height = 16;
    texture.DepthOrArraySize = texture.MipLevels = texture.SampleDesc.Count = 1;
    texture.DepthOrArraySize = layers;
    texture.SampleDesc.Count = samples;
    texture.Format = desc.RTVFormats[0];
    texture.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    Microsoft::WRL::ComPtr<ID3D12Resource> target, readback, resolved;
    Check(context.Device()->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &texture,
        D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&target)));
    if (samples > 1) {
      texture.SampleDesc.Count = 1;
      texture.Flags = D3D12_RESOURCE_FLAG_NONE;
      Check(context.Device()->CreateCommittedResource(
          &heap, D3D12_HEAP_FLAG_NONE, &texture,
          D3D12_RESOURCE_STATE_RESOLVE_DEST, nullptr, IID_PPV_ARGS(&resolved)));
    }
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> footprints(layers);
    UINT64 bytes{};
    context.Device()->GetCopyableFootprints(
        &texture, 0, layers, 0, footprints.data(), nullptr, nullptr, &bytes);
    const auto &footprint = footprints[layered ? 1 : 0];
    D3D12_RESOURCE_DESC buffer{};
    buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer.Width = bytes;
    buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels =
        buffer.SampleDesc.Count = 1;
    buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    Check(context.Device()->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST,
        nullptr, IID_PPV_ARGS(&readback)));
    Microsoft::WRL::ComPtr<ID3D12Resource> counter_readback;
    if (captured) {
      buffer.Width = 16;
      Check(context.Device()->CreateCommittedResource(
          &heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST,
          nullptr, IID_PPV_ARGS(&counter_readback)));
    }
    D3D12_DESCRIPTOR_HEAP_DESC rtv_desc{};
    rtv_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    rtv_desc.NumDescriptors = 1;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> rtv_heap;
    Check(context.Device()->CreateDescriptorHeap(&rtv_desc,
                                                 IID_PPV_ARGS(&rtv_heap)));
    const auto rtv = rtv_heap->GetCPUDescriptorHandleForHeapStart();
    context.Device()->CreateRenderTargetView(target.Get(), nullptr, rtv);
    Microsoft::WRL::ComPtr<ID3D12Resource> stencil;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> dsv_heap;
    D3D12_CPU_DESCRIPTOR_HANDLE dsv{};
    if (non_polygon) {
      auto stencil_desc = target->GetDesc();
      stencil_desc.Format = desc.DSVFormat;
      stencil_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
      D3D12_CLEAR_VALUE stencil_clear{};
      stencil_clear.Format = desc.DSVFormat;
      stencil_clear.DepthStencil.Depth = 1;
      D3D12_HEAP_PROPERTIES stencil_heap{};
      stencil_heap.Type = D3D12_HEAP_TYPE_DEFAULT;
      Check(context.Device()->CreateCommittedResource(
          &stencil_heap, D3D12_HEAP_FLAG_NONE, &stencil_desc,
          D3D12_RESOURCE_STATE_DEPTH_WRITE, &stencil_clear,
          IID_PPV_ARGS(&stencil)));
      D3D12_DESCRIPTOR_HEAP_DESC dsv_desc{};
      dsv_desc.NumDescriptors = 1;
      dsv_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
      Check(context.Device()->CreateDescriptorHeap(&dsv_desc,
                                                   IID_PPV_ARGS(&dsv_heap)));
      dsv = dsv_heap->GetCPUDescriptorHandleForHeapStart();
      context.Device()->CreateDepthStencilView(stencil.Get(), nullptr, dsv);
    }
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commands;
    context.CreateDirectCommands(allocator, commands);
    const u32 base_vertex_instance[4]{};
    if (captured) {
      const auto stream = gpu_commands.BeginGeometry(commands.Get());
      commands->SetGraphicsRootSignature(root.Get());
      commands->SetGraphicsRoot32BitConstants(0, 4, base_vertex_instance, 0);
      commands->SetPipelineState(capture_pipeline.Get());
      commands->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
      commands->SOSetTargets(0, 1, &stream);
      commands->IASetPrimitiveTopology(
          lines           ? D3D_PRIMITIVE_TOPOLOGY_LINELIST
          : domain_points ? D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST
                          : D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
      commands->DrawInstanced(lines ? 4 : domain_points ? 6 : 8, 1, 0, 0);
      gpu_commands.EndGeometry(commands.Get(), capture_stride, 1);
      gpu_commands.CopyGeometryCounter(commands.Get(), counter_readback.Get());
    }
    const float clear[]{non_polygon ? 0.f : 1.f, 0, 0, non_polygon ? 0.f : 1.f};
    commands->ClearRenderTargetView(rtv, clear, 0, nullptr);
    if (non_polygon) {
      commands->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_STENCIL, 1, 0, 0,
                                      nullptr);
      commands->OMSetStencilRef(1);
    }
    commands->OMSetRenderTargets(1, &rtv, FALSE, non_polygon ? &dsv : nullptr);
    const D3D12_VIEWPORT viewports[2]{{0, 0, layered ? 16.f : 32.f, 16, 0, 1},
                                      {16, 0, 16, 16, 0, 1}};
    const D3D12_RECT scissors[2]{{0, 0, layered ? 16 : 32, 16},
                                 {16, 0, 32, 16}};
    commands->RSSetViewports(layered ? 2 : 1, viewports);
    commands->RSSetScissorRects(layered ? 2 : 1, scissors);
    commands->SetGraphicsRootSignature(root.Get());
    commands->SetGraphicsRoot32BitConstants(0, 4, base_vertex_instance, 0);
    commands->SetPipelineState(pipeline.Get());
    commands->IASetPrimitiveTopology(
        lines ? D3D_PRIMITIVE_TOPOLOGY_LINELIST
        : non_polygon && (!domain_points || captured)
            ? D3D_PRIMITIVE_TOPOLOGY_POINTLIST
            : D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST);
    if (captured) {
      commands->SetGraphicsRootShaderResourceView(
          1, gpu_commands.GeometryVertices()->GetGPUVirtualAddress());
      gpu_commands.ExecuteGeometry(commands.Get(), root.Get(), 2, 1);
    } else
      commands->DrawInstanced(domain_points ? 6 : non_polygon ? 8 : 3, 1, 0, 0);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {target.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                          D3D12_RESOURCE_STATE_RENDER_TARGET,
                          samples > 1 ? D3D12_RESOURCE_STATE_RESOLVE_SOURCE
                                      : D3D12_RESOURCE_STATE_COPY_SOURCE};
    commands->ResourceBarrier(1, &barrier);
    if (samples > 1) {
      for (u32 layer = 0; layer < layers; ++layer)
        commands->ResolveSubresource(resolved.Get(), layer, target.Get(), layer,
                                     texture.Format);
      barrier.Transition = {
          resolved.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
          D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
      commands->ResourceBarrier(1, &barrier);
    }
    D3D12_TEXTURE_COPY_LOCATION source{}, destination{};
    source.pResource = samples > 1 ? resolved.Get() : target.Get();
    source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    destination.pResource = readback.Get();
    destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    destination.PlacedFootprint = footprint;
    for (u32 layer = 0; layer < layers; ++layer) {
      source.SubresourceIndex = layer;
      destination.PlacedFootprint = footprints[layer];
      commands->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
    }
    Check(commands->Close());
    context.Wait(context.Submit(commands.Get()));
    if (captured) {
      u32 *count{};
      const D3D12_RANGE counter_range{0, 4};
      Check(counter_readback->Map(0, &counter_range,
                                  reinterpret_cast<void **>(&count)));
      const bool complete = domain_points
                                ? *count > 0 && *count <= capture_stride * 64 &&
                                      *count % capture_stride == 0
                                : *count == capture_stride * (lines ? 4 : 8);
      std::cout << "CAPTURE_RECORDS scenario=" << scenario
                << " vertices=" << *count / capture_stride
                << " samples=" << samples << " front_ccw=" << front_ccw << '\n';
      const D3D12_RANGE no_counter_writes{};
      counter_readback->Unmap(0, &no_counter_writes);
      if (!complete)
        throw std::runtime_error("Geometry capture lost point records");
    }
    u8 *data{};
    const D3D12_RANGE range{0, static_cast<SIZE_T>(bytes)};
    Check(readback->Map(0, &range, reinterpret_cast<void **>(&data)));
    const auto pixel =
        data + footprint.Offset + 8 * footprint.Footprint.RowPitch + 16 * 4;
    bool valid = pixel[0] == (scenario == 0 ? 0 : 255) &&
                 pixel[1] == (scenario == 0 ? 255 : 0) && pixel[2] == 0 &&
                 pixel[3] == 255;
    if (domain_points) {
      std::vector<u8> pixels;
      for (u32 y = 0; y < 16; ++y) {
        const auto row =
            data + footprint.Offset + y * footprint.Footprint.RowPitch;
        pixels.insert(pixels.end(), row, row + 32 * 4);
      }
      if (!captured) {
        domain_reference = pixels;
        valid = false;
        for (u32 i = 0; i < pixels.size(); i += 4)
          valid |= pixels[i] == 255 && pixels[i + 1] == 0 &&
                   pixels[i + 2] == 0 && pixels[i + 3] == 255;
      } else
        valid = pixels == domain_reference;
    } else if (non_polygon) {
      valid = true;
      for (u32 y = 0; y < 16; ++y)
        for (u32 x = 0; x < 32; ++x) {
          std::array<u8, 4> expected{};
          if (x == 4 && y == 8)
            expected = {255, 0, 0, 255};
          if (x >= 11 && x < 14 && y >= 7 && y < 10)
            expected = {0, 255, 0, 255};
          if (x >= 22 && x < 27 && y >= 6 && y < 11)
            expected = {0, 0, 255, 255};
          if (x >= 19 && x < 22 && y >= 2 && y < 5)
            expected = {0, 255, 255, 255};
          if (layered) {
            expected = {};
            if (x == 18 && y == 8)
              expected = {255, 0, 0, 255};
            if (x >= 21 && x < 24 && y >= 7 && y < 10)
              expected = {0, 255, 0, 255};
            if (x >= 26 && x < 31 && y >= 6 && y < 11)
              expected = {0, 0, 255, 255};
            if (x >= 24 && x < 27 && y >= 2 && y < 5)
              expected = {0, 255, 255, 255};
            if (identity) {
              expected = {};
              if (x == 18 && y == 8)
                expected = {255, 0, 0, 255};
              if (x == 22 && y == 8)
                expected = {0, 255, 0, 255};
              if (x == 28 && y == 8)
                expected = {0, 0, 255, 255};
              if (x == 25 && y == 3)
                expected = {0, 255, 255, 255};
            }
            if (lines) {
              expected = {};
              if (x >= 18 && x < 30 && y >= 3 && y < 6 &&
                  (!stipple || (x - 18) % 2 == 0))
                expected = {255, 0, 0, 255};
              if (x >= 18 && x < 30 && y >= 10 && y < 13 &&
                  (!stipple || (29 - x) % 2 == 0))
                expected = {0, 0, 255, 255};
            }
            const auto untouched = data + footprints[0].Offset +
                                   y * footprints[0].Footprint.RowPitch + x * 4;
            valid &= untouched[0] == 0 && untouched[1] == 0 &&
                     untouched[2] == 0 && untouched[3] == 0;
          }
          const auto actual = data + footprint.Offset +
                              y * footprint.Footprint.RowPitch + x * 4;
          valid &= std::memcmp(actual, expected.data(), 4) == 0;
        }
    }
    const D3D12_RANGE no_writes{};
    readback->Unmap(0, &no_writes);
    if (!valid) {
      std::cerr << "RASTER_SCENARIO_FAILED=" << scenario
                << " domain=" << domain_points << " captured=" << captured
                << '\n';
      throw std::runtime_error(non_polygon
                                   ? "Expanded primitive "
                                     "coverage differs from reference"
                                   : "Tessellation integer patch data did "
                                     "not survive HS/DS and rasterization");
    }
  }
  std::cout
      << "POINT_SIZE_PASS sizes=1,3,5 "
         "perspective=center-clip=depth-clip=user-clip=user-cull=readback\n";
  std::cout
      << "POINT_CAPTURE_PASS "
         "geometry=stream-out=counter=indirect=replay=primitive-id=readback\n";
  std::cout << "TESSELLATION_TYPES_PASS "
               "wide-line=stipple=viewport=layer=replay "
               "facing=both-windings=front-stencil=samples1+4 "
               "domain-point-capture=two-patches=identity=readback "
               "float=int=uint=arrays=matrices=builtins=clip=cull=packed=patch="
               "control-point=draw=readback=rejections\n";
}

void CheckConvertedImageTransfers(D3D12DeviceContext &context,
                                  D3D12::ShaderCache &shaders) {
  struct Conversion {
    vk::Format format;
    std::vector<uint32_t> words;
    uint32_t bytes;
    std::array<float, 4> expected;
    const char *element;
    bool download{true};
  };
  const std::array conversions{
      Conversion{
          vk::Format::eR8Srgb, {128}, 1, {0.2158605f, 0, 0, 1}, "float4"},
      Conversion{vk::Format::eR8G8Srgb,
                 {0x4080},
                 2,
                 {0.2158605f, 0.0512695f, 0, 1},
                 "float4"},
      Conversion{vk::Format::eR32G32B32Sfloat,
                 {0x3e800000, 0xbf000000, 0x40000000},
                 12,
                 {0.25f, -0.5f, 2, 1},
                 "float4"},
      Conversion{vk::Format::eR32G32B32Uint,
                 {1, 255, 4096},
                 12,
                 {1, 255, 4096, 1},
                 "uint4"},
      Conversion{vk::Format::eR32G32B32Sint,
                 {0xffffffff, 0xfffffeff, 3},
                 12,
                 {-1, -257, 3, 1},
                 "int4"},
      Conversion{vk::Format::eR5G5B5A1UnormPack16,
                 {(31u << 11) | (16u << 6) | (3u << 1) | 1},
                 2,
                 {1, 16.f / 31, 3.f / 31, 1},
                 "float4"},
      Conversion{vk::Format::eA2B10G10R10SintPack32,
                 {(3u << 30) | (511u << 20) | (512u << 10) | 1023},
                 4,
                 {-1, -512, 511, -1},
                 "int4"},
      Conversion{vk::Format::eA2B10G10R10SnormPack32,
                 {(1u << 30) | (511u << 20) | (2u << 10) | 1},
                 4,
                 {1.f / 511, 2.f / 511, 1, 1},
                 "float4",
                 false}};
  for (const auto &item : conversions) {
    std::vector<uint8_t> guest(16 * item.bytes);
    for (uint32_t pixel = 0; pixel < 16; ++pixel)
      std::memcpy(guest.data() + pixel * item.bytes, item.words.data(),
                  item.bytes);
    const auto original = guest;
    D3D12::ImageCache cache;
    cache.Initialize(
        context,
        [](VAddr address, std::span<u8> bytes) {
          std::memcpy(bytes.data(), reinterpret_cast<void *>(address),
                      bytes.size());
        },
        [](VAddr address, std::span<const u8> bytes) {
          std::memcpy(reinterpret_cast<void *>(address), bytes.data(),
                      bytes.size());
        });
    cache.ConfigureResidency(true);
    cache.BeginBatch();
    VideoCore::ImageInfo info{};
    info.pixel_format = item.format;
    info.type = AmdGpu::ImageType::Color2D;
    info.resources.levels = info.resources.layers = 1;
    info.size = {4, 4, 1};
    info.num_bits = item.bytes * 8;
    info.num_samples = 1;
    info.pitch = 4;
    info.tile_mode = AmdGpu::TileMode::DisplayLinearAligned;
    info.array_mode = AmdGpu::ArrayMode::ArrayLinearGeneral;
    info.guest_address = reinterpret_cast<VAddr>(guest.data());
    info.guest_size = static_cast<uint32_t>(guest.size());
    info.mips_layout[0] = {info.guest_size, 4, 4, 0};
    auto &image = cache.GetImage(info, D3D12::ConvertImageFormat(item.format),
                                 D3D12_RESOURCE_FLAG_NONE);
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commands;
    context.CreateDirectCommands(allocator, commands);
    cache.Upload(image, commands.Get());
    cache.Barrier(image, commands.Get(),
                  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    const auto shader = shaders.CompileHelperHlsl(
        std::string("Texture2D<") + item.element +
            "> image : register(t0); RWStructuredBuffer<float4> result : "
            "register(u0); "
            "[numthreads(1,1,1)] void main() { result[0] = "
            "float4(image.Load(int3(0,0,0))); }",
        Shader::SwStage::Compute);
    D3D12_DESCRIPTOR_RANGE ranges[2]{
        {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0},
        {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 1}};
    D3D12_ROOT_PARAMETER parameter{};
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable = {2, ranges};
    D3D12_ROOT_SIGNATURE_DESC signature{1, &parameter};
    Microsoft::WRL::ComPtr<ID3DBlob> blob, errors;
    Check(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1,
                                      &blob, &errors));
    Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
    Check(context.Device()->CreateRootSignature(0, blob->GetBufferPointer(),
                                                blob->GetBufferSize(),
                                                IID_PPV_ARGS(&root)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc{};
    pipeline_desc.pRootSignature = root.Get();
    pipeline_desc.CS = {shader->dxil.data(), shader->dxil.size()};
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline;
    Check(context.Device()->CreateComputePipelineState(
        &pipeline_desc, IID_PPV_ARGS(&pipeline)));
    D3D12_RESOURCE_DESC buffer{};
    buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer.Width = 16;
    buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = 1;
    buffer.SampleDesc.Count = 1;
    buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    buffer.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    Microsoft::WRL::ComPtr<ID3D12Resource> output, readback;
    Check(context.Device()->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &buffer,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&output)));
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    buffer.Flags = D3D12_RESOURCE_FLAG_NONE;
    Check(context.Device()->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST,
        nullptr, IID_PPV_ARGS(&readback)));
    D3D12_DESCRIPTOR_HEAP_DESC descriptors{};
    descriptors.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    descriptors.NumDescriptors = 2;
    descriptors.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> views;
    Check(context.Device()->CreateDescriptorHeap(&descriptors,
                                                 IID_PPV_ARGS(&views)));
    auto handle = views->GetCPUDescriptorHandleForHeapStart();
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = D3D12::ConvertImageFormat(item.format);
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Texture2D.MipLevels = 1;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    context.Device()->CreateShaderResourceView(image.Native(), &srv, handle);
    handle.ptr +=
        context.Device()->GetDescriptorHandleIncrementSize(descriptors.Type);
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
    uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uav.Buffer.NumElements = 1;
    uav.Buffer.StructureByteStride = 16;
    context.Device()->CreateUnorderedAccessView(output.Get(), nullptr, &uav,
                                                handle);
    ID3D12DescriptorHeap *heaps[]{views.Get()};
    commands->SetDescriptorHeaps(1, heaps);
    commands->SetComputeRootSignature(root.Get());
    commands->SetPipelineState(pipeline.Get());
    commands->SetComputeRootDescriptorTable(
        0, views->GetGPUDescriptorHandleForHeapStart());
    commands->Dispatch(1, 1, 1);
    D3D12_RESOURCE_BARRIER transition{};
    transition.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    transition.Transition = {output.Get(),
                             D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                             D3D12_RESOURCE_STATE_COPY_SOURCE};
    commands->ResourceBarrier(1, &transition);
    commands->CopyResource(readback.Get(), output.Get());
    image.written = image.download_requested = item.download;
    cache.PrepareDownloads(commands.Get());
    Check(commands->Close());
    context.Wait(context.Submit(commands.Get()));
    cache.CommitDownloads();
    cache.RetireUploads(context.LastSignaledValue());
    float *result{};
    D3D12_RANGE range{0, 16};
    Check(readback->Map(0, &range, reinterpret_cast<void **>(&result)));
    for (uint32_t component = 0; component < 4; ++component)
      if (!std::isfinite(result[component]) ||
          std::abs(result[component] - item.expected[component]) > 0.0004f) {
        std::cerr << "CONVERSION_FAILED format=" << uint32_t(item.format)
                  << " component=" << component
                  << " value=" << result[component]
                  << " expected=" << item.expected[component] << '\n';
        throw std::runtime_error(
            "Converted image shader interpretation differs");
      }
    D3D12_RANGE no_writes{};
    readback->Unmap(0, &no_writes);
    if (guest != original)
      throw std::runtime_error(
          "Converted image roundtrip changed guest texels");
  }
  std::cout << "CONVERTED_IMAGE_GROUP_PASS scenarios=8 "
               "srgb=rgb96=5551=sint10=snorm10=upload=shader-load=readback\n";
}

void CheckDepthStencilTransfers(D3D12DeviceContext &context) {
  uint32_t scenarios{};
  for (const auto format :
       {vk::Format::eD16UnormS8Uint, vk::Format::eD24UnormS8Uint,
        vk::Format::eD32SfloatS8Uint}) {
    for (const auto samples : {1u, 4u}) {
      const uint32_t bits = format == vk::Format::eD16UnormS8Uint ? 16 : 32;
      const auto [pitch, height, slice] =
          VideoCore::ImageSizeLinearAligned(8, 4, bits, samples);
      const auto [stencil_pitch, stencil_height, stencil_slice] =
          VideoCore::ImageSizeLinearAligned(8, 4, 8, samples);
      std::vector<uint8_t> depth(slice * 2), stencil(stencil_slice * 2, 0x35);
      const uint32_t initial = bits == 16 ? 0x4000
                               : format == vk::Format::eD24UnormS8Uint
                                   ? 0xa5400000
                                   : 0x3e800000;
      for (size_t offset = 0; offset < depth.size(); offset += bits / 8)
        std::memcpy(depth.data() + offset, &initial, bits / 8);
      const auto original_depth = depth;
      const auto original_stencil = stencil;
      D3D12::ImageCache cache;
      cache.Initialize(
          context,
          [](VAddr address, std::span<u8> bytes) {
            std::memcpy(bytes.data(), reinterpret_cast<void *>(address),
                        bytes.size());
          },
          [](VAddr address, std::span<const u8> bytes) {
            std::memcpy(reinterpret_cast<void *>(address), bytes.data(),
                        bytes.size());
          });
      cache.ConfigureResidency(true);
      VideoCore::ImageInfo info{};
      info.pixel_format = format;
      info.type = AmdGpu::ImageType::Color2DArray;
      info.resources.levels = 1;
      info.resources.layers = 2;
      info.size = {8, 4, 1};
      info.num_bits = bits;
      info.num_samples = samples;
      info.pitch = 8;
      info.tile_mode = AmdGpu::TileMode::DisplayLinearAligned;
      info.array_mode = AmdGpu::ArrayMode::ArrayLinearGeneral;
      info.props.is_depth = info.props.has_stencil = 1;
      info.guest_address = reinterpret_cast<VAddr>(depth.data());
      info.guest_size = static_cast<uint32_t>(depth.size());
      info.stencil_addr = reinterpret_cast<VAddr>(stencil.data());
      info.stencil_size = static_cast<uint32_t>(stencil.size());
      info.mips_layout[0] = {info.guest_size, pitch, height, 0};
      cache.BeginBatch();
      auto &image = cache.GetImage(info, D3D12::ConvertImageFormat(format),
                                   D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
      D3D12_DESCRIPTOR_HEAP_DESC heap_desc{};
      heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
      heap_desc.NumDescriptors = 1;
      Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
      Check(context.Device()->CreateDescriptorHeap(&heap_desc,
                                                   IID_PPV_ARGS(&heap)));
      for (uint32_t phase = 0; phase < 2; ++phase) {
        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
        Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commands;
        context.CreateDirectCommands(allocator, commands);
        if (phase == 0)
          cache.Upload(image, commands.Get());
        cache.BarrierDepthStencilPlanes(
            image, commands.Get(),
            phase == 0 ? D3D12_RESOURCE_STATE_DEPTH_READ
                       : D3D12_RESOURCE_STATE_DEPTH_WRITE,
            phase == 0 ? D3D12_RESOURCE_STATE_DEPTH_WRITE
                       : D3D12_RESOURCE_STATE_DEPTH_READ);
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
        dsv.Format = image.dsv_format;
        dsv.Flags = phase == 0 ? D3D12_DSV_FLAG_READ_ONLY_DEPTH
                               : D3D12_DSV_FLAG_READ_ONLY_STENCIL;
        if (samples > 1) {
          dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
          dsv.Texture2DMSArray = {0, 2};
        } else {
          dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
          dsv.Texture2DArray = {0, 0, 2};
        }
        const auto handle = heap->GetCPUDescriptorHandleForHeapStart();
        context.Device()->CreateDepthStencilView(image.Native(), &dsv, handle);
        commands->ClearDepthStencilView(handle,
                                        phase == 0 ? D3D12_CLEAR_FLAG_STENCIL
                                                   : D3D12_CLEAR_FLAG_DEPTH,
                                        0.75f, 0xa6, 0, nullptr);
        image.written = true;
        image.stencil_written = true;
        image.download_requested = true;
        cache.PrepareDownloads(commands.Get());
        Check(commands->Close());
        context.Wait(context.Submit(commands.Get()));
        cache.CommitDownloads();
        cache.RetireUploads(context.LastSignaledValue());
        for (uint32_t plane = 0; plane < 2 * samples; ++plane)
          for (uint32_t row = 0; row < 4; ++row)
            for (uint32_t column = 0; column < 8; ++column) {
              const auto stencil_offset =
                  (plane * stencil_height + row) * stencil_pitch + column;
              if (stencil[stencil_offset] != 0xa6)
                throw std::runtime_error(
                    "Stencil-only clear or depth-only preservation failed");
              const auto offset =
                  ((plane * height + row) * pitch + column) * (bits / 8);
              uint32_t value{};
              std::memcpy(&value, depth.data() + offset, bits / 8);
              const uint32_t expected = phase == 0   ? initial
                                        : bits == 16 ? 49151u
                                        : format == vk::Format::eD24UnormS8Uint
                                            ? 0xa5bfffffu
                                            : 0x3f400000u;
              if (value != expected) {
                std::cerr << "DEPTH_TRANSFER_FAILED format=" << uint32_t(format)
                          << " samples=" << samples << " phase=" << phase
                          << " value=" << value << " expected=" << expected
                          << '\n';
                throw std::runtime_error(
                    "Independent depth/stencil roundtrip differs");
              }
            }
        ++scenarios;
      }
    }
  }
  std::cout << "DEPTH_STENCIL_GROUP_PASS scenarios=" << scenarios
            << " independent-clears=two-layers=samples1+4=upload=readback\n";
}

void CheckPackedColorOutputs(D3D12DeviceContext &context,
                             D3D12::ShaderCache &shaders) {
  const auto vertex = shaders.CompileHelperHlsl(
      "float4 main(uint id : SV_VertexID) : SV_Position { "
      "return float4(id == 2 ? 3 : -1, id == 1 ? 3 : -1, 0.5, 1); }",
      Shader::SwStage::Vertex);
  const auto fragment = shaders.CompileHelperHlsl(
      "struct SPIRV_Cross_Output { float4 color : SV_Target0; }; "
      "SPIRV_Cross_Output main() { SPIRV_Cross_Output result; "
      "result.color = float4(-0.5,0.25,1,-1); return result; }",
      Shader::SwStage::Fragment);
  uint32_t scenarios{};
  for (const auto samples : {1u, 4u}) {
    for (const auto mask : {1u, 5u, 15u}) {
      std::vector<uint32_t> guest(16 * samples, 0x81234567);
      D3D12::ImageCache cache;
      cache.Initialize(
          context,
          [](VAddr address, std::span<u8> bytes) {
            std::memcpy(bytes.data(), reinterpret_cast<void *>(address),
                        bytes.size());
          },
          [](VAddr address, std::span<const u8> bytes) {
            std::memcpy(reinterpret_cast<void *>(address), bytes.data(),
                        bytes.size());
          });
      cache.ConfigureResidency(true);
      cache.BeginBatch();
      VideoCore::ImageInfo info{};
      info.pixel_format = vk::Format::eA2B10G10R10SnormPack32;
      info.type = AmdGpu::ImageType::Color2D;
      info.resources.levels = info.resources.layers = 1;
      info.size = {4, 4, 1};
      info.num_bits = 32;
      info.num_samples = samples;
      info.pitch = 4;
      info.tile_mode = AmdGpu::TileMode::DisplayLinearAligned;
      info.array_mode = AmdGpu::ArrayMode::ArrayLinearGeneral;
      info.guest_address = reinterpret_cast<VAddr>(guest.data());
      info.guest_size = static_cast<uint32_t>(guest.size() * 4);
      info.mips_layout[0] = {info.guest_size, 4, 4, 0};
      auto &image = cache.GetImage(info, DXGI_FORMAT_R32G32B32A32_UINT,
                                   D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, 0,
                                   0, false, mask, false, false, false, true);
      std::array<DXGI_FORMAT, 8> formats{};
      std::array<uint32_t, 8> masks{};
      std::array<D3D12::LogicOpPackedFormat, 8> packed_formats{};
      formats[0] = DXGI_FORMAT_R32G32B32A32_UINT;
      masks[0] = mask;
      packed_formats[0] = D3D12::LogicOpPackedFormat::A2B10G10R10Snorm;
      const auto packed = shaders.CompilePackedColorOutput(
          *fragment, formats, masks, packed_formats);
      D3D12_ROOT_SIGNATURE_DESC signature{};
      signature.Flags =
          D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
      Microsoft::WRL::ComPtr<ID3DBlob> blob, errors;
      Check(D3D12SerializeRootSignature(
          &signature, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors));
      Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
      Check(context.Device()->CreateRootSignature(0, blob->GetBufferPointer(),
                                                  blob->GetBufferSize(),
                                                  IID_PPV_ARGS(&root)));
      D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
      desc.pRootSignature = root.Get();
      desc.VS = {vertex->dxil.data(), vertex->dxil.size()};
      desc.PS = {packed->dxil.data(), packed->dxil.size()};
      desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
          (1u << std::popcount(mask)) - 1;
      desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
      desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
      desc.RasterizerState.DepthClipEnable = TRUE;
      desc.RasterizerState.MultisampleEnable = samples > 1;
      desc.SampleMask = UINT_MAX;
      desc.SampleDesc.Count = samples;
      desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
      desc.NumRenderTargets = 1;
      desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_UINT;
      Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline;
      Check(context.Device()->CreateGraphicsPipelineState(
          &desc, IID_PPV_ARGS(&pipeline)));
      D3D12_DESCRIPTOR_HEAP_DESC heap_desc{};
      heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
      heap_desc.NumDescriptors = 1;
      Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
      Check(context.Device()->CreateDescriptorHeap(&heap_desc,
                                                   IID_PPV_ARGS(&heap)));
      D3D12_RENDER_TARGET_VIEW_DESC rtv{};
      rtv.Format = DXGI_FORMAT_R32G32B32A32_UINT;
      rtv.ViewDimension = samples > 1 ? D3D12_RTV_DIMENSION_TEXTURE2DMS
                                      : D3D12_RTV_DIMENSION_TEXTURE2D;
      const auto target = heap->GetCPUDescriptorHandleForHeapStart();
      context.Device()->CreateRenderTargetView(image.Native(), &rtv, target);
      Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
      Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commands;
      context.CreateDirectCommands(allocator, commands);
      cache.Upload(image, commands.Get());
      cache.Barrier(image, commands.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET);
      commands->SetGraphicsRootSignature(root.Get());
      commands->SetPipelineState(pipeline.Get());
      commands->OMSetRenderTargets(1, &target, FALSE, nullptr);
      const D3D12_VIEWPORT viewport{0, 0, 4, 4, 0, 1};
      const D3D12_RECT scissor{0, 0, 4, 4};
      commands->RSSetViewports(1, &viewport);
      commands->RSSetScissorRects(1, &scissor);
      commands->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      commands->DrawInstanced(3, 1, 0, 0);
      image.written = image.download_requested = true;
      cache.PrepareDownloads(commands.Get());
      Check(commands->Close());
      context.Wait(context.Submit(commands.Get()));
      cache.CommitDownloads();
      cache.RetireUploads(context.LastSignaledValue());
      uint32_t expected = 0x81234567;
      const std::array<uint32_t, 4> fields{768, 128, 511, 3};
      for (uint32_t component = 0; component < 4; ++component) {
        if (!(mask & (1u << component)))
          continue;
        const auto shift = component * 10;
        const auto bits = component == 3 ? 3u : 1023u;
        expected = (expected & ~(bits << shift)) |
                   ((fields[component] & bits) << shift);
      }
      for (const auto value : guest)
        if (value != expected) {
          std::cerr << "PACKED_OUTPUT_FAILED samples=" << samples
                    << " mask=" << mask << " value=" << value
                    << " expected=" << expected << '\n';
          throw std::runtime_error(
              "Packed SNORM draw or masked readback differs");
        }
      ++scenarios;
    }
  }
  std::cout << "PACKED_COLOR_GROUP_PASS scenarios=" << scenarios
            << " snorm10=partial-masks=samples1+4=draw=readback\n";
}

void CheckSharedBcDecoding() {
  uint8_t *memory{};
  for (const auto address :
       {0x6000000000ull, 0x5000000000ull, 0x4000000000ull}) {
    memory = static_cast<uint8_t *>(
        VirtualAlloc(reinterpret_cast<void *>(uintptr_t(address)), 65536,
                     MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (memory)
      break;
  }
  if (!memory)
    throw std::runtime_error("Shared BC backing allocation failed");
  const auto release = std::shared_ptr<void>(
      memory, [](void *p) { VirtualFree(p, 0, MEM_RELEASE); });
  D3D12::CommandRuntime runtime;
  runtime.Initialize(
      [](VAddr address, std::span<u8> bytes) {
        std::memcpy(bytes.data(), reinterpret_cast<void *>(address),
                    bytes.size());
      },
      [](VAddr address, std::span<const u8> bytes) {
        std::memcpy(reinterpret_cast<void *>(address), bytes.data(),
                    bytes.size());
      });
  struct BcCase {
    uint32_t format, number;
    std::array<uint32_t, 4> words;
    std::array<float, 4> expected;
    bool edge{};
  };
  const float gray = std::pow((16.f / 31.f + .055f) / 1.055f, 2.4f);
  const float green = std::pow((32.f / 63.f + .055f) / 1.055f, 2.4f);
  const std::array cases{
      BcCase{35,
             0,
             {0xffff0000, 0xaaaaaaaa},
             {128.f / 255, 128.f / 255, 128.f / 255, 1}},
      BcCase{35,
             9,
             {0xffff0000, 0xaaaaaaaa},
             {.2158605f, .2158605f, .2158605f, 1}},
      BcCase{35, 9, {0xffff0000, 0xffffffff}, {0, 0, 0, 0}},
      BcCase{37,
             9,
             {0x00028040, 0, 0x84108410, 0},
             {gray, green, gray, 76.8f / 255}},
      BcCase{38, 0, {0x0002ff00}, {.2f, 0, 0, 1}},
      BcCase{38, 1, {0x00027f80}, {-.6f, 0, 0, 1}},
      BcCase{39, 0, {0x0002ff00, 0, 0x0003ff00}, {.2f, .4f, 0, 1}},
      BcCase{39, 1, {0x00027f80, 0, 0x00027f00}, {-.6f, .2f, 0, 1}},
      BcCase{35,
             0,
             {0xffff0000, 0xaaaaaaaa},
             {128.f / 255, 128.f / 255, 128.f / 255, 1},
             true}};
  const auto descriptor = [&](uint32_t format, uint32_t number,
                              uint32_t offset = 0) {
    return std::array<uint64_t, 4>{
        (uintptr_t(memory + offset) >> 8) | (uint64_t(format) << 52) |
            (uint64_t(number) << 58),
        15ull | (15ull << 14) | (4ull << 32) | (5ull << 35) | (6ull << 38) |
            (7ull << 41) | (8ull << 52) | (9ull << 60),
        63ull << 13, 0};
  };
  uint32_t code[]{0x7e000280, 0x7e020280, 0xf0001f00, 0x00000400, 0xbf8c0f70,
                  0x7e000280, 0x7e020280, 0xf0201f00, 0x00020400, 0xbf810000};
  Shader::RuntimeInfo state{};
  state.Initialize(Shader::HwStage::Compute, Shader::SwStage::Compute);
  state.props.num_user_data = 16;
  state.props.num_allocated_sgprs = 32;
  state.props.num_allocated_vgprs = 16;
  state.hw.cs.workgroup_size = {1, 1, 1};
  for (const auto &item : cases) {
    std::memset(memory, 0, 65536);
    const uint32_t block_bytes =
        item.format == 35 || item.format == 38 ? 8 : 16;
    for (uint32_t offset = 0; offset < 256; offset += block_bytes)
      std::memcpy(memory + offset, item.words.data(), block_bytes);
    auto source = descriptor(item.format, item.number);
    if (item.edge)
      source[1] = (source[1] & ~0x3fffull) | 4ull;
    code[0] = 0x7e000280 + (item.edge ? 4 : 0);
    code[1] = 0x7e020280 + (item.edge ? 6 : 0);
    const auto destination = descriptor(14, 4, 256);
    std::array<uint32_t, 16> users{};
    std::memcpy(users.data(), source.data(), 32);
    std::memcpy(users.data() + 8, destination.data(), 32);
    runtime.Dispatch({users, code, 0xbc120000u}, state, {1, 1, 1});
    runtime.Flush();
    std::array<float, 4> result{};
    std::memcpy(result.data(), memory + 256, 16);
    for (uint32_t component = 0; component < 4; ++component)
      if (!std::isfinite(result[component]) ||
          std::abs(result[component] - item.expected[component]) > 0.006f) {
        std::cerr << "SHARED_BC_FAILED format=" << item.format
                  << " number=" << item.number << " component=" << component
                  << " value=" << result[component]
                  << " expected=" << item.expected[component]
                  << " all=" << result[0] << "," << result[1] << ","
                  << result[2] << "," << result[3] << '\n';
        throw std::runtime_error(
            "Shared BC shader decode differs from reference");
      }
  }
  CheckGpuMessages(runtime.Device().Device());
  std::cout
      << "SHARED_BC_GROUP_PASS scenarios=9 "
         "gcn=spirv=hlsl=dxil=alias=bc1=bc3=bc4=bc5=srgb-alpha=readback\n";
}

void CheckResidentPresentation() {
  std::vector<uint8_t> guest(12288, 0x17);
  D3D12::CommandRuntime runtime;
  runtime.Initialize(
      [](VAddr address, std::span<u8> bytes) {
        std::memcpy(bytes.data(), reinterpret_cast<void *>(address),
                    bytes.size());
      },
      [](VAddr address, std::span<const u8> bytes) {
        std::memcpy(reinterpret_cast<void *>(address), bytes.data(),
                    bytes.size());
      },
      [](VAddr address, u64) -> std::optional<VAddr> { return address; });
  auto &cache = runtime.Resources();
  auto &device = runtime.Device();
  cache.ConfigureResidency(true);
  cache.SetBackingResolver([](VAddr address, u64 size) {
    return std::vector<D3D12::ResourceCache::Range>{{address, size}};
  });
  uint32_t scenarios{}, format_index{};
  for (const auto format :
       {vk::Format::eR8G8B8A8Srgb, vk::Format::eA2B10G10R10UnormPack32,
        vk::Format::eR16G16B16A16Sfloat}) {
    cache.BeginBatch();
    const uint32_t pixel_bytes =
        format == vk::Format::eR16G16B16A16Sfloat ? 8 : 4;
    const uint32_t guest_pitch = 64 * pixel_bytes;
    const auto size = guest_pitch * 4;
    const D3D12::ResourceCache::Range range{
        reinterpret_cast<VAddr>(guest.data() + format_index * 4096), size};
    cache.PrepareViews({&range, 1});
    auto views = cache.GetViews({&range, 1});
    if (views.size() != 1)
      throw std::runtime_error("Presentation backing was split");
    auto &view = views.front();
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commands;
    device.CreateDirectCommands(allocator, commands);
    cache.Upload(*view.buffer, commands.Get());
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    Microsoft::WRL::ComPtr<ID3D12Resource> upload;
    Check(device.Device()->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ,
        nullptr, IID_PPV_ARGS(&upload)));
    uint8_t *mapped{};
    D3D12_RANGE no_read{};
    Check(upload->Map(0, &no_read, reinterpret_cast<void **>(&mapped)));
    std::vector<uint8_t> expected(size);
    for (uint32_t offset = 0; offset < size; ++offset)
      expected[offset] = uint8_t(0x40 + offset % 93);
    std::memcpy(mapped, expected.data(), size);
    upload->Unmap(0, nullptr);
    cache.Barrier(*view.buffer, commands.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
    commands->CopyBufferRegion(view.buffer->native.Get(), view.offset,
                               upload.Get(), 0, size);
    Check(commands->Close());
    device.Wait(device.Submit(commands.Get()));
    cache.MarkWritten(view);
    VideoCore::ImageInfo info{};
    info.pixel_format = format;
    info.type = AmdGpu::ImageType::Color2D;
    info.size = {4, 4, 1};
    info.pitch = 64;
    info.num_bits = pixel_bytes * 8;
    info.num_samples = 1;
    info.resources.levels = info.resources.layers = 1;
    info.tile_mode = AmdGpu::TileMode::DisplayLinearAligned;
    info.array_mode = AmdGpu::ArrayMode::ArrayLinearAligned;
    info.guest_address = range.address;
    info.guest_size = size;
    info.mips_layout[0] = {size, 64, 4, 0};
    const auto frame = runtime.CapturePresentation(info);
    if (!frame || !frame->handle || !frame->bytes ||
        frame->row_pitch < 4 * pixel_bytes)
      throw std::runtime_error("Written resident buffer was not captured");
    Microsoft::WRL::ComPtr<ID3D12Resource> captured, readback;
    Check(device.Device()->OpenSharedHandle(frame->handle.get(),
                                            IID_PPV_ARGS(&captured)));
    desc.Width = frame->bytes;
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    Check(device.Device()->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
        nullptr, IID_PPV_ARGS(&readback)));
    device.CreateDirectCommands(allocator, commands);
    commands->CopyBufferRegion(readback.Get(), 0, captured.Get(), 0,
                               frame->bytes);
    Check(commands->Close());
    device.Wait(device.Submit(commands.Get()));
    D3D12_RANGE readable{0, SIZE_T(frame->bytes)};
    Check(readback->Map(0, &readable, reinterpret_cast<void **>(&mapped)));
    for (uint32_t row = 0; row < 4; ++row)
      if (std::memcmp(mapped + row * frame->row_pitch,
                      expected.data() + row * guest_pitch, 4 * pixel_bytes))
        throw std::runtime_error(
            "Resident capture changed pixels or row pitch");
    readback->Unmap(0, nullptr);
    ++scenarios;
    auto unsupported = info;
    unsupported.pixel_format = vk::Format::eR8G8B8A8Unorm;
    if (runtime.CapturePresentation(unsupported))
      throw std::runtime_error("Unsupported raw VideoOut format was captured");
    ++scenarios;
    cache.InvalidateMemory(info.guest_address, 1);
    cache.InvalidateCpu({&range, 1});
    cache.BeginBatch();
    if (runtime.CapturePresentation(info))
      throw std::runtime_error("CPU-dirty resident buffer was captured");
    ++scenarios;
    cache.InvalidateCpu({}, true);
    ++format_index;
  }
  CheckGpuMessages(device.Device());
  std::cout << "RESIDENT_PRESENTATION_GROUP_PASS scenarios=" << scenarios
            << " raw-buffer=three-formats=row-pitch=shared-handle=readback="
               "fallback\n";
}

void CheckPresentationSubresources(D3D12DeviceContext &context) {
  std::vector<uint8_t> guest(640, 0x55);
  D3D12::ImageCache cache;
  cache.Initialize(
      context,
      [](VAddr address, std::span<u8> bytes) {
        std::memcpy(bytes.data(), reinterpret_cast<void *>(address),
                    bytes.size());
      },
      [](VAddr address, std::span<const u8> bytes) {
        std::memcpy(reinterpret_cast<void *>(address), bytes.data(),
                    bytes.size());
      });
  cache.ConfigureResidency(true);
  cache.BeginBatch();
  VideoCore::ImageInfo info{};
  info.pixel_format = vk::Format::eR8G8B8A8Srgb;
  info.type = AmdGpu::ImageType::Color2DArray;
  info.size = {8, 8, 1};
  info.pitch = 8;
  info.num_bits = 32;
  info.num_samples = 1;
  info.resources.levels = info.resources.layers = 2;
  info.tile_mode = AmdGpu::TileMode::DisplayLinearAligned;
  info.array_mode = AmdGpu::ArrayMode::ArrayLinearGeneral;
  info.guest_address = reinterpret_cast<VAddr>(guest.data());
  info.guest_size = static_cast<uint32_t>(guest.size());
  info.mips_layout[0] = {512, 8, 8, 0};
  info.mips_layout[1] = {128, 4, 4, 512};
  auto &image =
      cache.GetImage(info, D3D12::ConvertImageFormat(info.pixel_format),
                     D3D12_RESOURCE_FLAG_NONE);
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commands;
  context.CreateDirectCommands(allocator, commands);
  cache.Upload(image, commands.Get());
  Check(commands->Close());
  context.Wait(context.Submit(commands.Get()));
  cache.RetireUploads(context.LastSignaledValue());
  image.written = true;
  uint32_t scenarios{};
  auto view = info;
  view.type = AmdGpu::ImageType::Color2D;
  view.resources.levels = view.resources.layers = 1;
  for (const auto selection : {std::array<uint32_t, 2>{0, 0}, {1, 0}, {1, 1}}) {
    const auto mip = selection[0], layer = selection[1];
    const auto extent = 8u >> mip;
    const auto bytes = extent * extent * 4;
    view.size = {extent, extent, 1};
    view.pitch = extent;
    view.guest_address =
        info.guest_address + info.mips_layout[mip].offset + layer * bytes;
    view.guest_size = bytes;
    view.mips_layout[0] = {bytes, u16(extent), u16(extent), 0};
    const auto found = cache.FindPresentation(view);
    if (found.image != &image || found.subresource != mip + layer * 2 ||
        found.conflicting_write)
      throw std::runtime_error("Presentation selected the wrong mip or slice");
    ++scenarios;
  }
  image.cpu_dirty = true;
  const auto dirty = cache.FindPresentation(view);
  if (dirty.image || !dirty.conflicting_write)
    throw std::runtime_error(
        "Presentation ignored a CPU-dirty written texture");
  ++scenarios;
  image.cpu_dirty = false;
  view.guest_address += 4;
  const auto partial = cache.FindPresentation(view);
  if (partial.image || !partial.conflicting_write)
    throw std::runtime_error("Presentation accepted an interior slice address");
  ++scenarios;
  std::cout << "PRESENTATION_SUBRESOURCE_GROUP_PASS scenarios=" << scenarios
            << " mip=slice=upload=dirty-conflict=partial-range-rejection\n";
}

int main() {
  try {
    Check(RoInitialize(RO_INIT_MULTITHREADED));
    Microsoft::WRL::ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
      debug->EnableDebugLayer();
    D3D12DeviceContext context;
    context.Initialize();
    Common::FS::SetUserPath(Common::FS::PathType::CacheDir,
                            std::filesystem::current_path() / "parity-cache");
    D3D12::ShaderCache shaders;
    shaders.Initialize(context.Device());
    CheckRasterization(context, shaders);
    CheckConvertedImageTransfers(context, shaders);
    CheckDepthStencilTransfers(context);
    CheckPackedColorOutputs(context, shaders);
    CheckSharedBcDecoding();
    CheckResidentPresentation();
    CheckPresentationSubresources(context);
    const auto shader = shaders.CompileHelperHlsl(
        "Texture2D<float4> source : register(t0); RWStructuredBuffer<float4> "
        "result : "
        "register(u0);"
        "[numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) { "
        "result[0]=source.Load(int3(0,0,0)); }",
        Shader::SwStage::Compute);
    D3D12_DESCRIPTOR_RANGE ranges[2]{};
    ranges[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
    ranges[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 1};
    D3D12_ROOT_PARAMETER parameter{};
    parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameter.DescriptorTable = {2, ranges};
    D3D12_ROOT_SIGNATURE_DESC root_desc{1, &parameter};
    Microsoft::WRL::ComPtr<ID3DBlob> root_blob, errors;
    Check(D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                      &root_blob, &errors));
    Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
    Check(context.Device()->CreateRootSignature(
        0, root_blob->GetBufferPointer(), root_blob->GetBufferSize(),
        IID_PPV_ARGS(&root)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc{};
    pipeline_desc.pRootSignature = root.Get();
    pipeline_desc.CS = {shader->dxil.data(), shader->dxil.size()};
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline;
    Check(context.Device()->CreateComputePipelineState(
        &pipeline_desc, IID_PPV_ARGS(&pipeline)));
    const std::array cases{
        Case{vk::Format::eR8Unorm, vk::Format::eR8Uint, DXGI_FORMAT_R8_UNORM,
             DXGI_FORMAT_R8_UINT, 1, 8},
        Case{vk::Format::eR8G8Snorm, vk::Format::eR8G8Uint,
             DXGI_FORMAT_R8G8_SNORM, DXGI_FORMAT_R8G8_UINT, 2, 8},
        Case{vk::Format::eR8G8B8A8Srgb, vk::Format::eR8G8B8A8Uint,
             DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UINT, 4, 8},
        Case{vk::Format::eR16Sfloat, vk::Format::eR16Uint,
             DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16_UINT, 1, 16},
        Case{vk::Format::eR16G16Sfloat, vk::Format::eR16G16Uint,
             DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16_UINT, 2, 16},
        Case{vk::Format::eR16G16B16A16Snorm, vk::Format::eR16G16B16A16Uint,
             DXGI_FORMAT_R16G16B16A16_SNORM, DXGI_FORMAT_R16G16B16A16_UINT, 4,
             16},
        Case{vk::Format::eR32Sfloat, vk::Format::eR32Uint,
             DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT, 1, 32},
        Case{vk::Format::eR32G32Sfloat, vk::Format::eR32G32Uint,
             DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32_UINT, 2, 32},
        Case{vk::Format::eR32G32B32A32Sfloat, vk::Format::eR32G32B32A32Uint,
             DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32B32A32_UINT, 4,
             32},
        Case{vk::Format::eBc1RgbaUnormBlock, vk::Format::eBc1RgbaSrgbBlock,
             DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC1_UNORM_SRGB, 4, 0, 8},
        Case{vk::Format::eBc1RgbaSrgbBlock, vk::Format::eBc1RgbaUnormBlock,
             DXGI_FORMAT_BC1_UNORM_SRGB, DXGI_FORMAT_BC1_UNORM, 4, 0, 8, true},
        Case{vk::Format::eBc2UnormBlock, vk::Format::eBc2SrgbBlock,
             DXGI_FORMAT_BC2_UNORM, DXGI_FORMAT_BC2_UNORM_SRGB, 4, 0, 16},
        Case{vk::Format::eBc2SrgbBlock, vk::Format::eBc2UnormBlock,
             DXGI_FORMAT_BC2_UNORM_SRGB, DXGI_FORMAT_BC2_UNORM, 4, 0, 16, true},
        Case{vk::Format::eBc3UnormBlock, vk::Format::eBc3SrgbBlock,
             DXGI_FORMAT_BC3_UNORM, DXGI_FORMAT_BC3_UNORM_SRGB, 4, 0, 16},
        Case{vk::Format::eBc3SrgbBlock, vk::Format::eBc3UnormBlock,
             DXGI_FORMAT_BC3_UNORM_SRGB, DXGI_FORMAT_BC3_UNORM, 4, 0, 16,
             true}};
    uint32_t passed{};
    for (const auto &item : cases) {
      const auto bytes_per_pixel = item.components * item.component_bits / 8;
      std::vector<uint8_t> guest(16 * bytes_per_pixel, 0x17);
      if (item.block_bytes) {
        guest.assign(item.block_bytes, 0);
        const auto color_offset = item.block_bytes == 8 ? 0 : 8;
        const uint16_t color = 0x8410;
        std::memcpy(guest.data() + color_offset, &color, 2);
        std::memcpy(guest.data() + color_offset + 2, &color, 2);
        if (item.first_view == DXGI_FORMAT_BC2_UNORM ||
            item.first_view == DXGI_FORMAT_BC2_UNORM_SRGB)
          std::fill_n(guest.begin(), 8, 0x88);
        if (item.first_view == DXGI_FORMAT_BC3_UNORM ||
            item.first_view == DXGI_FORMAT_BC3_UNORM_SRGB)
          guest[0] = guest[1] = 128;
      }
      if (item.block_bytes)
        guest.resize(std::get<2>(VideoCore::ImageSizeLinearAligned(1, 1, item.block_bytes * 8, 1)), 0);
      const auto original = guest;
      const auto flags = item.block_bytes
                             ? D3D12_RESOURCE_FLAG_NONE
                             : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
      D3D12::ImageCache cache;
      cache.Initialize(
          context,
          [](VAddr address, std::span<u8> data) {
            std::memcpy(data.data(), reinterpret_cast<void *>(address),
                        data.size());
          },
          [](VAddr address, std::span<const u8> data) {
            std::memcpy(reinterpret_cast<void *>(address), data.data(),
                        data.size());
          });
      cache.ConfigureResidency(true);
      cache.BeginBatch();
      VideoCore::ImageInfo info{};
      info.pixel_format = item.first;
      info.type = AmdGpu::ImageType::Color2D;
      info.resources.levels = info.resources.layers = 1;
      info.size = {4, 4, 1};
      info.num_bits =
          item.block_bytes ? item.block_bytes * 8 : bytes_per_pixel * 8;
      info.props.is_block = item.block_bytes != 0;
      info.num_samples = 1;
      info.pitch = 4;
      info.tile_mode = AmdGpu::TileMode::DisplayLinearAligned;
      info.array_mode = AmdGpu::ArrayMode::ArrayLinearGeneral;
      info.guest_address = reinterpret_cast<VAddr>(guest.data());
      info.guest_size = static_cast<uint32_t>(guest.size());
      info.mips_layout[0] = {info.guest_size, 4, 4, 0};
      if (item.block_bytes) {
        info.array_mode = AmdGpu::ArrayMode::ArrayLinearAligned;
        VideoCore::ComputeImageSize(info.pitch, 4, 1, 1, 1, info.num_bits, 1, true, false, false,
                                   info.tile_mode, info.array_mode, &info.guest_size,
                                   &info.micro_tiled_mips, info.mips_layout.data());
        if (info.guest_size != guest.size())
          throw std::runtime_error("BC diagnostic layout size mismatch");
      }
      auto &first =
          cache.GetImage(info, D3D12::TypelessFormat(item.first_view), flags);
      Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
      Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> commands;
      context.CreateDirectCommands(allocator, commands);
      cache.Upload(first, commands.Get());
      info.pixel_format = item.second;
      auto &second =
          cache.GetImage(info, D3D12::TypelessFormat(item.second_view), flags);
      if (&first != &second)
        throw std::runtime_error(
            "Cache created incoherent duplicate typed views");
      D3D12_DESCRIPTOR_HEAP_DESC heap_desc{};
      heap_desc.NumDescriptors = 3;
      heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
      Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> cpu_heap, gpu_heap;
      Check(context.Device()->CreateDescriptorHeap(&heap_desc,
                                                   IID_PPV_ARGS(&cpu_heap)));
      heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
      Check(context.Device()->CreateDescriptorHeap(&heap_desc,
                                                   IID_PPV_ARGS(&gpu_heap)));
      D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
      srv.Format = item.first_view;
      srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
      srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      srv.Texture2D.MipLevels = 1;
      context.Device()->CreateShaderResourceView(
          first.Native(), &srv, cpu_heap->GetCPUDescriptorHandleForHeapStart());
      D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
      uav.Format = item.second_view;
      uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
      auto cpu = cpu_heap->GetCPUDescriptorHandleForHeapStart();
      cpu.ptr +=
          context.Device()->GetDescriptorHandleIncrementSize(heap_desc.Type);
      if (!item.block_bytes) {
        context.Device()->CreateUnorderedAccessView(second.Native(), nullptr,
                                                    &uav, cpu);
        context.Device()->CreateUnorderedAccessView(
            second.Native(), nullptr, &uav,
            gpu_heap->GetCPUDescriptorHandleForHeapStart());
      }
      ID3D12DescriptorHeap *heaps[]{gpu_heap.Get()};
      commands->SetDescriptorHeaps(1, heaps);
      const std::array<UINT, 4> values =
          item.component_bits == 8 ? std::array<UINT, 4>{0x21, 0x43, 0x65, 0x87}
          : item.component_bits == 16
              ? std::array<UINT, 4>{0x3c00, 0x4000, 0x4200, 0x4400}
              : std::array<UINT, 4>{0x3f800000, 0x40000000, 0x40400000,
                                    0x40800000};
      if (!item.block_bytes) {
        cache.Barrier(second, commands.Get(),
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        commands->ClearUnorderedAccessViewUint(
            gpu_heap->GetGPUDescriptorHandleForHeapStart(), cpu,
            second.Native(), values.data(), 0, nullptr);
        cache.Barrier(second, commands.Get(),
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }
      D3D12_RESOURCE_DESC result_desc{};
      result_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
      result_desc.Width = 16;
      result_desc.Height = result_desc.DepthOrArraySize =
          result_desc.MipLevels = 1;
      result_desc.SampleDesc.Count = 1;
      result_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
      result_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
      D3D12_HEAP_PROPERTIES default_heap{};
      default_heap.Type = D3D12_HEAP_TYPE_DEFAULT;
      Microsoft::WRL::ComPtr<ID3D12Resource> output, output_readback;
      Check(context.Device()->CreateCommittedResource(
          &default_heap, D3D12_HEAP_FLAG_NONE, &result_desc,
          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
          IID_PPV_ARGS(&output)));
      default_heap.Type = D3D12_HEAP_TYPE_READBACK;
      result_desc.Flags = D3D12_RESOURCE_FLAG_NONE;
      Check(context.Device()->CreateCommittedResource(
          &default_heap, D3D12_HEAP_FLAG_NONE, &result_desc,
          D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
          IID_PPV_ARGS(&output_readback)));
      const auto increment =
          context.Device()->GetDescriptorHandleIncrementSize(heap_desc.Type);
      auto srv_cpu = gpu_heap->GetCPUDescriptorHandleForHeapStart();
      srv_cpu.ptr += increment;
      context.Device()->CreateShaderResourceView(first.Native(), &srv, srv_cpu);
      srv_cpu.ptr += increment;
      D3D12_UNORDERED_ACCESS_VIEW_DESC result_uav{};
      result_uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      result_uav.Buffer.NumElements = 1;
      result_uav.Buffer.StructureByteStride = 16;
      context.Device()->CreateUnorderedAccessView(output.Get(), nullptr,
                                                  &result_uav, srv_cpu);
      cache.Barrier(second, commands.Get(),
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      commands->SetPipelineState(pipeline.Get());
      commands->SetComputeRootSignature(root.Get());
      auto table = gpu_heap->GetGPUDescriptorHandleForHeapStart();
      table.ptr += increment;
      commands->SetComputeRootDescriptorTable(0, table);
      commands->Dispatch(1, 1, 1);
      D3D12_RESOURCE_BARRIER result_barrier{};
      result_barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      result_barrier.Transition = {output.Get(),
                                   D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_COPY_SOURCE};
      commands->ResourceBarrier(1, &result_barrier);
      commands->CopyResource(output_readback.Get(), output.Get());
      second.written = second.download_requested = true;
      cache.PrepareDownloads(commands.Get());
      Check(commands->Close());
      context.Wait(context.Submit(commands.Get()));
      cache.CommitDownloads();
      cache.RetireUploads(context.LastSignaledValue());
      float *sampled{};
      D3D12_RANGE read_range{0, 16};
      Check(output_readback->Map(0, &read_range,
                                 reinterpret_cast<void **>(&sampled)));
      for (uint32_t component = 0; component < 4; ++component) {
        float expected = component == 3 ? 1.0f : 0.0f;
        if (item.block_bytes) {
          expected = component == 1 ? 32.f / 63.f : 16.f / 31.f;
          if (component == 3)
            expected = item.block_bytes == 8 ? 1.f
                       : item.first_view == DXGI_FORMAT_BC2_UNORM ||
                               item.first_view == DXGI_FORMAT_BC2_UNORM_SRGB
                           ? 8.f / 15.f
                           : 128.f / 255.f;
          else if (item.srgb)
            expected = std::pow((expected + 0.055f) / 1.055f, 2.4f);
        } else if (component < item.components) {
          if (item.first == vk::Format::eR8G8Snorm)
            expected = float(values[component]) / 127.0f;
          else if (item.first == vk::Format::eR16G16B16A16Snorm)
            expected = float(values[component]) / 32767.0f;
          else if (item.component_bits == 8) {
            expected = float(values[component]) / 255.0f;
            if (item.first == vk::Format::eR8G8B8A8Srgb && component < 3)
              expected = expected <= 0.04045f
                             ? expected / 12.92f
                             : std::pow((expected + 0.055f) / 1.055f, 2.4f);
          } else
            expected = float(component + 1);
        }
        if (!std::isfinite(sampled[component]) ||
            std::abs(sampled[component] - expected) >
                (item.block_bytes ? 0.006f : 0.0003f))
          throw std::runtime_error(
              "GPU float/SNORM/sRGB interpretation differs from reference");
      }
      D3D12_RANGE no_writes{};
      output_readback->Unmap(0, &no_writes);
      if (item.block_bytes && guest != original)
        throw std::runtime_error(
            "Compressed block readback changed guest data");
      for (uint32_t pixel = 0; pixel < (item.block_bytes ? 0u : 16u); ++pixel)
        for (uint32_t component = 0; component < item.components; ++component) {
          uint32_t value{};
          std::memcpy(&value,
                      guest.data() + pixel * bytes_per_pixel +
                          component * item.component_bits / 8,
                      item.component_bits / 8);
          if (value != values[component])
            throw std::runtime_error(
                "Typed UAV readback did not preserve data");
        }
      ++passed;
      std::cout << "FORMAT_GROUP_PASS=" << item.first_view << '/'
                << item.second_view << '\n';
    }
    std::cout << "RESOURCE_GROUP_PASS scenarios=" << passed
              << " allocation=views=cache=upload=uav=barriers=shader-load="
                 "fence=readback\n";
    Microsoft::WRL::ComPtr<ID3D12InfoQueue> messages;
    if (SUCCEEDED(context.Device()->QueryInterface(IID_PPV_ARGS(&messages)))) {
      for (uint64_t index = 0; index < messages->GetNumStoredMessages();
           ++index) {
        SIZE_T size{};
        Check(messages->GetMessage(index, nullptr, &size));
        std::vector<uint8_t> storage(size);
        auto *message = reinterpret_cast<D3D12_MESSAGE *>(storage.data());
        Check(messages->GetMessage(index, message, &size));
        if (message->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
            message->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION) {
          std::cerr << message->pDescription << '\n';
          throw std::runtime_error("D3D12 validation reported an error");
        }
      }
      std::cout << "D3D12_VALIDATION_PASS errors=0\n";
    } else {
      std::cout << "D3D12_VALIDATION_UNAVAILABLE\n";
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
