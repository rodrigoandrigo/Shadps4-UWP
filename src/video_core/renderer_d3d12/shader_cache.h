#pragma once

#include "shader_recompiler/info.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "video_core/renderer_d3d12/descriptor_limits.h"
#include "video_core/renderer_d3d12/image_buffer_alias.h"
#include "video_core/renderer_d3d12/logic_op_format.h"
#include "video_core/renderer_d3d12/native_capabilities_query.h"
#include "video_core/renderer_d3d12/persistent_cache.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include <array>
#include <d3d12.h>
#include <dxcapi.h>
#include <map>
#include <memory>
#include <optional>
#include <vector>
#include <wrl/client.h>

namespace D3D12 {
class ResourceCache;
struct ShaderVariant;
enum class ResourceKind { Buffer, Image, Sampler, Constants };
struct ShaderBinding {
    ResourceKind kind;
    D3D12_DESCRIPTOR_RANGE_TYPE type;
    u32 binding;
    u32 space;
    u32 count;
};
struct ShaderBinary {
    std::vector<u8> dxil;
    std::string hlsl;
    std::vector<ShaderBinding> bindings;
};
struct CompiledShader {
    Shader::Info info;
    Shader::RuntimeInfo runtime;
    Shader::Backend::Bindings start_bindings;
    Shader::Backend::Bindings end_bindings;
    std::shared_ptr<const ShaderBinary> binary;
    std::map<u32, std::vector<u32>> image_address_tables{};
    // Indexed by the retained image handles after shared-storage lowering.
    std::vector<u8> write_only_typed_images{};
};
struct TessellationLink {
    void ValidateNativeTopology() const;
    AmdGpu::TessellationType type;
    AmdGpu::TessellationPartitioning partitioning;
    AmdGpu::TessellationTopology topology;
    u32 input_control_points, output_control_points;
};
struct TranslatedShader {
    CompiledShader shader;
    std::optional<Shader::IR::Program> program;
    std::shared_ptr<ShaderVariant> variant;
    std::optional<Shader::ShaderParams> params;
    Shader::Profile guest_profile;
};
struct PreparedShader {
    CompiledShader shader;
    std::vector<u32> words;
};
class ShaderCache {
  public:
      enum class RectangleMode {
          Fill,
          Wireframe,
          Points,
          QuadFill,
          QuadStripFill,
          QuadStripWindows
      };
      struct StageOutput {
          std::string semantic;
          u32 index, components;
          u8 component_mask;
          bool integer, signed_integer;
      };
    std::vector<StageOutput> StageOutputs(const ShaderBinary& binary);
    std::string OutputInterface(const ShaderBinary& binary);
    std::string GeometryReplayInterface(const ShaderBinary& binary);
    struct RasterIndexShaders {
        std::shared_ptr<const ShaderBinary> producer;
        std::shared_ptr<const ShaderBinary> geometry;
    };
    std::shared_ptr<const ShaderBinary> RemapRasterIndexProducer(const ShaderBinary& source,
                                                                 Shader::SwStage stage);
    RasterIndexShaders CompileRasterIndexRouting(const ShaderBinary& source, Shader::SwStage stage,
                                                 AmdGpu::GsOutputPrimitiveType primitive,
                                                 bool adjacency);
    std::shared_ptr<const ShaderBinary>
    CompilePrimitiveCapture(const ShaderBinary& source, AmdGpu::GsOutputPrimitiveType primitive);
    std::shared_ptr<const ShaderBinary>
    CompileGeometryReplay(const ShaderBinary& source, AmdGpu::GsOutputPrimitiveType primitive);
    std::shared_ptr<const ShaderBinary>
    CompileFragmentInterface(std::shared_ptr<const ShaderBinary> fragment,
                             const ShaderBinary& producer);
    void Initialize(ID3D12Device* device, const ResourceCache* resources = nullptr,
                    D3D_SHADER_MODEL maximum_model = D3D_SHADER_MODEL_6_6,
                    bool aniso_filter_with_point_mip_supported = false);
    D3D_SHADER_MODEL ShaderModel() const { return shader_model; }
    DescriptorBindingTier DescriptorTier() const { return descriptor_tier; }
    bool FeatureLevel11_1OrHigher() const { return feature_level_11_1_or_higher; }
    bool SupportsViewportIndexFromAnyShaderWithoutGSEmulation() const {
        return viewport_index_from_any_shader_without_gs;
    }
    std::unique_ptr<TranslatedShader> Translate(Shader::ShaderParams params,
                                                Shader::RuntimeInfo runtime);
    PreparedShader Prepare(std::unique_ptr<TranslatedShader> translated,
                           Shader::Backend::Bindings bindings,
                           std::span<const ShaderResourceRange> stage_resources,
                           const IndexFetch& indices = {});
    PreparedShader Prepare(Shader::ShaderParams params, Shader::RuntimeInfo runtime,
                           Shader::Backend::Bindings bindings);
    CompiledShader Finalize(PreparedShader& shader, bool flip_y, bool sample_mask,
                            bool sample_shading, const TessellationLink* tessellation,
                            std::span<const u32> peer = {}, bool depth_bounds = false,
                            bool flip_x = false);
    CompiledShader Compile(Shader::ShaderParams params, Shader::RuntimeInfo runtime,
                           Shader::Backend::Bindings bindings = {}, bool flip_y = false,
                           bool sample_mask = false, bool sample_shading = false,
                           const TessellationLink* tessellation = nullptr,
                           bool depth_bounds = false, bool flip_x = false);
    std::shared_ptr<const ShaderBinary>
    CompileSpirv(std::span<const u32> words, Shader::SwStage stage, bool flip_y = false,
                 bool sample_mask = false, bool sample_shading = false,
                 const TessellationLink* tessellation = nullptr, std::span<const u32> peer = {},
                 bool depth_bounds = false, bool flip_x = false);
    std::shared_ptr<const ShaderBinary> CompilePackedColorOutput(
        const ShaderBinary& fragment, const std::array<DXGI_FORMAT, 8>& formats,
        const std::array<u32, 8>& masks, const std::array<LogicOpPackedFormat, 8>& packed_formats);
    std::shared_ptr<const ShaderBinary>
    CompileRectangle(const ShaderBinary& vertex, const Shader::HwFragmentRuntimeInfo& fragment,
                     bool flat_last, RectangleMode mode, bool transform_viewport = false,
                     bool route_raster_indices = false);
    std::shared_ptr<const ShaderBinary>
    CompilePointFill(const ShaderBinary& vertex, bool keep_front, bool front_ccw, bool cull = true,
                     const Shader::HwFragmentRuntimeInfo* fragment = nullptr, bool masks = false,
                     bool replay = false, bool native_primitive = false,
                     const ShaderBinary* remapped = nullptr);
    std::shared_ptr<const ShaderBinary> CompilePointExpand(const ShaderBinary& source,
                                                           const std::array<f32, 32>& viewport_dims,
                                                           bool depth_clip, bool replay = false,
                                                           const ShaderBinary* remapped = nullptr);
    std::shared_ptr<const ShaderBinary> CompileLineExpand(
        const ShaderBinary& vertex, const Shader::HwFragmentRuntimeInfo& fragment, bool keep_front,
        bool front_ccw, D3D12_PRIMITIVE_TOPOLOGY_TYPE topology_type, bool adjacency, float width_px,
        u16 pattern, u16 repeat, bool pattern_msb_first, float pattern_scale,
        const std::array<f32, 32>& viewport_dims, bool cull = true, bool batches = false,
        bool masks = false, u32 linear_mask = 0, u32 flat_mask = 0, bool depth_clip = true,
        bool replay = false, const ShaderBinary* remapped = nullptr);
    std::shared_ptr<const ShaderBinary> CompileHlslRaw(const std::string& hlsl,
                                                       std::wstring_view target,
                                                       std::span<const std::wstring> defines);
    std::shared_ptr<const ShaderBinary> CompileHelperHlsl(const std::string& hlsl,
                                                          Shader::SwStage stage);
    std::shared_ptr<const ShaderBinary>
    CompileBlendOutputRemap(const ShaderBinary& fragment, const StageOutput& primary_output,
                            std::optional<float> secondary_alpha);
    std::shared_ptr<const ShaderBinary> CompileFaceFragment(const ShaderBinary& fragment,
                                                            bool front);
    u64 MemoryBytes() const { return cache_bytes + variant_bytes; }
    void TrimMemory(u64 target);
    struct Statistics {
        u64 translations{}, variant_hits{};
    };
    const Statistics& GetStatistics() const { return statistics; }
    const PersistentCache::Statistics& PersistentStatistics() const {
        return persistent.GetStatistics();
    }
    const Shader::Profile& Profile() const { return profile; }

  private:
    std::unique_ptr<TranslatedShader> TranslateUncached(Shader::ShaderParams params,
                                                        Shader::RuntimeInfo runtime,
                                                        bool retain_variant = true);
    Shader::Profile GuestShaderProfile() const;
    std::vector<std::shared_ptr<ShaderVariant>> variants;
    size_t variant_bytes{};
    u64 variant_age{};
    Statistics statistics{};
    PersistentCache persistent;
    void Remember(std::vector<u32> key, std::shared_ptr<const ShaderBinary> binary);
    Shader::Profile profile{};
    std::array<std::unique_ptr<Shader::Pools>, Shader::MaxStageTypes> pools;
    Microsoft::WRL::ComPtr<IDxcUtils> utils;
    Microsoft::WRL::ComPtr<IDxcCompiler3> compiler;
    std::map<std::vector<u32>, std::shared_ptr<const ShaderBinary>> cache;
    size_t cache_bytes{};
    bool fixed_graphics_wave64{};
    bool native_float64{};
    D3D_SHADER_MODEL shader_model{D3D_SHADER_MODEL_6_4};
    DescriptorBindingTier descriptor_tier{DescriptorBindingTier::Tier1};
    bool feature_level_11_1_or_higher{};
    bool viewport_index_from_any_shader_without_gs{};
    bool aniso_filter_with_point_mip_supported{};
    const ResourceCache* resources{};
    ID3D12Device* native_device{};
    std::vector<u32> LinkRasterIndexOutputs(std::span<const StageOutput> source,
                                            const ShaderBinary& remapped);
    void CompileHlsl(ShaderBinary& binary, Shader::SwStage stage);
};
} // namespace D3D12
