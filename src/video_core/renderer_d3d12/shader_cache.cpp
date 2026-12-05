#include "video_core/renderer_d3d12/shader_cache.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <appmodel.h>
#include <d3d12shader.h>
#include <spirv_hlsl.hpp>
#include <winrt/base.h>
#include "common/elf_info.h"
#include "core/emulator_settings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/fetch_shader.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "video_core/renderer_d3d12/depth_bounds.h"
#include "video_core/renderer_d3d12/image_buffer_alias.h"
#include "video_core/renderer_d3d12/logic_op_format.h"
#include "video_core/renderer_d3d12/profile.h"
#include "video_core/renderer_d3d12/resource_cache.h"

namespace D3D12 {
namespace {
Profile shader_profile;
}
struct ShaderVariant {
    struct Prepared {
        Shader::Backend::Bindings bindings;
        std::vector<ShaderResourceRange> stage_resources;
        u64 mapping_generation;
        IndexFetch indices;
        PreparedShader shader;
    };
    std::vector<u32> code, copy_code, dependencies;
    Shader::RuntimeInfo input_runtime{};
    Shader::GuestIsaGeneration guest_isa_generation{Shader::GuestIsaGeneration::Unknown};
    CompiledShader translated{};
    std::vector<Prepared> prepared;
    size_t bytes{};
    u64 used{};
    bool direct_memory_access{};
};
namespace {
bool SameRuntime(const Shader::RuntimeInfo& first, const Shader::RuntimeInfo& second) {
    if (!(first == second))
        return false;
    if (first.hw_stage == Shader::HwStage::Compute &&
        first.hw.cs.shared_memory_size != second.hw.cs.shared_memory_size)
        return false;
    if (first.hw_stage == Shader::HwStage::Geometry)
        return first.hw.gs.in_vertex_data_size == second.hw.gs.in_vertex_data_size &&
               first.hw.gs.out_vertex_data_size == second.hw.gs.out_vertex_data_size &&
               first.hw.gs.mode == second.hw.gs.mode;
    return true;
}
void BindUserData(Shader::Info& info, std::span<const u32> user_data) {
    info.user_data = user_data;
    info.RefreshFlatBuf();
}
void DetachUserData(Shader::Info& info) {
    info.user_data = {};
    info.flat_ud = nullptr;
}
std::vector<u32> TranslationDependencies(const Shader::Info& info) {
    std::vector<u32> result(info.flat_ud, info.flat_ud + info.srt_info.flattened_bufsize_dw);
    const auto append = [&](const auto& value) {
        static_assert(sizeof(value) % sizeof(u32) == 0);
        const size_t offset = result.size();
        result.resize(offset + sizeof(value) / sizeof(u32));
        std::memcpy(result.data() + offset, &value, sizeof(value));
    };
    for (const auto& sampler : info.samplers)
        append(sampler.GetSharp(info));
    if (info.has_fetch_shader) {
        Shader::Gcn::FetchShaderData fetch;
        if (!Shader::Gcn::ParseFetchShader(info, fetch))
            throw std::runtime_error("Invalid cached D3D12 fetch shader");
        const auto* code = Shader::Gcn::GetFetchShaderCode(info, info.fetch_shader_sgpr_base);
        result.push_back(fetch.size);
        result.insert(result.end(), code, code + fetch.size / sizeof(u32));
        for (const auto& attribute : fetch.attributes)
            append(attribute.GetSharp(info));
    }
    if (info.tess_consts_dword_offset >= 0) {
        Shader::TessellationDataConstantBuffer constants{};
        info.ReadTessConstantBuffer(constants);
        append(constants);
    }
    return result;
}
size_t InfoBytes(const Shader::Info& info) {
    return sizeof(info) + info.flattened_ud_buf.capacity() * sizeof(u32) +
           info.buffers.size() * sizeof(Shader::BufferResource) +
           info.images.size() * sizeof(Shader::ImageResource) +
           info.samplers.size() * sizeof(Shader::SamplerResource) +
           info.fmasks.size() * sizeof(Shader::FMaskResource) +
           info.gs_copy_data.attr_map.size() * (sizeof(u32) * 8);
}
size_t PreparedBytes(const PreparedShader& prepared) {
    size_t bytes = sizeof(prepared) + InfoBytes(prepared.shader.info) +
                   prepared.words.capacity() * sizeof(u32) +
                   prepared.shader.write_only_typed_images.capacity() * sizeof(u8);
    for (const auto& [binding, table] : prepared.shader.image_address_tables)
        bytes += sizeof(binding) + sizeof(table) + table.capacity() * sizeof(u32) + 32;
    return bytes;
}
bool SameRanges(std::span<const ShaderResourceRange> first,
                std::span<const ShaderResourceRange> second) {
    return std::ranges::equal(first, second, [](const auto& a, const auto& b) {
        return a.address == b.address && a.size == b.size && a.stage == b.stage &&
               a.written == b.written;
    });
}
std::vector<u8> ShaderDiskKey(std::span<const u32> key) {
    std::vector<u8> result{2};
    const auto* bytes = reinterpret_cast<const u8*>(key.data());
    result.insert(result.end(), bytes, bytes + key.size_bytes());
    return result;
}
std::vector<u8> EncodeBinary(const ShaderBinary& binary) {
    const u32 sizes[]{u32(binary.dxil.size()), u32(binary.hlsl.size()),
                      u32(binary.bindings.size())};
    const auto* header = reinterpret_cast<const u8*>(sizes);
    std::vector<u8> bytes(header, header + sizeof(sizes));
    bytes.insert(bytes.end(), binary.dxil.begin(), binary.dxil.end());
    bytes.insert(bytes.end(), binary.hlsl.begin(), binary.hlsl.end());
    for (const auto& binding : binary.bindings) {
        const u32 fields[]{u32(binding.kind), u32(binding.type), binding.binding, binding.space,
                           binding.count};
        const auto* first = reinterpret_cast<const u8*>(fields);
        bytes.insert(bytes.end(), first, first + sizeof(fields));
    }
    return bytes;
}
bool ValidDxil(std::span<const u8> bytes) {
    return bytes.size() >= 32 && std::memcmp(bytes.data(), "DXBC", 4) == 0;
}
std::shared_ptr<ShaderBinary> DecodeBinary(std::span<const u8> bytes) {
    u32 sizes[3]{};
    if (bytes.size() < sizeof(sizes))
        return {};
    std::memcpy(sizes, bytes.data(), sizeof(sizes));
    if (sizes[2] > 1024 ||
        u64(sizes[0]) + sizes[1] + u64(sizes[2]) * 20 + sizeof(sizes) != bytes.size())
        return {};
    bytes = bytes.subspan(sizeof(sizes));
    if (!ValidDxil(bytes.first(sizes[0])))
        return {};
    auto binary = std::make_shared<ShaderBinary>();
    binary->dxil.assign(bytes.begin(), bytes.begin() + sizes[0]);
    bytes = bytes.subspan(sizes[0]);
    binary->hlsl.assign(reinterpret_cast<const char*>(bytes.data()), sizes[1]);
    bytes = bytes.subspan(sizes[1]);
    for (u32 i = 0; i < sizes[2]; ++i) {
        u32 fields[5];
        std::memcpy(fields, bytes.data(), sizeof(fields));
        bytes = bytes.subspan(sizeof(fields));
        if (fields[0] > u32(ResourceKind::Constants) ||
            fields[1] > D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER || !fields[4] || fields[4] > 1024 ||
            fields[3] > Shader::MaxStageTypes)
            return {};
        binary->bindings.push_back({ResourceKind(fields[0]), D3D12_DESCRIPTOR_RANGE_TYPE(fields[1]),
                                    fields[2], fields[3], fields[4]});
    }
    return binary;
}
struct CompilerModule {
    HMODULE handle{};
    static void Anchor() {}
    explicit CompilerModule(const wchar_t* name) {
        handle = LoadPackagedLibrary(name, 0);
        UINT32 size{};
        if (!handle && GetCurrentPackageFullName(&size, nullptr) == APPMODEL_ERROR_NO_PACKAGE) {
            HMODULE self{};
            winrt::check_bool(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                                     GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                                 reinterpret_cast<LPCWSTR>(&Anchor), &self));
            std::wstring path(32768, L'\0');
            const auto length = GetModuleFileNameW(self, path.data(), path.size());
            if (!length || length == path.size())
                throw std::runtime_error("Cannot locate native shader compiler directory");
            path.resize(length);
            const auto slash = path.find_last_of(L"\\/");
            path.resize(slash + 1);
            path += name;
            handle =
                LoadLibraryExW(path.c_str(), nullptr,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        }
        if (!handle)
            throw std::runtime_error("Cannot load native shader compiler module");
    }
    ~CompilerModule() { FreeLibrary(handle); }
    template <typename T> T Function(const char* name) const {
        const auto function = reinterpret_cast<T>(GetProcAddress(handle, name));
        if (!function)
            throw std::runtime_error("Missing native shader compiler entry point");
        return function;
    }
};
std::string SemanticMember(const std::string& source, std::string_view structure,
                           std::string_view semantic) {
    const auto begin = source.find("struct " + std::string(structure));
    if (begin == std::string::npos)
        throw std::runtime_error("Missing HLSL stage interface structure");
    const auto end = source.find("};", begin);
    const auto colon = source.find(": " + std::string(semantic), begin);
    if (colon == std::string::npos || colon > end)
        return {};
    size_t last = colon;
    while (last > begin && std::isspace(static_cast<unsigned char>(source[last - 1])))
        --last;
    size_t first = last;
    while (first > begin && (std::isalnum(static_cast<unsigned char>(source[first - 1])) ||
                             source[first - 1] == '_'))
        --first;
    if (first == last)
        throw std::runtime_error("Invalid HLSL stage semantic member");
    return source.substr(first, last - first);
}
constexpr std::pair<std::string_view, std::string_view> GeometryReplaySemantics[]{
    {"SV_PrimitiveID", "SHAD_PRIMITIVE_ID"},
    {"SV_ViewportArrayIndex", "SHAD_VIEWPORT_INDEX"},
    {"SV_RenderTargetArrayIndex", "SHAD_LAYER_INDEX"},
};
bool IsRasterIndex(std::string_view semantic) {
    return semantic == "SV_ViewportArrayIndex" || semantic == "SV_RenderTargetArrayIndex";
}
void RemapGeometryReplayInput(std::string& source, bool raster_indices_only = false) {
    const auto first = source.find("struct SPIRV_Cross_Output");
    if (first == std::string::npos)
        return;
    const auto last = source.find("};", first);
    auto input_declaration = source.substr(first, last + 2 - first);
    const bool replay = source.find("#define SHAD_GEOMETRY_REPLAY_INPUT 1") != std::string::npos;
    bool changed{};
    for (const auto& [semantic, replacement] : GeometryReplaySemantics) {
        if (raster_indices_only ? !IsRasterIndex(semantic)
                                : (!replay && semantic != "SV_PrimitiveID"))
            continue;
        if (const auto offset = input_declaration.find(semantic); offset != std::string::npos) {
            input_declaration.replace(offset, semantic.size(), replacement);
            changed = true;
        }
    }
    const std::regex signature{R"(SPIRV_Cross_Output input\[(\d+)\])"};
    std::smatch match;
    const auto main = source.find("void main(");
    if (!changed || main == std::string::npos)
        return;
    auto entry = source.substr(main);
    const auto body = entry.find('{');
    if (body == std::string::npos)
        return;
    const auto parameters = entry.substr(0, body);
    // Generated helpers can unpack to a local input[] of the same type.
    // Remap only the geometry shader's entry parameters, never that local.
    if (!std::regex_search(parameters, match, signature))
        return;
    input_declaration.replace(input_declaration.find("SPIRV_Cross_Output"), 18, "Capture_Output");
    const u32 count = std::stoul(match[1].str());
    entry.replace(match.position(), match.length(),
                  "Capture_Output captured[" + std::to_string(count) + "]");
    std::string unpack = "\nSPIRV_Cross_Output input[" + std::to_string(count) + "];\n";
    const auto output = source.substr(first, last + 2 - first);
    const std::regex member{R"((\w+)\s*:\s*\w+\s*;)"};
    for (auto it = std::sregex_iterator(output.begin(), output.end(), member);
         it != std::sregex_iterator(); ++it)
        for (u32 i = 0; i < count; ++i)
            unpack += "input[" + std::to_string(i) + "]." + (*it)[1].str() + " = captured[" +
                      std::to_string(i) + "]." + (*it)[1].str() + ";\n";
    entry.insert(entry.find('{') + 1, unpack);
    source.replace(main, source.size() - main, entry);
    source.insert(last + 2, "\n" + input_declaration);
}
void AddSemanticMember(std::string& source, std::string_view structure,
                       std::string_view declaration) {
    const auto begin = source.find("struct " + std::string(structure));
    const auto end = source.find("};", begin);
    if (begin == std::string::npos || end == std::string::npos)
        throw std::runtime_error("Missing HLSL stage interface structure");
    source.insert(end, std::string(declaration) + "\n");
}
void AlignSemanticRows(std::string& source, std::string_view structure,
                       bool position_required = false) {
    const auto begin = source.find("struct " + std::string(structure));
    if (begin == std::string::npos)
        return;
    const auto brace = source.find('{', begin);
    const auto end = source.find("};", brace);
    if (brace == std::string::npos || end == std::string::npos)
        throw std::runtime_error("Invalid HLSL stage interface structure");
    std::map<u32, std::string> slots;
    std::vector<std::string> others;
    std::string position;
    u32 span{};
    for (size_t start = brace + 1; start < end;) {
        const auto stop = source.find(";\n", start);
        if (stop == std::string::npos || stop >= end)
            break;
        const auto member = source.substr(start, stop - start);
        const auto colon = member.rfind(" : ");
        if (colon != std::string::npos && (member.substr(colon + 3) == "SV_Position" ||
                                           member.substr(colon + 3) == "SV_POSITION")) {
            if (!position.empty())
                throw std::runtime_error("Duplicate HLSL position semantic");
            position = member;
        } else if (colon != std::string::npos &&
                   member.compare(colon + 3, std::char_traits<char>::length("TEXCOORD"),
                                  "TEXCOORD") == 0) {
            const auto digits =
                member.substr(colon + 3 + std::char_traits<char>::length("TEXCOORD"));
            u32 index = 0;
            bool valid = !digits.empty();
            for (const char character : digits) {
                if (!std::isdigit(static_cast<unsigned char>(character))) {
                    valid = false;
                    break;
                }
                index = index * 10 + u32(character - '0');
            }
            if (!valid || index >= 32)
                throw std::runtime_error("Invalid HLSL stage texcoord semantic index");
            if (const auto [iter, inserted] = slots.try_emplace(index, member); !inserted)
                throw std::runtime_error("Duplicate HLSL stage texcoord semantic index");
            span = std::max(span, index + 1);
        } else {
            others.push_back(member);
        }
        start = stop + 2;
    }
    if (position_required && span && position.empty())
        position = "    float4 shadInterfacePosition : SV_Position";
    if (!span && position.empty())
        return;
    std::string body;
    if (!position.empty())
        body += position + ";\n";
    for (u32 index = 0; index < span; ++index) {
        if (const auto found = slots.find(index); found != slots.end()) {
            body += found->second + ";\n";
        } else {
            body += "    float4 shadRow" + std::to_string(index) + " : TEXCOORD" +
                    std::to_string(index) + ";\n";
        }
    }
    for (const auto& member : others) {
        body += member + ";\n";
    }
    source.replace(brace + 2, end - brace - 2, body);
}
void ApplySampleMasks(std::string& source, bool sample_shading) {
    auto entry = source.find(" main(");
    if (entry == std::string::npos)
        throw std::runtime_error("Missing HLSL fragment entry point");
    const auto close = source.find(')', entry);
    const bool has_input = close > entry + 6;
    const auto line = source.rfind('\n', entry);
    const bool has_output = source
                                .substr(line == std::string::npos ? 0 : line + 1,
                                        entry - (line == std::string::npos ? 0 : line + 1))
                                .find("void") == std::string::npos;
    std::string position = "shadMsaaPosition";
    std::string sample = "shadSampleIndex";
    if (has_input) {
        const auto member = SemanticMember(source, "SPIRV_Cross_Input", "SV_Position");
        if (member.empty())
            AddSemanticMember(source, "SPIRV_Cross_Input",
                              "float4 shadMsaaPosition : SV_Position;");
        else
            position = member;
        position = "input." + position;
        if (sample_shading) {
            const auto sample_member =
                SemanticMember(source, "SPIRV_Cross_Input", "SV_SampleIndex");
            if (sample_member.empty())
                AddSemanticMember(source, "SPIRV_Cross_Input",
                                  "uint shadSampleIndex : SV_SampleIndex;");
            else
                sample = sample_member;
            sample = "input." + sample;
        }
    }
    std::string coverage = "shadMsaaCoverage";
    if (has_output) {
        const auto member = SemanticMember(source, "SPIRV_Cross_Output", "SV_Coverage");
        if (member.empty())
            AddSemanticMember(source, "SPIRV_Cross_Output", "uint shadMsaaCoverage : SV_Coverage;");
        else
            coverage = member;
        const bool exported = !member.empty();
        coverage += exported ? " &= mask;" : " = mask;";
    } else {
        source += "\nstruct ShadMsaaOutput { uint shadMsaaCoverage : SV_Coverage; };\n";
        coverage += " = mask;";
    }
    entry = source.find(" main(");
    source.replace(entry + 1, 4, "shad_guest_main");
    source += "\ncbuffer ShadMsaaState : register(b3, space0) { uint4 shadMsaaMasks; };\n";
    if (source.find("[earlydepthstencil]") != std::string::npos)
        source += "[earlydepthstencil]\n";
    source += has_output ? "SPIRV_Cross_Output" : "ShadMsaaOutput";
    if (has_input)
        source += " main(SPIRV_Cross_Input input) {\n";
    else
        source += sample_shading ? " main(float4 shadMsaaPosition : SV_Position, uint "
                                   "shadSampleIndex : SV_SampleIndex) {\n"
                                 : " main(float4 shadMsaaPosition : SV_Position) {\n";
    source += "uint2 pixel = uint2(" + position +
              ".xy);\nuint mask = shadMsaaMasks[(pixel.x & 1) | ((pixel.y & 1) << 1)];\n";
    if (sample_shading)
        source += "mask &= (1u << " + sample + ");\n";
    if (has_output)
        source += "SPIRV_Cross_Output output = shad_guest_main(";
    else
        source += "shad_guest_main(";
    source += has_input ? "input);\n" : ");\n";
    if (!has_output)
        source += "ShadMsaaOutput output;\n";
    source += "output." + coverage + "\nreturn output;\n}\n";
}
const wchar_t* Target(Shader::SwStage stage, D3D_SHADER_MODEL model) {
    switch (stage) {
    case Shader::SwStage::Vertex:
        return model >= D3D_SHADER_MODEL_6_6 ? L"vs_6_6" : L"vs_6_4";
    case Shader::SwStage::Fragment:
        return model >= D3D_SHADER_MODEL_6_6 ? L"ps_6_6" : L"ps_6_4";
    case Shader::SwStage::Compute:
        return model >= D3D_SHADER_MODEL_6_6 ? L"cs_6_6" : L"cs_6_4";
    case Shader::SwStage::Geometry:
        return model >= D3D_SHADER_MODEL_6_6 ? L"gs_6_6" : L"gs_6_4";
    case Shader::SwStage::TessellationControl:
        return model >= D3D_SHADER_MODEL_6_6 ? L"hs_6_6" : L"hs_6_4";
    case Shader::SwStage::TessellationEval:
        return model >= D3D_SHADER_MODEL_6_6 ? L"ds_6_6" : L"ds_6_4";
    default:
        throw std::runtime_error("Invalid D3D12 shader stage");
    }
}
spv::ExecutionModel Model(Shader::SwStage stage) {
    switch (stage) {
    case Shader::SwStage::Vertex:
        return spv::ExecutionModelVertex;
    case Shader::SwStage::Fragment:
        return spv::ExecutionModelFragment;
    case Shader::SwStage::Compute:
        return spv::ExecutionModelGLCompute;
    case Shader::SwStage::Geometry:
        return spv::ExecutionModelGeometry;
    case Shader::SwStage::TessellationControl:
        return spv::ExecutionModelTessellationControl;
    case Shader::SwStage::TessellationEval:
        return spv::ExecutionModelTessellationEvaluation;
    default:
        throw std::runtime_error("Invalid D3D12 shader stage");
    }
}
} // namespace
NativeCapabilitySnapshot QueryNativeDeviceCapabilities(ID3D12Device* device,
                                                       D3D_SHADER_MODEL maximum_model) {
    if (!device)
        throw std::invalid_argument("Cannot query capabilities from a null D3D12 device");
    if (maximum_model < D3D_SHADER_MODEL_6_4 || maximum_model > D3D_SHADER_MODEL_6_6)
        throw std::runtime_error("Invalid D3D12 shader model query ceiling");

    D3D12_FEATURE_DATA_SHADER_MODEL model{maximum_model};
    auto status = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model));
    if (status == E_INVALIDARG && maximum_model > D3D_SHADER_MODEL_6_4) {
        model.HighestShaderModel = D3D_SHADER_MODEL_6_4;
        status = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model));
    }
    winrt::check_hresult(status);

    D3D12_FEATURE_DATA_D3D12_OPTIONS1 wave_options{};
    winrt::check_hresult(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &wave_options,
                                                     sizeof(wave_options)));
    D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
    winrt::check_hresult(
        device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options)));
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 options3{};
    const HRESULT options3_status =
        device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &options3, sizeof(options3));
    if (options3_status == E_INVALIDARG) {
        LOG_WARNING(Core, "D3D12_OPTIONS3 query unavailable; fragment barycentrics disabled");
    } else {
        winrt::check_hresult(options3_status);
    }
    const bool fragment_shader_barycentrics_supported =
        SUCCEEDED(options3_status) && bool(options3.BarycentricsSupported);
    constexpr D3D_FEATURE_LEVEL requested_feature_levels[]{D3D_FEATURE_LEVEL_11_1,
                                                           D3D_FEATURE_LEVEL_11_0};
    D3D12_FEATURE_DATA_FEATURE_LEVELS feature_levels{};
    feature_levels.NumFeatureLevels = 2;
    feature_levels.pFeatureLevelsRequested = requested_feature_levels;
    winrt::check_hresult(device->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &feature_levels,
                                                     sizeof(feature_levels)));

    NativeCapabilitySnapshot capabilities{
        .shader_model = static_cast<u32>(model.HighestShaderModel),
        .wave_ops = bool(wave_options.WaveOps),
        .wave_lane_count_min = wave_options.WaveLaneCountMin,
        .wave_lane_count_max = wave_options.WaveLaneCountMax,
        .feature_level = static_cast<u32>(feature_levels.MaxSupportedFeatureLevel),
        .resource_binding_tier = static_cast<u32>(options.ResourceBindingTier),
        .int64_shader_ops = bool(wave_options.Int64ShaderOps),
        .double_precision_float_shader_ops = bool(options.DoublePrecisionFloatShaderOps),
        .viewport_index_from_any_shader_without_gs = bool(
            options.VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation),
        .fragment_shader_barycentrics_supported = fragment_shader_barycentrics_supported,
    };
    const auto failure = RequiredCapabilityFailure(capabilities);
    if (failure != NativeCapabilityFailure::None) {
        throw std::runtime_error(fmt::format(
            "Native D3D12 device lacks required {} (shader model={:#x}, WaveOps={}, "
            "wave lanes={}..{}, feature level={:#x}, binding tier={})",
            CapabilityFailureName(failure), capabilities.shader_model, capabilities.wave_ops,
            capabilities.wave_lane_count_min, capabilities.wave_lane_count_max,
            capabilities.feature_level, capabilities.resource_binding_tier));
    }
    return capabilities;
}
void ShaderCache::Initialize(ID3D12Device* device, const ResourceCache* resources,
                             D3D_SHADER_MODEL maximum_model,
                             bool aniso_filter_with_point_mip_supported) {
    variants.clear();
    variant_bytes = 0;
    variant_age = 0;
    statistics = {};
    cache.clear();
    cache_bytes = 0;
    this->resources = resources;
    native_device = device;
    this->aniso_filter_with_point_mip_supported = aniso_filter_with_point_mip_supported;
    descriptor_tier = DescriptorBindingTier::Tier1;
    feature_level_11_1_or_higher = false;
    viewport_index_from_any_shader_without_gs = false;
    persistent.Initialize("shaders");
    if (maximum_model < D3D_SHADER_MODEL_6_4 || maximum_model > D3D_SHADER_MODEL_6_6)
        throw std::runtime_error("Invalid D3D12 shader model ceiling");
    const auto capabilities = QueryNativeDeviceCapabilities(device, maximum_model);
    viewport_index_from_any_shader_without_gs =
        capabilities.viewport_index_from_any_shader_without_gs;
    LOG_INFO(Core, "[UWP stage] viewport index from VS/DS without GS={}",
             viewport_index_from_any_shader_without_gs);
    LOG_INFO(Core, "[UWP stage] anisotropic point-mip filter support={}",
             aniso_filter_with_point_mip_supported);
    const auto reported_model = static_cast<D3D_SHADER_MODEL>(capabilities.shader_model);
    shader_model =
        reported_model >= D3D_SHADER_MODEL_6_6 ? D3D_SHADER_MODEL_6_6 : D3D_SHADER_MODEL_6_4;
    LOG_INFO(Core, "[UWP stage] native shader model {}.{} (reported {}.{})", u32(shader_model) >> 4,
             u32(shader_model) & 15, capabilities.shader_model >> 4,
             capabilities.shader_model & 15);
    LOG_INFO(Core, "[UWP stage] native wave capabilities: ops={} lanes={}..{}",
             capabilities.wave_ops, capabilities.wave_lane_count_min,
             capabilities.wave_lane_count_max);
    const bool supports_wave64 =
        capabilities.wave_lane_count_min <= 64 && capabilities.wave_lane_count_max >= 64;
    const bool fixed_wave64 =
        capabilities.wave_lane_count_min == 64 && capabilities.wave_lane_count_max == 64;
    fixed_graphics_wave64 = fixed_wave64;
    winrt::check_hresult(DxcCreateInstance(CLSID_DxcUtils, IID_PPV_ARGS(&utils)));
    winrt::check_hresult(DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler)));
    profile.supported_spirv = 0x00010300;
    profile.is_d3d12_profile = true;
    profile.supports_fragment_shader_barycentric =
        capabilities.fragment_shader_barycentrics_supported;
    profile.subgroup_size = 64;
    profile.max_viewport_width = D3D12_VIEWPORT_BOUNDS_MAX;
    profile.max_viewport_height = D3D12_VIEWPORT_BOUNDS_MAX;
    profile.max_shared_memory_size = D3D12_CS_TGSM_REGISTER_COUNT * sizeof(u32);
    profile.support_bda = true;
    profile.support_int64 = capabilities.int64_shader_ops;
    LOG_INFO(Core, "[UWP stage] fragment shader barycentrics={}",
             profile.supports_fragment_shader_barycentric);
    // SM6.6 can require WaveSize(64); without that attribute (SM6.4), only a device
    // reporting an exact 64-lane range can safely run guest wave64 cross-lane code.
    const bool dpp_wave64_compatible =
        shader_model >= D3D_SHADER_MODEL_6_6 ? supports_wave64 : fixed_wave64;
    const bool data_share_wave_ops =
        capabilities.wave_ops && supports_wave64 && capabilities.int64_shader_ops;
    profile.supports_d3d12_data_share_compute =
        data_share_wave_ops && (fixed_wave64 || shader_model >= D3D_SHADER_MODEL_6_6);
    profile.supports_d3d12_data_share_graphics = data_share_wave_ops && fixed_wave64;
    LOG_INFO(Core, "[UWP stage] GCN DS append/consume wave64 compute={} graphics={}",
             profile.supports_d3d12_data_share_compute, profile.supports_d3d12_data_share_graphics);
    // Keep the host-only profile unqualified; GuestShaderProfile() adds a
    // guest generation only from the effective PS4 base/Neo title mode.
    constexpr bool d3d12_guest_isa_generation_qualified = false;
    profile.supports_dpp_subset = shader_model >= D3D_SHADER_MODEL_6_4 && capabilities.wave_ops &&
                                  dpp_wave64_compatible && capabilities.int64_shader_ops &&
                                  d3d12_guest_isa_generation_qualified;
    LOG_INFO(Core, "[UWP stage] DPP subset lowering={}", profile.supports_dpp_subset);
    // The shader binary has no per-shader ASIC field; the per-title guest mode
    // is applied later, when a shader is translated.
    LOG_INFO(Core, "[UWP stage] host-only guest ISA profile qualified={}",
             d3d12_guest_isa_generation_qualified);
    profile.supports_vop3_co_u32_subset = profile.is_d3d12_profile && profile.supports_dpp_subset &&
                                          d3d12_guest_isa_generation_qualified;
    LOG_INFO(Core, "[UWP stage] VOP3B CO_U32 add/sub/reverse lowering={}",
             profile.supports_vop3_co_u32_subset);
    profile.supports_vop3_mad64_subset = profile.is_d3d12_profile && capabilities.wave_ops &&
                                         dpp_wave64_compatible && capabilities.int64_shader_ops;
    LOG_INFO(Core, "[UWP stage] GCN2 VOP3a MAD64 implicit-VCC host capability support={}",
             profile.supports_vop3_mad64_subset);
    // SAD/MSAD byte/short lowering is host-cheap but still needs a qualified guest opcode table.
    profile.supports_vop3_sad_subset =
        profile.is_d3d12_profile && d3d12_guest_isa_generation_qualified;
    LOG_INFO(Core, "[UWP stage] VOP3 SAD/MSAD scalar U8/U16 lowering={}",
             profile.supports_vop3_sad_subset);
    // QSAD/MQSAD uses B64 S0 reads and U64 IR shifts; Int64ShaderOps is required even when
    // V_MQSAD_U32_U8's B128 accumulator/result are decomposed into four U32 VGPRs.
    profile.supports_vop3_sad_packed_subset = profile.is_d3d12_profile &&
                                              capabilities.int64_shader_ops &&
                                              d3d12_guest_isa_generation_qualified;
    LOG_INFO(Core, "[UWP stage] VOP3 QSAD/MQSAD B64-source lowering={}",
             profile.supports_vop3_sad_packed_subset);
    profile.supports_mul_hi_24_subset = d3d12_guest_isa_generation_qualified;
    LOG_INFO(Core, "[UWP stage] VOP2 MUL_HI 24-bit subset lowering={}",
             profile.supports_mul_hi_24_subset);
    // This subset reuses FP32 math and explicit half pack/unpack; it does not emit native HLSL
    // 16-bit arithmetic and therefore does not require OPTIONS4.Native16BitShaderOpsSupported.
    profile.supports_sdwa_f16_subset =
        shader_model >= D3D_SHADER_MODEL_6_4 && d3d12_guest_isa_generation_qualified;
    LOG_INFO(Core, "[UWP stage] SDWA F16 WORD subset lowering={}",
             profile.supports_sdwa_f16_subset);
    profile.supports_sdwa_vop1_subset =
        shader_model >= D3D_SHADER_MODEL_6_4 && d3d12_guest_isa_generation_qualified;
    LOG_INFO(Core, "[UWP stage] SDWA 32-bit VOP1 subset lowering={}",
             profile.supports_sdwa_vop1_subset);
    profile.supports_sdwa_vopc_subset =
        profile.supports_dpp_subset && d3d12_guest_isa_generation_qualified;
    LOG_INFO(Core, "[UWP stage] SDWA 32-bit VOPC/VCC subset lowering={}",
             profile.supports_sdwa_vopc_subset);
    switch (static_cast<D3D12_RESOURCE_BINDING_TIER>(capabilities.resource_binding_tier)) {
    case D3D12_RESOURCE_BINDING_TIER_1:
        descriptor_tier = DescriptorBindingTier::Tier1;
        break;
    case D3D12_RESOURCE_BINDING_TIER_2:
        descriptor_tier = DescriptorBindingTier::Tier2;
        break;
    case D3D12_RESOURCE_BINDING_TIER_3:
        descriptor_tier = DescriptorBindingTier::Tier3;
        break;
    default:
        throw std::runtime_error("Unknown D3D12 resource binding tier");
    }
    feature_level_11_1_or_higher =
        capabilities.feature_level >= static_cast<u32>(D3D_FEATURE_LEVEL_11_1);
    LOG_INFO(Core, "[UWP stage] native resource binding tier={} feature level 11.1+={}",
             u32(descriptor_tier), feature_level_11_1_or_higher);
    native_float64 = capabilities.double_precision_float_shader_ops;
    profile.support_float64 = native_float64;
    profile.allow_fp64_to_fp32_lowering = false;
    profile.support_fp32_denorm_flush = true;
    profile.support_fp32_denorm_preserve = true;
    LOG_INFO(Core, "[UWP stage] native FP64 support={}", native_float64);
    profile.supports_shader_stencil_export = true;
    profile.fast_shader_math = EmulatorSettings.IsFastShaderMath();
    profile.needs_image_load_feedback = true;
    profile.needs_subword_buffer_emulation = true;
    profile.needs_signed_atomic32_emulation = true;
    profile.needs_inline_vertex_fetch = true;
    profile.supports_image_sample_min_lod = true;
    profile.needs_unified_buffer_types = true;
    profile.needs_buffer_offsets = true;
    profile.reject_approximate_fmask_access = true;
    profile.supports_fmask_storage_lowering = true;
}
Shader::Profile ShaderCache::GuestShaderProfile() const {
    auto guest_profile = profile;
    guest_profile.guest_isa_generation = Shader::GuestIsaGeneration::Unknown;
    guest_profile.supports_vop3_mad64_subset = false;
    guest_profile.supports_vop3_lerp_u8_subset = false;
    const bool neo_guest_mode =
        EmulatorSettings.IsNeo() && Common::ElfInfo::Instance().GetPSFAttributes().support_neo_mode;
    if (!neo_guest_mode) {
        guest_profile.guest_isa_generation = Shader::GuestIsaGeneration::Gcn2SeaIslands;
        // The base PS4/Liverpool profile uses the GCN2 opcode table. These
        // lowerings have exact GCN2 raw mappings and require no newer ISA form.
        guest_profile.supports_vop3_lerp_u8_subset = guest_profile.is_d3d12_profile;
        guest_profile.supports_vop3_sad_subset = guest_profile.is_d3d12_profile;
        guest_profile.supports_vop3_sad_packed_subset =
            guest_profile.is_d3d12_profile && guest_profile.support_int64;
        guest_profile.supports_mul_hi_24_subset = guest_profile.is_d3d12_profile;
        guest_profile.supports_vop3_mad64_subset =
            guest_profile.is_d3d12_profile && profile.supports_vop3_mad64_subset;
    }
    return guest_profile;
}
void TessellationLink::ValidateNativeTopology() const {
    if (u32(type) > u32(AmdGpu::TessellationType::Quad))
        throw std::runtime_error("Invalid native tessellation domain");
    if (u32(topology) > u32(AmdGpu::TessellationTopology::TriangleCcw))
        throw std::runtime_error("Invalid native tessellation output topology");
    if (u32(partitioning) > u32(AmdGpu::TessellationPartitioning::FracEven))
        throw std::runtime_error("Invalid HLSL tessellation partitioning");
    if ((type == AmdGpu::TessellationType::Isoline &&
         topology != AmdGpu::TessellationTopology::Line &&
         topology != AmdGpu::TessellationTopology::Point) ||
        (type != AmdGpu::TessellationType::Isoline &&
         topology == AmdGpu::TessellationTopology::Line))
        throw std::runtime_error(
            "Guest tessellation domain/topology pair has no defined D3D12 connectivity lowering");
}
CompiledShader ShaderCache::Compile(Shader::ShaderParams params, Shader::RuntimeInfo runtime,
                                    Shader::Backend::Bindings bindings, bool flip_y,
                                    bool sample_mask, bool sample_shading,
                                    const TessellationLink* tessellation, bool depth_bounds,
                                    bool flip_x) {
    auto prepared = Prepare(params, runtime, bindings);
    return Finalize(prepared, flip_y, sample_mask, sample_shading, tessellation, {}, depth_bounds,
                    flip_x);
}
std::unique_ptr<TranslatedShader> ShaderCache::Translate(Shader::ShaderParams params,
                                                         Shader::RuntimeInfo runtime) {
    if (params.code.empty() || params.code.size() > 1024 * 1024 ||
        runtime.props.num_user_data > Shader::NUM_USER_DATA_REGS ||
        (runtime.sw_stage == Shader::SwStage::Fragment && runtime.hw.fs.num_inputs > 32))
        throw std::runtime_error("Invalid guest shader code or register bounds");
    const auto stage = static_cast<u32>(runtime.sw_stage);
    if (stage >= pools.size())
        throw std::runtime_error("Invalid D3D12 shader stage");
    const auto guest_profile = GuestShaderProfile();
    if (!EmulatorSettings.IsInlineFetchShader()) {
        for (const auto& variant : variants) {
            if (variant->translated.info.pgm_hash != params.hash ||
                variant->translated.info.pgm_base != params.Base() ||
                variant->direct_memory_access != EmulatorSettings.IsDirectMemoryAccessEnabled() ||
                variant->guest_isa_generation != guest_profile.guest_isa_generation ||
                !SameRuntime(variant->input_runtime, runtime) ||
                !std::ranges::equal(variant->code, params.code))
                continue;
            if (runtime.hw_stage == Shader::HwStage::Geometry &&
                !std::ranges::equal(variant->copy_code, runtime.hw.gs.vs_copy))
                continue;
            if (variant->translated.info.srt_info.flattened_bufsize_dw >= params.user_data.size() &&
                variant->dependencies.size() >= params.user_data.size() &&
                !std::ranges::equal(params.user_data, std::span{variant->dependencies}.first(
                                                          params.user_data.size())))
                continue;
            auto translated = std::make_unique<TranslatedShader>(
                TranslatedShader{variant->translated, {}, {}, {}, guest_profile});
            if (runtime.hw_stage == Shader::HwStage::Geometry)
                translated->shader.runtime.hw.gs.vs_copy = runtime.hw.gs.vs_copy;
            BindUserData(translated->shader.info, params.user_data);
            if (TranslationDependencies(translated->shader.info) != variant->dependencies)
                continue;
            translated->variant = variant;
            translated->params = params;
            if (shader_profile.enabled)
                shader_profile.Record("gcn_variant_hit", 128, 0);
            variant->used = ++variant_age;
            return translated;
        }
    }
    return TranslateUncached(params, runtime);
}
std::unique_ptr<TranslatedShader> ShaderCache::TranslateUncached(Shader::ShaderParams params,
                                                                 Shader::RuntimeInfo runtime,
                                                                 bool retain_variant) {
    ProfileScope timing{shader_profile, "gcn_translate", 16};
    const auto stage = static_cast<u32>(runtime.sw_stage);
    const auto input_runtime = runtime;
    if (!pools[stage])
        pools[stage] = std::make_unique<Shader::Pools>();
    auto translated = std::make_unique<TranslatedShader>(TranslatedShader{
        {Shader::Info{runtime.hw_stage, runtime.sw_stage, params}, runtime, {}, {}, {}}, {}});
    translated->guest_profile = GuestShaderProfile();
    auto& shader = translated->shader;
    translated->program.emplace(Shader::TranslateProgram(
        params.code, *pools[stage], shader.info, shader.runtime, translated->guest_profile));
    if (shader.info.uses_fp64 && !native_float64)
        throw std::runtime_error(
            "Guest FP64 requires native double precision or a precise software implementation");
    shader.info.RefreshFlatBuf();
    ++statistics.translations;
    translated->params = params;
    if (!EmulatorSettings.IsInlineFetchShader()) {
        auto variant = std::make_shared<ShaderVariant>();
        variant->code.assign(params.code.begin(), params.code.end());
        variant->input_runtime = input_runtime;
        variant->guest_isa_generation = translated->guest_profile.guest_isa_generation;
        variant->direct_memory_access = EmulatorSettings.IsDirectMemoryAccessEnabled();
        if (runtime.hw_stage == Shader::HwStage::Geometry) {
            variant->copy_code.assign(input_runtime.hw.gs.vs_copy.begin(),
                                      input_runtime.hw.gs.vs_copy.end());
            variant->input_runtime.hw.gs.vs_copy = variant->copy_code;
        }
        variant->dependencies = TranslationDependencies(shader.info);
        variant->translated = shader;
        if (runtime.hw_stage == Shader::HwStage::Geometry)
            variant->translated.runtime.hw.gs.vs_copy = variant->copy_code;
        DetachUserData(variant->translated.info);
        variant->bytes = sizeof(ShaderVariant) +
                         (variant->code.capacity() + variant->copy_code.capacity() +
                          variant->dependencies.capacity()) *
                             sizeof(u32) +
                         InfoBytes(shader.info);
        if (retain_variant) {
            constexpr size_t budget = 64 * 1024 * 1024;
            if (variant->bytes <= budget) {
                while (!variants.empty() &&
                       (variants.size() >= 512 || variant_bytes + variant->bytes > budget)) {
                    const auto oldest = std::ranges::min_element(
                        variants, {}, [](const auto& entry) { return entry->used; });
                    variant_bytes -= (*oldest)->bytes;
                    variants.erase(oldest);
                }
                variant->used = ++variant_age;
                variant_bytes += variant->bytes;
                variants.push_back(variant);
            }
        }
        translated->variant = std::move(variant);
    }
    return translated;
}
PreparedShader ShaderCache::Prepare(Shader::ShaderParams params, Shader::RuntimeInfo runtime,
                                    Shader::Backend::Bindings bindings) {
    return Prepare(Translate(params, runtime), bindings, {});
}
PreparedShader ShaderCache::Prepare(std::unique_ptr<TranslatedShader> translated,
                                    Shader::Backend::Bindings bindings,
                                    std::span<const ShaderResourceRange> stage_resources,
                                    const IndexFetch& indices) {
    if (translated->guest_profile.guest_isa_generation !=
        GuestShaderProfile().guest_isa_generation) {
        throw std::runtime_error(
            "Guest ISA mode changed between shader translation and preparation");
    }
    const u64 mapping_generation = resources ? resources->MappingGeneration() : 0;
    auto variant = translated->variant;
    if (!translated->program) {
        for (const auto& prepared : variant->prepared) {
            if (prepared.bindings != bindings ||
                prepared.mapping_generation != mapping_generation || prepared.indices != indices ||
                !SameRanges(prepared.stage_resources, stage_resources))
                continue;
            auto result = prepared.shader;
            if (result.shader.runtime.hw_stage == Shader::HwStage::Geometry)
                result.shader.runtime.hw.gs.vs_copy = translated->shader.runtime.hw.gs.vs_copy;
            BindUserData(result.shader.info, translated->params->user_data);
            ++statistics.variant_hits;
            return result;
        }
        auto runtime = variant->input_runtime;
        if (runtime.hw_stage == Shader::HwStage::Geometry)
            runtime.hw.gs.vs_copy = translated->shader.runtime.hw.gs.vs_copy;
        translated = TranslateUncached(*translated->params, runtime, false);
        translated->variant = variant;
    }
    const auto& guest_profile = translated->guest_profile;
    auto& result = translated->shader;
    auto& program = *translated->program;
    result.start_bindings = bindings;
    result.end_bindings = bindings;
    const bool index_fetch = LowerIndexFetch(result, program, indices);
    if (result.info.has_inline_fetch_shader)
        for (auto& buffer : result.info.buffers)
            if (buffer.buffer_type == Shader::BufferType::Guest)
                buffer.is_coherent = true;
    const bool image_aliases =
        LowerImageBufferAliases(result, program, resources, stage_resources, native_device,
                                aniso_filter_with_point_mip_supported);
    if (LowerBufferAliases(result, program, resources) || image_aliases || index_fetch) {
        Shader::Optimization::ConstantPropagationPass(program.post_order_blocks);
        Shader::Optimization::DeadCodeEliminationPass(program);
        Shader::Optimization::CollectShaderInfoPass(program, guest_profile);
    }
    result.info.ResolveDirectReads();
    if (result.info.buffers.size() >
        Shader::NUM_BUFFERS - std::min(bindings.buffer, Shader::NUM_BUFFERS))
        throw std::runtime_error("D3D12 shader stages exceed push buffer offset capacity");
    const auto words = Shader::Backend::SPIRV::EmitSPIRV(guest_profile, result.runtime, program,
                                                         result.end_bindings);
    result.info.RefreshFlatBuf();
    PreparedShader prepared{std::move(result), words};
    if (variant && (!resources || mapping_generation == resources->MappingGeneration())) {
        constexpr size_t budget = 64 * 1024 * 1024;
        const size_t bytes = PreparedBytes(prepared) +
                             stage_resources.size() * sizeof(ShaderResourceRange) +
                             sizeof(ShaderVariant::Prepared);
        const size_t required = bytes + variant->bytes;
        if (required <= budget) {
            if (const auto found = std::ranges::find(variants, variant); found != variants.end()) {
                variant_bytes -= variant->bytes;
                variants.erase(found);
            }
            while (!variants.empty() &&
                   (variants.size() >= 512 || variant_bytes + required > budget)) {
                const auto oldest = std::ranges::min_element(
                    variants, {}, [](const auto& entry) { return entry->used; });
                variant_bytes -= (*oldest)->bytes;
                variants.erase(oldest);
            }
            if (std::ranges::find(variants, variant) == variants.end()) {
                variant_bytes += variant->bytes;
                variants.push_back(variant);
            }
            auto snapshot = prepared;
            DetachUserData(snapshot.shader.info);
            if (snapshot.shader.runtime.hw_stage == Shader::HwStage::Geometry)
                snapshot.shader.runtime.hw.gs.vs_copy = variant->copy_code;
            variant->prepared.push_back({bindings,
                                         {stage_resources.begin(), stage_resources.end()},
                                         mapping_generation,
                                         indices,
                                         std::move(snapshot)});
            variant->bytes += bytes;
            variant_bytes += bytes;
            variant->used = ++variant_age;
        }
    }
    return prepared;
}
CompiledShader ShaderCache::Finalize(PreparedShader& prepared, bool flip_y, bool sample_mask,
                                     bool sample_shading, const TessellationLink* tessellation,
                                     std::span<const u32> peer, bool depth_bounds, bool flip_x) {
    auto& result = prepared.shader;
    const auto& words = prepared.words;
    const auto& runtime = result.runtime;
    std::optional<TessellationLink> link;
    if (tessellation) {
        link = *tessellation;
        if (runtime.sw_stage == Shader::SwStage::TessellationControl)
            link->output_control_points = result.runtime.sw.tcs.NumOutputControlPoints();
    }
    result.binary = CompileSpirv(words, runtime.sw_stage, flip_y, sample_mask, sample_shading,
                                 link ? &*link : nullptr, peer, depth_bounds, flip_x);
    return std::move(result);
}
std::shared_ptr<const ShaderBinary>
ShaderCache::CompileSpirv(std::span<const u32> words, Shader::SwStage stage, bool flip_y,
                          bool sample_mask, bool sample_shading,
                          const TessellationLink* tessellation_link, std::span<const u32> peer,
                          bool depth_bounds, bool flip_x) {
    if (words.size() < 5 || words.size() > 4 * 1024 * 1024 || words[0] != spv::MagicNumber)
        throw std::runtime_error("Invalid guest SPIR-V module");
    if (depth_bounds)
        throw std::runtime_error("Depth bounds requires output-merger state");
    if (tessellation_link)
        tessellation_link->ValidateNativeTopology();
    bool subgroup{};
    bool quad_only = true;
    for (size_t offset = 5; offset < words.size();) {
        const u32 length = words[offset] >> 16;
        if (!length || length > words.size() - offset)
            throw std::runtime_error("Invalid guest SPIR-V instruction length");
        const auto opcode = words[offset] & 0xffff;
        if (opcode == spv::OpCapability && length == 2 &&
            words[offset + 1] >= spv::CapabilityGroupNonUniform &&
            words[offset + 1] <= spv::CapabilityGroupNonUniformQuad) {
            subgroup = true;
            quad_only &= words[offset + 1] == spv::CapabilityGroupNonUniform ||
                         words[offset + 1] == spv::CapabilityGroupNonUniformQuad;
        }
        if (opcode >= spv::OpGroupNonUniformElect && opcode <= spv::OpGroupNonUniformQuadSwap) {
            subgroup = true;
            quad_only &= opcode == spv::OpGroupNonUniformQuadBroadcast ||
                         opcode == spv::OpGroupNonUniformQuadSwap;
        }
        if (opcode == spv::OpDecorate && length == 4 &&
            words[offset + 2] == spv::DecorationBuiltIn) {
            const auto builtin = words[offset + 3];
            if (builtin == spv::BuiltInSubgroupSize ||
                builtin == spv::BuiltInSubgroupLocalInvocationId ||
                (builtin >= spv::BuiltInSubgroupEqMask && builtin <= spv::BuiltInSubgroupLtMask)) {
                subgroup = true;
                quad_only = false;
            }
        }
        if (opcode == spv::OpCapability && length == 2 &&
            (words[offset + 1] == spv::CapabilitySubgroupBallotKHR ||
             words[offset + 1] == spv::CapabilitySubgroupVoteKHR)) {
            subgroup = true;
            quad_only = false;
        }
        offset += length;
    }
    if (stage != Shader::SwStage::Compute && !fixed_graphics_wave64 && subgroup && !quad_only)
        throw std::runtime_error(
            "D3D12 graphics stages cannot force 64-lane waves (WaveSize is compute-only); "
            "guest cross-lane operations require a fixed wave64 device");
    if (stage == Shader::SwStage::Compute && shader_model < D3D_SHADER_MODEL_6_6 &&
        !fixed_graphics_wave64 && subgroup && !quad_only)
        throw std::runtime_error(
            "D3D12 Shader Model 6.4 cross-lane compute requires a fixed wave64 device");
    std::vector<u32> key{static_cast<u32>(stage),        static_cast<u32>(flip_y),
                         static_cast<u32>(sample_mask),  static_cast<u32>(sample_shading),
                         static_cast<u32>(depth_bounds), static_cast<u32>(flip_x)};
    if (tessellation_link) {
        key.insert(key.end(), {static_cast<u32>(tessellation_link->type),
                               static_cast<u32>(tessellation_link->partitioning),
                               static_cast<u32>(tessellation_link->topology),
                               tessellation_link->input_control_points,
                               tessellation_link->output_control_points});
    }
    key.push_back(static_cast<u32>(shader_model));
    key.push_back(static_cast<u32>(words.size()));
    key.insert(key.end(), words.begin(), words.end());
    key.insert(key.end(), peer.begin(), peer.end());
    if (stage == Shader::SwStage::Geometry || stage == Shader::SwStage::TessellationEval)
        key.push_back(0xf0900002);
    if (const auto found = cache.find(key); found != cache.end()) {
        if (shader_profile.enabled)
            shader_profile.Record("spirv_ram_hit", 128, 0);
        return found->second;
    }
    const auto disk_key = ShaderDiskKey(key);
    if (const auto bytes = persistent.Load(disk_key); !bytes.empty()) {
        if (auto binary = DecodeBinary(bytes)) {
            if (shader_profile.enabled)
                shader_profile.Record("spirv_disk_hit", 32, 0);
            Remember(std::move(key), binary);
            return binary;
        }
        persistent.Remove(disk_key);
    }
    ProfileScope timing{shader_profile, "spirv_compile_miss", 16};
    spirv_cross::CompilerHLSL cross{words.data(), words.size()};
    const auto entries = cross.get_entry_points_and_stages();
    if (entries.size() != 1 || entries.front().execution_model != Model(stage))
        throw std::runtime_error("Guest shader entry point mismatch");
    cross.set_entry_point(entries.front().name, Model(stage));
    auto common_options = cross.get_common_options();
    common_options.vertex.flip_vert_y = flip_y;
    common_options.vertex.flip_pos_x = flip_x;
    cross.set_common_options(common_options);
    auto result = std::make_shared<ShaderBinary>();
    auto active_variables = cross.get_active_interface_variables();
    cross.set_enabled_interface_variables(active_variables);
    const auto resources = cross.get_shader_resources(active_variables);
    const u32 space = static_cast<u32>(stage) + 1;
    const auto bind = [&](const auto& list, ResourceKind kind, D3D12_DESCRIPTOR_RANGE_TYPE type) {
        for (const auto& resource : list) {
            const auto set = cross.get_decoration(resource.id, spv::DecorationDescriptorSet);
            const auto index = cross.get_decoration(resource.id, spv::DecorationBinding);
            const auto& resource_type = cross.get_type(resource.type_id);
            u32 count = 1;
            for (const auto dimension : resource_type.array) {
                if (dimension == 0 || dimension > 1024 || count > 1024 / dimension)
                    throw std::runtime_error("Unbounded guest shader descriptor array");
                count *= dimension;
            }
            spirv_cross::HLSLResourceBinding remap{};
            remap.stage = Model(stage);
            remap.desc_set = set;
            remap.binding = index;
            remap.cbv = remap.srv = remap.uav = remap.sampler = {space, index};
            cross.add_hlsl_resource_binding(remap);
            const auto existing = std::ranges::find_if(result->bindings, [&](const auto& binding) {
                return binding.binding == index && binding.space == space && binding.type == type;
            });
            if (existing == result->bindings.end())
                result->bindings.push_back({kind, type, index, space, count});
            else if (existing->count != count || existing->kind != kind)
                throw std::runtime_error("Incompatible guest descriptor aliases");
        }
    };
    bind(resources.storage_buffers, ResourceKind::Buffer, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
    bind(resources.uniform_buffers, ResourceKind::Constants, D3D12_DESCRIPTOR_RANGE_TYPE_CBV);
    bind(resources.storage_images, ResourceKind::Image, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
    bind(resources.separate_images, ResourceKind::Image, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
    bind(resources.separate_samplers, ResourceKind::Sampler, D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER);
    if (!resources.sampled_images.empty() || !resources.subpass_inputs.empty() ||
        !resources.atomic_counters.empty() || !resources.acceleration_structures.empty())
        throw std::runtime_error("Unsupported guest shader resource class");
    spirv_cross::HLSLResourceBinding push{};
    push.stage = Model(stage);
    push.desc_set = spirv_cross::ResourceBindingPushConstantDescriptorSet;
    push.binding = spirv_cross::ResourceBindingPushConstantBinding;
    push.cbv = {0, 0};
    cross.add_hlsl_resource_binding(push);
    if (stage == Shader::SwStage::Compute) {
        if (const auto workgroups = cross.remap_num_workgroups_builtin()) {
            active_variables.insert(workgroups);
            cross.set_enabled_interface_variables(active_variables);
            constexpr u32 auxiliary_set = UINT32_MAX - 1;
            cross.set_decoration(workgroups, spv::DecorationDescriptorSet, auxiliary_set);
            cross.set_decoration(workgroups, spv::DecorationBinding, 0);
            spirv_cross::HLSLResourceBinding remap{};
            remap.stage = Model(stage);
            remap.desc_set = auxiliary_set;
            remap.binding = 0;
            remap.cbv = {0, 2};
            cross.add_hlsl_resource_binding(remap);
        }
    }
    auto options = cross.get_hlsl_options();
    options.shader_model = shader_model >= D3D_SHADER_MODEL_6_6 ? 66 : 64;
    options.force_storage_buffer_as_uav = true;
    options.point_size_compat = true;
    options.preserve_point_size = true;
    options.support_nonzero_base_vertex_base_instance = true;
    if (tessellation_link) {
        if (!tessellation_link->input_control_points || !tessellation_link->output_control_points ||
            tessellation_link->input_control_points > 32 ||
            tessellation_link->output_control_points > 32)
            throw std::runtime_error("Invalid HLSL tessellation control point count");
        options.tessellation_input_control_points = tessellation_link->input_control_points;
        options.tessellation_output_control_points = tessellation_link->output_control_points;
        options.tessellation_domain =
            tessellation_link->type == AmdGpu::TessellationType::Triangle ? "tri"
            : tessellation_link->type == AmdGpu::TessellationType::Quad   ? "quad"
                                                                          : "isoline";
        options.tessellation_partitioning =
            tessellation_link->partitioning == AmdGpu::TessellationPartitioning::FracOdd
                ? "fractional_odd"
            : tessellation_link->partitioning == AmdGpu::TessellationPartitioning::FracEven
                ? "fractional_even"
                : "integer";
        options.tessellation_topology =
            tessellation_link->topology == AmdGpu::TessellationTopology::Point  ? "point"
            : tessellation_link->topology == AmdGpu::TessellationTopology::Line ? "line"
            : tessellation_link->topology == AmdGpu::TessellationTopology::TriangleCcw
                ? "triangle_ccw"
                : "triangle_cw";
        const auto control_words = stage == Shader::SwStage::TessellationControl ? words : peer;
        if (control_words.empty())
            throw std::runtime_error("HLSL tessellation requires the control stage interface");
        spirv_cross::Compiler control{control_words.data(), control_words.size()};
        const auto control_entries = control.get_entry_points_and_stages();
        if (control_entries.size() != 1 ||
            control_entries.front().execution_model != spv::ExecutionModelTessellationControl ||
            control.get_execution_mode_argument(spv::ExecutionModeOutputVertices) !=
                tessellation_link->output_control_points)
            throw std::runtime_error("HLSL tessellation control metadata does not match SPIR-V");
        control.update_active_builtins();
        const auto control_resources = control.get_shader_resources();
        for (const auto& resource : control_resources.stage_outputs) {
            const auto& type = control.get_type(resource.type_id);
            if ((type.basetype != spirv_cross::SPIRType::Float &&
                 type.basetype != spirv_cross::SPIRType::Int &&
                 type.basetype != spirv_cross::SPIRType::UInt) ||
                type.width != 32 || !type.columns || type.columns > 4)
                throw std::runtime_error("Unsupported HLSL tessellation interface type");
            spirv_cross::CompilerHLSL::Options::TessellationField field{};
            field.location = control.get_decoration(resource.id, spv::DecorationLocation);
            field.components = type.vecsize;
            field.basetype = type.basetype;
            field.columns = type.columns;
            field.elements = type.columns;
            field.patch = control.has_decoration(resource.id, spv::DecorationPatch);
            if (!field.patch && type.array.empty())
                throw std::runtime_error("Missing HLSL tessellation control point array");
            const auto inner_dimensions = type.array.size() - (field.patch ? 0 : 1);
            for (size_t dimension = 0; dimension < inner_dimensions; ++dimension) {
                if (!type.array_size_literal[dimension] || !type.array[dimension] ||
                    type.array[dimension] > 32 / field.elements)
                    throw std::runtime_error("Invalid HLSL tessellation interface array");
                field.array_dimensions.push_back(type.array[dimension]);
                field.elements *= type.array[dimension];
            }
            options.tessellation_fields.push_back(field);
        }
        for (const auto& resource : control_resources.builtin_outputs) {
            const auto builtin = resource.builtin;
            if ((builtin != spv::BuiltInPosition && builtin != spv::BuiltInPointSize &&
                 builtin != spv::BuiltInClipDistance && builtin != spv::BuiltInCullDistance) ||
                !control.has_active_builtin(builtin, spv::StorageClassOutput))
                continue;
            const auto& type = control.get_type(resource.value_type_id);
            if (type.basetype != spirv_cross::SPIRType::Float || type.width != 32 ||
                type.columns != 1)
                throw std::runtime_error("Unsupported HLSL tessellation builtin type");
            spirv_cross::CompilerHLSL::Options::TessellationField field{};
            field.builtin = builtin;
            field.components = type.vecsize;
            for (size_t dimension = 0; dimension < type.array.size(); ++dimension) {
                if (!type.array_size_literal[dimension] || !type.array[dimension] ||
                    type.array[dimension] > 32 / field.elements)
                    throw std::runtime_error("Invalid HLSL tessellation builtin array");
                field.array_dimensions.push_back(type.array[dimension]);
                field.elements *= type.array[dimension];
            }
            options.tessellation_fields.push_back(field);
        }
        std::ranges::sort(options.tessellation_fields, [](const auto& a, const auto& b) {
            return std::tuple{a.patch, a.builtin, a.location} <
                   std::tuple{b.patch, b.builtin, b.location};
        });
        if (stage == Shader::SwStage::TessellationControl && subgroup)
            throw std::runtime_error(
                "Patch-serial HLSL tessellation cannot preserve subgroup operations");
    }
    cross.set_hlsl_aux_buffer_binding(spirv_cross::HLSL_AUX_BINDING_BASE_VERTEX_INSTANCE, 1, 0);
    cross.set_hlsl_options(options);
    const bool tessellation =
        stage == Shader::SwStage::TessellationControl || stage == Shader::SwStage::TessellationEval;
    if (!tessellation && tessellation_link)
        throw std::runtime_error("Tessellation metadata supplied for a different shader stage");
    if (tessellation && !tessellation_link)
        throw std::runtime_error("Native tessellation compilation requires linked stage metadata");
    result->hlsl = cross.compile();
    for (size_t offset = 5; offset < words.size();) {
        const u32 length = words[offset] >> 16;
        if (!length || length > words.size() - offset)
            throw std::runtime_error("Invalid numeric SPIR-V instruction");
        if ((words[offset] & 0xffff) == spv::OpExecutionMode && length == 4 &&
            words[offset + 3] == 32) {
            if (words[offset + 2] == spv::ExecutionModeDenormPreserve)
                result->hlsl.insert(0, "#define SHAD_FP32_DENORM_PRESERVE 1\n");
            else if (words[offset + 2] == spv::ExecutionModeDenormFlushToZero)
                result->hlsl.insert(0, "#define SHAD_FP32_DENORM_FLUSH 1\n");
        }
        offset += length;
    }
    AlignSemanticRows(result->hlsl, "SPIRV_Cross_Input");
    AlignSemanticRows(result->hlsl, "SPIRV_Cross_Output");
    if (sample_mask || sample_shading) {
        if (stage != Shader::SwStage::Fragment)
            throw std::runtime_error("Sample masks require a fragment shader");
        ApplySampleMasks(result->hlsl, sample_shading);
    }
    if (stage == Shader::SwStage::Compute && shader_model >= D3D_SHADER_MODEL_6_6) {
        const auto entry = result->hlsl.find("[numthreads(");
        if (entry == std::string::npos)
            throw std::runtime_error("Missing guest compute workgroup declaration");
        result->hlsl.insert(entry, "[WaveSize(64)]\n");
    }
    CompileHlsl(*result, stage);
    persistent.Store(disk_key, EncodeBinary(*result));
    Remember(std::move(key), result);
    return result;
}
void ShaderCache::TrimMemory(u64 target) {
    for (auto& pool : pools)
        pool.reset();
    while (MemoryBytes() > target && !variants.empty()) {
        const auto oldest = std::ranges::min_element(
            variants, {}, [](const auto& variant) { return variant->used; });
        variant_bytes -= (*oldest)->bytes;
        variants.erase(oldest);
    }
    while (MemoryBytes() > target && !cache.empty()) {
        const auto& oldest = *cache.begin();
        cache_bytes -= oldest.first.size() * sizeof(u32) + oldest.second->dxil.size() +
                       oldest.second->hlsl.size();
        cache.erase(cache.begin());
    }
}
void ShaderCache::Remember(std::vector<u32> key, std::shared_ptr<const ShaderBinary> result) {
    const size_t bytes_used = key.size() * sizeof(u32) + result->dxil.size() + result->hlsl.size();
    if (bytes_used > 64 * 1024 * 1024)
        throw std::runtime_error("Guest shader exceeds D3D12 compiler cache budget");
    while (!cache.empty() && (cache.size() >= 512 || cache_bytes + bytes_used > 64 * 1024 * 1024)) {
        const auto& oldest = *cache.begin();
        cache_bytes -= oldest.first.size() * sizeof(u32) + oldest.second->dxil.size() +
                       oldest.second->hlsl.size();
        cache.erase(cache.begin());
    }
    cache_bytes += bytes_used;
    cache.emplace(std::move(key), result);
}
std::shared_ptr<const ShaderBinary>
ShaderCache::CompileBlendOutputRemap(const ShaderBinary& fragment,
                                     const StageOutput& primary_output,
                                     std::optional<float> secondary_alpha) {
    auto source = fragment.hlsl;
    const auto entry = source.find(" main(");
    if (primary_output.semantic != "SV_Target" || primary_output.index >= 8 ||
        primary_output.component_mask != 0x0f ||
        (primary_output.integer && (primary_output.components != 4 || secondary_alpha)) ||
        entry == std::string::npos)
        throw std::runtime_error("Blend output remapping requires one fully reflected float4 or "
                                 "non-secondary int4 output");
    const auto guest_semantic = "SV_Target" + std::to_string(primary_output.index);
    if (SemanticMember(source, "SPIRV_Cross_Output", guest_semantic).empty())
        throw std::runtime_error("Blend output remap metadata does not match HLSL");
    const auto close = source.find(')', entry);
    if (close == std::string::npos)
        throw std::runtime_error("Invalid constant alpha blend fragment entry");
    const auto arguments = source.substr(entry + 6, close - entry - 6);
    std::string forwarded;
    std::istringstream argument_stream(arguments);
    for (std::string argument; std::getline(argument_stream, argument, ',');) {
        std::istringstream declaration(argument);
        std::string type, name;
        if (!(declaration >> type >> name))
            throw std::runtime_error("Invalid blend output remap fragment argument");
        if (!forwarded.empty())
            forwarded += ", ";
        forwarded += name;
    }
    const auto output_start = source.find("struct SPIRV_Cross_Output");
    const auto output_end = source.find("};", output_start);
    if (output_start == std::string::npos || output_end == std::string::npos)
        throw std::runtime_error("Missing blend output remap interface");
    const std::regex members{R"(((?:float|uint|int)[1-4]?)\s+(\w+)\s*:\s*(\w+)\s*;)"};
    const auto output = source.substr(output_start, output_end - output_start);
    std::string declaration = "\nstruct ShadBlendOutput {\n", copies;
    bool copied_primary_output{};
    for (std::sregex_iterator field(output.begin(), output.end(), members), end; field != end;
         ++field) {
        const auto semantic = (*field)[3].str();
        const auto name = (*field)[2].str();
        if (semantic.starts_with("SV_Target")) {
            if (semantic != guest_semantic)
                continue;
            const auto expected_type = primary_output.integer
                                           ? primary_output.signed_integer ? "int4" : "uint4"
                                           : "float4";
            if ((*field)[1].str() != expected_type)
                throw std::runtime_error("Blend output remap type does not match DXIL reflection");
            auto member = field->str();
            const auto semantic_offset = member.rfind(guest_semantic);
            if (semantic_offset == std::string::npos)
                throw std::runtime_error("Invalid blend output remap semantic");
            member.replace(semantic_offset, guest_semantic.size(), "SV_Target0");
            declaration += member + "\n";
            copied_primary_output = true;
        } else {
            declaration += field->str() + "\n";
        }
        copies += "value." + name + " = guest." + name + ";\n";
    }
    if (!copied_primary_output)
        throw std::runtime_error("Blend output disappeared from HLSL interface");
    if (secondary_alpha)
        declaration += "float4 shadBlendAlpha : SV_Target1;\n";
    declaration += "};\n";
    const auto renamed = source.find(" main(");
    source.replace(renamed + 1, 4, "shad_blend_guest_main");
    source += declaration;
    if (source.find("[earlydepthstencil]") != std::string::npos)
        source += "\n[earlydepthstencil]\n";
    source += "\nShadBlendOutput main(" + arguments + ") {\n";
    source += "SPIRV_Cross_Output guest = shad_blend_guest_main(" + forwarded + ");\n";
    source += "ShadBlendOutput value;\n" + copies;
    if (secondary_alpha)
        source += fmt::format("value.shadBlendAlpha = asfloat({}u).xxxx;\n",
                              std::bit_cast<u32>(*secondary_alpha));
    source += "return value; }\n";
    std::vector<u32> key{UINT32_MAX - 6, u32(shader_model)};
    for (const unsigned char character : source)
        key.push_back(character);
    for (const auto& binding : fragment.bindings)
        key.insert(key.end(), {u32(binding.kind), u32(binding.type), binding.binding, binding.space,
                               binding.count});
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    auto result = std::make_shared<ShaderBinary>(fragment);
    result->hlsl = std::move(source);
    CompileHlsl(*result, Shader::SwStage::Fragment);
    Remember(std::move(key), result);
    return result;
}
std::shared_ptr<const ShaderBinary> ShaderCache::CompileFaceFragment(const ShaderBinary& fragment,
                                                                     bool front) {
    auto source = fragment.hlsl;
    const auto field = SemanticMember(source, "SPIRV_Cross_Input", "SV_IsFrontFace");
    const std::regex signature{R"(\bmain\s*\(\s*SPIRV_Cross_Input\s+(\w+))"};
    std::smatch match;
    if (field.empty() || !std::regex_search(source, match, signature))
        throw std::runtime_error("Missing fragment front-face interface");
    const auto body = source.find('{', size_t(match.position() + match.length()));
    if (body == std::string::npos)
        throw std::runtime_error("Missing fragment entry body");
    source.insert(body + 1,
                  "\n" + match[1].str() + "." + field + " = " + (front ? "true" : "false") + ";\n");
    std::vector<u32> key{UINT32_MAX - 8, u32(shader_model), u32(fragment.bindings.size())};
    for (const auto& binding : fragment.bindings)
        key.insert(key.end(), {u32(binding.kind), u32(binding.type), binding.binding, binding.space,
                               binding.count});
    for (const unsigned char character : source)
        key.push_back(character);
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    auto result = std::make_shared<ShaderBinary>(fragment);
    result->hlsl = std::move(source);
    CompileHlsl(*result, Shader::SwStage::Fragment);
    Remember(std::move(key), result);
    return result;
}
std::shared_ptr<const ShaderBinary>
ShaderCache::CompilePointFill(const ShaderBinary& vertex, bool keep_front, bool front_ccw,
                              bool cull, const Shader::HwFragmentRuntimeInfo* fragment, bool masks,
                              bool replay, bool native_primitive, const ShaderBinary* remapped) {
    if ((replay && native_primitive) || (remapped && !native_primitive))
        throw std::runtime_error("Point fill has competing input signatures");
    const auto point_interface = native_primitive ? OutputInterface(vertex) : vertex.hlsl;
    const auto first = point_interface.find("struct SPIRV_Cross_Output");
    const auto last = point_interface.find("};", first);
    if (first == std::string::npos || last == std::string::npos || last - first > 16384)
        throw std::runtime_error("Invalid point fill vertex interface");
    const auto position = SemanticMember(point_interface, "SPIRV_Cross_Output", "SV_Position");
    if (position.empty())
        throw std::runtime_error("Point fill requires a position export");
    auto result = std::make_shared<ShaderBinary>();
    result->hlsl = (replay ? "#define SHAD_GEOMETRY_REPLAY_INPUT 1\n" : "") +
                   point_interface.substr(first, last + 2 - first);
    if (native_primitive) {
        if (!SemanticMember(point_interface, "SPIRV_Cross_Output", "SV_PrimitiveID").empty())
            throw std::runtime_error("Point fill requires native triangle primitive numbering");
        auto input = OutputInterface(remapped ? *remapped : vertex);
        constexpr std::string_view name = "SPIRV_Cross_Output";
        input.replace(input.find(name), name.size(), "PointFillInput");
        AddSemanticMember(result->hlsl, name, "uint shadPointPrimitive : SV_PrimitiveID;");
        result->hlsl += "\n" + input;
    }
    if (masks)
        result->hlsl +=
            "cbuffer FaceMask : register(b0,space100) { uint face_batch; uint polygon_mask; };\n";
    result->hlsl += "\n[maxvertexcount(3)]\nvoid main(triangle ";
    result->hlsl += native_primitive ? "PointFillInput routed[3], uint primitive : SV_PrimitiveID, "
                                     : "SPIRV_Cross_Output input[3], ";
    result->hlsl += "inout PointStream<SPIRV_Cross_Output> stream) {\n";
    if (native_primitive) {
        const auto fields = StageOutputs(vertex);
        const auto mapping =
            remapped ? LinkRasterIndexOutputs(fields, *remapped) : std::vector<u32>{};
        result->hlsl += "SPIRV_Cross_Output input[3]; for (uint i = 0; i < 3; ++i) {\n";
        for (u32 field = 0; field < fields.size(); ++field)
            result->hlsl += "input[i].p" + std::to_string(field) + " = routed[i].p" +
                            std::to_string(remapped ? mapping[field] : field) + ";\n";
        result->hlsl += "input[i].shadPointPrimitive = primitive; }\n";
    }
    for (u32 i = 0; i < 3; ++i)
        result->hlsl += "float4 h" + std::to_string(i) + " = input[" + std::to_string(i) + "]." +
                        position + ";\n";
    result->hlsl += "float det = h0.x * (h1.y * h2.w - h1.w * h2.y) - h0.y * (h1.x * h2.w - h1.w * "
                    "h2.x) + h0.w * (h1.x * h2.y - h1.y * h2.x);\n";
    result->hlsl +=
        std::string("bool frontfacing = ") + (front_ccw ? "det > 0.0" : "det < 0.0") + ";\n";
    if (cull)
        result->hlsl +=
            std::string("if (!(") + (keep_front ? "frontfacing" : "!frontfacing") + ")) return;\n";
    for (u32 i = 0; i < 3; ++i) {
        if (masks)
            result->hlsl += "if ((polygon_mask & " + std::to_string(1u << (i + 3)) + ") != 0) ";
        result->hlsl += "{ SPIRV_Cross_Output value = input[" + std::to_string(i) + "];\n";
        if (fragment)
            for (u32 input = 0; input < fragment->num_inputs; ++input) {
                const auto& item = fragment->inputs[input];
                if (!item.is_flat)
                    continue;
                const auto field = SemanticMember(point_interface, "SPIRV_Cross_Output",
                                                  "TEXCOORD" + std::to_string(item.param_index));
                if (!field.empty())
                    result->hlsl += "value." + field + " = input[0]." + field + ";\n";
            }
        // Every point belongs to the original triangle, not to a separately
        // submitted vertex. Keep the leading vertex's raster routing.
        for (const auto* semantic : {"SV_ViewportArrayIndex", "SV_RenderTargetArrayIndex"}) {
            const auto field = SemanticMember(point_interface, "SPIRV_Cross_Output", semantic);
            if (!field.empty())
                result->hlsl += "value." + field + " = input[0]." + field + ";\n";
        }
        result->hlsl += "stream.Append(value); }\n";
    }
    result->hlsl += "}\n";
    std::vector<u32> key{UINT32_MAX - 1};
    for (const unsigned char character : result->hlsl)
        key.push_back(character);
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    CompileHlsl(*result, Shader::SwStage::Geometry);
    const auto bytes = key.size() * sizeof(u32) + result->hlsl.size() + result->dxil.size();
    while (!cache.empty() && (cache.size() >= 512 || cache_bytes + bytes > 64 * 1024 * 1024)) {
        const auto& oldest = *cache.begin();
        cache_bytes -= oldest.first.size() * sizeof(u32) + oldest.second->dxil.size() +
                       oldest.second->hlsl.size();
        cache.erase(cache.begin());
    }
    cache_bytes += bytes;
    cache.emplace(std::move(key), result);
    return result;
}
std::shared_ptr<const ShaderBinary>
ShaderCache::CompilePointExpand(const ShaderBinary& source,
                                const std::array<f32, 32>& viewport_dims, bool depth_clip,
                                bool replay, const ShaderBinary* remapped) {
    if (replay && remapped)
        throw std::runtime_error("Point expansion has two competing input signatures");
    const auto outputs = StageOutputs(source);
    const auto mapping = remapped ? LinkRasterIndexOutputs(outputs, *remapped) : std::vector<u32>{};
    auto input = remapped ? OutputInterface(*remapped)
                 : replay ? GeometryReplayInterface(source)
                          : OutputInterface(source);
    auto output = OutputInterface(source);
    const auto input_position = SemanticMember(input, "SPIRV_Cross_Output", "SV_Position");
    const auto output_position = SemanticMember(output, "SPIRV_Cross_Output", "SV_Position");
    if (input_position.empty() || output_position.empty())
        throw std::runtime_error("Point expansion requires a position export");
    const auto size = SemanticMember(input, "SPIRV_Cross_Output", "PSIZE0");
    const auto viewport =
        SemanticMember(input, "SPIRV_Cross_Output",
                       (remapped || replay) ? "SHAD_VIEWPORT_INDEX" : "SV_ViewportArrayIndex");
    const auto primitive_id = SemanticMember(output, "SPIRV_Cross_Output", "SV_PrimitiveID");
    if (primitive_id.empty())
        output.insert(output.rfind("};"), "uint shadPointPrimitive : SV_PrimitiveID;\n");
    input.replace(input.find("SPIRV_Cross_Output"), 18, "ShadPointInput");
    std::string hlsl = input + output;
    hlsl += "[maxvertexcount(4)] void main(point ShadPointInput input[1], uint primitive : "
            "SV_PrimitiveID, inout TriangleStream<SPIRV_Cross_Output> stream) {\n";
    hlsl += "float4 center = input[0]." + input_position +
            ";\n"
            "if (!all(isfinite(center)) || !(center.w > 0) || any(abs(center.xy) > center.ww)) "
            "return;\n";
    if (depth_clip)
        hlsl += "if (center.z < 0 || center.z > center.w) return;\n";
    hlsl += "float size = " + (size.empty() ? std::string("1.0") : "input[0]." + size) +
            ";\n"
            "if (!(size > 0) || !isfinite(size)) return;\n";
    hlsl += "float dims[32] = {";
    for (u32 i = 0; i < viewport_dims.size(); ++i) {
        if (!std::isfinite(viewport_dims[i]) || viewport_dims[i] < 0)
            throw std::runtime_error("Invalid point expansion viewport extent");
        hlsl += (i ? "," : "") + fmt::format("{:.9e}", viewport_dims[i]);
    }
    hlsl += "};\nuint viewport = " +
            (viewport.empty() ? std::string("0") : "uint(input[0]." + viewport + ")") +
            ";\n"
            "if (viewport >= 16) return; float2 extent = float2(dims[viewport*2], "
            "dims[viewport*2+1]);\n"
            "if (any(extent <= 0)) return;\n"
            "float2 offset = size * center.w / extent;\n"
            "float2 corners[4] = {float2(-1,-1),float2(-1,1),float2(1,-1),float2(1,1)};\n"
            "for (uint corner = 0; corner < 4; ++corner) {\n"
            "SPIRV_Cross_Output value;\n";
    for (u32 i = 0; i < outputs.size(); ++i)
        hlsl += "value.p" + std::to_string(i) + " = input[0].p" +
                std::to_string(remapped ? mapping[i] : i) + ";\n";
    if (primitive_id.empty())
        hlsl += "value.shadPointPrimitive = primitive;\n";
    hlsl += "value." + output_position +
            ".xy += corners[corner] * offset;\n"
            "stream.Append(value);\n}\nstream.RestartStrip();\n}\n";
    return CompileHelperHlsl(hlsl, Shader::SwStage::Geometry);
}
std::shared_ptr<const ShaderBinary> ShaderCache::CompileLineExpand(
    const ShaderBinary& vertex, const Shader::HwFragmentRuntimeInfo& fragment, bool keep_front,
    bool front_ccw, D3D12_PRIMITIVE_TOPOLOGY_TYPE topology_type, bool adjacency, float width_px,
    u16 pattern, u16 repeat, bool pattern_msb_first, float pattern_scale,
    const std::array<f32, 32>& viewport_dims, bool cull, bool batches, bool masks, u32 linear_mask,
    u32 flat_mask, bool depth_clip, bool replay, const ShaderBinary* remapped) {
    if (replay && remapped)
        throw std::runtime_error("Line expansion has two competing input signatures");
    const auto output_interface = remapped ? OutputInterface(vertex) : vertex.hlsl;
    const auto first = output_interface.find("struct SPIRV_Cross_Output");
    const auto last = output_interface.find("};", first);
    if (first == std::string::npos || last == std::string::npos || last - first > 16384)
        throw std::runtime_error("Invalid line expansion vertex interface");
    const auto position = SemanticMember(output_interface, "SPIRV_Cross_Output", "SV_Position");
    if (position.empty())
        throw std::runtime_error("Line expansion requires a position export");
    const auto viewport_index =
        SemanticMember(output_interface, "SPIRV_Cross_Output", "SV_ViewportArrayIndex");
    const bool stipple = pattern_scale > 0.f && pattern != u16(0xFFFF);
    const bool wire = topology_type == D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    if (topology_type != D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE && !wire)
        throw std::runtime_error("Unsupported topology for line expansion");
    auto result = std::make_shared<ShaderBinary>();
    result->hlsl = (replay ? "#define SHAD_GEOMETRY_REPLAY_INPUT 1\n" : "") +
                   output_interface.substr(first, last + 2 - first);
    const auto fields = StageOutputs(vertex);
    if (remapped) {
        if (!SemanticMember(output_interface, "SPIRV_Cross_Output", "SV_PrimitiveID").empty())
            throw std::runtime_error("Raster index routing requires a native primitive ID");
        const auto mapping = LinkRasterIndexOutputs(fields, *remapped);
        result->hlsl.insert(result->hlsl.rfind("};"), "uint shadLinePrimitive : SV_PrimitiveID;\n");
        auto input = OutputInterface(*remapped);
        constexpr std::string_view structure = "SPIRV_Cross_Output";
        input.replace(input.find(structure), structure.size(), "LineRasterInput");
        result->hlsl +=
            "\n" + input +
            "SPIRV_Cross_Output UnpackLineInput(LineRasterInput input, uint primitive) {"
            " SPIRV_Cross_Output value;\n";
        for (u32 i = 0; i < fields.size(); ++i)
            result->hlsl +=
                "value.p" + std::to_string(i) + " = input.p" + std::to_string(mapping[i]) + ";\n";
        result->hlsl += "value.shadLinePrimitive = primitive; return value; }\n";
    }
    std::string input_type;
    u32 input_count{}, pair_count{};
    std::array<u32, 3> bases{};
    if (!wire && !adjacency) {
        input_type = "line";
        input_count = 2;
        pair_count = 1;
        bases = {0u, 1u, 0u};
    } else if (!wire) {
        input_type = "lineadj";
        input_count = 4;
        pair_count = 1;
        bases = {1u, 2u, 0u};
    } else if (!adjacency) {
        input_type = "triangle";
        input_count = 3;
        pair_count = 3;
        bases = {0u, 1u, 2u};
    } else {
        input_type = "triangleadj";
        input_count = 6;
        pair_count = 3;
        bases = {0u, 2u, 4u};
    }
    u32 components = remapped ? 1 : 0;
    for (const auto& output : fields)
        components += output.components;
    const u32 windows_per_instance =
        stipple ? std::max(1u, std::min(128u, 1024u / (4 * components))) : 1u;
    const u32 instance_groups = 32 / pair_count;
    if (batches)
        result->hlsl +=
            std::string("cbuffer LineBatch : register(b0,space100) { uint line_batch; ") +
            (masks ? "uint polygon_mask; " : "") + "};\n";
    result->hlsl += "\n[maxvertexcount(" + std::to_string(4u * windows_per_instance) +
                    ")]\n[instance(" + std::to_string(stipple ? 32u : pair_count) +
                    ")]\nvoid main(" + input_type +
                    (remapped ? " LineRasterInput routed[" : " SPIRV_Cross_Output input[") +
                    std::to_string(input_count) + "], uint inst : SV_GSInstanceID, " +
                    (remapped ? "uint primitive : SV_PrimitiveID, " : "") +
                    "inout TriangleStream<SPIRV_Cross_Output> stream) {\n";
    if (remapped) {
        const auto count = std::to_string(input_count);
        result->hlsl += "SPIRV_Cross_Output input[" + count + "]; for (uint i=0;i<" + count +
                        ";++i) input[i] = UnpackLineInput(routed[i], primitive);\n";
    }
    const auto provoking_field = [&](std::string_view member) {
        return "input[" + std::to_string(bases[0]) + "]." + std::string(member);
    };
    if (wire) {
        const auto at = [&](u32 offset) {
            return "input[" + std::to_string(bases[offset]) + "]." + position;
        };
        result->hlsl += "float4 h0 = " + at(0) + "; float4 h1 = " + at(1) +
                        "; float4 h2 = " + at(2) +
                        ";\nfloat det = h0.x * (h1.y * h2.w - h1.w * "
                        "h2.y) - h0.y * (h1.x * h2.w - h1.w * h2.x) + h0.w * (h1.x * h2.y - h1.y * "
                        "h2.x);\n";
        if (cull)
            result->hlsl += std::string("bool frontfacing = ") +
                            (front_ccw ? "det > 0.0" : "det < 0.0") + ";\nif (!(" +
                            (keep_front ? "frontfacing" : "!frontfacing") + ")) return;\n";
    }
    result->hlsl += "if (inst >= " + std::to_string(instance_groups * pair_count) +
                    ") return;\nSPIRV_Cross_Output vset[2];\nfor (uint seg = 0; seg < " +
                    std::to_string(pair_count) + "; ++seg) {\nif (seg != inst % " +
                    std::to_string(pair_count) + ") continue;\n";
    if (masks)
        result->hlsl += "if ((polygon_mask & (1u << seg)) == 0) continue;\n";
    result->hlsl += "if (seg == 0) { vset[0] = input[" + std::to_string(bases[0]) +
                    "]; vset[1] = input[" + std::to_string(bases[1]) + "]; }\n";
    if (pair_count == 3) {
        result->hlsl += "else if (seg == 1) { vset[0] = input[" + std::to_string(bases[1]) +
                        "]; vset[1] = input[" + std::to_string(bases[2]) + "]; }\n";
        result->hlsl += "else { vset[0] = input[" + std::to_string(bases[2]) +
                        "]; vset[1] = input[" + std::to_string(bases[0]) + "]; }\n";
    }
    result->hlsl += "float4 ha = vset[0]." + position + "; float4 hb = vset[1]." + position + ";\n";
    result->hlsl += R"(
float4 original_a = ha, original_b = hb;
float clip_lo = 0.0, clip_hi = 1.0;
float aplanes[6] = {ha.w+ha.x,ha.w-ha.x,ha.w+ha.y,ha.w-ha.y,ha.z,ha.w-ha.z};
float bplanes[6] = {hb.w+hb.x,hb.w-hb.x,hb.w+hb.y,hb.w-hb.y,hb.z,hb.w-hb.z};
bool outside = false;
)";
    result->hlsl +=
        "for(uint plane=0;plane<" + std::to_string(depth_clip ? 6 : 4) +
        ";++plane) { float a=aplanes[plane], b=bplanes[plane]; if(a<0 && b<0) outside=true; else "
        "if(a<0) clip_lo=max(clip_lo,a/(a-b)); else if(b<0) clip_hi=min(clip_hi,a/(a-b)); }\n";
    result->hlsl += R"(
if(outside || clip_lo>clip_hi) continue;
ha = clip_lo == 0 ? original_a : lerp(original_a,original_b,clip_lo);
hb = clip_hi == 1 ? original_b : lerp(original_a,original_b,clip_hi);
if (!(ha.w > 0.0 && hb.w > 0.0)) continue;
float inv_w0 = 1.0 / ha.w, inv_w1 = 1.0 / hb.w;
float3 ndc0 = ha.xyz * inv_w0, ndc1 = hb.xyz * inv_w1;
)";
    std::string vp_table;
    for (u32 k = 0; k < 32; ++k) {
        if (k) {
            vp_table += ", ";
        }
        vp_table += std::to_string(viewport_dims[k]);
    }
    result->hlsl += "float vp_dim[32] = {" + vp_table + "};\n";
    if (viewport_index.empty()) {
        result->hlsl += "uint vp_idx = 0;\n";
    } else {
        result->hlsl += "uint vp_idx = uint(" + provoking_field(viewport_index) + ");\n";
    }
    result->hlsl += "if(vp_idx>=16) continue; float2 vp = float2(vp_dim[vp_idx * 2], vp_dim[vp_idx "
                    "* 2 + 1]); if(!(vp.x>0 && vp.y>0)) continue;\n";
    result->hlsl += "float2 dp = (ndc1.xy - ndc0.xy) * 0.5 * vp;\nfloat seg_len = length(dp);\n"
                    "if (!(seg_len > 0.0001)) continue;\n"
                    "float2 dir = dp / seg_len;\nfloat2 perp = float2(dir.y, -dir.x);\n"
                    "float2 off = perp / (0.5 * vp) * " +
                    std::to_string(width_px * 0.5f) + ";\n";
    std::string emit_body =
        "SPIRV_Cross_Output dash[4];\nfor (uint corner = 0; corner < 4; ++corner) {\n"
        "float tsel = (corner == 0 || corner == 1) ? t0 : t1;\n"
        "float2 pdir = (corner == 0 || corner == 3) ? off : -off;\n"
        "float2 pos_ndc = ndc0.xy + tsel * (ndc1.xy - ndc0.xy);\n"
        "float w = tsel==0 ? ha.w : tsel==1 ? hb.w : 1.0 / (inv_w0 + tsel * (inv_w1 - inv_w0));\n"
        "dash[corner]." +
        position +
        " = tsel==0 ? ha : tsel==1 ? hb : float4(pos_ndc * w, lerp(ndc0.z,ndc1.z,tsel) * w,w);\n"
        "dash[corner]." +
        position + ".xy += pdir * w;\n";
    if (remapped)
        emit_body += "dash[corner].shadLinePrimitive = primitive;\n";
    const auto body = output_interface.find('{', first);
    std::istringstream members(output_interface.substr(body + 1, last - body - 1));
    for (std::string member; std::getline(members, member, ';');) {
        std::istringstream declaration(member);
        std::string type, name, colon, semantic;
        if (!(declaration >> type))
            continue;
        if (!(declaration >> name >> colon >> semantic) || colon != ":" ||
            name.find('[') != std::string::npos)
            throw std::runtime_error("Unsupported line expansion stage interface member");
        bool flat{}, linear{};
        for (u32 i = 0; i < fragment.num_inputs; ++i) {
            const auto& input = fragment.inputs[i];
            if (semantic == "TEXCOORD" + std::to_string(input.param_index) &&
                input.param_index < 32) {
                flat |= input.is_flat || (flat_mask & (1u << input.param_index));
                linear |= (linear_mask & (1u << input.param_index)) != 0;
            }
        }
        if (semantic == "SV_Position") {
            continue;
        }
        if (IsRasterIndex(semantic) || flat ||
            (type != "float" && type != "float2" && type != "float3" && type != "float4")) {
            const auto value =
                wire || IsRasterIndex(semantic) ? provoking_field(name) : "vset[0]." + name;
            emit_body += "dash[corner]." + name + " = " + value + ";\n";
        } else {
            const auto a = "vset[0]." + name;
            const auto b = "vset[1]." + name;
            const auto left = "(clip_lo==0 ? " + a + " : lerp(" + a + "," + b + "," +
                              (linear ? "clip_lo*original_b.w*inv_w0" : "clip_lo") + "))";
            const auto right = "(clip_hi==1 ? " + b + " : lerp(" + a + "," + b + "," +
                               (linear ? "clip_hi*original_b.w*inv_w1" : "clip_hi") + "))";
            emit_body += "dash[corner]." + name + " = tsel==0 ? " + left + " : tsel==1 ? " + right +
                         " : " +
                         (linear ? "lerp(" + left + "," + right + ",tsel)"
                                 : "lerp(" + left + "*inv_w0," + right + "*inv_w1,tsel)*w") +
                         ";\n";
        }
    }
    emit_body += "}\n";
    // The default dash strip is clockwise in clip XY. Swap each endpoint pair
    // when the source triangle is counter-clockwise so fragment facing agrees.
    if (wire)
        emit_body += "if (det > 0.0) { stream.Append(dash[1]); stream.Append(dash[0]); "
                     "stream.Append(dash[2]); stream.Append(dash[3]); } else ";
    emit_body += "{ stream.Append(dash[0]); stream.Append(dash[1]); stream.Append(dash[3]); "
                 "stream.Append(dash[2]); } stream.RestartStrip();\n";
    if (stipple) {
        result->hlsl +=
            "const float bit_len = " +
            fmt::format("{:.9e}", double(pattern_scale) * (u32(repeat) + 1)) +
            ";\n"
            "const uint pattern_u = " +
            std::to_string(u32(pattern)) +
            ";\n"

            "float clipped_distance = 0;\n"
            "if(original_a.w>0 && clip_lo>0) clipped_distance = length((ndc0.xy - "
            "original_a.xy/original_a.w)*0.5*vp);\n"
            "float phase = clipped_distance / bit_len; uint phase_bit = "
            "uint(fmod(floor(phase),16.0));\n"
            "float phase_fraction = frac(phase);\n"
            "for (uint bit = (inst / " +
            std::to_string(pair_count) + ") * " + std::to_string(windows_per_instance) +
            "; bit < (inst / " + std::to_string(pair_count) + " + 1) * " +
            std::to_string(windows_per_instance) + "; ++bit) {\n" +
            (batches ? "uint window_bit = bit + line_batch * " +
                           std::to_string(instance_groups * windows_per_instance) + ";\n"
                     : "uint window_bit = bit;\n") +
            "float win_start = (float(window_bit) - phase_fraction) * bit_len;\n"
            "if (win_start >= seg_len) break;\n"
            "uint sel = (phase_bit + window_bit) % 16;\nsel = " +
            std::string(pattern_msb_first ? "15 - sel" : "sel") +
            ";\nif (!((pattern_u >> sel) & 1)) continue;\n"
            "float t0 = max(win_start,0.0) / seg_len;\n"
            "float t1 = min(win_start + bit_len, seg_len) / seg_len;\n" +
            emit_body + "}\n";
    } else {
        result->hlsl += "{ float t0 = 0.0; float t1 = 1.0;\n" + emit_body + "}\n";
    }
    result->hlsl += "}\n}\n";
    std::vector<u32> key{UINT32_MAX - 2};
    for (const unsigned char character : result->hlsl)
        key.push_back(character);
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    CompileHlsl(*result, Shader::SwStage::Geometry);
    const auto bytes = key.size() * sizeof(u32) + result->hlsl.size() + result->dxil.size();
    while (!cache.empty() && (cache.size() >= 512 || cache_bytes + bytes > 64 * 1024 * 1024)) {
        const auto& oldest = *cache.begin();
        cache_bytes -= oldest.first.size() * sizeof(u32) + oldest.second->dxil.size() +
                       oldest.second->hlsl.size();
        cache.erase(cache.begin());
    }
    cache_bytes += bytes;
    cache.emplace(std::move(key), result);
    return result;
}
std::shared_ptr<const ShaderBinary> ShaderCache::CompilePackedColorOutput(
    const ShaderBinary& fragment, const std::array<DXGI_FORMAT, 8>& formats,
    const std::array<u32, 8>& masks, const std::array<LogicOpPackedFormat, 8>& packed_formats) {
    std::vector<u32> key{0x50434f55};
    for (const auto format : formats)
        key.push_back(u32(format));
    for (const auto format : packed_formats)
        key.push_back(u32(format));
    key.insert(key.end(), masks.begin(), masks.end());
    key.push_back(u32(fragment.dxil.size()));
    for (u32 offset = 0; offset < fragment.dxil.size(); offset += 4) {
        u32 word{};
        std::memcpy(&word, fragment.dxil.data() + offset,
                    std::min<size_t>(4, fragment.dxil.size() - offset));
        key.push_back(word);
    }
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    auto result = std::make_shared<ShaderBinary>(fragment);
    std::string helpers = R"(
uint LogicUnsignedFloat(float v, uint mantissa) {
    if (isnan(v)) return (31u << mantissa) | 1u;
    v = clamp(v, 0.0, (2.0 - exp2(-float(mantissa))) * 32768.0);
    uint word = asuint(v);
    if ((word >> 23u) < 113u) return uint(round(v * exp2(14.0 + float(mantissa))));
    uint shift = 23u - mantissa;
    return ((word + ((1u << (shift - 1u)) - 1u) + ((word >> shift) & 1u)) >> shift) - (112u << mantissa);
}
uint LogicA2Snorm(float v, uint bits) {
    if (isnan(v)) return 0u;
    uint maximum = (1u << (bits - 1u)) - 1u;
    precise float scaled = abs(clamp(v, -1.0, 1.0)) * float(maximum);
    precise float magnitude = floor(scaled + 0.5);
    int signed_value = int(magnitude);
    if (v < 0.0) signed_value = -signed_value;
    return asuint(signed_value) & ((1u << bits) - 1u);
}
)";
    const std::regex declaration(
        R"(((?:float|uint|int)[1-4]?)\s+(\w+)\s*:\s*SV_Target([0-7])\s*;)");
    const auto start = result->hlsl.find("struct SPIRV_Cross_Output");
    const auto end = result->hlsl.find("};", start);
    if (start == std::string::npos || end == std::string::npos)
        throw std::runtime_error("Packed color output requires a fragment output structure");
    std::string structure = result->hlsl.substr(start, end + 2 - start);
    const std::string original = structure;
    for (std::sregex_iterator it(original.begin(), original.end(), declaration), last; it != last;
         ++it) {
        const auto& match = *it;
        const u32 slot = u32(match[3].str()[0] - '0');
        if (formats[slot] == DXGI_FORMAT_UNKNOWN)
            continue;
        const auto format = GetLogicOpFormat(formats[slot], packed_formats[slot]);
        const auto name = match[2].str();
        const auto type = match[1].str();
        const u32 count = std::isdigit(type.back()) ? u32(type.back() - '0') : 1;
        const auto base_type = type.substr(0, type.size() - (std::isdigit(type.back()) ? 1 : 0));
        if (packed_formats[slot] == LogicOpPackedFormat::A2B10G10R10Snorm && base_type != "float")
            throw std::runtime_error("A2B10G10R10 SNORM output requires floating-point exports");
        const std::string function = "LogicPack" + std::to_string(slot);
        helpers += "uint4 " + function + "(" + base_type + "4 v) { uint4 r = 0;\n";
        u32 packed_component = 0;
        for (u32 c = 0; c < 4; ++c) {
            const u32 bits = format.bits[c];
            if (!bits || !(masks[slot] & (1u << c)))
                continue;
            const auto component = "v[" + std::to_string(c) + "]";
            std::string value = component;
            if (format.srgb && c < 3)
                value = "(" + component + " <= 0.0031308 ? " + component +
                        " * 12.92 : 1.055 * pow(max(" + component + ", 0.0), 1.0 / 2.4) - 0.055)";
            using Encoding = LogicOpFormat::Encoding;
            if (format.encoding == Encoding::Uint) {
                value = bits == 32
                            ? "uint(" + value + ")"
                            : "min(uint(" + value + "), " + std::to_string((1u << bits) - 1) + "u)";
            } else if (format.encoding == Encoding::Sint) {
                if (bits < 32)
                    value = "clamp(int(" + value + "), -" + std::to_string(1u << (bits - 1)) +
                            ", " + std::to_string((1u << (bits - 1)) - 1) + ")";
                value = "asuint(" + value + ")";
            } else if (format.encoding == Encoding::Float)
                value = bits == 32 ? "asuint(" + value + ")"
                                   : "f32tof16(clamp(" + value + ", -65504.0, 65504.0))";
            else if (format.encoding == Encoding::UnsignedFloat)
                value = "LogicUnsignedFloat(" + value + ", " + std::to_string(bits - 5) + "u)";
            else if (packed_formats[slot] == LogicOpPackedFormat::A2B10G10R10Snorm)
                value = "LogicA2Snorm(" + component + ", " + std::to_string(bits) + "u)";
            else if (format.encoding == Encoding::Snorm) {
                const auto maximum = std::to_string((1u << (bits - 1)) - 1) + ".0";
                value = "(asuint(int(sign(" + value + ") * floor(abs(clamp(" + value +
                        ", -1.0, 1.0)) * " + maximum + " + 0.5))) & " +
                        std::to_string((1u << bits) - 1) + "u)";
            } else
                value = "uint(floor(saturate(" + value + ") * " + std::to_string((1u << bits) - 1) +
                        ".0 + 0.5))";
            helpers += "r[" + std::to_string(packed_component++) + "] = " + value + ";\n";
        }
        helpers += "return r; }\n";
        const auto declaration_at = structure.find(match.str());
        structure.replace(declaration_at, match.length(),
                          "uint4 " + name + " : SV_Target" + std::to_string(slot) + ";");
        const std::regex assignment("(\\b\\w+\\." + name + "\\s*=\\s*)([^;]+);");
        std::string rewritten;
        size_t previous = 0;
        bool assigned = false;
        for (std::sregex_iterator item(result->hlsl.begin(), result->hlsl.end(), assignment),
             finish;
             item != finish; ++item) {
            rewritten += result->hlsl.substr(previous, item->position() - previous);
            std::string expression = (*item)[2].str();
            if (count < 4) {
                expression = base_type + "4(" + expression;
                for (u32 c = count; c < 4; ++c)
                    expression += c == 3 ? ", 1.0" : ", 0.0";
                expression += ")";
            }
            rewritten += (*item)[1].str() + function + "(" + expression + ");";
            previous = item->position() + item->length();
            assigned = true;
        }
        if (!assigned)
            throw std::runtime_error("Missing packed color output assignment");
        rewritten += result->hlsl.substr(previous);
        result->hlsl = std::move(rewritten);
    }
    const auto structure_end = result->hlsl.find("};", start);
    result->hlsl.replace(start, structure_end + 2 - start, structure);
    result->hlsl.insert(0, helpers);
    CompileHlsl(*result, Shader::SwStage::Fragment);
    const auto bytes = key.size() * sizeof(u32) + result->hlsl.size() + result->dxil.size();
    if (bytes > 64 * 1024 * 1024)
        throw std::runtime_error("Packed color output shader exceeds cache budget");
    while (!cache.empty() && (cache.size() >= 512 || cache_bytes + bytes > 64 * 1024 * 1024)) {
        const auto& oldest = *cache.begin();
        cache_bytes -= oldest.first.size() * sizeof(u32) + oldest.second->dxil.size() +
                       oldest.second->hlsl.size();
        cache.erase(cache.begin());
    }
    cache.emplace(std::move(key), result);
    cache_bytes += bytes;
    return result;
}
std::shared_ptr<const ShaderBinary> ShaderCache::CompileRectangle(
    const ShaderBinary& vertex, const Shader::HwFragmentRuntimeInfo& fragment, bool flat_last,
    RectangleMode mode, bool transform_viewport, bool route_raster_indices) {
    const bool points = mode == RectangleMode::Points;
    const bool strip_windows = mode == RectangleMode::QuadStripWindows;
    const bool quad_strip = mode == RectangleMode::QuadStripFill || strip_windows;
    const bool quads = mode == RectangleMode::QuadFill || quad_strip;
    const auto first = vertex.hlsl.find("struct SPIRV_Cross_Output");
    const auto last = vertex.hlsl.find("};", first);
    if (first == std::string::npos || last == std::string::npos || last - first > 16384)
        throw std::runtime_error("Invalid rectangle vertex interface");
    const auto position = SemanticMember(vertex.hlsl, "SPIRV_Cross_Output", "SV_Position");
    if (position.empty())
        throw std::runtime_error("Rectangle expansion requires a position export");
    auto result = std::make_shared<ShaderBinary>();
    result->hlsl = vertex.hlsl.substr(first, last + 2 - first);
    if (quads) {
        auto output = result->hlsl;
        output.replace(output.find("SPIRV_Cross_Output"), 18, "ShadQuadOutput");
        output.insert(output.rfind("};"), "uint shadPrimitiveId : SV_PrimitiveID; ");
        result->hlsl += "\n" + output;
    }
    if (transform_viewport)
        result->hlsl += "\ncbuffer ViewportConfig : register(b0,space102) { float4 ViewportXY[16]; "
                        "uint4 ViewportFlags[4]; };\n";
    const u32 max_vertices = points ? 6 : 4;
    const std::string stream = points ? "PointStream" : "TriangleStream";
    result->hlsl += "\n[maxvertexcount(" + std::to_string(max_vertices) +
                    ")]\n"
                    "void main(" +
                    std::string(quads ? "lineadj" : "triangle") + " SPIRV_Cross_Output input[" +
                    std::string(quads ? "4" : "3") + "], " +
                    (quads ? "uint primitive : SV_PrimitiveID, " : "") + "inout " + stream + "<" +
                    std::string(quads ? "ShadQuadOutput" : "SPIRV_Cross_Output") + "> stream) {\n";
    if (strip_windows) {
        // Native line adjacency slides by one vertex. Keep every second window
        // and reconstruct the original PrimitiveID before emitting triangles.
        result->hlsl += "if ((primitive & 1u) != 0u) return;\nprimitive >>= 1u;\n";
    }
    if (quads) {
        result->hlsl += "SPIRV_Cross_Output v[4]; v[0] = input[1]; v[2] = input[0]; ";
        result->hlsl += quad_strip ? "v[1] = input[3]; v[3] = input[2];\n"
                                   : "v[1] = input[2]; v[3] = input[3];\n";
    } else {
        result->hlsl += "float3 weight; uint corner = 0;\n";
        for (u32 i = 0; i < 3; ++i) {
            const auto a = "input[" + std::to_string(i) + "]." + position;
            const auto b = "input[" + std::to_string((i + 1) % 3) + "]." + position;
            const auto c = "input[" + std::to_string((i + 2) % 3) + "]." + position;
            result->hlsl += "bool edge" + std::to_string(i) + " = (" + a + ".x == " + b + ".x && " +
                            a + ".y == " + c + ".y) || (" + a + ".y == " + b + ".y && " + a +
                            ".x == " + c + ".x);\nweight[" + std::to_string(i) + "] = edge" +
                            std::to_string(i) + " ? -1.0 : 1.0;\n";
        }
        result->hlsl += "corner = edge1 ? 1 : (edge2 ? 2 : 0);\n"
                        "SPIRV_Cross_Output v[4];\n"
                        "v[0] = input[corner]; v[1] = input[(corner+1)%3]; "
                        "v[2] = input[(corner+2)%3]; v[3] = input[0];\n";
    }
    std::string quad_fields, viewport_index;
    const auto body = vertex.hlsl.find('{', first);
    std::istringstream members(vertex.hlsl.substr(body + 1, last - body - 1));
    for (std::string member; std::getline(members, member, ';');) {
        std::istringstream declaration(member);
        std::string type, name, colon, semantic;
        if (!(declaration >> type))
            continue;
        const bool explicit_flat = type == "nointerpolation";
        if (explicit_flat)
            declaration >> type;
        const bool integer = type == "uint" || type == "uint2" || type == "uint3" ||
                             type == "uint4" || type == "int" || type == "int2" || type == "int3" ||
                             type == "int4";
        if (!(declaration >> name >> colon >> semantic) || colon != ":" ||
            ((!quads || route_raster_indices) && name.find('[') != std::string::npos) ||
            (type != "float" && type != "float2" && type != "float3" && type != "float4" &&
             !integer))
            throw std::runtime_error("D3D12 rectangle/quad has an unsupported vertex output");
        const bool raster_index = IsRasterIndex(semantic);
        if (raster_index && (!route_raster_indices || type != "uint"))
            throw std::runtime_error("D3D12 rectangle/quad requires scalar raster-index routing");
        if (semantic == "SV_ViewportArrayIndex")
            viewport_index = name;
        if (integer && !quads && !raster_index && !semantic.starts_with("TEXCOORD"))
            throw std::runtime_error("D3D12 RectList cannot lower this integer system value");
        if (quads) {
            name = name.substr(0, name.find('['));
            quad_fields += "expanded." + name + " = v[i]." + name + ";\n";
        }
        bool flat = integer || explicit_flat;
        for (u32 i = 0; i < fragment.num_inputs; ++i) {
            const auto& input = fragment.inputs[i];
            flat |= input.is_flat && semantic == "TEXCOORD" + std::to_string(input.param_index);
        }
        if (flat) {
            result->hlsl +=
                "for(uint i=0;i<4;++i) v[i]." + name + " = input[" +
                std::string(flat_last && !raster_index ? (quads && !quad_strip ? "3" : "2") : "0") +
                "]." + name + ";\n";
        } else if (!quads) {
            result->hlsl += "v[3]." + name + " = input[0]." + name + " * weight.x + input[1]." +
                            name + " * weight.y + input[2]." + name + " * weight.z;\n";
        }
    }
    if (transform_viewport) {
        const auto value = "v[i]." + position;
        // Raster indices have been copied from input[0] to every corner.
        // Use the same viewport for clip-space adjustment and GS output.
        result->hlsl += "uint viewport = " +
                        (viewport_index.empty() ? std::string("0") : "v[0]." + viewport_index) +
                        "; if(viewport>=16) viewport=0; "
                        "uint flags = ViewportFlags[viewport/4][viewport%4]; "
                        "for(uint i=0;i<4;++i) { ";
        if (!viewport_index.empty())
            result->hlsl += "v[i]." + viewport_index + " = viewport; ";
        result->hlsl += "if ((flags & 4) != 0) { float2 window = " + value +
                        ".xy * ViewportXY[viewport].xy + ViewportXY[viewport].zw; " + value +
                        ".xy = float2(window.x/8192.0-1.0,1.0-window.y/8192.0); } else { "
                        "if((flags&1)!=0) " +
                        value + ".x = -" + value + ".x; if((flags&2)!=0) " + value + ".y = -" +
                        value + ".y; } ";
        // Use the reconstructed homogeneous position, including the fourth
        // corner. The constant is only set when viewport endpoints were swapped.
        result->hlsl += "if((flags&" + std::to_string(RasterizerLogic::InvertViewportDepth) +
                        ")!=0) " + value + ".z = " + value + ".w - " + value + ".z; }\n";
    }
    if (quads) {
        result->hlsl += "for(uint i=0;i<4;++i) { ShadQuadOutput expanded; "
                        "expanded.shadPrimitiveId = primitive;\n" +
                        quad_fields + "stream.Append(expanded); } stream.RestartStrip();\n}\n";
    } else if (points) {
        result->hlsl += "stream.Append(v[0]); stream.Append(v[1]); stream.Append(v[2]); "
                        "stream.Append(v[2]); stream.Append(v[1]); stream.Append(v[3]);\n}\n";
    } else {
        result->hlsl += "for(uint i=0;i<4;++i) stream.Append(v[i]); stream.RestartStrip();\n}\n";
    }
    if (route_raster_indices) {
        RemapGeometryReplayInput(result->hlsl, true);
        if (result->hlsl.find("Capture_Output captured[") == std::string::npos)
            throw std::runtime_error("D3D12 rectangle/quad raster-index input was not remapped");
    }
    std::vector<u32> key{UINT32_MAX};
    for (const unsigned char character : result->hlsl)
        key.push_back(character);
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    CompileHlsl(*result, Shader::SwStage::Geometry);
    const auto bytes = key.size() * sizeof(u32) + result->hlsl.size() + result->dxil.size();
    while (!cache.empty() && (cache.size() >= 512 || cache_bytes + bytes > 64 * 1024 * 1024)) {
        const auto& oldest = *cache.begin();
        cache_bytes -= oldest.first.size() * sizeof(u32) + oldest.second->dxil.size() +
                       oldest.second->hlsl.size();
        cache.erase(cache.begin());
    }
    cache_bytes += bytes;
    cache.emplace(std::move(key), result);
    return result;
}
std::vector<ShaderCache::StageOutput> ShaderCache::StageOutputs(const ShaderBinary& binary) {
    DxcBuffer buffer{binary.dxil.data(), binary.dxil.size(), 0};
    Microsoft::WRL::ComPtr<ID3D12ShaderReflection> reflection;
    winrt::check_hresult(utils->CreateReflection(&buffer, IID_PPV_ARGS(&reflection)));
    D3D12_SHADER_DESC description{};
    winrt::check_hresult(reflection->GetDesc(&description));
    std::vector<StageOutput> outputs;
    for (u32 i = 0; i < description.OutputParameters; ++i) {
        D3D12_SIGNATURE_PARAMETER_DESC parameter{};
        winrt::check_hresult(reflection->GetOutputParameterDesc(i, &parameter));
        std::string semantic = parameter.SemanticName;
        switch (parameter.SystemValueType) {
        case D3D_NAME_POSITION:
            semantic = "SV_Position";
            break;
        case D3D_NAME_CLIP_DISTANCE:
            semantic = "SV_ClipDistance";
            break;
        case D3D_NAME_CULL_DISTANCE:
            semantic = "SV_CullDistance";
            break;
        case D3D_NAME_RENDER_TARGET_ARRAY_INDEX:
            semantic = "SV_RenderTargetArrayIndex";
            break;
        case D3D_NAME_VIEWPORT_ARRAY_INDEX:
            semantic = "SV_ViewportArrayIndex";
            break;
        case D3D_NAME_PRIMITIVE_ID:
            semantic = "SV_PrimitiveID";
            break;
        default:
            break;
        }
        outputs.push_back({semantic, parameter.SemanticIndex,
                           u32(std::popcount(u32(parameter.Mask))), static_cast<u8>(parameter.Mask),
                           parameter.ComponentType != D3D_REGISTER_COMPONENT_FLOAT32,
                           parameter.ComponentType == D3D_REGISTER_COMPONENT_SINT32});
    }
    return outputs;
}
std::string ShaderCache::OutputInterface(const ShaderBinary& binary) {
    std::string result = "struct SPIRV_Cross_Output {\n";
    const auto outputs = StageOutputs(binary);
    for (u32 i = 0; i < outputs.size(); ++i) {
        const auto& output = outputs[i];
        result += std::string(output.integer ? output.signed_integer ? "int" : "uint" : "float");
        if (output.components > 1)
            result += std::to_string(output.components);
        result += " p" + std::to_string(i) + " : " +
                  (output.semantic.starts_with("SV_") && !output.index
                       ? output.semantic
                       : output.semantic + std::to_string(output.index)) +
                  ";\n";
    }
    return result + "};\n";
}
std::string ShaderCache::GeometryReplayInterface(const ShaderBinary& binary) {
    auto result = OutputInterface(binary);
    for (const auto& [semantic, replacement] : GeometryReplaySemantics)
        if (const auto offset = result.find(semantic); offset != std::string::npos)
            result.replace(offset, semantic.size(), replacement);
    return result;
}
std::shared_ptr<const ShaderBinary>
ShaderCache::RemapRasterIndexProducer(const ShaderBinary& source, Shader::SwStage stage) {
    if (stage != Shader::SwStage::Vertex && stage != Shader::SwStage::TessellationEval)
        throw std::runtime_error("Raster index routing requires a vertex or domain shader");
    const auto fields = StageOutputs(source);
    if (std::ranges::none_of(fields,
                             [](const auto& field) { return IsRasterIndex(field.semantic); }))
        return {};

    // Never rewrite patch-constant or control-point inputs on the linked domain shader.
    auto producer = source.hlsl;
    constexpr std::string_view output_struct = "struct SPIRV_Cross_Output";
    const auto output_start = producer.find(output_struct);
    if (output_start == std::string::npos)
        throw std::runtime_error("Raster index routing requires a raster output interface");
    const auto brace = producer.find_first_not_of(" \t\r\n", output_start + output_struct.size());
    if (brace == std::string::npos || producer[brace] != '{')
        throw std::runtime_error("Invalid raster output declaration");
    const auto output_end = producer.find("};", brace);
    if (output_end == std::string::npos)
        throw std::runtime_error("Invalid raster output interface for raster index routing");
    auto declaration = producer.substr(output_start, output_end + 2 - output_start);
    for (const auto& [semantic, replacement] : GeometryReplaySemantics) {
        if (!IsRasterIndex(semantic))
            continue;
        const auto reflected = std::ranges::find_if(
            fields, [&](const auto& field) { return field.semantic == semantic; });
        if (reflected == fields.end())
            continue;
        const auto tag = ": " + std::string(semantic) + ";";
        const auto local = declaration.find(tag);
        if (local == std::string::npos || reflected->index != 0 || !reflected->integer ||
            reflected->components != 1)
            throw std::runtime_error("Invalid raster index output");
        declaration.replace(local + 2, semantic.size(), replacement);
    }
    producer.replace(output_start, output_end + 2 - output_start, declaration);
    return CompileHelperHlsl(producer, stage);
}
std::vector<u32> ShaderCache::LinkRasterIndexOutputs(std::span<const StageOutput> fields,
                                                     const ShaderBinary& remapped) {
    const auto inputs = StageOutputs(remapped);
    if (inputs.size() != fields.size())
        throw std::runtime_error("Raster index routing changed the number of raster outputs");
    std::vector<u32> mapping;
    mapping.reserve(fields.size());
    for (const auto& field : fields) {
        std::string_view semantic = field.semantic;
        for (const auto& [original, replacement] : GeometryReplaySemantics) {
            if (IsRasterIndex(original) && original == semantic)
                semantic = replacement;
        }
        // DXC can change signature ordering when system values become varyings.
        const auto match = std::ranges::find_if(inputs, [&](const auto& in) {
            return in.index == field.index &&
                   std::ranges::equal(in.semantic, semantic, [](unsigned char a, unsigned char b) {
                       return std::tolower(a) == std::tolower(b);
                   });
        });
        if (match == inputs.end() || match->components != field.components ||
            match->integer != field.integer || match->signed_integer != field.signed_integer)
            throw std::runtime_error("Raster index routing changed a raster output type");
        mapping.push_back(static_cast<u32>(match - inputs.begin()));
    }
    return mapping;
}
ShaderCache::RasterIndexShaders
ShaderCache::CompileRasterIndexRouting(const ShaderBinary& source, Shader::SwStage stage,
                                       AmdGpu::GsOutputPrimitiveType primitive, bool adjacency) {
    const auto remapped = RemapRasterIndexProducer(source, stage);
    if (!remapped)
        return {};
    const auto fields = StageOutputs(source);
    const auto mapping = LinkRasterIndexOutputs(fields, *remapped);
    auto output = OutputInterface(source);
    constexpr std::string_view interface_name = "SPIRV_Cross_Output";
    output.replace(output.find(interface_name), interface_name.size(), "Raster_Output");
    if (!SemanticMember(output, "Raster_Output", "SV_PrimitiveID").empty())
        throw std::runtime_error("Raster index routing requires native primitive numbering");
    output.insert(output.find("};"), "uint shadPrimitive : SV_PrimitiveID;\n");

    const u32 count = primitive == AmdGpu::GsOutputPrimitiveType::PointList       ? 1
                      : primitive == AmdGpu::GsOutputPrimitiveType::LineStrip     ? 2
                      : primitive == AmdGpu::GsOutputPrimitiveType::TriangleStrip ? 3
                                                                                  : 0;
    if (!count || (adjacency && (count == 1 || stage != Shader::SwStage::Vertex)))
        throw std::runtime_error("Invalid input topology for raster index routing");
    const auto input = OutputInterface(*remapped);
    const std::string vertices = std::to_string(count);
    const char* topology = count == 1   ? "point"
                           : count == 2 ? (adjacency ? "lineadj" : "line")
                                        : (adjacency ? "triangleadj" : "triangle");
    // The IA supplies the primitive in winding order starting with its leading
    // vertex, including odd triangles and native restart. Do not compute strip
    // parity from PrimitiveID: it counts across cuts. Ignore adjacent vertices.
    const u32 input_count = adjacency ? count * 2 : count;
    const char* leading = adjacency && count == 2 ? "1" : "0";
    const char* vertex_index = !adjacency ? "i" : count == 2 ? "i+1" : "2*i";
    std::string hlsl = input + output + "[maxvertexcount(" + vertices + ")] void main(" + topology +
                       " SPIRV_Cross_Output input[" + std::to_string(input_count) +
                       "], uint primitive : SV_PrimitiveID, inout " +
                       (count == 1   ? "PointStream"
                        : count == 2 ? "LineStream"
                                     : "TriangleStream") +
                       "<Raster_Output> stream) { for (uint i=0;i<" + vertices +
                       ";++i) { Raster_Output value;\n";
    for (u32 i = 0; i < fields.size(); ++i)
        hlsl += "value.p" + std::to_string(i) + " = input[" +
                (IsRasterIndex(fields[i].semantic) ? leading : vertex_index) + "].p" +
                std::to_string(mapping[i]) + ";\n";
    hlsl += "value.shadPrimitive = primitive; stream.Append(value); } }\n";
    // With tessellation this is the patch ID; otherwise it is the IA's primitive ID.
    return {remapped, CompileHelperHlsl(hlsl, Shader::SwStage::Geometry)};
}
std::shared_ptr<const ShaderBinary>
ShaderCache::CompilePrimitiveCapture(const ShaderBinary& source,
                                     AmdGpu::GsOutputPrimitiveType primitive) {
    const u32 vertices = primitive == AmdGpu::GsOutputPrimitiveType::PointList       ? 1
                         : primitive == AmdGpu::GsOutputPrimitiveType::LineStrip     ? 2
                         : primitive == AmdGpu::GsOutputPrimitiveType::TriangleStrip ? 3
                                                                                     : 0;
    if (!vertices)
        throw std::runtime_error("Invalid primitive capture topology");
    const auto input = OutputInterface(source);
    if (!SemanticMember(input, "SPIRV_Cross_Output", "SV_PrimitiveID").empty())
        throw std::runtime_error("Primitive capture requires a producer without PrimitiveID");
    auto output = input;
    output.replace(output.find("SPIRV_Cross_Output"), 18, "Capture_Output");
    output.insert(output.find("};"), "uint capture_primitive : SV_PrimitiveID;\n");
    std::string hlsl = input + output + "[maxvertexcount(" + std::to_string(vertices) +
                       ")] void main(" +
                       (vertices == 1   ? "point"
                        : vertices == 2 ? "line"
                                        : "triangle") +
                       " SPIRV_Cross_Output input[" + std::to_string(vertices) +
                       "], uint primitive : SV_PrimitiveID, inout " +
                       (vertices == 1   ? "PointStream"
                        : vertices == 2 ? "LineStream"
                                        : "TriangleStream") +
                       "<Capture_Output> stream) { for (uint i=0;i<" + std::to_string(vertices) +
                       ";++i) { Capture_Output value;\n";
    const auto fields = StageOutputs(source);
    for (u32 field = 0; field < fields.size(); ++field)
        hlsl += "value.p" + std::to_string(field) + " = input[i].p" + std::to_string(field) + ";\n";
    hlsl += "value.capture_primitive = primitive; stream.Append(value); } }\n";
    return CompileHelperHlsl(hlsl, Shader::SwStage::Geometry);
}
std::shared_ptr<const ShaderBinary>
ShaderCache::CompileGeometryReplay(const ShaderBinary& source,
                                   AmdGpu::GsOutputPrimitiveType primitive) {
    const u32 vertices = primitive == AmdGpu::GsOutputPrimitiveType::PointList       ? 1
                         : primitive == AmdGpu::GsOutputPrimitiveType::LineStrip     ? 2
                         : primitive == AmdGpu::GsOutputPrimitiveType::TriangleStrip ? 3
                                                                                     : 0;
    if (!vertices)
        throw std::runtime_error("Invalid geometry replay topology");
    std::string hlsl = "#define SHAD_GEOMETRY_REPLAY_INPUT 1\n" + OutputInterface(source) +
                       "[maxvertexcount(" + std::to_string(vertices) + ")] void main(" +
                       (vertices == 1   ? "point"
                        : vertices == 2 ? "line"
                                        : "triangle") +
                       " SPIRV_Cross_Output input[" + std::to_string(vertices) + "], inout " +
                       (vertices == 1   ? "PointStream"
                        : vertices == 2 ? "LineStream"
                                        : "TriangleStream") +
                       "<SPIRV_Cross_Output> stream) {\n";
    for (u32 vertex = 0; vertex < vertices; ++vertex)
        hlsl += "stream.Append(input[" + std::to_string(vertex) + "]);\n";
    return CompileHelperHlsl(hlsl + "}\n", Shader::SwStage::Geometry);
}
std::shared_ptr<const ShaderBinary>
ShaderCache::CompileFragmentInterface(std::shared_ptr<const ShaderBinary> fragment,
                                      const ShaderBinary& producer) {
    const auto& source = fragment->hlsl;
    const auto first = source.find("struct SPIRV_Cross_Input");
    if (first == std::string::npos ||
        SemanticMember(source, "SPIRV_Cross_Input", "SV_PrimitiveID").empty())
        return fragment;
    const auto fields = StageOutputs(producer);
    const auto primitive = std::ranges::find_if(
        fields, [](const auto& field) { return field.semantic == "SV_PrimitiveID"; });
    if (primitive == fields.end())
        return fragment;
    std::string padding;
    for (auto field = fields.begin(); field != primitive; ++field) {
        const auto semantic = field->semantic.starts_with("SV_") && !field->index
                                  ? field->semantic
                                  : field->semantic + std::to_string(field->index);
        if (!SemanticMember(source, "SPIRV_Cross_Input", semantic).empty() ||
            (!field->index &&
             !SemanticMember(source, "SPIRV_Cross_Input", field->semantic).empty()))
            continue;
        padding += std::string(field->integer ? "nointerpolation " : "") +
                   (field->integer ? field->signed_integer ? "int" : "uint" : "float");
        if (field->components > 1)
            padding += std::to_string(field->components);
        auto name = "shadLink" + std::to_string(field - fields.begin());
        while (source.find(name) != std::string::npos)
            name += "_";
        padding += " " + name + " : " + semantic + ";\n";
    }
    if (padding.empty())
        return fragment;
    auto result = std::make_shared<ShaderBinary>(*fragment);
    const auto brace = source.find('{', first);
    const auto semantic = source.find("SV_PrimitiveID", brace);
    const auto previous = source.rfind(';', semantic);
    result->hlsl.insert(previous != std::string::npos && previous > brace ? previous + 1
                                                                          : brace + 1,
                        "\n" + padding);
    std::vector<u32> key{UINT32_MAX - 7, u32(shader_model), u32(result->bindings.size())};
    for (const auto& binding : result->bindings)
        key.insert(key.end(), {u32(binding.kind), u32(binding.type), binding.binding, binding.space,
                               binding.count});
    for (const unsigned char character : result->hlsl)
        key.push_back(character);
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    CompileHlsl(*result, Shader::SwStage::Fragment);
    Remember(std::move(key), result);
    return result;
}
std::shared_ptr<const ShaderBinary> ShaderCache::CompileHelperHlsl(const std::string& hlsl,
                                                                   Shader::SwStage stage) {
    std::vector<u32> key{UINT32_MAX - 5, u32(stage), u32(shader_model)};
    for (const unsigned char character : hlsl)
        key.push_back(character);
    if (const auto found = cache.find(key); found != cache.end())
        return found->second;
    auto result = std::make_shared<ShaderBinary>();
    result->hlsl = hlsl;
    CompileHlsl(*result, stage);
    Remember(std::move(key), result);
    return result;
}
void ShaderCache::CompileHlsl(ShaderBinary& result, Shader::SwStage stage) {
    if (stage == Shader::SwStage::Vertex)
        AlignSemanticRows(result.hlsl, "SPIRV_Cross_Output");
    else if (stage == Shader::SwStage::Fragment)
        AlignSemanticRows(result.hlsl, "SPIRV_Cross_Input", true);
    if (stage == Shader::SwStage::Geometry)
        RemapGeometryReplayInput(result.hlsl);
    std::vector<std::wstring> arguments;
    if (result.hlsl.find("#define SHAD_FP32_DENORM_PRESERVE 1") != std::string::npos)
        arguments = {L"-denorm", L"preserve"};
    else if (result.hlsl.find("#define SHAD_FP32_DENORM_FLUSH 1") != std::string::npos)
        arguments = {L"-denorm", L"ftz"};
    result.dxil = CompileHlslRaw(result.hlsl, Target(stage, shader_model), arguments)->dxil;
}

std::shared_ptr<const ShaderBinary>
ShaderCache::CompileHlslRaw(const std::string& hlsl, std::wstring_view target,
                            std::span<const std::wstring> defines) {
    std::wstring selected_target{target};
    if (selected_target.size() == 6 && selected_target[2] == L'_' && selected_target[3] == L'6' &&
        selected_target[4] == L'_' &&
        selected_target[5] > (shader_model >= D3D_SHADER_MODEL_6_6 ? L'6' : L'4'))
        selected_target[5] = shader_model >= D3D_SHADER_MODEL_6_6 ? L'6' : L'4';
    target = selected_target;
    std::vector<const wchar_t*> arguments{L"-E",
                                          L"main",
                                          L"-T",
                                          target.data(),
                                          L"-HV",
                                          L"2021",
                                          L"-Gis",
                                          L"-O3",
                                          L"-validator-version",
                                          shader_model >= D3D_SHADER_MODEL_6_6 ? L"1.6" : L"1.4"};
    for (const auto& define : defines)
        arguments.push_back(define.c_str());
    std::vector<u8> key{1};
    const auto append = [&](const void* data, size_t size) {
        const u64 length = size;
        const auto* header = reinterpret_cast<const u8*>(&length);
        key.insert(key.end(), header, header + sizeof(length));
        const auto* first = static_cast<const u8*>(data);
        key.insert(key.end(), first, first + size);
    };
    append(hlsl.data(), hlsl.size());
    for (const auto* argument : arguments)
        append(argument, std::wcslen(argument) * sizeof(wchar_t));
    if (auto bytes = persistent.Load(key); !bytes.empty()) {
        if (ValidDxil(bytes)) {
            auto result = std::make_shared<ShaderBinary>();
            result->dxil = std::move(bytes);
            return result;
        }
        persistent.Remove(key);
    }
    const DxcBuffer source{hlsl.data(), hlsl.size(), DXC_CP_UTF8};
    Microsoft::WRL::ComPtr<IDxcResult> compiled;
    ProfileSample(shader_profile, "dxc_compile", 16, [&] {
        winrt::check_hresult(compiler->Compile(&source, arguments.data(),
                                               static_cast<u32>(arguments.size()), nullptr,
                                               IID_PPV_ARGS(&compiled)));
    });
    HRESULT status;
    winrt::check_hresult(compiled->GetStatus(&status));
    if (FAILED(status)) {
        Microsoft::WRL::ComPtr<IDxcBlobUtf8> errors;
        compiled->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errors), nullptr);
        throw std::runtime_error(errors ? errors->GetStringPointer()
                                        : "Compute DXIL compilation failed");
    }
    Microsoft::WRL::ComPtr<IDxcBlob> binary;
    winrt::check_hresult(compiled->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&binary), nullptr));
    auto result = std::make_shared<ShaderBinary>();
    const auto* bytes = static_cast<const u8*>(binary->GetBufferPointer());
    result->dxil.assign(bytes, bytes + binary->GetBufferSize());
    persistent.Store(key, result->dxil);
    return result;
}
} // namespace D3D12
