#include "video_core/renderer_d3d12/command_runtime.h"

#include <stdexcept>
#include <winrt/base.h>
#include "video_core/renderer_d3d12/profile.h"

namespace D3D12 {
namespace {
Profile pipeline_profile;
}
Microsoft::WRL::ComPtr<ID3DBlob> CommandRuntime::SerializeRootSignature(
    const D3D12_ROOT_SIGNATURE_DESC& description) {
    const auto serialize = [&] {
        ProfileScope timing{pipeline_profile, "root_signature_serialize", 16};
        Microsoft::WRL::ComPtr<ID3DBlob> blob, errors;
        winrt::check_hresult(D3D12SerializeRootSignature(&description, D3D_ROOT_SIGNATURE_VERSION_1,
                                                         &blob, &errors));
        return blob;
    };
    if (description.NumStaticSamplers || (description.NumParameters && !description.pParameters))
        return serialize();
    std::vector<u32> key{u32(description.Flags), description.NumParameters};
    for (u32 index = 0; index < description.NumParameters; ++index) {
        const auto& parameter = description.pParameters[index];
        key.insert(key.end(), {u32(parameter.ParameterType), u32(parameter.ShaderVisibility)});
        switch (parameter.ParameterType) {
        case D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: {
            const auto& table = parameter.DescriptorTable;
            if (table.NumDescriptorRanges && !table.pDescriptorRanges)
                return serialize();
            key.push_back(table.NumDescriptorRanges);
            for (u32 range_index = 0; range_index < table.NumDescriptorRanges; ++range_index) {
                const auto& range = table.pDescriptorRanges[range_index];
                key.insert(key.end(),
                           {u32(range.RangeType), range.NumDescriptors, range.BaseShaderRegister,
                            range.RegisterSpace, range.OffsetInDescriptorsFromTableStart});
            }
            break;
        }
        case D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS:
            key.insert(key.end(),
                       {parameter.Constants.ShaderRegister, parameter.Constants.RegisterSpace,
                        parameter.Constants.Num32BitValues});
            break;
        case D3D12_ROOT_PARAMETER_TYPE_CBV:
        case D3D12_ROOT_PARAMETER_TYPE_SRV:
        case D3D12_ROOT_PARAMETER_TYPE_UAV:
            key.insert(key.end(),
                       {parameter.Descriptor.ShaderRegister, parameter.Descriptor.RegisterSpace});
            break;
        default:
            return serialize();
        }
    }
    if (const auto found = root_blobs.find(key); found != root_blobs.end()) {
        if (pipeline_profile.enabled)
            pipeline_profile.Record("root_signature_hit", 128, 0);
        return found->second;
    }
    auto blob = serialize();
    if (root_blobs.size() >= 64) {
        root_blobs.clear();
        root_signature_bytes = 0;
    }
    root_signature_bytes += key.capacity() * sizeof(u32) + blob->GetBufferSize() +
                            sizeof(decltype(root_blobs)::value_type) + 4 * sizeof(void*);
    root_blobs.emplace(std::move(key), blob);
    return blob;
}
CommandRuntime::Pipeline& CommandRuntime::GetPipeline(
    std::vector<u8> key, ID3DBlob* blob,
    const std::function<HRESULT(ID3D12RootSignature*, ID3D12PipelineState**,
                                D3D12_CACHED_PIPELINE_STATE)>& create) {
    constexpr size_t limit = 32 * 1024 * 1024;
    if (key.size() > limit)
        throw std::runtime_error("D3D12 pipeline exceeds cache budget");
    if (const auto found = pipelines.find(key); found != pipelines.end()) {
        if (pipeline_profile.enabled)
            pipeline_profile.Record("pipeline_ram_hit", 128, 0);
        return found->second;
    }
    ProfileScope timing{pipeline_profile, "pipeline_miss", 16};
    // Synchronous submissions wait in FinishRecording; async contexts are reused only after their
    // fence completes. PSO creation itself does not require an idle queue.
    while (!pipelines.empty() && (pipelines.size() >= 128 || pipeline_bytes + key.size() > limit)) {
        pipeline_bytes -= pipelines.begin()->first.size();
        pipelines.erase(pipelines.begin());
    }
    Pipeline created;
    winrt::check_hresult(device.Device()->CreateRootSignature(
        0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&created.root)));
    const auto cached = ProfileSample(pipeline_profile, "pipeline_disk_load", 16,
                                      [&] { return persistent_pipelines.Load(key); });
    HRESULT result = create(created.root.Get(), created.state.ReleaseAndGetAddressOf(),
                            {cached.data(), cached.size()});
    const bool reused = SUCCEEDED(result) && !cached.empty();
    if (pipeline_profile.enabled)
        pipeline_profile.Record(reused ? "pipeline_blob_hit" : "pipeline_blob_miss", 16, 0);
    if (FAILED(result) && !cached.empty()) {
        persistent_pipelines.Remove(key);
        created.state.Reset();
        result = create(created.root.Get(), created.state.ReleaseAndGetAddressOf(), {});
    }
    // Preserve the recoverable HRESULT; CheckResult reports failures as runtime_error.
    if (result == E_OUTOFMEMORY)
        winrt::throw_hresult(result);
    device.CheckResult(result, L"Native D3D12 pipeline creation");
    device.CheckResult(device.Device()->GetDeviceRemovedReason(),
                       L"Native D3D12 device after pipeline creation");
    Microsoft::WRL::ComPtr<ID3DBlob> compiled;
    if (persistent_pipelines.Enabled() && !reused &&
        SUCCEEDED(created.state->GetCachedBlob(&compiled)) && compiled)
        persistent_pipelines.Store(key, {static_cast<const u8*>(compiled->GetBufferPointer()),
                                        compiled->GetBufferSize()});
    device.CheckResult(device.Device()->GetDeviceRemovedReason(),
                       L"Native D3D12 device after pipeline cache extraction");
    const size_t bytes = key.size();
    auto found = pipelines.emplace(std::move(key), std::move(created)).first;
    pipeline_bytes += bytes;
    return found->second;
}
} // namespace D3D12
