#pragma once

#include <cstdint>

namespace D3D12::AttachmentFeedback {

constexpr bool IsSafeArrayReadRange(std::uint32_t first_layer, std::uint32_t layer_count,
                                    std::uint32_t snapshot_first_layer,
                                    std::uint32_t snapshot_layer_count, bool attachment_writes,
                                    bool writes_only_single_layer, std::uint32_t written_layer,
                                    std::uint32_t *snapshot_first_array_layer = nullptr) noexcept {
    if (layer_count == 0 || first_layer < snapshot_first_layer)
        return false;
    const std::uint32_t relative_first_layer = first_layer - snapshot_first_layer;
    if (relative_first_layer >= snapshot_layer_count ||
        layer_count > snapshot_layer_count - relative_first_layer)
        return false;
    if (attachment_writes &&
        (!writes_only_single_layer ||
         (written_layer >= first_layer && written_layer - first_layer < layer_count)))
        return false;
    if (snapshot_first_array_layer)
        *snapshot_first_array_layer = relative_first_layer;
    return true;
}

} // namespace D3D12::AttachmentFeedback
