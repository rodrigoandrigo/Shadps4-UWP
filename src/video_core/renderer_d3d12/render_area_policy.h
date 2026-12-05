// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace D3D12::RenderAreaPolicy {

struct Extent {
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t layers{};
    bool has_attachments{};

    constexpr void Include(std::uint32_t attachment_width, std::uint32_t attachment_height,
                           std::uint32_t attachment_layers) noexcept {
        if (!has_attachments) {
            width = attachment_width;
            height = attachment_height;
            layers = attachment_layers;
            has_attachments = true;
            return;
        }
        width = std::min(width, attachment_width);
        height = std::min(height, attachment_height);
        layers = std::min(layers, attachment_layers);
    }
};

struct Rect {
    std::int32_t left{};
    std::int32_t top{};
    std::int32_t right{};
    std::int32_t bottom{};

    friend constexpr bool operator==(const Rect &, const Rect &) = default;
};

constexpr std::int32_t Coordinate(std::uint32_t value) noexcept {
    constexpr auto max_coordinate =
        static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
    return static_cast<std::int32_t>(std::min(value, max_coordinate));
}

constexpr Rect FullRect(const Extent &extent) noexcept {
    return {0, 0, Coordinate(extent.width), Coordinate(extent.height)};
}

constexpr Rect ClipToExtent(Rect rect, const Extent &extent) noexcept {
    if (!extent.has_attachments) {
        return rect;
    }
    const auto right_limit = Coordinate(extent.width);
    const auto bottom_limit = Coordinate(extent.height);
    rect.left = std::clamp(rect.left, 0, right_limit);
    rect.right = std::clamp(rect.right, 0, right_limit);
    rect.top = std::clamp(rect.top, 0, bottom_limit);
    rect.bottom = std::clamp(rect.bottom, 0, bottom_limit);
    if (rect.right < rect.left) {
        rect.right = rect.left;
    }
    if (rect.bottom < rect.top) {
        rect.bottom = rect.top;
    }
    return rect;
}

} // namespace D3D12::RenderAreaPolicy
