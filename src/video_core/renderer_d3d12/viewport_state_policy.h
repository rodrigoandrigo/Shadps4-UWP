#pragma once

#include <cmath>

namespace D3D12::ViewportStatePolicy {
[[nodiscard]] constexpr bool HasZeroScale(float xscale, float yscale) noexcept {
    return xscale == 0.0f || yscale == 0.0f;
}

[[nodiscard]] constexpr bool HasUsableViewportScale(bool xscale_finite, bool yscale_finite,
                                                    bool xscale_nonzero,
                                                    bool yscale_nonzero) noexcept {
    return xscale_finite && yscale_finite && xscale_nonzero && yscale_nonzero;
}

[[nodiscard]] constexpr bool ShouldUseDummyPrimaryViewport(bool viewport_index_enabled,
                                                           bool primary_xy_finite) noexcept {
    return viewport_index_enabled && !primary_xy_finite;
}

[[nodiscard]] constexpr bool ShouldUseDummyViewportForUnrepresentableDepthRange(
    bool viewport_index_enabled, bool range_requires_unrestricted_depth) noexcept {
    return viewport_index_enabled && range_requires_unrestricted_depth;
}

[[nodiscard]] constexpr bool ShouldRejectViewportBounds(bool viewport_index_enabled,
                                                        bool viewport_bounds_valid) noexcept {
    return !viewport_index_enabled && !viewport_bounds_valid;
}

template <typename Viewport>
[[nodiscard]] bool FitsD3D12ViewportBounds(const Viewport &viewport, float minimum,
                                           float maximum) noexcept {
    const double left = viewport.TopLeftX;
    const double top = viewport.TopLeftY;
    const double width = viewport.Width;
    const double height = viewport.Height;
    return std::isfinite(left) && std::isfinite(top) && std::isfinite(width) &&
           std::isfinite(height) && width >= 0.0 && height >= 0.0 && left >= minimum &&
           top >= minimum && left <= maximum && top <= maximum && left + width <= maximum &&
           top + height <= maximum;
}

template <typename Viewport>
[[nodiscard]] constexpr Viewport MakeDummyViewport(float min_depth, float max_depth) noexcept {
    Viewport viewport{};
    viewport.Width = 1.0f;
    viewport.Height = 1.0f;
    viewport.MinDepth = min_depth;
    viewport.MaxDepth = max_depth;
    return viewport;
}
} // namespace D3D12::ViewportStatePolicy
