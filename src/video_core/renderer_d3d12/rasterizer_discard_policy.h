#pragma once

namespace RasterizerDiscardPolicy {

template <typename Rect> constexpr Rect EmptyScissor(Rect rect) noexcept {
    rect.right = rect.left;
    rect.bottom = rect.top;
    return rect;
}

} // namespace RasterizerDiscardPolicy
