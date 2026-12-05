#pragma once

#include <d3d12.h>

namespace D3D12 {
inline D3D12_RASTERIZER_DESC NonPolygonRasterizer(D3D12_RASTERIZER_DESC state) {
    state.FillMode = D3D12_FILL_MODE_SOLID;
    state.CullMode = D3D12_CULL_MODE_NONE;
    state.FrontCounterClockwise = FALSE;
    return state;
}
}
