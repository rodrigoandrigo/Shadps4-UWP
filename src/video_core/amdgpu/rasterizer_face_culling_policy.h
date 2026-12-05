#pragma once

#include "video_core/amdgpu/regs_primitive.h"
#include "video_core/amdgpu/regs_vertex.h"

namespace AmdGpu::RasterizerFaceCullingPolicy {
constexpr bool PrimitiveUsesFaceCulling(PrimitiveType type) {
    switch (type) {
    case PrimitiveType::TriangleList:
    case PrimitiveType::TriangleFan:
    case PrimitiveType::TriangleStrip:
    case PrimitiveType::PatchPrimitive:
    case PrimitiveType::AdjTriangleList:
    case PrimitiveType::AdjTriangleStrip:
    case PrimitiveType::QuadList:
    case PrimitiveType::QuadStrip:
    case PrimitiveType::Polygon:
        return true;
    case PrimitiveType::None:
    case PrimitiveType::PointList:
    case PrimitiveType::LineList:
    case PrimitiveType::LineStrip:
    case PrimitiveType::AdjLineList:
    case PrimitiveType::AdjLineStrip:
    case PrimitiveType::RectList:
    case PrimitiveType::LineLoop:
        return false;
    default:
        return true;
    }
}

constexpr bool ShouldCullFaces(PrimitiveType input_type, bool geometry_enabled,
                               GsOutputPrimitiveType geometry_output, bool tessellation_enabled,
                               TessellationTopology tessellation_output) {
    if (geometry_enabled) {
        return geometry_output == GsOutputPrimitiveType::TriangleStrip;
    }
    if (tessellation_enabled) {
        return tessellation_output == TessellationTopology::TriangleCw ||
               tessellation_output == TessellationTopology::TriangleCcw;
    }
    // RectList is a special screen-aligned rectangle primitive, not a culled triangle list.
    return PrimitiveUsesFaceCulling(input_type);
}
} // namespace AmdGpu::RasterizerFaceCullingPolicy
