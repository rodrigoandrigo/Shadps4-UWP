#pragma once
#include <span>
#include <vector>
#include "video_core/texture_cache/image_info.h"
namespace VideoCore {
bool SupportsRgb96Tiling(const ImageInfo& info);
bool SupportsTiledRgb96(const ImageInfo& info);
std::vector<u32> BuildImageAddressTable(const ImageInfo& info);
void ConvertTiling(std::span<const u8> source, std::span<u8> destination, const ImageInfo& info,
                   bool encode);
} // namespace VideoCore
