#pragma once

#include "common/types.h"

#include <algorithm>

namespace D3D12::IndirectBatchPolicy {
constexpr u32 MaxCommands = 4096;

struct Batch {
    u32 first;
    u32 count;
};

constexpr Batch At(u32 total, u32 first) noexcept {
    return {first, first < total ? std::min(total - first, MaxCommands) : 0};
}
} // namespace D3D12::IndirectBatchPolicy
