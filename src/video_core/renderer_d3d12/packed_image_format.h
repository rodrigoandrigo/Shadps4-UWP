// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace D3D12::PackedImageFormat {

enum class Format16 : std::uint8_t { R5G6B5, A1R5G5B5, R5G5B5A1, B4G4R4A4 };

struct Layout16 {
    std::array<std::uint8_t, 4> bits;
    std::array<std::uint8_t, 4> guest_offsets;
    std::array<std::uint8_t, 4> dxgi_offsets;
};

constexpr Layout16 GetLayout16(Format16 format) noexcept {
    switch (format) {
    case Format16::R5G6B5:
        return {{5, 6, 5, 0}, {11, 5, 0, 0}, {11, 5, 0, 0}};
    case Format16::A1R5G5B5:
        return {{5, 5, 5, 1}, {10, 5, 0, 15}, {10, 5, 0, 15}};
    case Format16::R5G5B5A1:
        return {{5, 5, 5, 1}, {11, 6, 1, 0}, {10, 5, 0, 15}};
    case Format16::B4G4R4A4:
        return {{4, 4, 4, 4}, {4, 8, 12, 0}, {8, 4, 0, 12}};
    }
    return {};
}

constexpr std::uint16_t Convert16(std::uint16_t value, Format16 format, bool to_dxgi) noexcept {
    const auto layout = GetLayout16(format);
    std::uint16_t result{};
    for (unsigned component = 0; component < layout.bits.size(); ++component) {
        if (!layout.bits[component])
            continue;
        const auto source_offset =
            to_dxgi ? layout.guest_offsets[component] : layout.dxgi_offsets[component];
        const auto destination_offset =
            to_dxgi ? layout.dxgi_offsets[component] : layout.guest_offsets[component];
        const auto mask = static_cast<std::uint16_t>((1u << layout.bits[component]) - 1u);
        result |=
            static_cast<std::uint16_t>(((value >> source_offset) & mask) << destination_offset);
    }
    return result;
}

constexpr std::uint16_t ToDxgi16(std::uint16_t value, Format16 format) noexcept {
    return Convert16(value, format, true);
}

constexpr std::uint16_t FromDxgi16(std::uint16_t value, Format16 format) noexcept {
    return Convert16(value, format, false);
}

struct R5G5B5A1Texel {
    std::uint16_t r, g, b, a;
};

constexpr R5G5B5A1Texel UnpackR5G5B5A1(std::uint16_t value) noexcept {
    return {static_cast<std::uint16_t>((value >> 11) & 0x1f),
            static_cast<std::uint16_t>((value >> 6) & 0x1f),
            static_cast<std::uint16_t>((value >> 1) & 0x1f), static_cast<std::uint16_t>(value & 1)};
}

constexpr std::uint16_t PackR5G5B5A1(const R5G5B5A1Texel &texel) noexcept {
    return static_cast<std::uint16_t>(((texel.r & 0x1f) << 11) | ((texel.g & 0x1f) << 6) |
                                      ((texel.b & 0x1f) << 1) | (texel.a & 1));
}

constexpr std::uint16_t R5G5B5A1ToB5G5R5A1(std::uint16_t value) noexcept {
    return ToDxgi16(value, Format16::R5G5B5A1);
}

constexpr std::uint16_t B5G5R5A1ToR5G5B5A1(std::uint16_t value) noexcept {
    return FromDxgi16(value, Format16::R5G5B5A1);
}

constexpr std::int32_t SignExtend(std::uint32_t value, unsigned bits) noexcept {
    const std::uint32_t mask = (1u << bits) - 1;
    const std::uint32_t sign = 1u << (bits - 1);
    value &= mask;
    return value & sign ? static_cast<std::int32_t>(value) - static_cast<std::int32_t>(1u << bits)
                        : static_cast<std::int32_t>(value);
}

struct A2B10G10R10SintTexel {
    std::int32_t r, g, b, a;
};

struct A2B10G10R10SnormTexel {
    float r, g, b, a;
};
static_assert(sizeof(A2B10G10R10SintTexel) == 16);
static_assert(sizeof(A2B10G10R10SnormTexel) == 16);

constexpr A2B10G10R10SintTexel UnpackA2B10G10R10Sint(std::uint32_t value) noexcept {
    return {
        SignExtend(value, 10),
        SignExtend(value >> 10, 10),
        SignExtend(value >> 20, 10),
        SignExtend(value >> 30, 2),
    };
}

constexpr std::uint32_t PackA2B10G10R10Sint(const A2B10G10R10SintTexel &texel) noexcept {
    return (static_cast<std::uint32_t>(texel.r) & 0x3ffu) |
           ((static_cast<std::uint32_t>(texel.g) & 0x3ffu) << 10) |
           ((static_cast<std::uint32_t>(texel.b) & 0x3ffu) << 20) |
           ((static_cast<std::uint32_t>(texel.a) & 0x3u) << 30);
}

constexpr std::array<std::uint32_t, 4>
ExpandA2B10G10R10SintForLogicOp(std::uint32_t packed) noexcept {
    const auto texel = UnpackA2B10G10R10Sint(packed);
    return {static_cast<std::uint32_t>(texel.r), static_cast<std::uint32_t>(texel.g),
            static_cast<std::uint32_t>(texel.b), static_cast<std::uint32_t>(texel.a)};
}

constexpr std::uint32_t
PackA2B10G10R10SintAfterLogicOp(const std::array<std::uint32_t, 4> &components) noexcept {
    return PackA2B10G10R10Sint({SignExtend(components[0], 10), SignExtend(components[1], 10),
                                SignExtend(components[2], 10), SignExtend(components[3], 2)});
}

inline void CopyA2B10G10R10SintLogicOpTexel(std::uint8_t *guest, std::uint8_t *native, bool upload,
                                            std::uint32_t write_mask) noexcept {
    if (upload) {
        std::uint32_t packed{};
        std::memcpy(&packed, guest, sizeof(packed));
        const auto expanded = ExpandA2B10G10R10SintForLogicOp(packed);
        std::memset(native, 0, 16);
        unsigned packed_component = 0;
        for (unsigned component = 0; component < expanded.size(); ++component) {
            if (!(write_mask & (1u << component)))
                continue;
            const std::uint32_t value = expanded[component];
            std::memcpy(native + packed_component++ * sizeof(value), &value, sizeof(value));
        }
        return;
    }

    std::array<std::uint32_t, 4> components{};
    std::memcpy(components.data(), native, sizeof(components));
    std::uint32_t original{};
    std::memcpy(&original, guest, sizeof(original));
    auto guest_components = ExpandA2B10G10R10SintForLogicOp(original);
    unsigned packed_component = 0;
    for (unsigned component = 0; component < guest_components.size(); ++component) {
        if (write_mask & (1u << component))
            guest_components[component] = components[packed_component++];
    }
    const std::uint32_t packed = PackA2B10G10R10SintAfterLogicOp(guest_components);
    std::memcpy(guest, &packed, sizeof(packed));
}

constexpr std::array<std::uint32_t, 4>
ExpandA2B10G10R10SnormForLogicOp(std::uint32_t packed) noexcept {
    return {packed & 0x3ffu, (packed >> 10) & 0x3ffu, (packed >> 20) & 0x3ffu,
            (packed >> 30) & 0x3u};
}

constexpr std::uint32_t
PackA2B10G10R10SnormAfterLogicOp(const std::array<std::uint32_t, 4> &components) noexcept {
    return (components[0] & 0x3ffu) | ((components[1] & 0x3ffu) << 10) |
           ((components[2] & 0x3ffu) << 20) | ((components[3] & 0x3u) << 30);
}

inline std::int32_t QuantizeSnorm(float value, unsigned bits) noexcept {
    if (bits < 2 || bits > 31 || value != value)
        return 0;
    const auto maximum = static_cast<std::int32_t>((1u << (bits - 1)) - 1u);
    if (value <= -1.0f)
        return -maximum;
    if (value >= 1.0f)
        return maximum;
    const float scaled = value * static_cast<float>(maximum);
    const auto rounded = static_cast<std::int32_t>(std::floor(std::fabs(scaled) + 0.5f));
    return value < 0.0f ? -rounded : rounded;
}

inline std::array<std::uint32_t, 4>
QuantizeA2B10G10R10SnormForLogicOp(const A2B10G10R10SnormTexel &texel) noexcept {
    return {static_cast<std::uint32_t>(QuantizeSnorm(texel.r, 10)),
            static_cast<std::uint32_t>(QuantizeSnorm(texel.g, 10)),
            static_cast<std::uint32_t>(QuantizeSnorm(texel.b, 10)),
            static_cast<std::uint32_t>(QuantizeSnorm(texel.a, 2))};
}

inline void CopyA2B10G10R10SnormLogicOpTexel(std::uint8_t *guest, std::uint8_t *native, bool upload,
                                             std::uint32_t write_mask) noexcept {
    if (upload) {
        std::uint32_t packed{};
        std::memcpy(&packed, guest, sizeof(packed));
        const auto expanded = ExpandA2B10G10R10SnormForLogicOp(packed);
        std::memset(native, 0, 16);
        unsigned packed_component = 0;
        for (unsigned component = 0; component < expanded.size(); ++component) {
            if (!(write_mask & (1u << component)))
                continue;
            const std::uint32_t value = expanded[component];
            std::memcpy(native + packed_component++ * sizeof(value), &value, sizeof(value));
        }
        return;
    }

    std::array<std::uint32_t, 4> components{};
    std::memcpy(components.data(), native, sizeof(components));
    std::uint32_t original{};
    std::memcpy(&original, guest, sizeof(original));
    auto guest_components = ExpandA2B10G10R10SnormForLogicOp(original);
    constexpr std::array<std::uint32_t, 4> masks{0x3ffu, 0x3ffu, 0x3ffu, 0x3u};
    unsigned packed_component = 0;
    for (unsigned component = 0; component < guest_components.size(); ++component) {
        if (write_mask & (1u << component))
            guest_components[component] = components[packed_component++] & masks[component];
    }
    const std::uint32_t packed = PackA2B10G10R10SnormAfterLogicOp(guest_components);
    std::memcpy(guest, &packed, sizeof(packed));
}

constexpr float DecodeSnorm(std::int32_t value, unsigned bits) noexcept {
    const std::int32_t maximum = (1 << (bits - 1)) - 1;
    return value < -maximum ? -1.0f : static_cast<float>(value) / static_cast<float>(maximum);
}

constexpr A2B10G10R10SnormTexel UnpackA2B10G10R10Snorm(std::uint32_t value) noexcept {
    return {
        DecodeSnorm(SignExtend(value, 10), 10),
        DecodeSnorm(SignExtend(value >> 10, 10), 10),
        DecodeSnorm(SignExtend(value >> 20, 10), 10),
        DecodeSnorm(SignExtend(value >> 30, 2), 2),
    };
}

} // namespace D3D12::PackedImageFormat
