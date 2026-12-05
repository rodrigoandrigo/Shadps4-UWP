// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <orbis/GnmDriver.h>
#include <orbis/libkernel.h>
namespace {
struct BinaryInfo {
  char signature[7];
  uint8_t version;
  uint32_t length, usage;
  uint64_t hash;
  uint32_t crc;
};
struct Commands {
  uint32_t *begin;
  uint32_t *current;
  void Packet(uint32_t opcode, std::initializer_list<uint32_t> body,
              bool compute = false) {
    *current++ = 0xc0000000 | ((uint32_t(body.size()) - 1) << 16) |
                 (opcode << 8) | (compute ? 2 : 0);
    for (auto word : body)
      *current++ = word;
  }
  void Register(uint32_t reg, uint32_t value) {
    Packet(0x76, {reg - 0x2c00, value}, true);
  }
};
bool Run(uint8_t *bytes, const uint32_t *code, uint32_t size,
         const std::array<uint32_t, 16> &users) {
  auto *shader = bytes + 0x10000;
  std::memcpy(shader, code, size);
  uint64_t hash = 1469598103934665603ull;
  for (uint32_t i = 0; i < size / 4; ++i)
    hash = (hash ^ code[i]) * 1099511628211ull;
  const BinaryInfo info{
      {'O', 'r', 'b', 'S', 'h', 'd', 'r'}, 1, size << 8, 0, hash, 0};
  std::memcpy(shader + 0x800, &info, sizeof(info));
  auto *words = reinterpret_cast<uint32_t *>(bytes);
  int initialized = sceGnmDrawInitDefaultHardwareState350(words, 0x1000);
  if (initialized <= 0 || initialized > 0x1000)
    return false;
  Commands commands{words, words + initialized};
  for (uint32_t reg = 0x2e04; reg <= 0x2e06; ++reg)
    commands.Register(reg, 0);
  for (uint32_t reg = 0x2e07; reg <= 0x2e09; ++reg)
    commands.Register(reg, 1);
  auto address = uintptr_t(shader);
  commands.Register(0x2e0c, uint32_t(address >> 8));
  commands.Register(0x2e0d, uint32_t(address >> 40));
  commands.Register(0x2e12, 3 | (1 << 6) | (3 << 18) | (1 << 23));
  commands.Register(0x2e13, 16 << 1);
  commands.Register(0x2e15, 0x170);
  commands.Register(0x2e16, ~0u);
  commands.Register(0x2e17, ~0u);
  for (uint32_t i = 0; i < users.size(); ++i)
    commands.Register(0x2e40 + i, users[i]);
  commands.Packet(0x15, {1, 1, 1, 0x21}, true);
  auto *fence = reinterpret_cast<volatile uint32_t *>(bytes + 0x30000);
  *fence = 0;
  auto completion = uintptr_t(fence);
  commands.Packet(0x48,
                  {47u | (6u << 8), uint32_t(completion),
                   uint32_t(completion >> 32) | (2u << 29), 1},
                  true);
  commands.Packet(0x47, {20u | (5u << 8), uint32_t(completion),
                         uint32_t(completion >> 32) | (1u << 29), 2, 0});
  void *addresses[]{words};
  uint32_t sizes[]{uint32_t((commands.current - words) * 4)};
  if (sceGnmSubmitCommandBuffers(1, addresses, sizes, nullptr, nullptr) < 0)
    return false;
  sceGnmSubmitDone();
  while (*fence != 2)
    sceKernelUsleep(1000);
  return true;
}
} // namespace
int main() {
  constexpr size_t size = 1024 * 1024;
  off_t physical{};
  void *memory{};
  if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), size,
                                    0x10000, 3, &physical) < 0)
    return 1;
  if (sceKernelMapDirectMemory(&memory, size, 0x33, 0, physical, 0x10000) < 0) {
    sceKernelReleaseDirectMemory(physical, size);
    return 1;
  }
  auto *bytes = static_cast<uint8_t *>(memory);
  std::memset(bytes, 0, size);
  bool pass = true;
  const auto vop1 = [](uint32_t op, uint32_t dst, uint32_t src) {
    return 0x7e000000u | (dst << 17) | (op << 9) | src;
  };
  const auto descriptor = [&](uint32_t format, uint32_t number) {
    const uint64_t address = uintptr_t(bytes + 0x40000) >> 8;
    return std::array<uint64_t, 4>{
        address | (uint64_t(format) << 52) | (uint64_t(number) << 58),
        15ull | (15ull << 14) | (4ull << 32) | (5ull << 35) | (6ull << 38) |
            (7ull << 41) | (8ull << 52) | (9ull << 60),
        63ull << 13, 0};
  };
  std::array<uint32_t, 16> users{};
  auto rgba = descriptor(10, 0);
  std::memcpy(users.data(), rgba.data(), 32);
  const uint32_t code[]{
      vop1(1, 0, 131), vop1(1, 1, 130), vop1(1, 4, 242), vop1(1, 5, 128),
      vop1(1, 6, 128), vop1(1, 7, 242), 0xf0201f00,      0x00000400,
      0xbf8c0f70,      0xf0001100,      0x00020800,      0xbf8c0f70,
      vop1(1, 0, 132), 0xf0201100,      0x00020800,      0xbf810000};
  for (uint32_t view = 0; view < 3; ++view) {
    auto integer = descriptor(view == 0 ? 4 : 10, view == 2 ? 5 : 4);
    std::memcpy(users.data() + 8, integer.data(), 32);
    std::memset(bytes + 0x40000, 0x5a, 4096);
    if (!Run(bytes, code, sizeof(code), users))
      return 2;
    uint32_t mismatch{};
    for (uint32_t word = 0; word < 1024; ++word) {
      uint32_t value{};
      std::memcpy(&value, bytes + 0x40000 + word * 4, 4);
      const uint32_t expected = word == 2 * 64 + 3 ? 0xff0000ff
                                : word == 2 * 64 + 4
                                    ? (view == 0 ? 0xff0000ff : 0x5a5a5aff)
                                    : 0x5a5a5a5a;
      mismatch += value != expected;
    }
    pass &= mismatch == 0;
    std::printf("SAME_BASE_VIEW view=%u mismatches=%u %s\n", view, mismatch,
                mismatch == 0 ? "PASS" : "FAIL");
  }
  struct FormatProbe {
    uint32_t format, number, bytes;
    std::array<uint32_t, 4> texel;
    std::array<float, 4> expected;
    bool compressed{};
    bool tiled{};
    bool integer{};
  };
  const std::array probes{
      FormatProbe{1, 9, 1, {128}, {0.2158605f, 0, 0, 1}},
      FormatProbe{3, 9, 2, {0x4080}, {0.2158605f, 0.0512695f, 0, 1}},
      FormatProbe{13,
                  7,
                  12,
                  {0x3e800000, 0xbf000000, 0x40000000},
                  {0.25f, -0.5f, 2, 1}},
      FormatProbe{13,
                  7,
                  12,
                  {0x3e800000, 0xbf000000, 0x40000000},
                  {0.25f, -0.5f, 2, 1},
                  false,
                  true},
      FormatProbe{1, 9, 1, {128}, {0.2158605f, 0, 0, 1}, false, true},
      FormatProbe{
          3, 9, 2, {0x4080}, {0.2158605f, 0.0512695f, 0, 1}, false, true},
      FormatProbe{8,
                  5,
                  4,
                  {(3u << 30) | (511u << 20) | (512u << 10) | 1023},
                  {-1, -512, 511, -1},
                  false,
                  true,
                  true},
      FormatProbe{18,
                  0,
                  2,
                  {(31u << 11) | (16u << 6) | (3u << 1) | 1},
                  {1, 16.f / 31, 3.f / 31, 1}},
      FormatProbe{35,
                  9,
                  8,
                  {0xffff0000, 0xaaaaaaaa},
                  {.2158605f, .2158605f, .2158605f, 1},
                  true},
      FormatProbe{38, 0, 8, {0x2492ff00, 0x49249249}, {.2f, 0, 0, 1}, true},
      FormatProbe{38, 1, 8, {0x24927f80, 0x49249249}, {-.6f, 0, 0, 1}, true},
      FormatProbe{39,
                  1,
                  16,
                  {0x24927f80, 0x49249249, 0x24927f00, 0x49249249},
                  {-.6f, .2f, 0, 1},
                  true}};
  const uint32_t load_code[]{vop1(1, 0, 131), vop1(1, 1, 130), 0xf0001f00,
                             0x00000400,      0xbf8c0f70,      0xf0201f00,
                             0x00020400,      0xbf810000};
  for (const auto &probe : probes) {
    auto input = descriptor(probe.format, probe.number);
    if (probe.tiled)
      input[1] = (input[1] & ~(31ull << 52)) | (13ull << 52);
    auto output = descriptor(14, 4);
    output[0] =
        (output[0] & ~((1ull << 38) - 1)) | (uintptr_t(bytes + 0x50000) >> 8);
    std::memcpy(users.data(), input.data(), 32);
    std::memcpy(users.data() + 8, output.data(), 32);
    std::memset(bytes + 0x40000, 0x5a, 0x20000);
    const size_t texel =
        probe.compressed ? 0 : (probe.tiled ? 13 : 2 * 64 + 3) * probe.bytes;
    std::memcpy(bytes + 0x40000 + texel, probe.texel.data(), probe.bytes);
    if (!Run(bytes, load_code, sizeof(load_code), users))
      return 2;
    std::array<float, 4> values{};
    std::memcpy(values.data(), bytes + 0x50000 + (2 * 64 + 3) * 16, 16);
    if (probe.integer) {
      std::array<int32_t, 4> integers{};
      std::memcpy(integers.data(), values.data(), 16);
      for (size_t component = 0; component < values.size(); ++component)
        values[component] = static_cast<float>(integers[component]);
    }
    uint32_t mismatches{};
    for (size_t component = 0; component < values.size(); ++component)
      mismatches += !std::isfinite(values[component]) ||
                    std::abs(values[component] - probe.expected[component]) >
                        (probe.compressed ? 0.006f : 0.0004f);
    pass &= mismatches == 0;
    std::printf("FORMAT_LOAD format=%u number=%u tiled=%u values=%g,%g,%g,%g "
                "mismatches=%u %s\n",
                probe.format, probe.number, probe.tiled, values[0], values[1],
                values[2], values[3], mismatches,
                mismatches == 0 ? "PASS" : "FAIL");
  }
  sceKernelMunmap(memory, size);
  sceKernelReleaseDirectMemory(physical, size);
  return pass ? 0 : 3;
}
