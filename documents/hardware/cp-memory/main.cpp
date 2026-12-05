// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <orbis/GnmDriver.h>
#include <orbis/libkernel.h>

namespace {
struct Commands {
    uint32_t* begin;
    uint32_t* current;
    void Packet(uint32_t opcode, std::initializer_list<uint32_t> body) {
        *current++ = 0xc0000000u | ((uint32_t(body.size()) - 1) << 16) | (opcode << 8);
        for (auto word : body)
            *current++ = word;
    }
    void Write(uintptr_t address, uint32_t value) {
        Packet(0x37, {(5u << 8) | (1u << 20), uint32_t(address), uint32_t(address >> 32), value});
    }
    uint32_t Bytes() const {
        return uint32_t(current - begin) * 4;
    }
};
} // namespace

int main() {
    constexpr size_t size = 1024 * 1024;
    off_t physical{};
    if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), size, 0x10000, 3,
                                      &physical) < 0)
        return 1;
    void* memory{};
    if (sceKernelMapDirectMemory(&memory, size, 0x33, 0, physical, 0x10000) < 0) {
        sceKernelReleaseDirectMemory(physical, size);
        return 1;
    }
    auto* bytes = static_cast<uint8_t*>(memory);
    std::memset(bytes, 0x5a, size);
    const uintptr_t word = uintptr_t(bytes + 0x20000);
    const uintptr_t semaphore = uintptr_t(bytes + 0x20100);
    const uintptr_t marker = uintptr_t(bytes + 0x20200);
    const uintptr_t completion = uintptr_t(bytes + 0x20300);
    *reinterpret_cast<volatile uint64_t*>(semaphore) = 0;
    *reinterpret_cast<volatile uint32_t*>(completion) = 0;
    auto* child_words = reinterpret_cast<uint32_t*>(bytes + 0x10000);
    Commands child{child_words, child_words};
    child.Write(marker, 0x2468ace0);
    auto* words = reinterpret_cast<uint32_t*>(bytes);
    const int initialized = sceGnmDrawInitDefaultHardwareState350(words, 0x1000);
    if (initialized <= 0 || initialized > 0x1000)
        return 1;
    Commands commands{words, words + initialized};
    commands.Write(word, 0x13579bdf);
    commands.Packet(0x3c,
                    {3u | (1u << 4), uint32_t(word), uint32_t(word >> 32), 0x13579bdf, ~0u, 10});
    commands.Packet(0x39, {uint32_t(semaphore), uint32_t(semaphore >> 32) | (6u << 29)});
    commands.Packet(0x39, {uint32_t(semaphore), uint32_t(semaphore >> 32) | (7u << 29)});
    const uintptr_t child_address = uintptr_t(child_words);
    commands.Packet(0x3f, {uint32_t(child_address), uint32_t(child_address >> 32),
                           child.Bytes() / 4 | (1u << 23)});
    commands.Packet(0x47, {20u | (5u << 8), uint32_t(completion),
                           uint32_t(completion >> 32) | (1u << 29), 1, 0});
    void* addresses[]{words};
    uint32_t sizes[]{commands.Bytes()};
    const int submitted = sceGnmSubmitCommandBuffers(1, addresses, sizes, nullptr, nullptr);
    if (submitted < 0)
        return 1;
    sceGnmSubmitDone();
    auto* fence = reinterpret_cast<volatile uint32_t*>(completion);
    for (uint32_t poll = 0; *fence != 1 && poll < 10000; ++poll)
        sceKernelUsleep(1000);
    if (*fence != 1) {
        std::printf("CP_MEMORY_TIMEOUT\n");
        return 1;
    }
    const uint32_t actual_word = *reinterpret_cast<volatile uint32_t*>(word);
    const uint64_t actual_semaphore = *reinterpret_cast<volatile uint64_t*>(semaphore);
    const uint32_t actual_marker = *reinterpret_cast<volatile uint32_t*>(marker);
    bool guards = true;
    for (uint32_t i = 8; i < 256; ++i)
        guards &=
            bytes[0x20000 + i] == 0x5a && bytes[0x20100 + i] == 0x5a && bytes[0x20200 + i] == 0x5a;
    const bool passed =
        actual_word == 0x13579bdf && actual_semaphore == 0 && actual_marker == 0x2468ace0 && guards;
    std::printf("CP_MEMORY_RESULT %s word=%08x semaphore=%llu marker=%08x guards=%u\n",
                passed ? "PASS" : "FAIL", actual_word,
                static_cast<unsigned long long>(actual_semaphore), actual_marker, guards);
    sceKernelMunmap(memory, size);
    sceKernelReleaseDirectMemory(physical, size);
    return passed ? 0 : 1;
}
