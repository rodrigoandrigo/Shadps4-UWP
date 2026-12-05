#include "../../src/uwp/shadps4_api.h"
#include <algorithm>
#include <cstdio>
#include <roapi.h>
#include <vector>
#include <windows.h>

int main(int argc, char **argv) {
    std::puts("INPUT_ISOLATION=NO_WINDOW_NO_INPUT_POLLING");
    if (FAILED(RoInitialize(RO_INIT_MULTITHREADED)))
        return 1;
    const auto module = LoadLibraryW(L"shadPS4.dll");
    if (!module) {
        std::printf("LOAD_FAILED=%lu\n", GetLastError());
        return 2;
    }
    const auto open = reinterpret_cast<decltype(&shadps4_open_file_handle)>(
        GetProcAddress(module, "shadps4_open_file_handle"));
    const auto read =
        reinterpret_cast<decltype(&shadps4_file_read)>(GetProcAddress(module, "shadps4_file_read"));
    const auto seek =
        reinterpret_cast<decltype(&shadps4_file_seek)>(GetProcAddress(module, "shadps4_file_seek"));
    const auto close = reinterpret_cast<decltype(&shadps4_file_close)>(
        GetProcAddress(module, "shadps4_file_close"));
    if (!open || !read || !seek || !close)
        return 3;
    const auto version = reinterpret_cast<decltype(&shadps4_get_api_version)>(
        GetProcAddress(module, "shadps4_get_api_version"));
    const auto backend = reinterpret_cast<decltype(&shadps4_set_graphics_backend)>(
        GetProcAddress(module, "shadps4_set_graphics_backend"));
    const auto check = reinterpret_cast<decltype(&shadps4_check_environment)>(
        GetProcAddress(module, "shadps4_check_environment"));
    const auto error =
        reinterpret_cast<decltype(&shadps4_get_error)>(GetProcAddress(module, "shadps4_get_error"));
    if (!version || !backend || !check || !error)
        return 3;
    std::printf("API_VERSION=%u\n", version());
    if (argc > 1 && argv[1][0] != 's') {
        const auto selected =
            argv[1][0] == 'd' ? SHADPS4_GRAPHICS_D3D12_NATIVE : SHADPS4_GRAPHICS_VULKAN_DOZEN;
        if (backend(selected) || check()) {
            char message[2048]{};
            error(message, sizeof(message));
            std::printf("GRAPHICS_FAILED=%s\n", message);
            return 11;
        }
        std::puts("GRAPHICS_ENVIRONMENT=PASS");
    }
    std::vector<unsigned char> source(3 * 1024 * 1024 + 37);
    for (size_t i = 0; i < source.size(); ++i)
        source[i] = (i * 37 + (i >> 16)) & 255;
    HANDLE file = CreateFileW(L"storage-diagnostic.bin", GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_TEMPORARY, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return 4;
    DWORD written{};
    if (!WriteFile(file, source.data(), static_cast<DWORD>(source.size()), &written, nullptr) ||
        written != source.size())
        return 5;
    CloseHandle(file);
    file = CreateFileW(L"storage-diagnostic.bin", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                       nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    uint64_t token{};
    if (open(file, SHADPS4_FILE_READ, &token))
        return 6;
    CloseHandle(file);
    for (uint64_t offset :
         {0ULL, 17ULL, 1048573ULL, static_cast<unsigned long long>(source.size() - 7),
          static_cast<unsigned long long>(source.size()),
          static_cast<unsigned long long>(source.size() + 31)}) {
        for (uint64_t count : {0ULL, 17ULL, 131072ULL, 1048576ULL, 4194304ULL}) {
            uint64_t position{}, actual{};
            std::vector<unsigned char> destination(count + 64, 0x6d);
            if (seek(token, offset, 0, &position) ||
                read(token, destination.data(), count, &actual))
                return 7;
            const auto expected =
                offset < source.size() ? std::min<uint64_t>(count, source.size() - offset) : 0;
            if (actual != expected ||
                !std::equal(destination.begin(), destination.begin() + expected,
                            source.begin() + std::min<uint64_t>(offset, source.size())))
                return 8;
            if (!std::all_of(destination.begin() + expected, destination.end(),
                             [](auto value) { return value == 0x6d; }))
                return 9;
            if (seek(token, 0, 1, &position) || position != offset + actual)
                return 10;
        }
    }
    close(token);
    DeleteFileW(L"storage-diagnostic.bin");
    std::puts("BROKERED_QUEUED_READ_PASS cases=30 tail=eof sentinels=preserved");
    std::puts("DIAGNOSTIC_RESULT=PASS");
    return 0;
}
