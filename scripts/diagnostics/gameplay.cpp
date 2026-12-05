#include "../../src/uwp/shadps4_api.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <thread>
#include <stdexcept>
#include <windows.h>
#include <winrt/Windows.Storage.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/base.h>

template <typename T> T Resolve(HMODULE module, const char* name) {
    auto function = reinterpret_cast<T>(GetProcAddress(module, name));
    if (!function) throw std::runtime_error(name);
    return function;
}

LONG CALLBACK CaptureNullGuestFault(EXCEPTION_POINTERS* exception) {
    const auto& record = *exception->ExceptionRecord;
    const auto& context = *exception->ContextRecord;
    if (record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 ||
        record.ExceptionInformation[1] >= 65536 || context.Rip < 0x400000 ||
        context.Rip >= 0x100000000ULL)
        return EXCEPTION_CONTINUE_SEARCH;
    wchar_t path[80];
    swprintf_s(path, L"guest-fault-%lu.bin", GetCurrentThreadId());
    const auto file = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                                  FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file != INVALID_HANDLE_VALUE) {
        DWORD written;
        WriteFile(file, &record, sizeof(record), &written, nullptr);
        WriteFile(file, &context, sizeof(context), &written, nullptr);
        unsigned char stack[8192];
        SIZE_T bytes{};
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(context.Rsp), stack,
                          sizeof(stack), &bytes);
        WriteFile(file, stack, static_cast<DWORD>(bytes), &written, nullptr);
        CloseHandle(file);
    }
    swprintf_s(path, L"guest-memory-%lu.bin", GetCurrentThreadId());
    const auto memory_file = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                         CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (memory_file != INVALID_HANDLE_VALUE) {
        const uint64_t registers[]{context.Rax, context.Rcx, context.Rdx, context.Rbx,
            context.Rsp, context.Rbp, context.Rsi, context.Rdi, context.R8, context.R9,
            context.R10, context.R11, context.R12, context.R13, context.R14, context.R15};
        uint64_t visited[512]{};
        size_t visited_count{};
        unsigned char page[4096];
        const auto capture_pages = [&](uint64_t pointer, uint64_t size) {
            if (pointer < 65536 || pointer >= 0x10000000000ULL)
                return;
            for (uint64_t address = pointer & ~uint64_t{4095};
                 address < (pointer & ~uint64_t{4095}) + size && visited_count < 512;
                 address += 4096) {
                bool seen{};
                for (size_t i = 0; i < visited_count; ++i)
                    seen |= visited[i] == address;
                if (seen)
                    continue;
                visited[visited_count++] = address;
                SIZE_T bytes{};
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(address), page,
                                  sizeof(page), &bytes);
                if (!bytes)
                    continue;
                const uint64_t header[]{address, bytes};
                DWORD written;
                WriteFile(memory_file, header, sizeof(header), &written, nullptr);
                WriteFile(memory_file, page, static_cast<DWORD>(bytes), &written, nullptr);
            }
        };
        for (const auto pointer : registers)
            capture_pages(pointer, 65536);
        uint64_t stack_pointers[128]{};
        SIZE_T stack_bytes{};
        ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(context.Rsp), stack_pointers,
                          sizeof(stack_pointers), &stack_bytes);
        for (size_t i = 0; i < stack_bytes / sizeof(uint64_t); ++i)
            capture_pages(stack_pointers[i], 8192);
        CloseHandle(memory_file);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

int wmain(int argc, wchar_t** argv) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    if (argc != 4 && argc != 5) return 2;
    const auto capture_interval =
        std::chrono::seconds{argc == 5 ? std::wcstoll(argv[4], nullptr, 10) : 30};
    if (capture_interval.count() < 1 || capture_interval.count() > 300) return 2;
    try {
        winrt::init_apartment(winrt::apartment_type::multi_threaded);
        const auto profile = std::getenv("GAME_PROFILE");
        std::printf("GAME_PROFILE_ENV=%s\n", profile ? profile : "<unset>");
        const auto module = LoadLibraryW(L"shadPS4.dll");
        if (!module) { std::printf("LOAD_FAILED=%lu\n", GetLastError()); return 3; }
        auto initialize = Resolve<decltype(&shadps4_initialize_offscreen)>(module, "shadps4_initialize_offscreen");
        auto mount = Resolve<decltype(&shadps4_mount_pkg_file)>(module, "shadps4_mount_pkg_file");
        auto run = Resolve<decltype(&shadps4_run)>(module, "shadps4_run");
        auto stop = Resolve<decltype(&shadps4_request_stop)>(module, "shadps4_request_stop");
        auto shutdown = Resolve<decltype(&shadps4_shutdown)>(module, "shadps4_shutdown");
        auto render = Resolve<decltype(&shadps4_render_host_frame)>(module, "shadps4_render_host_frame");
        auto frames = Resolve<decltype(&shadps4_get_game_frame_count)>(module, "shadps4_get_game_frame_count");
        auto error = Resolve<decltype(&shadps4_get_error)>(module, "shadps4_get_error");
        auto capture = Resolve<decltype(&shadps4_request_presentation_capture)>(module, "shadps4_request_presentation_capture");
        auto text_input = Resolve<decltype(&shadps4_get_text_input)>(module, "shadps4_get_text_input");
        auto complete_text = Resolve<decltype(&shadps4_complete_text_input)>(module, "shadps4_complete_text_input");
        auto log = Resolve<decltype(&shadps4_set_log_callback)>(module, "shadps4_set_log_callback");
        log([](void*, uint32_t, const char* message) { std::fprintf(stderr, "%s\n", message); }, nullptr);
        ShadPS4Config config{sizeof(ShadPS4Config), 1, argv[2], nullptr, 1280, 720};
        if (initialize(&config)) { char text[2048]{}; error(text, sizeof(text)); std::printf("INITIALIZE_FAILED=%s\n", text); return 4; }
        auto file = winrt::Windows::Storage::StorageFile::GetFileFromPathAsync(argv[1]).get();
        int32_t bootable{};
        if (mount("/game", winrt::get_abi(file), &bootable) || !bootable) return 5;
        if (const auto update_path = _wgetenv(L"GAME_UPDATE_PACKAGE"); update_path && *update_path) {
            auto mount_update = Resolve<decltype(&shadps4_mount_pkg_update_file)>(
                module, "shadps4_mount_pkg_update_file");
            auto update = winrt::Windows::Storage::StorageFile::GetFileFromPathAsync(update_path).get();
            if (mount_update("/game", winrt::get_abi(update))) {
                char text[2048]{};
                error(text, sizeof(text));
                std::printf("UPDATE_MOUNT_FAILED=%s\n", text);
                shutdown();
                return 5;
            }
            std::puts("UPDATE_PACKAGE_MOUNTED=1");
        }
        std::puts("INPUT_ISOLATION=NO_WINDOW_NO_PHYSICAL_INPUT");
        std::puts("GAME_SAMPLING=OFFSCREEN_NOT_VERIFIED_GAMEPLAY");
        std::fflush(stdout);
        std::atomic_bool done{};
        int result{};
        std::thread guest([&] {
            winrt::init_apartment(winrt::apartment_type::multi_threaded);
            result = run(L"/game/eboot.bin");
            done.store(true);
            winrt::uninit_apartment();
        });
        const auto begin = std::chrono::steady_clock::now();
        auto last = begin;
        auto previous = frames();
        const auto duration = std::chrono::seconds{std::wcstoll(argv[3], nullptr, 10)};
        bool render_failed{};
        bool debugger_observed{};
        uint64_t observed_text{};
        void* fault_handler{};
        auto last_capture = begin - capture_interval;
        while (!done.load() && std::chrono::steady_clock::now() - begin < duration) {
            if (!debugger_observed && IsDebuggerPresent()) {
                debugger_observed = true;
                std::puts("DEBUGGER_OBSERVED=1");
                std::fflush(stdout);
            }
            if (render()) { render_failed = true; break; }
            if (!fault_handler && frames())
                fault_handler = AddVectoredExceptionHandler(1, CaptureNullGuestFault);
            ShadPS4TextInput request{sizeof(ShadPS4TextInput)};
            if (!text_input(&request) && request.id && request.id != observed_text) {
                observed_text = request.id;
                std::printf("TEXT_INPUT_PENDING id=%llu max_length=%u flags=%u\n",
                            request.id, request.max_length, request.flags);
                const auto value = _wgetenv(L"SHADPS4_UWP_TEST_TEXT");
                if (value && *value && !(request.flags & (SHADPS4_TEXT_PASSWORD | SHADPS4_TEXT_NUMBER)))
                    std::printf("TEXT_INPUT_RESPONSE result=%d\n", complete_text(request.id, 1, value));
                std::fflush(stdout);
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - last >= std::chrono::seconds{1}) {
                const auto current = frames();
                if (std::getenv("SHADPS4_UWP_CAPTURE_FRAMES") && current &&
                    now - last_capture >= capture_interval) {
                    std::printf("CAPTURE_REQUEST result=%d frame=%llu\n", capture(), current);
                    last_capture = now;
                }
                std::printf("GAME_SAMPLE seconds=%.3f frames=%llu fps=%.3f\n",
                    std::chrono::duration<double>(now - begin).count(), current,
                    (current - previous) / std::chrono::duration<double>(now - last).count());
                std::fflush(stdout);
                last = now;
                previous = current;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{4});
        }
        stop();
        guest.join();
        if (fault_handler)
            RemoveVectoredExceptionHandler(fault_handler);
        const auto total = frames();
        const auto stopped = shutdown();
        std::printf("GAME_END result=%d render_failed=%d shutdown=%d frames=%llu\n", result, render_failed, stopped, total);
        if (result || render_failed || stopped || !total) {
            char text[2048]{}; error(text, sizeof(text)); std::printf("GAME_FAILED=%s\n", text); return 6;
        }
        std::puts("DIAGNOSTIC_RESULT=PASS");
        return 0;
    } catch (const winrt::hresult_error& error) {
        std::fprintf(stderr, "HRESULT=%08x %ls\n", static_cast<unsigned>(error.code().value), error.message().c_str());
        return 7;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "EXCEPTION=%s\n", error.what());
        return 8;
    }
}
