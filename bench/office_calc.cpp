// Только изолированная проверка Calc. Доступ к книге через отрисовку
// и события мыши и клавиатуры. Координаты и цифры выбирает внешний агент.
#ifdef _WIN32
#define NOMINMAX 1
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <ole2.h>
#undef DELETE
#endif
#include <cassert>
#define LOK_USE_UNSTABLE_API 1
#include <LibreOfficeKitInit.h>
#include <LibreOfficeKitEnums.h>

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
constexpr int width = 1200;
constexpr int height = 480;
constexpr int enter = 1280;  // com.sun.star.awt.Key.RETURN

static void require(bool ok) {
    if (!ok) throw std::runtime_error("Неверная команда или ошибка Calc.");
}

#ifdef _WIN32
static bool verbose() { return std::getenv("SHIRO_CALC_TRACE") != nullptr; }

static void marker(const char *label) {
    if (verbose()) {
        // Без путей, названий окон и содержимого документа.
        std::fprintf(stderr, "calc: %s\n", label);
        std::fflush(stderr);
    }
}

static BOOL CALLBACK owned_windows(HWND handle, LPARAM ref) {
    DWORD owner = 0;
    GetWindowThreadProcessId(handle, &owner);
    if (owner == GetCurrentProcessId()) {
        int *counts = reinterpret_cast<int *>(ref);
        ++counts[0];
        if (IsWindowVisible(handle)) ++counts[1];
        wchar_t name[80]{};
        if (GetClassNameW(handle, name, 80) && wcscmp(name, L"#32770") == 0) ++counts[2];
    }
    return TRUE;
}

static void progress(int event, const char *, void *) {
    static std::atomic<int> left{40};
    if (left.fetch_sub(1) > 0) {
        std::fprintf(stderr, "calc: callback %d on thread %lu\n", event, GetCurrentThreadId());
        std::fflush(stderr);
    }
}

static void monitor() {
    for (int i = 0; i < 5; ++i) {
        Sleep(5000);
        int windows[3]{};
        EnumWindows(owned_windows, reinterpret_cast<LPARAM>(windows));
        std::fprintf(stderr, "calc: own windows %d; visible %d; standard dialogs %d\n",
                     windows[0], windows[1], windows[2]);
        std::fflush(stderr);
    }
}

static std::function<bool()> receive;
static bool has_command() {
    DWORD available = 0;
    if (!PeekNamedPipe(GetStdHandle(STD_INPUT_HANDLE), nullptr, 0, nullptr, &available, nullptr))
        std::_Exit(2);
    return available > 0;
}

static void pump() {
    // Получаем только сообщения текущего потока служебного процесса.
    for (int i = 0; i < 128; ++i) {
        MSG msg{};
        if (!PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) break;
        if (msg.message == WM_QUIT) std::_Exit(2);
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

static void CALLBACK tick(HWND, UINT, UINT_PTR, DWORD) {
    // Только сообщения текущего процесса. Из-за вложенных циклов диспетчер
    // может повторно вызвать таймер во время открытия документа.
    static bool busy = false;
    if (busy) return;
    busy = true;
    try {
        if (has_command() && !receive()) std::_Exit(0);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "calc: %s\n", error.what());
        std::_Exit(2);
    }
    busy = false;
}
#else
static void marker(const char *) {}
#endif

static std::string url(const fs::path &path) {
    auto raw = fs::absolute(path).generic_u8string();
    std::string output = "file://";
#ifdef _WIN32
    require(raw.size() > 3 && raw[1] == ':' && raw[2] == '/');
    output += "/" + raw.substr(0, 2);
    raw.erase(0, 2);
#endif
    const char *alphabet = "0123456789ABCDEF";
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.') {
            output.push_back(static_cast<char>(c));
        } else {
            output += '%';
            output += alphabet[c >> 4];
            output += alphabet[c & 15];
        }
    }
    return output;
}

static int integer(std::istringstream &input, int lo, int hi) {
    int value;
    require(bool(input >> value) && value >= lo && value <= hi);
    return value;
}

static void end(std::istringstream &input) {
    std::string more;
    require(!(input >> more));
}

static void key(LibreOfficeKitDocument *doc, int character, int code) {
    doc->pClass->postKeyEvent(doc, LOK_KEYEVENT_KEYINPUT, character, code);
    doc->pClass->postKeyEvent(doc, LOK_KEYEVENT_KEYUP, character, code);
}

static void run(const char *program) {
    require(fs::create_directory("profile"));
    auto close_office = [](LibreOfficeKit *office) { office->pClass->destroy(office); };
    auto close_document = [](LibreOfficeKitDocument *doc) { doc->pClass->destroy(doc); };
    using Office = std::unique_ptr<LibreOfficeKit, decltype(close_office)>;
    using Sheet = std::unique_ptr<LibreOfficeKitDocument, decltype(close_document)>;
    marker("begin init");
#ifdef _WIN32
    if (verbose()) std::thread(monitor).detach();
#endif
    Office office(lok_init_2(program, url("profile").c_str()), close_office);
    require(office != nullptr && LIBREOFFICEKIT_HAS(office, getVersionInfo));
    marker("init ready");
    char *version = office->pClass->getVersionInfo(office.get());
    require(version != nullptr);
    std::cout << "READY " << version << std::endl;
    office->pClass->freeError(version);

    Sheet sheet(nullptr, close_document);
    std::vector<unsigned char> data(width * height * 4);
    std::string line, name;
    int scale = 0;
    int episode = -1;
    bool clicked = false;
    int cycle = 0;
    auto command_once = [&]() -> bool {
        if (cycle >= 32768 || !std::getline(std::cin, line)) return false;
        if (++cycle == 1) {
            marker("first command received");
#ifdef _WIN32
            if (verbose()) {
                office->pClass->registerCallback(office.get(), progress, nullptr);
                marker("callback ready");
            }
#endif
        }
        require(line.size() <= 64);
        std::istringstream input(line);
        std::string command;
        require(bool(input >> command));
        if (command == "quit") {
            end(input);
            sheet.reset();
            return false;
        }
        if (command == "open") {
            int n = integer(input, 0, 999);
            scale = integer(input, 9, 18);
            end(input);
            require(n == episode + 1);
            episode = n;
            clicked = false;
            name = std::to_string(n);
            fs::path path = "input-" + name + ".xlsx";
            require(fs::is_regular_file(fs::symlink_status(path)) && fs::file_size(path) < 65536);
            sheet.reset();
            marker("load start");
#ifdef _WIN32
            auto address = url(path);
            require(address.rfind("file:///", 0) == 0);
            sheet.reset(office->pClass->documentLoadWithOptions(
                office.get(), address.c_str(), "Batch=true,Language=en-US,EnableMacrosExecution=false"));
#else
            sheet.reset(office->pClass->documentLoad(office.get(), url(path).c_str()));
#endif
            marker("load returned");
            require(sheet != nullptr && LIBREOFFICEKIT_DOCUMENT_HAS(sheet, setClientZoom));
            auto c = sheet->pClass;
            require(c->getDocumentType(sheet.get()) == LOK_DOCTYPE_SPREADSHEET);
            marker("sheet detected");
            c->initializeForRendering(sheet.get(), "{}");
            marker("render ready");
            c->setClientZoom(sheet.get(), width, height, width * scale, height * scale);
        } else {
            require(sheet != nullptr);
            auto c = sheet->pClass;
            auto doc = sheet.get();
            if (command == "frame") {
                end(input);
                int mode = c->getTileMode(doc);
                require(mode == LOK_TILEMODE_RGBA || mode == LOK_TILEMODE_BGRA);
                c->paintTile(doc, data.data(), width, height, 0, 0, width * scale, height * scale);
                std::cout << (mode == LOK_TILEMODE_RGBA ? "RGBA" : "BGRA") << '\n';
                std::cout.write(reinterpret_cast<const char *>(data.data()), data.size());
                std::cout.flush();
                return true;
            } else if (command == "click") {
                int x = integer(input, 0, width - 1);
                int y = integer(input, 0, height - 1);
                end(input);
                c->postMouseEvent(doc, LOK_MOUSEEVENT_MOUSEBUTTONDOWN, x * scale, y * scale, 1, 1, 0);
                c->postMouseEvent(doc, LOK_MOUSEEVENT_MOUSEBUTTONUP, x * scale, y * scale, 1, 1, 0);
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
                clicked = true;
            } else if (command == "type") {
                require(clicked);
                clicked = false;
                std::string digits;
                require(bool(input >> digits) && !digits.empty() && digits.size() <= 9);
                end(input);
                require(digits.find_first_not_of("0123456789") == std::string::npos);
                for (char symbol : digits) key(doc, symbol, 0);
                key(doc, 0, enter);
                // Асинхронное подтверждение ввода, последующий кадр проверит цифры.
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            } else if (command == "save") {
                end(input);
                fs::path out = "output-" + name + ".xlsx";
                require(!fs::exists(fs::symlink_status(out)));
                require(c->saveAs(doc, url(out).c_str(), "xlsx", nullptr));
                sheet.reset();
            } else {
                require(false);
            }
        }
        std::cout << "OK" << std::endl;
        return true;
    };
#ifdef _WIN32
    std::string loop = std::getenv("SHIRO_CALC_LOOP") ? std::getenv("SHIRO_CALC_LOOP") : "";
    if (loop == "direct") {
        marker("start private message pump");
        // InitVCL выполнен в текущем потоке. События обрабатываются тут же.
        for (;;) {
            pump();
            if (has_command()) {
                if (!command_once()) std::_Exit(0);
            } else {
                MsgWaitForMultipleObjects(0, nullptr, FALSE, 5, QS_ALLINPUT);
            }
        }
    }
    if (loop == "poll") {
        marker("start callback loop");
        receive = command_once;
        HWND hwnd = CreateWindowExW(0, L"STATIC", L"", 0, 0, 0, 0, 0, HWND_MESSAGE,
                                     nullptr, GetModuleHandleW(nullptr), nullptr);
        require(hwnd && SetTimer(hwnd, 1, 10, tick));
        office->pClass->runLoop(office.get(),
            [](void *, int) -> int {
                tick(nullptr, 0, 0, 0);
                Sleep(2);
                return 0;
            }, [](void *) {}, nullptr);
        marker("callback loop ended");
        std::_Exit(2);
    }
    if (loop == "worker") {
        marker("start command thread");
        std::thread worker([&]() {
            OleInitialize(nullptr);
            try {
                while (command_once()) {}
                std::_Exit(0);
            } catch (...) {
                marker("command thread error");
                std::_Exit(2);
            }
        });
        for (;;) {
            pump();
            MsgWaitForMultipleObjects(0, nullptr, FALSE, 5, QS_ALLINPUT);
        }
    }
#endif
    marker("standard loop");
    while (command_once()) {}
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    try {
        require(argc == 2 && fs::path(argv[1]).is_absolute());
#ifdef _WIN32
        require(_setmode(_fileno(stdin), _O_BINARY) != -1);
        require(_setmode(_fileno(stdout), _O_BINARY) != -1);
        OleInitialize(nullptr);
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
        require(SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS));
        require(AddDllDirectory(argv[1]) != nullptr);
#endif
        run(fs::path(argv[1]).u8string().c_str());
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
