// Только изолированная проверка Calc. Доступ к книге через отрисовку
// и события мыши и клавиатуры. Координаты и цифры выбирает внешний агент.
#ifdef _WIN32
#define NOMINMAX 1
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <fcntl.h>
#include <io.h>
#endif
#include <cassert>
#define LOK_USE_UNSTABLE_API 1
#include <LibreOfficeKitInit.h>
#include <LibreOfficeKitEnums.h>

#include <cctype>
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
    Office office(lok_init_2(program, url("profile").c_str()), close_office);
    require(office != nullptr && LIBREOFFICEKIT_HAS(office, getVersionInfo));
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
    for (int cycle = 0; cycle < 32768 && std::getline(std::cin, line); ++cycle) {
        require(line.size() <= 64);
        std::istringstream input(line);
        std::string command;
        require(bool(input >> command));
        if (command == "quit") {
            end(input);
            return;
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
            sheet.reset(office->pClass->documentLoad(office.get(), url(path).c_str()));
            require(sheet != nullptr && LIBREOFFICEKIT_DOCUMENT_HAS(sheet, setClientZoom));
            auto c = sheet->pClass;
            require(c->getDocumentType(sheet.get()) == LOK_DOCTYPE_SPREADSHEET);
            c->initializeForRendering(sheet.get(), "{}");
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
                continue;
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
    }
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
