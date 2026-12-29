// Изолированное окно LibreOffice Calc для ручной проверки на одноразовом runner.
// Получает только нумерованные учебные книги. Нет глобального ввода,
// буфера обмена или доступа к экрану. Снимки клиентской части через PrintWindow.
#define NOMINMAX 1
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <shlwapi.h>
#include <fcntl.h>
#include <io.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <vector>

namespace fs = std::filesystem;
using std::string;
using std::wstring;

static void require(bool ok, const char *stage) {
    if (!ok) throw std::runtime_error(stage);
}
static void close(HANDLE &h) {
    if (h) CloseHandle(h);
    h = nullptr;
}
static wstring between(const fs::path &path) {
    const auto raw = fs::absolute(path).wstring();
    require(raw.find(L'"') == wstring::npos, "name");
    return L"\"" + raw + L"\"";
}
static int number(std::istringstream &input, int left, int right) {
    int n;
    require(bool(input >> n) && left <= n && n <= right, "range");
    return n;
}
static void end(std::istringstream &input) {
    string extra;
    require(!(input >> extra), "extra");
}

// VCL интерпретирует два быстрых нажатия в одной точке как открытие
// редактора. После Enter фокус уже перешёл на следующую строку. Разделяем
// только повторы в зоне двойного щелчка, запас в два тика системных часов.
static constexpr DWORD retry_wait(ULONGLONG elapsed, DWORD interval,
                                  int dx, int dy, int width, int height) {
    if (dx * 2 > width || dy * 2 > height) return 0;
    const DWORD gap = std::max<DWORD>(interval, 500) + 32;
    return elapsed < gap ? static_cast<DWORD>(gap - elapsed) : 0;
}
static_assert(retry_wait(480, 500, 0, 0, 4, 4) == 52);
static_assert(retry_wait(480, 600, 2, 2, 4, 4) == 152);
static_assert(retry_wait(650, 600, 0, 0, 4, 4) == 0);
static_assert(retry_wait(200, 600, 0, 23, 4, 4) == 0);

class Window {
    HANDLE job = nullptr, process = nullptr;
    fs::path binary, launcher;
    wstring name;
    HWND view = nullptr;
    DWORD owner = 0;
    int width = 0, height = 0, visible = 0, candidates = 0;
    bool clicked = false, dirty = false;
    ULONGLONG last_release = 0;
    int last_x = 0, last_y = 0;

    std::vector<DWORD> members;
    void refresh() {
        alignas(JOBOBJECT_BASIC_PROCESS_ID_LIST)
            unsigned char storage[sizeof(JOBOBJECT_BASIC_PROCESS_ID_LIST) + 64 * sizeof(ULONG_PTR)]{};
        auto *ids = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST *>(storage);
        require(QueryInformationJobObject(job, JobObjectBasicProcessIdList, ids,
                sizeof(storage), nullptr) && ids->NumberOfProcessIdsInList <= 64, "members");
        members.assign(ids->ProcessIdList, ids->ProcessIdList + ids->NumberOfProcessIdsInList);
    }

    bool own(DWORD pid) const {
        if (std::find(members.begin(), members.end(), pid) == members.end()) return false;
        // Ни класс, ни заголовок не запрашиваем, пока не подтверждён
        // PID в нашей Job и абсолютный путь к soffice.bin.
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        if (!h) return false;
        BOOL inside = FALSE;
        wchar_t text[MAX_PATH * 4]{};
        DWORD len = MAX_PATH * 4;
        bool result = IsProcessInJob(h, job, &inside) && inside &&
            QueryFullProcessImageNameW(h, 0, text, &len) &&
            _wcsicmp(binary.c_str(), text) == 0;
        close(h);
        return result;
    }

    bool page(HWND hwnd, DWORD pid) const {
        if (!own(pid) || !IsWindowVisible(hwnd) || GetWindow(hwnd, GW_OWNER) ||
            GetAncestor(hwnd, GA_ROOT) != hwnd) return false;
        wchar_t title[1024]{};
        if (!GetWindowTextW(hwnd, title, 1024)) return false;
        return wcsstr(title, name.c_str()) && wcsstr(title, L"Calc");
    }
    static BOOL CALLBACK find(HWND hwnd, LPARAM opaque) {
        auto &self = *reinterpret_cast<Window *>(opaque);
        DWORD pid = 0;
        if (!GetWindowThreadProcessId(hwnd, &pid) || !self.own(pid) ||
            !IsWindowVisible(hwnd)) return TRUE;
        ++self.visible;
        if (self.page(hwnd, pid)) {
            ++self.candidates;
            self.view = hwnd;
            self.owner = pid;
        }
        return TRUE;
    }

    void verify(bool input = true) const {
        DWORD pid = 0;
        require(view && GetWindowThreadProcessId(view, &pid) && pid == owner &&
                page(view, pid) && (!input || (IsWindowEnabled(view) && !IsIconic(view))),
                "window changed or modal");
        RECT r{};
        require(GetClientRect(view, &r) && r.right == width && r.bottom == height,
                "client size changed");
    }
    void send(UINT code, WPARAM key, LPARAM data) const {
        verify();
        DWORD_PTR result = 0;
        require(SendMessageTimeoutW(view, code, key, data, SMTO_ABORTIFHUNG |
            SMTO_BLOCK | SMTO_ERRORONEXIT, 3000, &result), "event");
    }
public:
    explicit Window(const fs::path &program)
        : binary(program / "soffice.bin"), launcher(program / "soffice.exe") {
        require(program.is_absolute() && fs::is_regular_file(binary) &&
                fs::is_regular_file(launcher), "program");
    }
    Window(const Window &) = delete;
    ~Window() {
        // Завершаются только программы в нашем объекте Job.
        if (job) TerminateJobObject(job, 0);
        if (process) WaitForSingleObject(process, 4000);
        close(process);
        close(job);
    }
    void start(const wstring &token, int seq) {
        name = L"Shiro-" + token + L"-" + std::to_wstring(seq);
        fs::path book = fs::absolute(name + L".xlsx");
        require(fs::is_regular_file(fs::symlink_status(book)) && fs::file_size(book) < 65536,
                "book");
        fs::path profile = fs::absolute(L"p" + std::to_wstring(seq));
        require(fs::is_regular_file(profile / L"user/registrymodifications.xcu"), "profile");
        wchar_t value[4096]{};
        DWORD size = 4096;
        require(SUCCEEDED(UrlCreateFromPathW(profile.c_str(), value, &size, 0)) &&
                size > 0 && size < 4096 && wstring(value).find(L"file:///") == 0 &&
                wstring(value).find(L'"') == wstring::npos, "profile path");
        wstring command = between(launcher) + L" \"-env:UserInstallation=" + value +
            L"\" --nologo --norestore --nofirststartwizard " + between(book);
        job = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        require(job && SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                &limits, sizeof(limits)), "job");
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_SHOWMAXIMIZED;
        PROCESS_INFORMATION info{};
        require(CreateProcessW(launcher.c_str(), command.data(), nullptr, nullptr, FALSE,
                CREATE_SUSPENDED, nullptr, nullptr, &si, &info), "create");
        process = info.hProcess;
        bool ok = AssignProcessToJobObject(job, process) && ResumeThread(info.hThread) != DWORD(-1);
        close(info.hThread);
        if (!ok) TerminateProcess(process, 2);
        require(ok, "assign");
        for (int i = 0; i < 400; ++i) {
            visible = candidates = 0;
            view = nullptr;
            refresh();
            EnumWindows(find, reinterpret_cast<LPARAM>(this));
            if (candidates == 1 && IsWindowEnabled(view)) break;
            if (i == 50 || i == 200 || i == 399) {
                DWORD code = 0;
                GetExitCodeProcess(process, &code);
                std::cerr << "Calc processes " << members.size() << ", visible " << visible << ", books " << candidates <<
                    ", launcher " << code << std::endl;
            }
            Sleep(75);
        }
        require(candidates == 1 && view, "window not found");
        if (!IsZoomed(view) && page(view, owner)) ShowWindowAsync(view, SW_MAXIMIZE);
        Sleep(700);
        RECT r{};
        require(GetClientRect(view, &r) && r.right >= 640 && r.right <= 4096 &&
                r.bottom >= 390 && r.bottom <= 2160, "size");
        width = r.right;
        height = r.bottom;
        verify(false);
        std::cerr << "Calc client " << width << "x" << height << " enabled "
                  << !!IsWindowEnabled(view) << std::endl;
    }

    void frame(int mode) const {
        verify(false);
        HDC dc = CreateCompatibleDC(nullptr);
        require(dc != nullptr, "memory");
        BITMAPINFO bi{};
        bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        bi.bmiHeader.biWidth = width;
        bi.bmiHeader.biHeight = -height;
        bi.bmiHeader.biPlanes = 1;
        bi.bmiHeader.biBitCount = 32;
        bi.bmiHeader.biCompression = BI_RGB;
        void *data = nullptr;
        HBITMAP image = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &data, nullptr, 0);
        require(image && data, "bitmap");
        auto old = SelectObject(dc, image);
        std::memset(data, 0, size_t(width) * height * 4);
        verify(false);
        BOOL ok = PrintWindow(view, dc, PW_CLIENTONLY | (mode == 0 ? 2 : 0));
        GdiFlush();
        verify(false);
        std::cout << "FRAME " << width << " " << height << " " << !!ok << '\n';
        std::cout.write(reinterpret_cast<char *>(data), size_t(width) * height * 4);
        std::cout.flush();
        SelectObject(dc, old);
        DeleteObject(image);
        DeleteDC(dc);
    }
    void click(int x, int y) {
        require(!clicked && x >= 12 && y >= 100 && x < width - 12 && y < height - 32,
                "outside sheet");
        if (last_release) {
            DWORD wait = retry_wait(GetTickCount64() - last_release, GetDoubleClickTime(),
                std::abs(last_x - x), std::abs(last_y - y), GetSystemMetrics(SM_CXDOUBLECLK),
                GetSystemMetrics(SM_CYDOUBLECLK));
            if (wait) {
                std::cerr << "Calc: retry gap " << wait << " ms\n";
                Sleep(wait);
            }
        }
        send(WM_MOUSEMOVE, 0, MAKELPARAM(x, y));
        send(WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(x, y));
        send(WM_LBUTTONUP, 0, MAKELPARAM(x, y));
        last_release = GetTickCount64();
        last_x = x;
        last_y = y;
        clicked = true;
        Sleep(125);
    }
    void type(const string &digits) {
        require(clicked && digits.size() && digits.size() <= 8 &&
                digits.find_first_not_of("0123456789") == string::npos, "digits");
        clicked = false;
        for (char digit : digits) send(WM_CHAR, digit, 1);
        send(WM_CHAR, VK_RETURN, 1);
        dirty = true;
        Sleep(170);
    }
    void cancel() {
        // Только после неверного входа в режим редактирования. Повторный
        // выбор возможен, только если кадр после Escape совпал с исходным.
        require(clicked && dirty, "cancel outside retry");
        const LPARAM code = 1 | (MapVirtualKeyW(VK_ESCAPE, MAPVK_VK_TO_VSC) << 16);
        send(WM_KEYDOWN, VK_ESCAPE, code);
        send(WM_KEYUP, VK_ESCAPE, code | 0xc0000000UL);
        clicked = false;
        Sleep(120);
    }
    void save() {
        require(dirty && !clicked, "unchanged");
        // F3 назначена команде «Сохранить» только во временном профиле.
        const LPARAM code = 1 | (MapVirtualKeyW(VK_F3, MAPVK_VK_TO_VSC) << 16);
        send(WM_KEYDOWN, VK_F3, code);
        send(WM_KEYUP, VK_F3, code | 0xc0000000UL);
        Sleep(250);
        dirty = false;
    }
};

int wmain(int argc, wchar_t **argv) {
    try {
        require(argc == 3 && _wgetenv(L"GITHUB_ACTIONS") &&
                !wcscmp(_wgetenv(L"GITHUB_ACTIONS"), L"true"), "manual CI only");
        const wstring token(argv[2]);
        require(token.size() == 12 && token.find_first_not_of(L"0123456789abcdef") ==
                wstring::npos, "token");
        require(_setmode(_fileno(stdin), _O_BINARY) != -1 &&
                _setmode(_fileno(stdout), _O_BINARY) != -1, "pipe");
        SetProcessDPIAware();
        std::unique_ptr<Window> window;
        int sequence = 0;
        string line;
        std::cout << "READY" << std::endl;
        for (int tick = 0; tick < 4096 && std::getline(std::cin, line); ++tick) {
            require(line.size() < 64, "line");
            std::istringstream input(line);
            string command;
            require(bool(input >> command), "command");
            if (command == "quit") return 0;
            if (command == "open") {
                int index = number(input, 0, 95);
                end(input);
                require(index == sequence++, "sequence");
                window.reset();
                window = std::make_unique<Window>(fs::path(argv[1]));
                window->start(token, index);
            } else {
                require(window != nullptr, "closed");
                if (command == "frame") {
                    int mode = number(input, 0, 1);
                    end(input);
                    window->frame(mode);
                    continue;
                } else if (command == "click") {
                    int x = number(input, 0, 4095);
                    int y = number(input, 0, 2159);
                    end(input);
                    window->click(x, y);
                } else if (command == "type") {
                    string digits;
                    require(bool(input >> digits), "type");
                    end(input);
                    window->type(digits);
                } else if (command == "cancel") {
                    end(input);
                    window->cancel();
                } else if (command == "save") {
                    end(input);
                    window->save();
                } else require(false, "unknown");
            }
            std::cout << "OK" << std::endl;
        }
    } catch (const std::exception &e) {
        std::cerr << "Calc: " << e.what() << ", Win32 " << GetLastError() << std::endl;
        return 1;
    }
    return 0;
}
