/* Собственное одноразовое окно приёмки. У него нет доступа к чужим окнам,
 * файлам, сети, буферу обмена и глобальному вводу. Только команды по stdin.
 * Канал stdout отдаёт кадры BGRA и после последнего шага — квитанцию. */
#define UNICODE
#define _UNICODE
#define WIN32_LEAN_AND_MEAN
#include <fcntl.h>
#include <io.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#include <windows.h>
#include <windowsx.h>

enum { W = 916, H = 636, LIMIT = 24, LOST = 1, SLIP = 2, STUCK = 4, TAMPER = 8, TWIN = 16 };
enum { CLASS_COUNT = 3 };
static const wchar_t *labels[] = {L"Недостача", L"Сходится", L"Избыток"};
typedef struct {
    int number, expected, actual, bucket;
} Row;
static Row data[LIMIT];
static int count, item, fault, seed, drag, xnow, ynow, drops, order[3], fresh;
static RECT buckets[3], block, button, under[2];
static HFONT face, caption, bold;
static HWND panel;
static HDC surface;
static unsigned char *pixels;
static unsigned char previous[W * H * 4];
static const COLORREF ink = RGB(32, 49, 73), note = RGB(79, 100, 125), mint = RGB(212, 243, 234);
static const COLORREF paper = RGB(245, 248, 251), teal = RGB(12, 102, 98), white = RGB(255, 255, 255);

static RECT rect(int x, int y, int w, int h) { return (RECT){x, y, x + w, y + h}; }
static int cx(RECT r) { return (r.left + r.right) / 2; }
static void fill(HDC h, RECT r, COLORREF color) {
    HBRUSH b = CreateSolidBrush(color);
    FillRect(h, &r, b);
    DeleteObject(b);
}
static void text(HDC h, RECT r, const wchar_t *s, HFONT font, COLORREF color, UINT align) {
    HFONT old = SelectObject(h, font);
    SetTextColor(h, color);
    SetBkMode(h, TRANSPARENT);
    DrawTextW(h, s, -1, &r, align | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    SelectObject(h, old);
}
static void field(HDC h, RECT r, const wchar_t *s, COLORREF bg, COLORREF fg, int thick) {
    fill(h, r, thick ? teal : RGB(123, 151, 175));
    int gap = thick ? 3 : 2;
    InflateRect(&r, -gap, -gap);
    fill(h, r, bg);
    text(h, r, s, face, fg, DT_CENTER);
}
static int phase(void) { return (seed % 191 + 29 * item) % 191; }
static void layout(void) {
    int j = phase();
    int w = 236 + (seed % 4) * 10;
    for (int i = 0; i < 3; i++)
        buckets[order[i]] = rect(147 + i * 301 - w / 2 + j % 13, 388, w, 55);
    int b = data[item].bucket;
    block = b >= 0 ? rect(cx(buckets[b]) - 77, 460, 154, 52) : rect(100 + (j * 47) % 580, 302, 154, 52);
    button = rect((seed % 2) ? 641 : 59, 554, 216, 51);
}
static void render(HDC h) {
    fill(h, rect(0, 0, W, H), paper);
    fill(h, rect(0, 0, W, 78), RGB(27, 47, 70));
    text(h, rect(30, 0, 512, 78), L"Склад   /   Сверка приёмки", bold, white, DT_LEFT);
    wchar_t tmp[64];
    swprintf(tmp, 64, L"%d из %d", item >= count ? count : item + 1, count);
    text(h, rect(650, 0, 227, 78), tmp, face, RGB(181, 232, 221), DT_RIGHT);
    if (item >= count) {
        text(h, rect(30, 174, 856, 72), L"Карточки распределены", bold, ink, DT_CENTER);
        field(h, rect(327, 300, 262, 64), L"Готово", mint, teal, 1);
        return;
    }
    layout();
    Row row = data[item];
    int j = phase(), flip = j % 2;
    for (int i = 0; i < 2; i++) {
        int actual = i ^ flip;
        int n = actual ? row.actual : row.expected;
        if (actual && item == 1 && (fault & TAMPER))
            n++;
        swprintf(tmp, 64, L"%d%lc%02d", n / 100, (j % 3) ? L',' : L'.', n % 100);
        int y = 105 + i * 72;
        int x = 42 + (j * 61) % 120;
        RECT title = rect(x, y, 237, 54);
        RECT price = rect(x + 278, y, 195, 54);
        if (j % 5 == 0 || seed % 7 == 1) {
            title.left += 236;
            title.right += 236;
            price.left -= 278;
            price.right -= 278;
        }
        field(h, title, actual ? L"По заявке" : L"По книге", white, ink, 0);
        field(h, price, tmp, white, ink, 0);
        text(h, rect(x + 502, y, 78, 54), L"руб.", caption, note, DT_LEFT);
        text(h, rect(665, y, 210, 54), actual ? L"Данные из письма" : L"Данные реестра", caption, note,
             DT_RIGHT);
    }
    for (int i = 0; i < 2; i++)
        fill(h, under[i], RGB(230, 123, 19));
    fill(h, rect(36, 263, 844, 1), RGB(192, 207, 221));
    text(h, rect(36, 267, 844, 29), L"Перетащите номер строки в подходящую колонку", caption, note,
         DT_LEFT);
    for (int i = 0; i < 3; i++) {
        int selected = row.bucket == i;
        if (selected)
            fill(h, rect(buckets[i].left - 4, 383, buckets[i].right - buckets[i].left + 8, 140), mint);
        field(h, buckets[i], labels[(fault & TWIN) && i == 1 ? 0 : i], selected ? mint : white, ink,
              selected);
    }
    swprintf(tmp, 64, L"%d", row.number);
    RECT r = drag == 1 ? rect(xnow - 77, ynow - 26, 154, 52) : block;
    if (drag == 1)
        fill(h, rect(r.left + 5, r.top + 6, 154, 52), RGB(164, 183, 193));
    field(h, r, tmp, RGB(253, 232, 163), ink, 1);
    if (row.bucket >= 0)
        field(h, button, L"Далее", mint, ink, 1);
    text(h, rect((button.left > 500) ? 40 : 324, 550, 550, 59),
         L"Учебная сверка   ·   Файлы не изменяются", caption, note,
         button.left > 500 ? DT_LEFT : DT_RIGHT);
}
static void refresh(void) {
    InvalidateRect(panel, NULL, FALSE);
    UpdateWindow(panel);
}
static LRESULT CALLBACK handler(HWND win, UINT msg, WPARAM wp, LPARAM lp) {
    POINT pt = {GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
    switch (msg) {
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC h = BeginPaint(win, &ps);
        render(h);
        EndPaint(win, &ps);
        return 0;
    }
    case WM_PRINTCLIENT:
        render((HDC)wp);
        return 0;
    case WM_LBUTTONDOWN:
        if (item >= count)
            break;
        if (PtInRect(&block, pt)) {
            drag = 1;
            xnow = pt.x;
            ynow = pt.y;
        } else if (data[item].bucket >= 0 && PtInRect(&button, pt))
            drag = -1;
        refresh();
        return 0;
    case WM_MOUSEMOVE:
        if (drag == 1 && (wp & MK_LBUTTON)) {
            xnow = pt.x;
            ynow = pt.y;
            refresh();
        }
        return 0;
    case WM_LBUTTONUP:
        if (item >= count)
            break;
        if (drag == -1 && PtInRect(&button, pt)) {
            item++;
            SetRectEmpty(&under[0]);
            SetRectEmpty(&under[1]);
        } else if (drag == 1) {
            for (int i = 0; i < CLASS_COUNT; i++) {
                if (!PtInRect(&buckets[i], pt))
                    continue;
                int k = drops++;
                if (fault & STUCK || (k == 0 && fault & LOST))
                    break;
                int slip = (fault & SLIP) && k == ((fault & LOST) ? 2 : 0);
                data[item].bucket = slip ? (i + 1) % 3 : i;
                break;
            }
        }
        drag = 0;
        refresh();
        return 0;
    case WM_CLOSE:
        DestroyWindow(win);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    default:
        break;
    }
    return DefWindowProcW(win, msg, wp, lp);
}

static int load(void) {
    char line[128];
    char z = 0;
    if (!fgets(line, sizeof(line), stdin) ||
        sscanf(line, "init %d %d %d %c", &seed, &fault, &count, &z) != 3 || seed < 0 ||
        seed > 1000000000 || fault < 0 || fault > 31 || count < 1 || count > LIMIT)
        return 0;
    for (int i = 0; i < count; i++) {
        Row *p = data + i;
        if (!fgets(line, sizeof(line), stdin) ||
            sscanf(line, "%d %d %d %c", &p->number, &p->expected, &p->actual, &z) != 3 ||
            p->number < 1000 || p->number > 9999 || p->expected < 100 || p->expected > 9999999 ||
            p->actual < 100 || p->actual > 9999998)
            return 0;
        p->bucket = -1;
    }
    for (int i = 0; i < 3; i++)
        order[i] = (seed % 3 + i * (seed % 2 + 1)) % 3;
    return 1;
}
static HFONT font(int height, int weight, const wchar_t *family) {
    return CreateFontW(-height, 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_TT_PRECIS,
                       CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, family);
}
static int init(void) {
    HINSTANCE ins = GetModuleHandleW(NULL);
    WNDCLASSW wc = {0};
    wc.lpfnWndProc = handler;
    wc.hInstance = ins;
    wc.lpszClassName = L"ShiroDispatchLab";
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    if (!RegisterClassW(&wc))
        return 0;
    SetProcessDPIAware();
    face = font(22 + seed % 4, FW_NORMAL, (seed % 3) ? L"Arial" : L"Segoe UI");
    caption = font(17, FW_NORMAL, L"Segoe UI");
    bold = font(30, FW_SEMIBOLD, L"Segoe UI");
    if (!face || !caption || !bold)
        return 0;
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU;
    DWORD ex = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
    RECT area = rect(0, 0, W, H);
    AdjustWindowRectEx(&area, style, FALSE, ex);
    panel = CreateWindowExW(ex, wc.lpszClassName, L"Широ   /   Учебный склад", style, 20, 25,
                            area.right - area.left, area.bottom - area.top, NULL, NULL, ins, NULL);
    if (!panel || !GetClientRect(panel, &area) || area.right != W || area.bottom != H)
        return 0;
    surface = CreateCompatibleDC(NULL);
    BITMAPINFO info = {0};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = W;
    info.bmiHeader.biHeight = -H;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    HBITMAP image = CreateDIBSection(surface, &info, DIB_RGB_COLORS, (void **)&pixels, NULL, 0);
    if (!surface || !image || !pixels || !SelectObject(surface, image))
        return 0;
    ShowWindow(panel, SW_SHOWNOACTIVATE);
    refresh();
    return 1;
}

static int capture(int emit) {
    MSG m;
    while (PeekMessageW(&m, NULL, 0, 0, PM_REMOVE)) {
        if (m.message == WM_QUIT)
            return 0;
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    if (!IsWindow(panel))
        return 0;
    SendMessageW(panel, WM_PRINTCLIENT, (WPARAM)surface, PRF_CLIENT);
    if (!GdiFlush())
        return 0;
    /* Сверка всех байтов перед следующим вводом внутри этого же процесса. */
    if (!emit)
        return fresh && !memcmp(previous, pixels, sizeof(previous));
    memcpy(previous, pixels, sizeof(previous));
    fresh = 1;
    return fwrite(pixels, 4, W * H, stdout) == W * H && fflush(stdout) == 0;
}
static int inside(int x, int y) { return x > 0 && x < W - 1 && y > 0 && y < H - 1; }
static int run(void) {
    char line[128], extra;
    while (fgets(line, sizeof(line), stdin)) {
        int x, y, u, v;
        if (!strcmp(line, "stop\n"))
            return 0;
        if (!strcmp(line, "frame\n")) {
            if (!capture(1))
                return 4;
            continue;
        }
        if (!capture(0))
            return 5;
        if (!strcmp(line, "done\n")) {
            if (item != count)
                return 6;
            for (int i = 0; i < count; i++)
                printf("%d %d\n", data[i].number, data[i].bucket);
            return fflush(stdout) == 0 ? 0 : 7;
        }
        if (sscanf(line, "mark %d %d %d %d %c", &x, &y, &u, &v, &extra) == 4) {
            if (!inside(x, y) || !inside(u, v) || item >= count)
                return 8;
            under[0] = rect(x - 63, y, 126, 4);
            under[1] = rect(u - 63, v, 126, 4);
            refresh();
        } else if (sscanf(line, "drag %d %d %d %d %c", &x, &y, &u, &v, &extra) == 4) {
            if (!inside(x, y) || !inside(u, v) || item >= count)
                return 9;
            SendMessageW(panel, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(x, y));
            if (drag != 1)
                return 10;
            for (int i = 1; i <= 10; i++) {
                SendMessageW(panel, WM_MOUSEMOVE, MK_LBUTTON,
                             MAKELPARAM(x + (u - x) * i / 10, y + (v - y) * i / 10));
                if (i == 5 && !capture(1))
                    return 11;
                Sleep(10);
            }
            SendMessageW(panel, WM_LBUTTONUP, 0, MAKELPARAM(u, v));
        } else if (sscanf(line, "click %d %d %c", &x, &y, &extra) == 2) {
            if (!inside(x, y) || item >= count)
                return 12;
            SendMessageW(panel, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(x, y));
            if (drag != -1)
                return 13;
            SendMessageW(panel, WM_LBUTTONUP, 0, MAKELPARAM(x, y));
        } else
            return 14;
        if (!capture(1))
            return 15;
    }
    return 16;
}
int main(void) {
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    if (!load())
        return 2;
    if (!init())
        return 3;
    int rc = run();
    if (IsWindow(panel))
        DestroyWindow(panel);
    return rc;
}
