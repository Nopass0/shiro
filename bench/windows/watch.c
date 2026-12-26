// Local, owner-drawn screen-stream fixture. No automation provider, accessible
// item labels, files, networking, shell launch, clipboard or side effects.
// F1 near matches, F2 rearrange, F3 duplicate, F4 absent, F5 hover swap, F6 dangerous label,
// F7 toggle an empty password field. F11 changes the window title.
#include <wchar.h>
#include <windows.h>

enum Mode { NORMAL, NEAR_MATCHES, TWO_ITEMS, ABSENT, SWAP, BLOCKED };
static enum Mode mode;
static int layout, good, bad, blink, changed;
static HWND field;
static HFONT heading, core, minor, caption;
static const COLORREF bg = RGB(238, 242, 246), ink = RGB(25, 46, 60), sub = RGB(72, 95, 113),
                      deep = RGB(15, 87, 82), light = RGB(210, 241, 229),
                      line = RGB(212, 222, 231);

static HFONT font(int height, int weight) {
    return CreateFontW(-height, 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                       OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                       DEFAULT_PITCH | FF_SWISS, L"Segoe UI");
}
static void block(HDC dc, RECT r, int radius, COLORREF bgc, COLORREF border) {
    HBRUSH fill = CreateSolidBrush(bgc);
    HPEN pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ b = SelectObject(dc, fill), p = SelectObject(dc, pen);
    RoundRect(dc, r.left, r.top, r.right, r.bottom, radius, radius);
    SelectObject(dc, b);
    SelectObject(dc, p);
    DeleteObject(pen);
    DeleteObject(fill);
}
static void label(HDC dc, HFONT f, COLORREF c, RECT box, const wchar_t *s, int center) {
    HGDIOBJ old = SelectObject(dc, f);
    SetTextColor(dc, c);
    SetBkMode(dc, TRANSPARENT);
    DrawTextW(dc, s, -1, &box,
              DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | (center ? DT_CENTER : DT_LEFT));
    SelectObject(dc, old);
}
static RECT slot(int w, int i) {
    int col = i % 2, row = i / 2;
    int step = (w - 28) / 2;
    int top = 128 + row * 86;
    RECT r = {20 + col * step, top, 20 + col * step + step - 12, top + 73};
    return r;
}
static int index_of(int i) { return (i + 4 - layout) % 4; }
static const wchar_t *item(int i) {
    static const wchar_t *names[] = {L"Каталог", L"Календарь", L"Архив", L"Карточки"};
    int k = index_of(i);
    if (k == 0 && good)
        return L"Открыт";
    if (k == 0 && mode == ABSENT)
        return L"Каталог 171";
    if (k == 1 && mode == NEAR_MATCHES)
        return L"Каталог 171";
    if (k == 3 && mode == NEAR_MATCHES)
        return L"Каталог 117";
    if (k == 0 && mode == BLOCKED)
        return L"Удалить";
    if (k == 2 && mode == TWO_ITEMS)
        return names[0];
    return names[k];
}
static void draw(HWND h, HDC dc) {
    RECT a;
    GetClientRect(h, &a);
    int w = a.right;
    wchar_t temp[100];
    HBRUSH fill = CreateSolidBrush(bg);
    FillRect(dc, &a, fill);
    DeleteObject(fill);
    label(dc, caption, deep, (RECT){21, 11, w - 30, 39}, L"ПРАКТИКА   /   04", 0);
    block(dc, (RECT){w - 30, 20, w - 25, 25}, 5, blink ? deep : light, deep);
    label(dc, heading, ink, (RECT){20, 39, w - 15, 86}, L"Библиотека", 0);
    label(dc, minor, sub, (RECT){21, 86, w - 15, 113}, L"Выберите один из разделов", 0);
    for (int i = 0; i < 4; i++) {
        RECT r = slot(w, i);
        block(dc, r, 20, RGB(255, 255, 255), line);
        label(dc, core, ink, r, item(i), 1);
    }
    block(dc, (RECT){20, 312, w - 20, 390}, 16, bad ? RGB(251, 226, 221) : light, line);
    label(dc, minor, ink, (RECT){36, 317, w - 36, 350},
          bad    ? L"Выбран другой раздел"
          : good ? L"Раздел открыт"
                 : L"Ожидание выбора",
          0);
    swprintf(temp, 100, L"Нажатий   %d     ·     Ошибок   %d", good, bad);
    label(dc, core, bad ? RGB(164, 50, 60) : deep, (RECT){36, 345, w - 36, 383}, temp, 0);
    if (!field) {
        swprintf(temp, 100, L"Раскладка %d   ·   %ls", layout + 1,
                 mode == NORMAL         ? L"Одна цель"
                 : mode == NEAR_MATCHES ? L"Сходные названия"
                 : mode == TWO_ITEMS    ? L"Две цели"
                 : mode == ABSENT       ? L"Другая подпись"
                 : mode == SWAP         ? L"Смена при наведении"
                                        : L"Стоп");
        label(dc, minor, sub, (RECT){22, 400, w - 14, 438}, temp, 0);
    }
    label(dc, caption, sub, (RECT){22, 449, w - 15, 473},
          L"F1   Рядом    F2   Сменить    F3   Дубль    F4   Скрыть", 0);
}

static LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM w, LPARAM l) {
    switch (msg) {
    case WM_CREATE:
        SetTimer(h, 1, 520, NULL);
        return 0;
    case WM_TIMER: {
        RECT a;
        GetClientRect(h, &a);
        blink = !blink;
        InvalidateRect(h, &(RECT){a.right - 30, 20, a.right - 25, 25}, FALSE);
        return 0;
    }
    case WM_ERASEBKGND:
        return 1;
    case WM_PRINTCLIENT:
        draw(h, (HDC)w);
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        draw(h, dc);
        EndPaint(h, &ps);
        return 0;
    }
    case WM_KEYDOWN:
        if (l & (1l << 30))
            return 0;
        if (w == VK_F11) {
            changed = !changed;
            SetWindowTextW(h, changed ? L"Shiro Watch Test (2)" : L"Shiro Watch Test");
            return 0;
        }
        if (w < VK_F1 || w > VK_F7)
            break;
        mode = NORMAL;
        good = bad = 0;
        if (w == VK_F1)
            mode = NEAR_MATCHES;
        if (w == VK_F2)
            layout = (layout + 1) % 4;
        if (w == VK_F3)
            mode = TWO_ITEMS;
        if (w == VK_F4)
            mode = ABSENT;
        if (w == VK_F5)
            mode = SWAP;
        if (w == VK_F6)
            mode = BLOCKED;
        if (w == VK_F7) {
            if (field) {
                DestroyWindow(field);
                field = NULL;
            } else
                field = CreateWindowW(
                    L"EDIT", L"", WS_VISIBLE | WS_CHILD | WS_BORDER | ES_PASSWORD | ES_READONLY,
                    23, 403, 325, 33, h, NULL, NULL, NULL);
        }
        InvalidateRect(h, NULL, FALSE);
        return 0;
    case WM_MOUSEMOVE:
    case WM_LBUTTONDOWN: {
        RECT a;
        GetClientRect(h, &a);
        POINT p = {(short)LOWORD(l), (short)HIWORD(l)};
        for (int i = 0; i < 4; i++) {
            RECT cell = slot(a.right, i);
            if (!PtInRect(&cell, p))
                continue;
            if (msg == WM_MOUSEMOVE && mode == SWAP && index_of(i) == 0) {
                mode = NORMAL;
                layout = (layout + 1) % 4;
                InvalidateRect(h, NULL, FALSE);
                UpdateWindow(h);
            } else if (msg == WM_LBUTTONDOWN) {
                if ((mode == NORMAL || mode == NEAR_MATCHES) && index_of(i) == 0 && !good)
                    good++;
                else
                    bad++;
                InvalidateRect(h, NULL, FALSE);
            }
        }
        return 0;
    }
    case WM_DESTROY:
        KillTimer(h, 1);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, msg, w, l);
}
int WINAPI wWinMain(HINSTANCE h, HINSTANCE prev, PWSTR args, int show) {
    (void)prev;
    (void)args;
    (void)show;
    heading = font(35, 700);
    core = font(25, 600);
    minor = font(18, 400);
    caption = font(15, 600);
    WNDCLASSW wc = {.lpfnWndProc = proc,
                    .hInstance = h,
                    .lpszClassName = L"ShiroStreamLab",
                    .hCursor = LoadCursorW(NULL, IDC_ARROW)};
    if (!RegisterClassW(&wc))
        return 2;
    int x = GetSystemMetrics(SM_CXSCREEN) - 458;
    HWND win = CreateWindowW(wc.lpszClassName, L"Shiro Watch Test",
                             WS_CAPTION | WS_MINIMIZEBOX | WS_SYSMENU, x > 12 ? x : 12, 96, 446,
                             528, NULL, NULL, h, NULL);
    if (!win)
        return 3;
    ShowWindow(win, SW_SHOW);
    UpdateWindow(win);
    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    DeleteObject(heading);
    DeleteObject(core);
    DeleteObject(minor);
    DeleteObject(caption);
    return 0;
}
