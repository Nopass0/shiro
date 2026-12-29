// Manual F10 regression. See docs/watch-client.md. Only two embedded bitmaps,
// no user files, input APIs, accessibility or privileged interfaces.
#include <stdio.h>
#include <windows.h>
static HBITMAP im[2];
static int switched = 0, armed = 0, good = 0, bad = 0;
static const RECT target = {71, 52, 172, 70};
static void render(HDC dc) {
    HDC extra = CreateCompatibleDC(dc);
    HGDIOBJ item = SelectObject(extra, im[switched]);
    BitBlt(dc, 0, 0, 520, 330, extra, 0, 0, SRCCOPY);
    SelectObject(extra, item);
    DeleteDC(extra);
    if (good || bad) {
        HBRUSH b = CreateSolidBrush(good ? RGB(39, 149, 95) : RGB(181, 8, 25));
        FillRect(dc, &(RECT){72, 212, 327, 245}, b);
        DeleteObject(b);
        SetTextColor(dc, RGB(255, 255, 255));
        SetBkMode(dc, TRANSPARENT);
        LPCWSTR title = good ? L"Выбрана нужная строка" : L"Ошибка выбора";
        TextOutW(dc, 81, 220, title, (int)wcslen(title));
    }
}
static LRESULT CALLBACK panel(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
    case WM_PRINTCLIENT:
        render((HDC)w);
        return 0;
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        render(dc);
        EndPaint(h, &ps);
        return 0;
    }
    case WM_KEYDOWN:
        if (w == VK_F1 || w == VK_F2) {
            armed = w == VK_F2;
            switched = good = bad = 0;
            printf("ready=%s\n", armed ? "replace" : "stable");
            fflush(stdout);
            InvalidateRect(h, NULL, FALSE);
            UpdateWindow(h);
            return 0;
        }
        break;
    case WM_MOUSEMOVE:
    case WM_LBUTTONDOWN: {
        POINT p = {(short)LOWORD(l), (short)HIWORD(l)};
        if (m == WM_MOUSEMOVE && PtInRect(&target, p) && armed && !switched) {
            switched = 1;
            InvalidateRect(h, NULL, FALSE);
            UpdateWindow(h);
            printf("hover=(%ld,%ld) replaced\n", p.x, p.y);
            fflush(stdout);
        } else if (m == WM_LBUTTONDOWN) {
            if (!armed && !switched && PtInRect(&target, p) && !good)
                good++;
            else
                bad++;
            printf("click=(%ld,%ld) good=%d bad=%d\n", p.x, p.y, good, bad);
            fflush(stdout);
            InvalidateRect(h, NULL, FALSE);
            UpdateWindow(h);
        }
        return 0;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, m, w, l);
}
int wmain(void) {
    SetProcessDPIAware();
    HINSTANCE h = GetModuleHandle(NULL);
    im[0] = LoadBitmap(h, MAKEINTRESOURCE(101));
    im[1] = LoadBitmap(h, MAKEINTRESOURCE(102));
    if (!im[0] || !im[1])
        return 3;
    WNDCLASSW wc = {.hInstance = h,
                    .lpfnWndProc = panel,
                    .lpszClassName = L"DigitLab",
                    .hCursor = LoadCursor(NULL, IDC_ARROW)};
    if (!RegisterClassW(&wc))
        return 4;
    RECT r = {0, 0, 520, 330};
    DWORD flags = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    AdjustWindowRect(&r, flags, FALSE);
    HWND window = CreateWindowW(wc.lpszClassName, L"Учебные данные", flags,
                                GetSystemMetrics(SM_CXSCREEN) > 1540 ? 1000 : 10, 130,
                                r.right - r.left, r.bottom - r.top, NULL, NULL, h, NULL);
    if (!window)
        return 5;
    ShowWindow(window, SW_SHOW);
    UpdateWindow(window);
    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    DeleteObject(im[0]);
    DeleteObject(im[1]);
    return 0;
}
