// Isolated native scrolling exercise. No child widgets or accessibility API.
// x86_64-w64-mingw32-clang -std=c11 -O2 -municode needle.c -lgdi32 -o ShiroNeedle.exe
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <windowsx.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>
#include <io.h>
#include <fcntl.h>

enum {
    W = 866,
    H = 832,
    L = 26,
    R = 800,
    TOP = 138,
    BOTTOM = 748,
    QY = 54,
    QB = 122,
    ROWS = 22,
    COLS = 56,
    CELL = 13,
    LINE = 27,
    OX = 49,
    OY = 146,
    VIS_COL = 10,
    VIS_ROWS = 8
};
enum { WORD_TASK, PHRASE_TASK, PICTURE_TASK };
#define NAVY RGB(16, 23, 39)
#define PANEL RGB(26, 37, 58)
#define PAGE RGB(240, 242, 235)
#define INK RGB(26, 36, 54)
#define LIT RGB(237, 243, 255)
#define MUTED RGB(165, 184, 210)
#define TEAL RGB(76, 213, 179)
#define GOLD RGB(246, 187, 89)
#define OUTLINE RGB(104, 134, 184)
#define FAIL RGB(244, 115, 137)
#define DEEP RGB(24, 32, 53)
#define COUNT(a) ((int)(sizeof(a) / sizeof((a)[0])))
static int mode, seed = 77, pages = 12, page, goal_page, goal_item, missing, object = 137;
static int solved, failed, attempts, errors, wheels, pending, last_x, last_y;
static RECT hits[ROWS * COLS], selection;
static int hit_count;
static DWORD started, elapsed;
static wchar_t query[COLS + 1] = L"путеводитель";
static HDC canvas;
static HBITMAP buffer;
static HFONT title, font, small, mono;
static unsigned char *bits;
static wchar_t (*file_lines)[COLS + 1];
static int line_count;
static const wchar_t *names[] = {L"Слово", L"Выражение", L"Иллюстрация"};
static const char *kinds[] = {"word", "phrase", "visual"};
static uint32_t state;

static uint32_t roll(void) {
    state = state * 1664525u + 1013904223u;
    return state ^ (state >> 15);
}
static void reset(void) {
    solved = failed = attempts = errors = wheels = pending = page = last_x = last_y = 0;
    started = elapsed = 0;
    state = (uint32_t)seed * 19857u + 163u;
    goal_page = pages - 1 - (int)(roll() % (1 + pages / 4));
    goal_item = (int)(roll() % (mode == PICTURE_TASK ? VIS_ROWS * VIS_COL : ROWS));
}
static void begin_time(void) {
    if (!started)
        started = GetTickCount();
    elapsed = GetTickCount() - started;
}
static void record(const char *event, int ok) {
    printf("{\"event\":\"%s\",\"seed\":%d,\"kind\":\"%s\",\"pages\":%d,\"page\":%d,"
           "\"wheels\":%d,\"attempts\":%d,\"errors\":%d,\"ok\":%d,\"found\":%d,"
           "\"x\":%d,\"y\":%d,\"elapsed_ms\":%lu}\n",
           event, seed, kinds[mode], pages, page + 1, wheels, attempts, errors, ok, solved, last_x,
           last_y, elapsed);
    fflush(stdout);
}
static void box(int x, int y, int w, int h, COLORREF c) {
    RECT bounds = {x, y, x + w, y + h};
    SetDCBrushColor(canvas, c);
    FillRect(canvas, &bounds, GetStockObject(DC_BRUSH));
}
static void disk(int x, int y, int r, COLORREF c) {
    SetDCBrushColor(canvas, c);
    Ellipse(canvas, x - r, y - r, x + r + 1, y + r + 1);
}
static void polygon(POINT *p, int n, COLORREF c) {
    SetDCBrushColor(canvas, c);
    Polygon(canvas, p, n);
}
static void outline(RECT rc, int w, COLORREF colour) {
    int l = rc.left, t = rc.top, r = rc.right, b = rc.bottom;
    box(l, t, r - l, w, colour);
    box(l, b - w, r - l, w, colour);
    box(l, t, w, b - t, colour);
    box(r - w, t, w, b - t, colour);
}
static HFONT face(int size, int bold, int fixed) {
    return CreateFontW(-size, 0, 0, 0, bold, 0, 0, 0, DEFAULT_CHARSET, OUT_TT_PRECIS,
                       CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                       fixed ? FIXED_PITCH | FF_MODERN : VARIABLE_PITCH,
                       fixed ? L"Consolas" : L"Tahoma");
}
static void label(int x, int y, const wchar_t *str, HFONT which, COLORREF c) {
    SetBkMode(canvas, TRANSPARENT);
    SetTextColor(canvas, c);
    SelectObject(canvas, which);
    TextOutW(canvas, x, y, str, lstrlenW(str));
}
static void print_row(int x, int y, const wchar_t *text) {
    int widths[COLS];
    int n = lstrlenW(text);
    if (n > COLS)
        n = COLS;
    for (int i = 0; i < n; i++)
        widths[i] = CELL;
    SetBkMode(canvas, TRANSPARENT);
    SetTextColor(canvas, INK);
    SelectObject(canvas, mono);
    ExtTextOutW(canvas, x, y, 0, NULL, text, (UINT)n, widths);
}
// A visible page number in a simple LED typeface remains readable for long
// documents, even when several pages share the same scrollbar pixel.
static void counter(int x, int n) {
    static const int segments[] = {63, 6, 91, 79, 102, 109, 125, 7, 127, 111};
    static const int strokes[7][4] = {{2, 0, 8, 2},  {10, 2, 2, 7}, {10, 11, 2, 7}, {2, 18, 8, 2},
                                      {0, 11, 2, 7}, {0, 2, 2, 7},  {2, 9, 8, 2}};
    while (n) {
        int mask = segments[n % 10];
        for (int i = 0; i < 7; i++)
            if (mask & (1 << i)) {
                const int *p = strokes[i];
                box(x + p[0], 19 + p[1], p[2], p[3], MUTED);
            }
        x -= 16;
        n /= 10;
    }
}
static int letter(wchar_t c) {
    return (c >= L'А' && c <= L'я') || c == L'Ё' || c == L'ё' || (c >= L'a' && c <= L'z') ||
           (c >= L'A' && c <= L'Z') || (c >= L'0' && c <= L'9') || c == L'-' || c == L'_';
}
static int target_at(const wchar_t *line, int at) {
    int n = lstrlenW(query);
    return (!at || !letter(line[at - 1])) && !wcsncmp(line + at, query, (size_t)n) &&
           !letter(line[at + n]);
}
static int contains(const wchar_t *line) {
    for (int j = 0; line[j]; j++)
        if (target_at(line, j))
            return 1;
    return 0;
}
static int read_book(const wchar_t *filename) {
    FILE *f = _wfopen(filename, L"rb");
    if (!f)
        return 0;
    if (fseek(f, 0, SEEK_END)) {
        fclose(f);
        return 0;
    }
    long len = ftell(f);
    rewind(f);
    if (len < 1 || len > 8 * 1024 * 1024) {
        fclose(f);
        return 0;
    }
    char *raw = malloc((size_t)len);
    if (!raw || fread(raw, 1, (size_t)len, f) != (size_t)len) {
        free(raw);
        fclose(f);
        return 0;
    }
    fclose(f);
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, raw, (int)len, NULL, 0);
    if (!n) {
        free(raw);
        return 0;
    }
    wchar_t *text = calloc((size_t)n + 1, sizeof(wchar_t));
    if (!text) {
        free(raw);
        return 0;
    }
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, raw, (int)len, text, n);
    free(raw);
    // Whitespace is collapsed for typesetting. Keep an entire matching phrase
    // together on one line so it stays readable across page boundaries.
    int k = 0;
    for (int i = 0; i < n; i++) {
        wchar_t c = text[i];
        if (c == 0xfeff)
            continue;
        if (c <= L' ' || c == 0xa0) {
            if (k && text[k - 1] != L' ')
                text[k++] = L' ';
            continue;
        }
        text[k++] = c;
    }
    text[k] = 0;
    file_lines = calloc(1000 * ROWS, sizeof(*file_lines));
    if (!file_lines) {
        free(text);
        return 0;
    }
    line_count = 0;
    for (int i = 0; i < k;) {
        if (line_count >= 1000 * ROWS) {
            free(text);
            return 0;
        }
        wchar_t *out = file_lines[line_count++];
        int used = 0;
        while (i < k) {
            while (i < k && text[i] == L' ')
                i++;
            if (i >= k)
                break;
            int start = i;
            int stop = i;
            while (stop < k && text[stop] != L' ') {
                if (target_at(text, stop))
                    stop += lstrlenW(query);
                else
                    stop++;
            }
            if (stop - start > COLS)
                stop = start + COLS;
            if (used && used + 1 + stop - start > COLS)
                break;
            if (used)
                out[used++] = L' ';
            while (i < stop)
                out[used++] = text[i++];
        }
    }
    free(text);
    if (!line_count)
        return 0;
    pages = (line_count + ROWS - 1) / ROWS;
    return 1;
}
static const wchar_t *when[] = {L"После дождя", L"За рекой", L"В октябре", L"С утра",
                                L"В субботу",   L"Зимой",    L"У причала", L"Поздно вечером",
                                L"На рассвете", L"Вчера"};
static const wchar_t *who[] = {L"геологи",  L"мастера", L"студенты", L"друзья",  L"художники",
                               L"историки", L"туристы", L"моряки",   L"коллеги", L"музыканты"};
static const wchar_t *how[] = {L"заметили", L"обсудили",  L"описали",  L"исследовали", L"показали",
                               L"изучили",  L"вспомнили", L"сравнили", L"нашли",       L"рассмотрели"};
static const wchar_t *what[] = {L"план усадьбы.",  L"архив писем.",  L"карту дорог.", L"старый мост.",
                                L"знак на стене.", L"следы зверей.", L"рисунок.",     L"новый маршрут.",
                                L"книгу.",         L"схему зала."};
#define PICK(a) a[roll() % (unsigned)COUNT(a)]

static void near_text(wchar_t *out, int variant) {
    int n = lstrlenW(query);
    lstrcpyW(out, query);
    if (variant == 0 && n < COLS - 1) {
        out[n] = L'а';
        out[n + 1] = 0;
        return;
    }
    if (variant == 1 && n < COLS - 1) {
        out[0] = L'с';
        lstrcpyW(out + 1, query);
        return;
    }
    int j = (int)(roll() % (unsigned)n);
    while (!letter(out[j]))
        j = (j + 1) % n;
    // Within-script pairs only. A Cyrillic а in place of Latin a can be a
    // byte-level difference with identical pixels in a monospaced typeface.
    const wchar_t *similar = L"еёийшщпнцуаоьъдзвбтгмлЕЁИЙШЩПНЦУАОЬЪДЗВБТГМЛ"
                             L"aocebdpquvAOCEBDPQUV0812345679";
    const wchar_t *found = wcschr(similar, out[j]);
    out[j] = found ? similar[(found - similar) ^ 1] : (out[j] < 128 ? L'z' : L'а');
    if (out[j] == query[j])
        out[j] = L'x';
}
static void make_row(wchar_t *out, int row) {
    state = (uint32_t)seed * 3169u + (uint32_t)(page * ROWS + row) * 119811u + 2371u;
    int right = !missing && goal_page == page && goal_item == row;
    wchar_t attempt[COLS + 2];
    if (right || roll() % 3 == 0) {
        if (right)
            lstrcpyW(attempt, query);
        else
            near_text(attempt, (int)(roll() % 6));
        int len = lstrlenW(attempt);
        int max = COLS - len;
        int prefix = (int)(roll() % (max + 1));
        if (prefix > 1) {
            const wchar_t *p = PICK(when);
            if (lstrlenW(p) + 1 <= prefix) {
                lstrcpyW(out, p);
                lstrcatW(out, L" ");
                if (contains(out))
                    out[0] = 0;
            }
        }
        lstrcatW(out, attempt);
        const wchar_t *end = PICK(what);
        if (lstrlenW(out) + lstrlenW(end) + 2 < COLS) {
            int prev = lstrlenW(out);
            lstrcatW(out, L"  ");
            lstrcatW(out, end);
            if (!right && contains(out))
                out[prev] = 0;
        }
        if (!right && contains(out))
            out[0] = 0;
    } else {
        for (int t = 0; t < 8; t++) {
            const wchar_t *a = PICK(when), *b = PICK(who), *c = PICK(how), *d = PICK(what);
            wsprintfW(out, L"%s %s %s %s", a, b, c, d);
            if (!contains(out))
                return;
        }
        out[0] = 0;
    }
}

static void draw_text(void) {
    for (int row = 0; row < ROWS; row++) {
        wchar_t line[128] = {0};
        if (file_lines) {
            int index = page * ROWS + row;
            if (index < line_count)
                lstrcpyW(line, file_lines[index]);
        } else
            make_row(line, row);
        int y = OY + row * LINE;
        print_row(OX, y, line);
        for (int i = 0; line[i]; i++)
            if (target_at(line, i)) {
                RECT hit = {OX + i * CELL, y, OX + (i + lstrlenW(query)) * CELL, y + 22};
                hits[hit_count++] = hit;
            }
    }
}

// Original spacecraft with independent colours, wing profiles, windows,
// antennae and exhausts. The same drawing routine paints the reference.
static void ship(int x, int y, int id) {
    static const COLORREF paint[] = {RGB(242, 126, 101), RGB(242, 196, 84),  RGB(90, 191, 204),
                                     RGB(171, 130, 235), RGB(244, 135, 183), RGB(87, 205, 152),
                                     RGB(111, 148, 245), RGB(223, 165, 93)};
    COLORREF hull = paint[id & 7];
    int wing = (id >> 3) & 3, orb = (id >> 5) & 3, signal = (id >> 7) & 3, flame = (id >> 9) & 3;
    COLORREF cabin = RGB(215, 235, 247);
    int spread = 19 + wing * 2;
    for (int side = -1; side <= 1; side += 2) {
        POINT fin[] = {{x + side * 5, y - 6},
                       {x + side * spread, y + 3 * wing - 4},
                       {x + side * (spread - 2), y + 13},
                       {x + side * 8, y + 8}};
        polygon(fin, 4, hull);
        box(x + side * (spread - 3) - 2, y + 6, 5, 3, cabin);
    }
    for (int k = -1; k <= 1; k++) {
        int tail = (k == 0 ? 7 : 3) + ((flame + k + 3) % 4);
        COLORREF fire = (flame & 1) ? RGB(248, 143, 87) : RGB(72, 190, 245);
        POINT jet[] = {{x + 5 * k - 3, y + 12}, {x + 5 * k + 3, y + 12}, {x + 5 * k, y + 12 + tail}};
        polygon(jet, 3, fire);
    }
    box(x - 9, y + 10, 18, 4, RGB(91, 113, 154));
    POINT body[] = {{x, y - 21}, {x + 9, y - 8}, {x + 8, y + 10}, {x - 8, y + 10}, {x - 9, y - 8}};
    polygon(body, 5, cabin);
    POINT nose[] = {{x, y - 22}, {x + 7, y - 11}, {x - 7, y - 11}};
    polygon(nose, 3, hull);
    disk(x, y - 4, 6, RGB(42, 59, 87));
    disk(x, y - 4, 4, hull);
    if (orb == 0)
        disk(x, y - 4, 2, cabin);
    else if (orb == 1)
        box(x - 3, y - 5, 7, 3, cabin);
    else if (orb == 2)
        box(x - 1, y - 7, 3, 7, cabin);
    else {
        box(x - 1, y - 7, 3, 7, cabin);
        box(x - 3, y - 5, 7, 3, cabin);
    }
    for (int i = 0; i <= signal; i++)
        box(x - signal * 2 + i * 4 - 1, y + 5, 3, 3, hull);
}
static void draw_field(void) {
    int right_page = !missing && page == goal_page;
    state = (uint32_t)seed * 6691u + (uint32_t)page * 88681u + 54871u;
    for (int i = 0; i < 310; i++) {
        int x = L + 6 + (int)(roll() % (R - L - 12)), y = TOP + 6 + (int)(roll() % (BOTTOM - TOP - 12));
        box(x, y, (i % 9 == 0) ? 2 : 1, 1, RGB(75, 92, 126));
    }
    for (int i = 0; i < VIS_ROWS * VIS_COL; i++) {
        int x = 72 + (i % VIS_COL) * 76 + (int)(roll() % 11) - 5;
        int y = 183 + (i / VIS_COL) * 74 + (int)(roll() % 11) - 5;
        int id = (int)(roll() % 2048);
        if (roll() % 3)
            id = object ^ (1 << (roll() % 11));
        if (id == object)
            id ^= 1;
        if (right_page && i == goal_item)
            id = object;
        box(x - 28, y - 25, 56, 51, DEEP);
        ship(x, y, id);
        if (id == object) {
            RECT hit = {x - 27, y - 24, x + 28, y + 25};
            hits[hit_count++] = hit;
        }
    }
}
static void draw(void) {
    hit_count = 0;
    wchar_t s[180];
    SelectObject(canvas, GetStockObject(NULL_PEN));
    SelectObject(canvas, GetStockObject(DC_BRUSH));
    box(0, 0, W, H, NAVY);
    box(0, 0, W, 131, PANEL);
    label(26, 13, L"Иголка в стоге", title, LIT);
    label(291, 20, names[mode], font, TEAL);
    label(538, 19, L"Страница", font, MUTED);
    counter(688, page + 1);
    label(714, 19, L"/", font, MUTED);
    counter(782, pages);
    COLORREF surface = mode == PICTURE_TASK ? DEEP : PAGE;
    box(L, QY, R - L, QB - QY, surface);
    outline((RECT){L, QY, R, QB}, 3, solved ? TEAL : failed ? FAIL : GOLD);
    if (mode == PICTURE_TASK)
        ship((R + L) / 2, (QY + QB) / 2, object);
    else
        print_row(OX, QY + 23, query);
    box(L, TOP, R - L, BOTTOM - TOP, surface);
    outline((RECT){L, TOP, R, BOTTOM}, 3, OUTLINE);
    if (mode == PICTURE_TASK)
        draw_field();
    else
        draw_text();
    if (solved)
        outline(selection, 3, TEAL);
    int track = BOTTOM - TOP - 6;
    int thumb = track / pages;
    if (thumb < 18)
        thumb = 18;
    int y = TOP + 3 + (pages <= 1 ? 0 : (track - thumb) * page / (pages - 1));
    box(812, TOP, 27, BOTTOM - TOP, PANEL);
    box(817, y, 17, thumb, TEAL);
    label(26, 762,
          solved              ? L"Найдено"
          : failed            ? L"Промах"
          : page + 1 == pages ? L"Последняя страница"
                              : L"Ищи точное совпадение",
          font,
          solved   ? TEAL
          : failed ? FAIL
                   : LIT);
    wsprintfW(s, L"Прокруток  %d       Ошибок  %d       Время  %lu,%03lu с", wheels, errors,
              elapsed / 1000, elapsed % 1000);
    label(315, 764, s, small, MUTED);
    label(26, 801,
          L"Колесо или PgDn   Прокрутка       F5   Сначала       F6   Режим       F7   Новое задание",
          small, MUTED);
}
static void scroll_page(HWND h, int sign) {
    if (solved)
        return;
    begin_time();
    int before = page;
    if (sign < 0 && page > 0)
        page--;
    if (sign > 0 && page + 1 < pages)
        page++;
    if (before != page)
        wheels++;
    failed = 0;
    record("scroll", before != page);
    InvalidateRect(h, NULL, FALSE);
    UpdateWindow(h);
}
static void next_mode(void) {
    mode = (mode + 1) % 3;
    lstrcpyW(query, mode == WORD_TASK ? L"путеводитель" : L"северный ветер");
}
static LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_ERASEBKGND:
        return TRUE;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        draw();
        BitBlt(dc, 0, 0, W, H, canvas, 0, 0, SRCCOPY);
        EndPaint(h, &ps);
        return 0;
    }
    case WM_PRINTCLIENT:
        if (wp) {
            draw();
            BitBlt((HDC)wp, 0, 0, W, H, canvas, 0, 0, SRCCOPY);
        }
        return 0;
    case WM_KEYDOWN:
        if (wp == VK_NEXT || wp == VK_DOWN) {
            scroll_page(h, 1);
            return 0;
        }
        if (wp == VK_PRIOR || wp == VK_UP) {
            scroll_page(h, -1);
            return 0;
        }
        if (wp == VK_F6 && !file_lines)
            next_mode();
        else if (wp == VK_F7 && !file_lines) {
            seed = (seed + 1) % 1000000;
            object = (object + 57) % 2048;
        } else if (wp != VK_F5 && wp != VK_HOME)
            break;
        reset();
        record("reset", 1);
        InvalidateRect(h, NULL, FALSE);
        return 0;
    case WM_MOUSEWHEEL:
        pending += GET_WHEEL_DELTA_WPARAM(wp);
        while (abs(pending) >= 3 * WHEEL_DELTA) {
            int delta = pending < 0 ? 1 : -1;
            pending += delta * 3 * WHEEL_DELTA;
            scroll_page(h, delta);
        }
        return 0;
    case WM_LBUTTONUP: {
        if (solved)
            return 0;
        POINT p = {GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
        if (p.x < L || p.x >= R || p.y < TOP || p.y >= BOTTOM)
            return 0;
        begin_time();
        last_x = p.x;
        last_y = p.y;
        attempts++;
        for (int i = 0; i < hit_count; i++)
            if (PtInRect(&hits[i], p)) {
                solved = 1;
                selection = hits[i];
                InflateRect(&selection, 2, 2);
                break;
            }
        if (!solved) {
            failed = 1;
            errors++;
        }
        record("click", solved);
        InvalidateRect(h, NULL, FALSE);
        UpdateWindow(h);
        return 0;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}
static int export_pages(void) {
    // Offline renderer. Only a concatenation of visible P6 RGB pages is
    // emitted, without labels, hit rectangles, scores, or control messages.
    _setmode(_fileno(stdout), _O_BINARY);
    unsigned char *out = malloc(3 * W * H);
    if (!out)
        return 1;
    for (page = 0; page < pages; page++) {
        draw();
        GdiFlush();
        for (int i = 0; i < W * H; i++) {
            out[3 * i] = bits[4 * i + 2];
            out[3 * i + 1] = bits[4 * i + 1];
            out[3 * i + 2] = bits[4 * i];
        }
        printf("P6\n%d %d\n255\n", W, H);
        if (fwrite(out, 1, 3 * W * H, stdout) != 3 * W * H) {
            free(out);
            return 1;
        }
        fflush(stdout);
    }
    free(out);
    return 0;
}
static int arguments(int argc, wchar_t **argv) {
    if (argc > 1)
        seed = abs(_wtoi(argv[1]) % 1000000);
    if (argc > 2) {
        if (!wcscmp(argv[2], L"word"))
            mode = WORD_TASK;
        else if (!wcscmp(argv[2], L"phrase"))
            mode = PHRASE_TASK;
        else if (!wcscmp(argv[2], L"visual"))
            mode = PICTURE_TASK;
        else
            return 0;
    }
    if (argc > 3)
        pages = _wtoi(argv[3]);
    if (pages < 1 || pages > 1000)
        return 0;
    if (mode == PICTURE_TASK) {
        if (argc > 4)
            object = _wtoi(argv[4]);
        if (object < 0 || object >= 2048)
            return 0;
    } else {
        const wchar_t *q =
            argc > 4 ? argv[4] : (mode == WORD_TASK ? L"путеводитель" : L"северный ветер");
        int n = lstrlenW(q);
        if (n < 2 || n > COLS - 2 || q[0] == L' ' || q[n - 1] == L' ')
            return 0;
        int spaces = 0;
        for (int i = 0; i < n; i++) {
            if (q[i] == L' ') {
                if (q[i + 1] == L' ')
                    return 0;
                spaces++;
            } else if (!letter(q[i]))
                return 0;
        }
        if ((mode == WORD_TASK && spaces) || (mode == PHRASE_TASK && !spaces))
            return 0;
        lstrcpyW(query, q);
    }
    if (argc > 5) {
        if (!wcscmp(argv[5], L"absent"))
            missing = 1;
        else if (!wcscmp(argv[5], L"file")) {
            if (argc <= 6 || mode == PICTURE_TASK || !read_book(argv[6]))
                return 0;
        } else if (wcscmp(argv[5], L"present"))
            return 0;
    }
    return 1;
}
int wmain(int argc, wchar_t **argv) {
    if (!arguments(argc, argv)) {
        fprintf(stderr, "Usage: ShiroNeedle.exe seed word|phrase|visual pages query present|absent|file "
                        "[path] [rgb]\n");
        return 2;
    }
    SetProcessDPIAware();
    HDC dc = GetDC(NULL);
    canvas = CreateCompatibleDC(dc);
    BITMAPINFO info = {0};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = W;
    info.bmiHeader.biHeight = -H;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    buffer = CreateDIBSection(dc, &info, DIB_RGB_COLORS, (void **)&bits, NULL, 0);
    ReleaseDC(NULL, dc);
    if (!canvas || !buffer || !bits)
        return 3;
    HGDIOBJ previous = SelectObject(canvas, buffer);
    title = face(25, 700, 0);
    font = face(18, 600, 0);
    small = face(15, 400, 0);
    mono = face(19, 400, 1);
    reset();
    int status = 0;
    if (argc > (file_lines ? 7 : 6) && !wcscmp(argv[argc - 1], L"rgb")) {
        status = export_pages();
    } else {
        WNDCLASSW wc = {0};
        wc.hInstance = GetModuleHandleW(NULL);
        wc.lpfnWndProc = proc;
        wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
        wc.lpszClassName = L"ShiroNeedleLab";
        if (!RegisterClassW(&wc))
            return 4;
        DWORD style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_OVERLAPPED;
        RECT rc = {0, 0, W, H};
        AdjustWindowRect(&rc, style, FALSE);
        int w = rc.right - rc.left, h = rc.bottom - rc.top;
        int x = GetSystemMetrics(SM_CXSCREEN) - w - 8;
        if (x < 0)
            x = 0;
        HWND root = CreateWindowW(wc.lpszClassName, L"Поиск · Иголка в стоге", style, x, 0, w, h, NULL,
                                  NULL, wc.hInstance, NULL);
        if (!root)
            return 5;
        ShowWindow(root, SW_SHOW);
        UpdateWindow(root);
        record("ready", 1);
        MSG msg;
        while (GetMessageW(&msg, NULL, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    SelectObject(canvas, previous);
    DeleteDC(canvas);
    DeleteObject(buffer);
    DeleteObject(title);
    DeleteObject(font);
    DeleteObject(small);
    DeleteObject(mono);
    free(file_lines);
    return status;
}
