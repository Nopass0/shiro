/* Native test fixture. Render only our own windows, never the desktop.
 * Build: x86_64-w64-mingw32-gcc -std=c11 -O2 -Wall -Wextra -municode
 *        bench/window_win32.c -lcomctl32 -lgdi32 -o fixture.exe
 * Run in an empty output directory: fixture.exe train|dev|test|fresh count
 * [replay.tsv] Click replay uses window-local messages only. No global input
 * hooks.
 */
#define _UNICODE
#define _WIN32_WINNT 0x0601
#include <windows.h>

#include <commctrl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

enum { MAX_ITEMS = 96, MAX_REPLAYS = 1600 };
typedef struct {
  HWND handle;
  int id, tool;
  const char *role;
  const WCHAR *name;
  RECT rect;
} Item;
typedef struct {
  int page, index, x, y;
} Attempt;

static Item items[MAX_ITEMS];
static Attempt attempts[MAX_REPLAYS];
static int nitems, nattempts, last_command;
static HWND window;
static WCHAR fixture_class[80];
static unsigned observed_classes;
static HFONT normal;
static HINSTANCE instance;
static uint32_t state;
static int scale, lang;

typedef struct {
  const WCHAR *en, *ru;
} Label;
/* Control texts and layout families are distinct between partitions. */
static const Label captions[4][12] = {{{L"Address", L"Адрес"},
                                       {L"Server", L"Сервер"},
                                       {L"Account", L"Профиль"},
                                       {L"Archive", L"Архив"},
                                       {L"Extension", L"Расширение"},
                                       {L"Channel", L"Канал"},
                                       {L"Subject", L"Тема"},
                                       {L"Country", L"Страна"},
                                       {L"Prefix", L"Префикс"},
                                       {L"Project", L"Проект"},
                                       {L"Group", L"Группа"},
                                       {L"Phone", L"Телефон"}},
                                      {{L"Office", L"Офис"},
                                       {L"Device", L"Устройство"},
                                       {L"Location", L"Регион"},
                                       {L"Author", L"Автор"},
                                       {L"Table", L"Таблица"},
                                       {L"Column", L"Столбец"},
                                       {L"Month", L"Месяц"},
                                       {L"Station", L"Станция"},
                                       {L"Street", L"Улица"},
                                       {L"Template", L"Шаблон"},
                                       {L"Department", L"Отдел"},
                                       {L"Transport", L"Транспорт"}},
                                      {{L"Amount", L"Сумма"},
                                       {L"Destination", L"Назначение"},
                                       {L"Document", L"Документ"},
                                       {L"Year", L"Год"},
                                       {L"Order", L"Заказ"},
                                       {L"District", L"Район"},
                                       {L"Sender", L"Отправитель"},
                                       {L"Ticket", L"Билет"},
                                       {L"City", L"Город"},
                                       {L"Product", L"Товар"},
                                       {L"Route", L"Маршрут"},
                                       {L"Color", L"Цвет"}},
                                      {{L"Package", L"Посылка"},
                                       {L"Warehouse", L"Склад"},
                                       {L"Floor", L"Этаж"},
                                       {L"Note", L"Примечание"},
                                       {L"Season", L"Сезон"},
                                       {L"Customer", L"Клиент"},
                                       {L"Category", L"Категория"},
                                       {L"Brand", L"Марка"},
                                       {L"Period", L"Период"},
                                       {L"Weight", L"Масса"},
                                       {L"Schedule", L"График"},
                                       {L"Price", L"Цена"}}};
static const Label actions[4][5] = {{{L"Accept", L"Принять"},
                                     {L"Cancel", L"Отмена"},
                                     {L"Check", L"Проверка"},
                                     {L"Choose", L"Выбрать"},
                                     {L"Options", L"Параметры"}},
                                    {{L"Append", L"Добавить"},
                                     {L"Exit", L"Выход"},
                                     {L"Load", L"Загрузить"},
                                     {L"Export", L"Экспорт"},
                                     {L"View", L"Просмотр"}},
                                    {{L"Save", L"Сохранить"},
                                     {L"Close", L"Закрыть"},
                                     {L"Find", L"Найти"},
                                     {L"Print", L"Печать"},
                                     {L"Read", L"Читать"}},
                                    {{L"Preview", L"Образец"},
                                     {L"Details", L"Подробно"},
                                     {L"Select", L"Выбор"},
                                     {L"Edit", L"Изменить"},
                                     {L"List", L"Список"}}};
static const WCHAR *arrows[3] = {L"Back", L"Forward", L"Up"};

static void fail(const char *stage) {
  fprintf(stderr, "fixture: %s failed (%lu)\n", stage, GetLastError());
  exit(2);
}
static int pick(int n) {
  state = state * 1664525u + 1013904223u;
  return (int)((state >> 8) % (uint32_t)n);
}
static int px(int value) { return MulDiv(value, scale, 100); }
static const WCHAR *label(const Label *entry) {
  return lang ? entry->ru : entry->en;
}
static void shuffle(int *ids, int count) {
  for (int i = count - 1; i > 0; i--) {
    int j = pick(i + 1), tmp = ids[i];
    ids[i] = ids[j];
    ids[j] = tmp;
  }
}
static void pump(void) {
  MSG message;
  while (PeekMessageW(&message, NULL, 0, 0, PM_REMOVE)) {
    TranslateMessage(&message);
    DispatchMessageW(&message);
  }
  GdiFlush();
}
static LRESULT CALLBACK handle(HWND hwnd, UINT type, WPARAM w, LPARAM l) {
  if (type == WM_GETMINMAXINFO) {
    /* PrintWindow also supports offscreen client pixels on a 1024x768
     * Windows runner. Override the desktop-sized default tracking limit
     * for this non-resizable test window only. */
    MINMAXINFO *bounds = (MINMAXINFO *)l;
    bounds->ptMaxTrackSize.x = 1600;
    bounds->ptMaxTrackSize.y = 1100;
    return 0;
  }
  if (type == WM_COMMAND) {
    if (HIWORD(w) == BN_CLICKED)
      last_command = LOWORD(w);
    return 0;
  }
  return DefWindowProcW(hwnd, type, w, l);
}
static HWND control(const WCHAR *klass, const WCHAR *text, DWORD style,
                    DWORD extra, int x, int y, int width, int height, int id) {
  HWND child = CreateWindowExW(
      extra, klass, text, WS_CHILD | WS_VISIBLE | style, px(x), px(y),
      px(width), px(height), window, (HMENU)(INT_PTR)id, instance, NULL);
  if (!child) {
    DWORD error = GetLastError();
    fprintf(stderr, "fixture: CreateWindowExW(%ls, id=%d) failed (%lu)\n",
            klass, id, error);
    exit(2);
  }
  const WCHAR *classes[] = {L"STATIC", L"BUTTON", L"EDIT", L"COMBOBOX",
                            TOOLBARCLASSNAMEW};
  for (size_t i = 0; i < sizeof(classes) / sizeof(classes[0]); ++i) {
    unsigned bit = 1u << i;
    if (!(observed_classes & bit) && !wcscmp(klass, classes[i])) {
      observed_classes |= bit;
      fprintf(stderr, "fixture: CreateWindowExW(%ls) ok\n", klass);
    }
  }
  SendMessageW(child, WM_SETFONT, (WPARAM)normal, TRUE);
  return child;
}
static void mark(HWND child, int id, int tool, const char *role,
                 const WCHAR *name) {
  if (nitems >= MAX_ITEMS)
    fail("too many entries");
  Item *item = &items[nitems++];
  item->handle = child;
  item->id = id;
  item->role = role;
  item->name = name;
  item->tool = tool;
}

static void measure(int page) {
  RECT client;
  if (!GetClientRect(window, &client))
    fail("client rectangle");
  for (int j = 0; j < nitems; ++j) {
    Item *item = &items[j];
    HWND child = item->handle;
    RECT box = {0};
    if (item->tool) {
      int pos = (int)SendMessageW(child, TB_COMMANDTOINDEX, item->id, 0);
      if (pos < 0 || !SendMessageW(child, TB_GETITEMRECT, pos, (LPARAM)&box))
        fail("toolbar item rectangle");
      MapWindowPoints(child, window, (POINT *)&box, 2);
    } else {
      if (!GetWindowRect(child, &box))
        fail("control rectangle");
      MapWindowPoints(HWND_DESKTOP, window, (POINT *)&box, 2);
    }
    item->rect = box;
    if (box.left < 0 || box.top < 0 || box.right > client.right ||
        box.bottom > client.bottom || box.left >= box.right ||
        box.top >= box.bottom) {
      fprintf(stderr,
              "fixture: page=%d, role=%s, id=%d, rect=(%ld,%ld,%ld,%ld), "
              "client=%ldx%ld\n",
              page, item->role, item->id, box.left, box.top, box.right,
              box.bottom, client.right, client.bottom);
    }
  }
}
static void button(const WCHAR *text, int x, int y, int w, int h, int id,
                   int target) {
  HWND v =
      control(L"BUTTON", text, WS_TABSTOP | BS_PUSHBUTTON, 0, x, y, w, h, id);
  if (target)
    mark(v, id, 0, "button", text);
}
static void text_at(const WCHAR *text, int x, int y, int width, int height,
                    BOOL right) {
  control(L"STATIC", text,
          SS_NOPREFIX | SS_CENTERIMAGE | (right ? SS_RIGHT : SS_LEFT), 0, x, y,
          width, height, 0);
}
static void bar(int x, int y, int wide, int split, int page) {
  int flat = (page % 2 == 0);
  int large = (page % 4 >= 2);
  HWND toolbar = control(TOOLBARCLASSNAMEW, L"",
                         CCS_NOPARENTALIGN | CCS_NORESIZE | CCS_NODIVIDER |
                             (flat ? TBSTYLE_FLAT : 0),
                         0, x, y, wide, 38, 450);
  SendMessageW(toolbar, TB_BUTTONSTRUCTSIZE, sizeof(TBBUTTON), 0);
  TBADDBITMAP views = {HINST_COMMCTRL,
                       large ? IDB_VIEW_LARGE_COLOR : IDB_VIEW_SMALL_COLOR};
  TBADDBITMAP history = {HINST_COMMCTRL,
                         large ? IDB_HIST_LARGE_COLOR : IDB_HIST_SMALL_COLOR};
  int side = large ? 24 : 16;
  SendMessageW(toolbar, TB_SETBITMAPSIZE, 0, MAKELPARAM(side, side));
  int vi = (int)SendMessageW(toolbar, TB_ADDBITMAP, 13, (LPARAM)&views);
  int hi = (int)SendMessageW(toolbar, TB_ADDBITMAP, 5, (LPARAM)&history);
  if (vi < 0 || hi < 0)
    fail("toolbar images");
  int images[8] = {hi + HIST_BACK,         hi + HIST_FORWARD,
                   vi + VIEW_PARENTFOLDER, vi + VIEW_NEWFOLDER,
                   vi + VIEW_LIST,         vi + VIEW_DETAILS,
                   hi + HIST_FAVORITES,    vi + VIEW_LARGEICONS};
  int order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  int count = (split >= 2 ? 8 : 6);
  shuffle(order, count);
  TBBUTTON buttons[8] = {0};
  for (int j = 0; j < count; j++) {
    buttons[j].iBitmap = images[order[j]];
    buttons[j].idCommand = 500 + order[j];
    buttons[j].fsState = TBSTATE_ENABLED;
    buttons[j].fsStyle = BTNS_BUTTON;
    buttons[j].iString = -1;
  }
  if (!SendMessageW(toolbar, TB_ADDBUTTONS, count, (LPARAM)buttons))
    fail("toolbar buttons");
  for (int j = 0; j < 3; j++)
    mark(toolbar, 500 + j, 1, "arrow", arrows[j]);
}

static void edit_row(const WCHAR *name, int x, int y, int width,
                     int orientation, int combo, int idx, int caption_width,
                     int with_button, const WCHAR *action) {
  int id = 200 + idx;
  WCHAR name_colon[96];
  swprintf(name_colon, 96, L"%ls:", name);
  int height = 19 + pick(7);
  int offset = (orientation == 2) ? 0 : caption_width;
  int right = orientation == 1;
  int row = (orientation == 2) ? y + 19 : y;
  int button_width = 85;
  int span = width - offset - (with_button ? button_width + 9 : 0);
  if (span < 78)
    fail("entry width");
  text_at(name_colon, x, y, orientation == 2 ? width : caption_width - 8,
          orientation == 2 ? 18 : height, right);
  HWND v;
  if (combo) {
    v = control(L"COMBOBOX", L"",
                WS_TABSTOP | CBS_DROPDOWN | CBS_HASSTRINGS | WS_VSCROLL, 0,
                x + offset, row, span, 105, id);
    SendMessageW(v, CB_ADDSTRING, 0, (LPARAM)name);
    SendMessageW(v, CB_ADDSTRING, 0, (LPARAM)(lang ? L"Другой" : L"Other"));
    mark(v, id, 0, "combo", name);
  } else {
    v = control(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE,
                x + offset, row, span, height, id);
    mark(v, id, 0, "edit", name);
  }
  if (with_button)
    button(action, x + width - button_width, row, button_width, height,
           300 + idx, 0);
}

static void page(int split, int index) {
  state = 2166136261u ^ (0x1d725831u * (uint32_t)(index + 5 + split * 701));
  scale = (int[]){100, 100, 110, 120, 125}[pick(5)];
  if (split >= 2 && index % 3 == 2)
    scale = 115;
  lang = ((index / 4 + index) % 2);
  int layout = split == 3 ? (index + 1) % 4 : index % 4;
  int two_columns = (split >= 2 && layout % 2 == 0);
  int rows = two_columns ? 3 : (3 + pick(4));
  int width = two_columns ? 860 : 550 + pick(205);
  int top = (split == 1 ? 116 : 82) + pick(18);
  int x = 16 + pick(19);
  int show_bar_below = (split >= 2 && layout >= 2);
  if (show_bar_below)
    top -= 34;
  int orientation = split >= 2 ? ((layout == 1 || layout == 2) ? 2 : 1)
                               : (layout >= 2 ? 2 : layout % 2);
  int step = (orientation == 2 ? 54 : 34) + pick(10);
  int height = top + rows * step + 106 + (show_bar_below ? 40 : 0);
  if (px(width) > 1290 || px(height) > 930)
    fail("client bounds");
  int font = 11 + pick(4);
  if (split >= 2 && index % 4 == 1)
    font = 15;
  normal = CreateFontW(-px(font), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       (index % 3 == 1) ? NONANTIALIASED_QUALITY
                                        : ANTIALIASED_QUALITY,
                       DEFAULT_PITCH | FF_DONTCARE,
                       (split >= 2 && index % 3 == 1) ? L"Arial" : L"Tahoma");
  if (!normal)
    fail("font");
  RECT rect = {0, 0, px(width), px(height)};
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  if (!AdjustWindowRectEx(&rect, style, 0, WS_EX_DLGMODALFRAME))
    fail("adjust window");
  window = CreateWindowExW(WS_EX_DLGMODALFRAME, fixture_class,
                           L"Shiro Win32 fixture", style, 34, 30,
                           rect.right - rect.left, rect.bottom - rect.top, NULL,
                           NULL, instance, NULL);
  if (!window)
    fail("fixture");
  /* A launcher can impose the initial position/size via STARTUPINFO. */
  RECT client;
  if (!GetClientRect(window, &client))
    fail("first client rectangle");
  if (client.right != px(width) || client.bottom != px(height)) {
    RECT outer;
    if (!GetWindowRect(window, &outer))
      fail("parent rectangle");
    if (!SetWindowPos(window, NULL, 0, 0,
                      outer.right - outer.left + px(width) - client.right,
                      outer.bottom - outer.top + px(height) - client.bottom,
                      SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE |
                          SWP_NOSENDCHANGING))
      fail("size window");
  }
  nitems = 0;
  int ids[12];
  for (int j = 0; j < 12; j++)
    ids[j] = j;
  shuffle(ids, 12);
  int tab = show_bar_below ? height - 47 : (split == 1 ? 41 : 7);
  int bar_x = split >= 2 ? width - 335 - pick(30) : x;
  if (split == 3)
    bar_x = x + pick(width - 329 - 2 * x);
  bar(bar_x, tab, 329, split, index);
  int heading = show_bar_below ? 10 : top - 36;
  text_at(split == 3   ? (lang ? L"Описание" : L"Description")
          : split == 2 ? (lang ? L"Заполните форму" : L"Complete details")
                       : (lang ? L"Данные" : L"Information"),
          x, heading, width - 2 * x, 22, FALSE);
  if (split == 1)
    text_at(lang ? L"Быстрый доступ" : L"Shortcuts", x, 7, width - 2 * x, 20,
            FALSE);
  int span = two_columns ? (width - 2 * x - 25) / 2 : width - 2 * x;
  int caption_width = 127 + pick(43);
  for (int j = 0; j < rows * (1 + two_columns); j++) {
    int row = j % rows;
    const WCHAR *title = label(&captions[split][ids[j]]);
    int with_button = two_columns ? (orientation == 2 && (j % 3 == 0))
                                  : (split == 0 ? layout % 2 : 1);
    int combo = ((j + index) % 3 == 0);
    edit_row(title, x + (j / rows) * (span + 25), top + row * step, span,
             orientation, combo, j, caption_width, with_button,
             label(&actions[split][2 + j % 3]));
  }
  int bottom = top + rows * step + 9;
  control(L"BUTTON", lang ? L"Запомнить параметры" : L"Remember preferences",
          BS_AUTOCHECKBOX, 0, x, bottom, width - 2 * x, 22, 408);
  for (int j = 0; j < 2; j++) {
    button(label(&actions[split][j]), width - x - 216 + j * 111, bottom + 36,
           105, 25, 410 + j, 1);
  }
  ShowWindow(window, SW_SHOWNORMAL);
  UpdateWindow(window);
  SetFocus(window);
  RedrawWindow(window, NULL, NULL,
               RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN | RDW_ERASE);
  pump();
  if (!GetClientRect(window, &client))
    fail("final client rectangle");
  if (!index || client.right != px(width) || client.bottom != px(height))
    fprintf(stderr,
            "fixture: page=%d, display=%dx%d, expected=%dx%d, actual=%ldx%ld\n",
            index, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN),
            px(width), px(height), client.right, client.bottom);
  /* Native common controls can finalize sizes on the first WM_PAINT. */
  measure(index);
}

static void capture(int index, int demo) {
  RECT rc;
  GetClientRect(window, &rc);
  int w = rc.right, h = rc.bottom;
  BITMAPINFO info = {0};
  info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  info.bmiHeader.biWidth = w;
  info.bmiHeader.biHeight = -h;
  info.bmiHeader.biPlanes = 1;
  info.bmiHeader.biBitCount = 32;
  info.bmiHeader.biCompression = BI_RGB;
  DWORD size = (DWORD)w * h * 4;
  HDC src = GetDC(window);
  HDC dest = CreateCompatibleDC(src);
  unsigned char *bits = NULL;
  HBITMAP dib =
      CreateDIBSection(src, &info, DIB_RGB_COLORS, (void **)&bits, NULL, 0);
  if (!dib || !dest || !src)
    fail("image");
  HGDIOBJ old = SelectObject(dest, dib);
  PatBlt(dest, 0, 0, w, h, WHITENESS);
  if (!PrintWindow(window, dest, PW_CLIENTONLY))
    fail("PrintWindow");
  GdiFlush();
  BITMAPFILEHEADER header = {0};
  header.bfType = 0x4d42;
  header.bfOffBits = sizeof(header) + sizeof(info.bmiHeader);
  header.bfSize = header.bfOffBits + size;
  char name[80];
  snprintf(name, sizeof(name), demo ? "after%03d.bmp" : "frame%03d.bmp", index);
  FILE *f = fopen(name, "wb");
  if (!f || fwrite(&header, sizeof(header), 1, f) != 1 ||
      fwrite(&info.bmiHeader, sizeof(info.bmiHeader), 1, f) != 1 ||
      fwrite(bits, 1, size, f) != size || fclose(f))
    fail("capture file");
  SelectObject(dest, old);
  DeleteObject(dib);
  DeleteDC(dest);
  ReleaseDC(window, src);
}

static void log_page(FILE *out, int index) {
  for (int j = 0; j < nitems; j++) {
    Item *item = &items[j];
    RECT r = item->rect;
    char name[150];
    if (!WideCharToMultiByte(CP_UTF8, 0, item->name, -1, name, sizeof(name),
                             NULL, NULL))
      fail("name");
    fprintf(out, "%d\t%d\t%s\t%s\t%ld\t%ld\t%ld\t%ld\n", index, j, item->role,
            name, r.left, r.top, r.right, r.bottom);
  }
}

static void replay(FILE *out, int index) {
  for (int j = 0; j < nattempts; j++) {
    Attempt a = attempts[j];
    if (a.page != index)
      continue;
    if (a.index < 0 || a.index >= nitems)
      fail("bad candidate index");
    Item *expected = &items[a.index];
    SetFocus(window);
    last_command = 0;
    POINT p = {a.x, a.y};
    RECT rc;
    GetClientRect(window, &rc);
    if (!PtInRect(&rc, p))
      fail("click escapes own client rectangle");
    HWND child = ChildWindowFromPointEx(
        window, p, CWP_SKIPINVISIBLE | CWP_SKIPDISABLED | CWP_SKIPTRANSPARENT);
    if (child && child != window && IsChild(window, child)) {
      MapWindowPoints(window, child, &p, 1);
      HWND nested = ChildWindowFromPointEx(
          child, p, CWP_SKIPINVISIBLE | CWP_SKIPDISABLED);
      if (nested && nested != child && IsChild(child, nested)) {
        MapWindowPoints(child, nested, &p, 1);
        child = nested;
      }
      PostMessageW(child, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(p.x, p.y));
      PostMessageW(child, WM_LBUTTONUP, 0, MAKELPARAM(p.x, p.y));
      pump();
    }
    HWND focused = GetFocus();
    int is_edit = expected->role[0] == 'e' || expected->role[0] == 'c';
    int received = is_edit ? (expected->handle == focused ||
                              IsChild(expected->handle, focused))
                           : (last_command == expected->id);
    int typed = 0;
    if (received && is_edit && focused && IsChild(window, focused)) {
      WCHAR buf[40];
      SendMessageW(focused, WM_CHAR, L'7', 1);
      pump();
      GetWindowTextW(focused, buf, 40);
      typed = (wcschr(buf, L'7') != NULL);
      if (index == 0 && typed && a.index == 4)
        capture(index, 1);
      SetWindowTextW(focused, L"");
    }
    for (int k = 0; k < nitems; k++)
      if (items[k].role[0] == 'c')
        SendMessageW(items[k].handle, CB_SHOWDROPDOWN, FALSE, 0);
    SetFocus(window);
    pump();
    fprintf(out, "%d\t%d\t%d\t%d\n", index, a.index, received, typed);
  }
}

int wmain(int argc, WCHAR **argv) {
  if (argc < 3 || argc > 4)
    return 1;
  int split = !wcscmp(argv[1], L"train")   ? 0
              : !wcscmp(argv[1], L"dev")   ? 1
              : !wcscmp(argv[1], L"test")  ? 2
              : !wcscmp(argv[1], L"fresh") ? 3
                                           : -1;
  int count = _wtoi(argv[2]);
  if (split < 0 || count <= 0 || count > 120)
    return 1;
  if (argc == 4) {
    FILE *log = _wfopen(argv[3], L"r");
    if (!log)
      fail("replay input");
    char line[100];
    while (fgets(line, sizeof(line), log) && nattempts < MAX_REPLAYS) {
      Attempt *a = &attempts[nattempts];
      int got = sscanf(line, "%d%d%d%d", &a->page, &a->index, &a->x, &a->y);
      if (got != 4 || a->page < 0 || a->page >= count)
        fail("malformed click");
      nattempts++;
    }
    if (nattempts == MAX_REPLAYS)
      fail("replay capacity");
    fclose(log);
  }
  SetProcessDPIAware();
  /* Our only Common Controls class is a toolbar. BUTTON, STATIC, EDIT and
   * COMBOBOX belong to USER32. ICC_STANDARD_CLASSES requires v6 and is
   * invalid for unmanifested executables on Windows with ComCtl32 v5. */
  _Static_assert(sizeof(INITCOMMONCONTROLSEX) == 8, "unexpected commctrl ABI");
  INITCOMMONCONTROLSEX init = {0};
  init.dwSize = sizeof(INITCOMMONCONTROLSEX);
  init.dwICC = ICC_BAR_CLASSES;
  SetLastError(ERROR_SUCCESS);
  BOOL registered = InitCommonControlsEx(&init);
  DWORD control_error = GetLastError();
  fprintf(stderr,
          "fixture: InitCommonControlsEx(size=%lu, ICC_BAR_CLASSES=0x%lx) = "
          "%d, error=%lu\n",
          init.dwSize, init.dwICC, registered, control_error);
  /* Some systems already registered the toolbar or only support the legacy
   * initializer. The decisive check is actual creation of the toolbar. */
  if (!registered)
    InitCommonControls();
  instance = GetModuleHandleW(NULL);
  if (!instance)
    fail("module");
  swprintf(fixture_class, sizeof(fixture_class) / sizeof(*fixture_class),
           L"ShiroTestControls_%lu", GetCurrentProcessId());
  WNDCLASSEXW k = {0};
  k.cbSize = sizeof(k);
  k.lpfnWndProc = handle;
  k.hInstance = instance;
  k.lpszClassName = fixture_class;
  k.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
  if (!RegisterClassExW(&k))
    fail("RegisterClassExW");
  fprintf(stderr, "fixture: registered local parent class\n");
  FILE *layout =
      fopen(argc == 4 ? "replay-controls.tsv" : "controls.tsv", "wb");
  FILE *report = argc == 4 ? fopen("events.tsv", "wb") : NULL;
  if (!layout || (argc == 4 && !report))
    fail("manifest");
  for (int index = 0; index < count; index++) {
    page(split, index);
    log_page(layout, index);
    if (argc == 4)
      replay(report, index);
    else
      capture(index, 0);
    DestroyWindow(window);
    pump();
    DeleteObject(normal);
  }
  if (!UnregisterClassW(fixture_class, instance))
    fail("UnregisterClassW");
  if (fclose(layout) || (report && fclose(report)))
    fail("close manifest");
  return 0;
}
