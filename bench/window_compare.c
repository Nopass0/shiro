/* Real Win32 list controls with fictional records. No hooks or external
 * input. The image pipe sees only our own list. 'demo' opens one manual
 * window, 'pipe' allows a benchmark to attempt one local row selection. */
#define wmain unused_controls_entry
#include "window_win32.c"
#undef wmain
#include <fcntl.h>
#include <io.h>

static HWND grid;
static int pos, picked, test_mode, value_col, filled, columns[3];
static WCHAR substituted[40];
static WNDPROC list_base;
enum { STALE = 10, MAX_KIND = 13 };

static LRESULT CALLBACK receive(HWND h, UINT m, WPARAM w, LPARAM l) {
  if (m == WM_NOTIFY && grid && l) {
    NMHDR *msg = (NMHDR *)l;
    if (msg->hwndFrom == grid && msg->code == (UINT)NM_CLICK) {
      picked = ((NMITEMACTIVATE *)msg)->iItem;
      if (filled) {
        printf("selection %s\n",
               picked == pos && !test_mode ? "match" : "error");
        fflush(stdout);
      }
    }
  }
  return handle(h, m, w, l);
}

static void check_list(void) {
  DWORD owner = 0;
  if (!window || !grid || GetParent(grid) != window ||
      GetWindowThreadProcessId(grid, &owner) != GetCurrentThreadId() ||
      owner != GetCurrentProcessId() || !IsWindowVisible(grid))
    fail("owned control");
}

static void substitute(void) {
  LVITEMW v = {.iSubItem = value_col, .pszText = substituted};
  if (!SendMessageW(grid, LVM_SETITEMTEXTW, pos, (LPARAM)&v))
    fail("update");
  filled = 2;
}

static LRESULT CALLBACK pointer(HWND h, UINT m, WPARAM w, LPARAM l) {
  if (m == WM_MOUSEMOVE && filled == 1 && test_mode == STALE) {
    LVHITTESTINFO info = {.pt = {LOWORD(l), HIWORD(l)}};
    if ((int)SendMessageW(grid, LVM_HITTEST, 0, (LPARAM)&info) == pos)
      substitute();
  }
  return CallWindowProcW(list_base, h, m, w, l);
}

static void data(int row, int column, WCHAR *word) {
  LVITEMW v = {
      .mask = LVIF_TEXT, .iItem = row, .iSubItem = column, .pszText = word};
  if (column ? !SendMessageW(grid, LVM_SETITEMTEXTW, row, (LPARAM)&v)
             : (int)SendMessageW(grid, LVM_INSERTITEMW, 0, (LPARAM)&v) != row)
    fail("data");
}

static void date_string(WCHAR *date, int value, int iso) {
  int y = 2020 + value / 336, m = value / 28 % 12 + 1, d = value % 28 + 1;
  if (iso)
    swprintf(date, 32, L"%04d-%02d-%02d", y, m, d);
  else
    swprintf(date, 32, L"%02d.%02d.%04d", d, m, y);
}
static void amount_string(WCHAR *amount, int cents, const WCHAR *unit,
                          int dot) {
  swprintf(amount, 40, L"%d %03d%lc%02d%ls", cents / 100000, cents / 100 % 1000,
           dot ? L'.' : L',', cents % 100, unit);
}

static void begin(int split, int idx, int n, int kind, int stage, int demo) {
  if (grid || split < 0 || split > 1 || idx < 0 || idx >= (split ? 416 : 320) ||
      stage < 0 || stage > 2 || n < 16 || n > 1024 || kind < 0 ||
      kind > MAX_KIND)
    fail("parameters");
  picked = -1;
  test_mode = kind;
  filled = 0;
  state = (split ? 0x05951299u : 0x6b7358b1u) ^ (0x924326b1u * (idx + 1u));
  int key = 13100 + pick(70500), day = 1 + pick(4100),
      cents = 1001234 + pick(8754321);
  const WCHAR *names[] = {L"Пакет",  L"Parcel", L"Смета",  L"Invoice",
                          L"Заявка", L"Report", L"Резерв", L"Ticket"};
  const WCHAR *word = names[4 * split + idx % 4];
  int eng = idx % 2, unit_idx = idx / 3 % 5, iso = (idx / 4) % 2;
  const WCHAR *units[] = {L"", L" $", L" €", L"", L""};
  const WCHAR *unit = units[unit_idx];
  WCHAR date[32], amount[40], goal[100];
  date_string(date, day, iso);
  amount_string(amount, cents, unit, 0);
  swprintf(goal, 100, L"%ls %05d | %ls | %ls", word, key, date, amount);
  state ^= 0x86d2eb63u * stage;
  pos = n == 16 ? 2 + pick(8) : (n * (1 + stage)) / 4 + pick(3);
  scale = (idx / 2) % 2 ? 125 : 100;
  const WCHAR *faces[] = {L"Arial", L"Tahoma", L"Times New Roman", L"Calibri"};
  int font = 16 + pick(5);
  normal = CreateFontW(-px(font), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE,
                       faces[(idx / 5 + stage) % 4]);
  int w = 668 + pick(44), h = 365 + pick(76);
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN;
  RECT rc = {0, 0, px(w), px(h)};
  if (!normal || !AdjustWindowRect(&rc, style, FALSE))
    fail("font or rect");
  const WCHAR *titles[] = {L"Журнал склада", L"Маршрутный лист",
                           L"Реестр смет"};
  int left = demo && GetSystemMetrics(SM_CXSCREEN) >= 1880 ? 932 : 8;
  window = CreateWindowW(fixture_class, titles[stage], style, left,
                         78 + stage * 60, rc.right - rc.left,
                         rc.bottom - rc.top, NULL, NULL, instance, NULL);
  if (!window)
    fail("parent");
  grid =
      control(WC_LISTVIEWW, L"",
              LVS_REPORT | LVS_SINGLESEL | LVS_SHOWSELALWAYS | LVS_NOSORTHEADER,
              0, 0, 0, w, h, 21);
  int layout[][4] = {{0, 1, 2, 3}, {1, 0, 3, 2}, {2, 3, 1, 0},
                     {3, 0, 2, 1}, {1, 3, 0, 2}, {0, 2, 1, 3}};
  int *order = layout[(idx + stage * 2) % 6];
  SendMessageW(grid, LVM_SETEXTENDEDLISTVIEWSTYLE, 0,
               LVS_EX_FULLROWSELECT |
                   ((idx / 7 + stage) % 2 ? LVS_EX_GRIDLINES : 0));
  const WCHAR *ru[] = {L"Документ", L"Дата", L"Сумма", L"Отдел"};
  const WCHAR *en[] = {L"Reference", L"Date", L"Amount", L"Branch"};
  int spans[] = {192, 155, 154, w - 529};
  for (int i = 0; i < 4; i++) {
    int j = order[i];
    if (j < 3)
      columns[j] = i;
    if (j == 2)
      value_col = i;
    LVCOLUMNW c = {.mask = LVCF_TEXT | LVCF_FMT | LVCF_WIDTH,
                   .cx = px(spans[j]),
                   .fmt = (j == 2 && i > 0 && idx % 3) ? LVCFMT_RIGHT
                                                       : LVCFMT_LEFT,
                   .pszText = (WCHAR *)(eng ? en : ru)[j]};
    if ((int)SendMessageW(grid, LVM_INSERTCOLUMNW, i, (LPARAM)&c) != i)
      fail("column");
  }
  int dot = (idx + stage) % 2;
  amount_string(substituted, cents ^ 1, unit, dot);
  for (int i = 0; i < n; i++) {
    int number = key + (i - pos) * 2;
    int when = 1 + pick(4100), cost = 1001234 + pick(8754321);
    if (i == pos - 1 || i == pos + 1) {
      when = day;
      cost = cents;
    }
    if (i == pos) {
      when = day;
      cost = cents;
      if (kind == 1 || kind == 3)
        when = day % 28 == 27 ? day - 1 : day + 1;
      if (kind == 2 || kind == 3)
        cost = cents ^ 1;
      if (kind == 4)
        number = key ^ 1;
    }
    if (i == pos + 1 && kind == 5)
      number = key;
    if (i == pos + 1 && kind == 6) {
      number = key;
      when = day + 1;
    }
    WCHAR id[40], extra[40];
    swprintf(id, 40, L"%ls %05d", word, number);
    date_string(date, when, (iso + stage) % 2);
    amount_string(amount, cost, unit, dot);
    if (i == pos) {
      if (kind == 7)
        amount_string(amount, cost, unit[0] ? L"" : L" $", dot);
      if (kind == 8) {
        wcscpy(extra, amount);
        swprintf(amount, 40, L"-%ls", extra);
      }
      if (kind == 9)
        wcscpy(date, L"");
      if (kind == 11)
        swprintf(id, 40, L"%ls %05d0", word, number);
      if (kind == 12) {
        wcscpy(extra, amount);
        swprintf(amount, 40, L"1%ls", extra);
      }
      if (kind == 13)
        wcscpy(amount, L"");
    }
    WCHAR *fields[] = {id, date, amount,
                       eng ? (i % 2 ? L"North" : L"Centre")
                           : (i % 2 ? L"Север" : L"Центр")};
    for (int j = 0; j < 4; j++)
      data(i, j, fields[order[j]]);
  }
  if (demo) {
    filled = 1;
    list_base =
        (WNDPROC)SetWindowLongPtrW(grid, GWLP_WNDPROC, (LONG_PTR)pointer);
    if (!list_base)
      fail("subclass");
  }
  ShowWindow(window, demo ? SW_SHOW : SW_SHOWNOACTIVATE);
  pump();
  check_list();
  char encoded[320];
  if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, goal, -1, encoded,
                           sizeof(encoded), NULL, NULL))
    fail("label");
  printf("LABEL %s\n", encoded);
  fflush(stdout);
}

static int width, height;
static unsigned char *before, *again;
static size_t bytes;
static void render(unsigned char *dest) {
  check_list();
  RedrawWindow(grid, NULL, NULL,
               RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN | RDW_ERASE);
  pump();
  check_list();
  HDC dc = GetDC(grid), mem = CreateCompatibleDC(dc);
  BITMAPINFO d = {0};
  d.bmiHeader.biSize = sizeof(d.bmiHeader);
  d.bmiHeader.biWidth = width;
  d.bmiHeader.biHeight = -height;
  d.bmiHeader.biPlanes = 1;
  d.bmiHeader.biBitCount = 32;
  unsigned char *pixels = NULL;
  HBITMAP bmp =
      CreateDIBSection(dc, &d, DIB_RGB_COLORS, (void **)&pixels, NULL, 0);
  if (!bmp || !mem || !dc || !pixels)
    fail("bitmap");
  HGDIOBJ prev = SelectObject(mem, bmp);
  if (!prev || !PatBlt(mem, 0, 0, width, height, WHITENESS) ||
      !PrintWindow(grid, mem, PW_CLIENTONLY))
    fail("pixels");
  GdiFlush();
  memcpy(dest, pixels, bytes);
  SelectObject(mem, prev);
  DeleteObject(bmp);
  DeleteDC(mem);
  ReleaseDC(grid, dc);
}

static void image(void) {
  render(before);
  printf("FRAME %d %d\n", width, height);
  if (fwrite(before, 1, bytes, stdout) != bytes || fflush(stdout))
    fail("image pipe");
}

static void finish(void) {
  free(before);
  free(again);
  before = again = NULL;
  if (!DestroyWindow(window))
    fail("destroy");
  grid = window = NULL;
  pump();
  DeleteObject(normal);
  normal = NULL;
}

static void attempt(int x, int y) {
  if (x < 0 || y < 0 || x >= width || y >= height)
    fail("bounds");
  if (test_mode == STALE)
    substitute();
  render(again);
  if (memcmp(before, again, bytes))
    puts("RESULT stale");
  else {
    check_list();
    LPARAM p = MAKELPARAM(x, y);
    if (!PostMessageW(grid, WM_LBUTTONDOWN, MK_LBUTTON, p) ||
        !PostMessageW(grid, WM_LBUTTONUP, 0, p))
      fail("local messages");
    pump();
    check_list();
    int selected = ListView_GetNextItem(grid, -1, LVNI_SELECTED);
    printf("RESULT %s\n", !test_mode && selected == pos && picked == pos
                              ? "clicked"
                          : selected < 0 ? "miss"
                                         : "wrong");
  }
  image();
  finish();
}

/* Grade all three proposed coordinates only when the caller commits to a
 * terminal decision. No index, text, or expected coordinate is returned. */
static void resolve(int select_row, int *points) {
  check_list();
  int valid = (test_mode == 0 || test_mode == STALE);
  for (int i = 0; i < 3; ++i) {
    int x = points[2 * i], y = points[2 * i + 1];
    if (x < 0 || y < 0 || x >= width || y >= height)
      fail("point");
    LVHITTESTINFO hit = {.pt = {x, y}};
    int row = (int)SendMessageW(grid, LVM_SUBITEMHITTEST, 0, (LPARAM)&hit);
    valid = valid && row == pos && hit.iSubItem == columns[i];
  }
  puts(valid ? "PROOF match" : "PROOF wrong");
  if (select_row)
    attempt(points[0], points[1]);
  else {
    puts("RESULT skip");
    fflush(stdout);
    finish();
  }
}

int wmain(int argc, WCHAR **argv) {
  if (_setmode(_fileno(stdin), _O_BINARY) < 0 ||
      _setmode(_fileno(stdout), _O_BINARY) < 0)
    fail("pipes");
  SetProcessDPIAware();
  instance = GetModuleHandle(NULL);
  INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_LISTVIEW_CLASSES};
  if (!InitCommonControlsEx(&ic))
    fail("list view");
  swprintf(fixture_class, 80, L"ShiroCompare_%lu", GetCurrentProcessId());
  WNDCLASSW wc = {.lpfnWndProc = receive,
                  .hInstance = instance,
                  .lpszClassName = fixture_class,
                  .hbrBackground = (HBRUSH)(COLOR_WINDOW + 1)};
  if (!RegisterClassW(&wc))
    fail("class");
  if (argc == 6 && !wcscmp(argv[1], L"demo")) {
    begin(0, _wtoi(argv[2]), _wtoi(argv[3]), _wtoi(argv[4]), _wtoi(argv[5]), 1);
    SetFocus(grid);
    MSG msg;
    while (IsWindow(window) && GetMessageW(&msg, NULL, 0, 0) > 0) {
      TranslateMessage(&msg);
      DispatchMessageW(&msg);
    }
    return 0;
  }
  if (argc != 1)
    return 1;
  char line[100];
  while (fgets(line, sizeof(line), stdin)) {
    int a, b, c, d, e = 0, points[6];
    if (!strcmp(line, "Q\n"))
      break;
    if (!grid && sscanf(line, "N %d %d %d %d %d", &a, &b, &c, &d, &e) >= 4) {
      begin(a, b, c, d, e, 0);
      RECT r;
      if (!GetClientRect(grid, &r) || r.right < 300 || r.bottom < 200 ||
          r.right > 960 || r.bottom > 720)
        fail("size");
      width = r.right;
      height = r.bottom;
      bytes = 4u * width * height;
      before = malloc(bytes);
      again = malloc(bytes);
      if (!before || !again)
        fail("buffers");
      image();
    } else if (!grid)
      fail("session");
    else if (!strcmp(line, "S\n")) {
      puts("RESULT skip");
      fflush(stdout);
      finish();
    } else if (sscanf(line, "W %d", &a) == 1 && a >= -8 && a <= 8 && a) {
      check_list();
      POINT p = {width / 2, height / 2};
      ClientToScreen(grid, &p);
      SendMessageW(grid, WM_MOUSEWHEEL, MAKEWPARAM(0, a * WHEEL_DELTA),
                   MAKELPARAM(p.x, p.y));
      image();
    } else if (sscanf(line, "V %d %d %d %d %d %d %d", &a, &points[0],
                      &points[1], &points[2], &points[3], &points[4],
                      &points[5]) == 7 && (a == 0 || a == 1))
      resolve(a, points);
    else if (sscanf(line, "C %d %d", &a, &b) == 2)
      attempt(a, b);
    else
      fail("instruction");
  }
  if (grid)
    finish();
  return 0;
}
