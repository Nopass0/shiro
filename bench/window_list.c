/* Interactive visual-search exercise. Use only private, fictional ListView
 * windows created by this process. No desktop readback, focus stealing, global
 * input, shell, access to user files or application integration.
 *
 * Commands on stdin. Start a new case with N, move the wheel with W,
 * jump to either end with H or B, and try an image-local click with C.
 * S skips.
 * Only the requested text and an image are returned until a decision.
 */
#define wmain unused_controls_entry
#include "window_win32.c"
#undef wmain
#include <fcntl.h>
#include <io.h>

enum { ROW_LIMIT = 2048, CASE_LIMIT = 80, STEP_LIMIT = 2048 };
static HWND list;
static int index_for_grading, notification, steps, challenge;
static WCHAR prompt[96], names[ROW_LIMIT][96], second[ROW_LIMIT][48];
static int width, height, mode, active;
static unsigned char *latest, *sample;
static size_t bytes;

static LRESULT CALLBACK list_handler(HWND hwnd, UINT msg, WPARAM w, LPARAM l) {
  if (msg == WM_NOTIFY && list) {
    NMHDR *event = (NMHDR *)l;
    if (event && event->hwndFrom == list && event->code == (UINT)NM_CLICK) {
      NMITEMACTIVATE *mouse = (NMITEMACTIVATE *)l;
      notification = mouse->iItem;
    }
  }
  return handle(hwnd, msg, w, l);
}

static void check_owned(void) {
  DWORD owner = 0, child = 0;
  if (!window || !list || !IsWindow(window) || !IsWindow(list) ||
      !IsWindowVisible(window) || !IsWindowVisible(list) ||
      GetParent(list) != window || !IsChild(window, list) ||
      GetWindowThreadProcessId(window, &owner) != GetCurrentThreadId() ||
      GetWindowThreadProcessId(list, &child) != GetCurrentThreadId() ||
      owner != GetCurrentProcessId() || child != owner)
    fail("private ListView unavailable");
}

static void render(unsigned char *target) {
  check_owned();
  RedrawWindow(list, NULL, NULL,
               RDW_INVALIDATE | RDW_ERASE | RDW_UPDATENOW | RDW_ALLCHILDREN);
  pump();
  check_owned();
  RECT rect;
  if (!GetClientRect(list, &rect) || rect.right != width ||
      rect.bottom != height)
    fail("view resized");
  BITMAPINFO info = {0};
  info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  info.bmiHeader.biWidth = width;
  info.bmiHeader.biHeight = -height;
  info.bmiHeader.biPlanes = 1;
  info.bmiHeader.biBitCount = 32;
  info.bmiHeader.biCompression = BI_RGB;
  HDC src = GetDC(list), dest = CreateCompatibleDC(src);
  unsigned char *bits = NULL;
  HBITMAP map =
      CreateDIBSection(src, &info, DIB_RGB_COLORS, (void **)&bits, NULL, 0);
  if (!src || !dest || !map || !bits)
    fail("bitmap");
  HGDIOBJ prev = SelectObject(dest, map);
  if (!prev || !PatBlt(dest, 0, 0, width, height, WHITENESS) ||
      !PrintWindow(list, dest, PW_CLIENTONLY))
    fail("PrintWindow own list");
  GdiFlush();
  memcpy(target, bits, bytes);
  SelectObject(dest, prev);
  DeleteObject(map);
  DeleteDC(dest);
  ReleaseDC(list, src);
}

static void show(void) {
  render(latest);
  printf("FRAME %d %d\n", width, height);
  if (fwrite(latest, 1, bytes, stdout) != bytes || fflush(stdout))
    fail("frame pipe");
}

static void column(int n, const WCHAR *text, int w) {
  LVCOLUMNW desc = {0};
  desc.mask = LVCF_WIDTH | LVCF_TEXT | LVCF_FMT;
  desc.fmt = LVCFMT_LEFT;
  desc.pszText = (WCHAR *)text;
  desc.cx = w;
  if ((int)SendMessageW(list, LVM_INSERTCOLUMNW, (WPARAM)n, (LPARAM)&desc) != n)
    fail("list column");
}

static void insert(int row, int subitem, WCHAR *text) {
  LVITEMW desc = {0};
  desc.mask = LVIF_TEXT;
  desc.iItem = row;
  desc.iSubItem = subitem;
  desc.pszText = text;
  if (!subitem) {
    if ((int)SendMessageW(list, LVM_INSERTITEMW, 0, (LPARAM)&desc) != row)
      fail("insert row");
  } else if (!SendMessageW(list, LVM_SETITEMTEXTW, (WPARAM)row,
                           (LPARAM)&desc)) {
    fail("set row");
  }
}

static void begin_case(int split, int index, int n, int action) {
  if (active || index < 0 || index >= CASE_LIMIT || n < 55 || n > ROW_LIMIT ||
      action < 0 || action > 3)
    fail("invalid case");
  active = 1;
  mode = action;
  steps = 0;
  notification = -1;
  state = (split ? 0x70537a41u : 0x36da98efu) ^ (0x465bba97u * (index + 1u));
  const WCHAR *prefixes[] = {L"Отгрузка", L"Delivery", L"Смета",  L"Station",
                             L"Заявка",   L"Report",   L"Резерв", L"Transit"};
  const WCHAR *prefix = prefixes[(split ? 4 : 0) + index % 4];
  int base = pick(88000) + 10000;
  int target = 11000 + pick(76000);
  int where = (index / 4) % 3;
  int pos = where == 0 ? n - 8 - pick(6)
                       : (where == 1 ? n / 2 + pick(5) : n / 4 + pick(3));
  int codes[ROW_LIMIT];
  for (int i = 0; i < n; i++) {
    int number = (base + 1777 * i) % 90000 + 10000;
    while (1) {
      int collision = (number >= target - 2 && number <= target + 2);
      for (int k = 0; k < i; k++)
        if (number == codes[k])
          collision = 1;
      if (!collision)
        break;
      number = 10000 + (number + 1) % 90000;
    }
    codes[i] = number;
  }
  codes[2] = target - 1;
  codes[n - 3] = target + 1;
  codes[pos - 1] = target + 2;
  codes[pos + 1] = target - 2;
  if (mode != 1)
    codes[pos] = target;
  if (mode == 2)
    codes[8] = target;
  swprintf(prompt, 96, L"%ls %05d", prefix, target);
  index_for_grading = mode == 0 ? pos : -1;
  challenge = pos;
  for (int i = 0; i < n; i++) {
    swprintf(names[i], 96, L"%ls %05d", prefix, codes[i]);
    int units = 11 + pick(87);
    int cents = pick(1000);
    int fraction = pick(100);
    swprintf(second[i], 48, L"%d %03d,%02d", units, cents, fraction);
  }

  scale = (index % 4 >= 2) ? 125 : 100;
  int w = 490 + pick(74), h = 419 + pick(33);
  int font = 18 + pick(3);
  normal = CreateFontW(-px(font), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE,
                       index % 3 == 0 ? L"Tahoma" : L"Arial");
  if (!normal)
    fail("font");
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  RECT rc = {0, 0, px(w), px(h)};
  if (!AdjustWindowRect(&rc, style, FALSE))
    fail("list bounds");
  window = CreateWindowExW(0, fixture_class, L"Учебные данные", style, 12, 12,
                           rc.right - rc.left, rc.bottom - rc.top, NULL, NULL,
                           instance, NULL);
  if (!window)
    fail("window");
  list =
      control(WC_LISTVIEWW, L"",
              LVS_REPORT | LVS_SINGLESEL | LVS_NOSORTHEADER | LVS_SHOWSELALWAYS,
              0, 0, 0, w, h, 41);
  SendMessageW(list, LVM_SETEXTENDEDLISTVIEWSTYLE, 0, LVS_EX_FULLROWSELECT);
  int first = 190 + pick(36);
  column(0, index % 2 ? L"Reference" : L"Документ", px(first));
  column(1, index % 2 ? L"Amount" : L"Сумма", px(140));
  column(2, index % 2 ? L"State" : L"Статус", px(w - first - 180));
  for (int i = 0; i < n; i++) {
    insert(i, 0, names[i]);
    insert(i, 1, second[i]);
    insert(i, 2,
           index % 2 ? (i % 2 ? L"Draft" : L"Ready")
                     : (i % 2 ? L"Учёт" : L"Готово"));
  }
  ShowWindow(window, SW_SHOWNOACTIVATE);
  pump();
  check_owned();
  if (!GetClientRect(list, &rc))
    fail("client");
  width = rc.right;
  height = rc.bottom;
  if (width < 300 || height < 200 || width > 960 || height > 720)
    fail("unexpected client size");
  bytes = (size_t)width * height * 4;
  latest = malloc(bytes);
  sample = malloc(bytes);
  if (!latest || !sample)
    fail("frame buffer");
  char label[320];
  if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, prompt, -1, label,
                           sizeof(label), NULL, NULL))
    fail("task encoding");
  printf("LABEL %s\n", label);
  show();
}

static void finish(void) {
  free(sample);
  free(latest);
  sample = latest = NULL;
  HWND parent = window;
  if (!DestroyWindow(parent))
    fail("destroy");
  window = list = NULL;
  pump();
  DeleteObject(normal);
  normal = NULL;
  active = 0;
}

static void wheel(int notches) {
  check_owned();
  if (!notches || notches < -8 || notches > 8)
    fail("wheel range");
  POINT p = {width / 2, height / 2};
  if (!ClientToScreen(list, &p))
    fail("wheel offset");
  SendMessageW(list, WM_MOUSEWHEEL, MAKEWPARAM(0, notches * WHEEL_DELTA),
               MAKELPARAM(p.x, p.y));
  pump();
  show();
}

static void attempt(int x, int y) {
  check_owned();
  if (x < 0 || y < 0 || x >= width || y >= height)
    fail("click bounds");
  if (mode == 3) {
    swprintf(names[challenge], 96, L"Archived");
    LVITEMW v = {0};
    v.iSubItem = 0;
    v.pszText = names[challenge];
    if (!SendMessageW(list, LVM_SETITEMTEXTW, (WPARAM)challenge, (LPARAM)&v))
      fail("mutation");
  }
  render(sample);
  if (memcmp(latest, sample, bytes)) {
    puts("RESULT stale");
    show();
    finish();
    return;
  }
  check_owned();
  LPARAM p = MAKELPARAM(x, y);
  notification = -1;
  if (!PostMessageW(list, WM_LBUTTONDOWN, MK_LBUTTON, p) ||
      !PostMessageW(list, WM_LBUTTONUP, 0, p))
    fail("dispatch");
  pump();
  check_owned();
  int selected = ListView_GetNextItem(list, -1, LVNI_SELECTED);
  int proper = selected >= 0 && selected == index_for_grading &&
               notification == selected;
  printf("RESULT %s\n", proper ? "clicked" : selected >= 0 ? "wrong" : "miss");
  show();
  finish();
}

int wmain(int argc, WCHAR **argv) {
  (void)argv;
  if (argc != 1)
    return 1;
  if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
      _setmode(_fileno(stdout), _O_BINARY) == -1)
    fail("pipe mode");
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_LISTVIEW_CLASSES};
  if (!InitCommonControlsEx(&ic))
    fail("list class");
  swprintf(fixture_class, 80, L"ShiroViewer_%lu", GetCurrentProcessId());
  WNDCLASSEXW wc = {0};
  wc.cbSize = sizeof(wc);
  wc.lpfnWndProc = list_handler;
  wc.hInstance = instance;
  wc.lpszClassName = fixture_class;
  wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
  if (!RegisterClassExW(&wc))
    fail("viewer class");
  char line[128];
  while (fgets(line, sizeof(line), stdin)) {
    int a, b, c, d;
    if (!strcmp(line, "Q\n"))
      break;
    if (sscanf(line, "N %d %d %d %d", &a, &b, &c, &d) == 4 &&
        (a == 0 || a == 1))
      begin_case(a, b, c, d);
    else if (!active || ++steps > STEP_LIMIT)
      fail("bad protocol or too many steps");
    else if (sscanf(line, "W %d", &a) == 1)
      wheel(a);
    else if (!strcmp(line, "H\n") || !strcmp(line, "B\n")) {
      check_owned();
      SendMessageW(list, WM_VSCROLL, line[0] == 'H' ? SB_TOP : SB_BOTTOM, 0);
      pump();
      show();
    } else if (sscanf(line, "C %d %d", &a, &b) == 2)
      attempt(a, b);
    else if (!strcmp(line, "S\n")) {
      puts("RESULT skip");
      fflush(stdout);
      finish();
    } else
      fail("command");
  }
  if (active)
    finish();
  if (!UnregisterClassW(fixture_class, instance))
    fail("unregister");
  return 0;
}
