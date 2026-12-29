/* Twelve new Win32 signs, captured inside our own window for later projection.
 * No desktop image, screen DC, application files, mouse or keyboard access. */
#define wmain previous_fixture_entry
#include "window_win32.c"
#undef wmain

static const WCHAR *subjects[] = {L"Партия",  L"Ticket", L"Билет", L"Part",
                                  L"Пропуск", L"Bill",   L"Номер", L"Stock",
                                  L"Группа",  L"Door",   L"Карта", L"Lot"};
static WCHAR labels[8][60];

static void row(int i, const char *kind, int x, int y, int wide, int tall) {
  HWND object =
      control(L"STATIC", labels[i], SS_NOPREFIX | SS_CENTER | SS_CENTERIMAGE, 0,
              x, y, wide, tall, 60 + i);
  mark(object, 60 + i, 0, kind, labels[i]);
}

static void panel(int page) {
  state = 0x15813759u ^ (page + 1u) * 0xf3c6682du;
  scale = (page / 2) % 2 == 0 ? 100 : 125;
  int id = 2000 + pick(6400);
  int extra = 1000 + pick(8999);
  int pair = id % 10 == 9 ? id - 1 : id + 1;
  int shuffled[] = {id, pair, id + 97, id - 113};
  shuffle(shuffled, 4);
  for (int i = 0; i < 4; i++)
    swprintf(labels[i], 60, L"%ls %04d", subjects[page], shuffled[i]);
  swprintf(labels[4], 60, page % 2 ? L"Code %04d" : L"Код %04d", extra);
  swprintf(labels[5], 60, page % 2 ? L"Code %04d" : L"Код %04d", extra);
  swprintf(labels[6], 60, page % 2 ? L"Zone %04d" : L"Зона %04d", extra);
  swprintf(labels[7], 60, page % 2 ? L"Zone %04d / %04d" : L"Зона %04d / %04d",
           extra, id);
  int w = 672, h = 378;
  normal = CreateFontW(-px(24 + pick(4)), 0, 0, 0,
                       page % 3 == 0 ? FW_BOLD : FW_NORMAL, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE,
                       page % 3 == 1 ? L"Tahoma" : L"Arial");
  if (!normal)
    fail("font");
  RECT bounds = {0, 0, px(w), px(h)};
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  if (!AdjustWindowRect(&bounds, style, FALSE))
    fail("geometry");
  window =
      CreateWindowExW(0, fixture_class, L"Учебная панель", style, 10, 10,
                      bounds.right - bounds.left, bounds.bottom - bounds.top,
                      NULL, NULL, instance, NULL);
  if (!window)
    fail("panel");
  nitems = 0;
  int flip = pick(2);
  int order[] = {4, 5, 6, 7};
  shuffle(order, 4);
  int y = 33 + pick(21);
  for (int j = 0; j < 4; j++) {
    row(j, "id", flip ? 346 : 16, y + j * 77, 310, 52);
    row(order[j],
        order[j] == 7   ? "pair"
        : order[j] == 6 ? "subphrase"
                        : "duplicate",
        flip ? 16 : 346, y + j * 77, 310, 52);
  }
  control(L"STATIC", L"", SS_ETCHEDVERT, 0, 334, 15, 3, 348, 20);
  ShowWindow(window, SW_SHOWNOACTIVATE);
  RedrawWindow(window, NULL, NULL,
               RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN);
  pump();
  measure(page);
}

int wmain(int argc, WCHAR **argv) {
  if (argc != 3 || wcscmp(argv[1], L"signs") || wcscmp(argv[2], L"12"))
    return 1;
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  swprintf(fixture_class, 80, L"ShiroContrast_%lu", GetCurrentProcessId());
  WNDCLASSEXW k = {0};
  k.cbSize = sizeof(k);
  k.lpfnWndProc = handle;
  k.hInstance = instance;
  k.lpszClassName = fixture_class;
  k.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
  if (!RegisterClassExW(&k))
    fail("register");
  FILE *out = fopen("controls.tsv", "wb");
  if (!out)
    fail("output");
  for (int page = 0; page < 12; ++page) {
    panel(page);
    log_page(out, page);
    capture(page, 0);
    DestroyWindow(window);
    pump();
    DeleteObject(normal);
  }
  if (!UnregisterClassW(fixture_class, instance) || fclose(out))
    fail("end");
  return 0;
}
