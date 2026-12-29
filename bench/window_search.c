/* Separate family of user32 search panels, rendered by the operating system.
 * Only fictional data and process-local input to the test controls. */
#define wmain original_dialog_main
#include "window_win32.c"
#undef wmain

static void form_search(int trial, int index) {
  state = 0xd2d64c3bu ^ ((index + 1u + trial * 81u) * 0x51e887b5u);
  int group = index % 3, type = (index / 3) % 4;
  int ru = group != 0;
  int unrelated = type == 3;
  int both = type != 0;
  int count = both ? 2 : 1;
  int above = (index / 12) % 3 == 1;
  int reverse = both && (index / 12) % 3 == 2;
  int ws = 430 + pick(160), x = 10 + pick(19), y = 17 + pick(22);
  int gap = 4 + pick(15), row = (above ? 46 : 30) + pick(7);
  int button_w = 111 + pick(23);
  int bw = ws - button_w - x;
  int cap = 102 + pick(24);
  int entry_left = x + (above ? 0 : cap);
  int entry_width = bw - entry_left - gap;
  int bottom = y + row * count + 15;
  int height = max(bottom + 102, y + 155);
  scale = (int[]){100, 110, 115, 125, 135}[pick(5)];
  int font = 11 + pick(4);
  normal = CreateFontW(
      -px(font), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
      OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
      (index / 3) % 2 ? ANTIALIASED_QUALITY : NONANTIALIASED_QUALITY,
      DEFAULT_PITCH | FF_DONTCARE, (index / 12) % 2 ? L"Arial" : L"Tahoma");
  if (!normal)
    fail("font");
  RECT rc = {0, 0, px(ws), px(height)};
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  AdjustWindowRectEx(&rc, style, 0, WS_EX_DLGMODALFRAME);
  window = CreateWindowExW(WS_EX_DLGMODALFRAME, fixture_class, L"Shiro Search",
                           style, 10, 10, rc.right - rc.left,
                           rc.bottom - rc.top, NULL, NULL, instance, NULL);
  if (!window)
    fail("search window");
  nitems = 0;
  const WCHAR *captions[3][2] = {{L"Find what", L"Replace with"},
                                 {L"Что", L"Чем"},
                                 {L"Образец", L"Заменить на"}};
  for (int j = 0; j < count; j++) {
    int target = reverse ? 1 - j : j;
    const WCHAR *caption = captions[group][target];
    if (unrelated)
      caption =
          target ? (ru ? L"Цвет" : L"Color") : (ru ? L"Версия" : L"Version");
    int origin = y + j * row;
    WCHAR text[60];
    swprintf(text, 60, L"%ls:", caption);
    text_at(text, x, origin, above ? entry_width : cap - 6, above ? 18 : 22,
            !above && index % 2 == 1);
    HWND entry = control(
        L"EDIT", L"", WS_TABSTOP | ES_AUTOHSCROLL, WS_EX_CLIENTEDGE, entry_left,
        origin + (above ? 18 : 0), entry_width, 22, 301 + target);
    mark(entry, 301 + target, 0,
         unrelated ? "empty" : (target ? "edit-replace" : "edit-find"),
         caption);
  }
  button(ru ? L"Найти далее" : L"Find next", bw, y, button_w, 22, 405, 0);
  if (both) {
    button(ru ? L"Заменить" : L"Replace", bw, y + 29, button_w, 22, 406, 0);
    button(ru ? L"Заменить все" : L"Replace all", bw, y + 58, button_w, 22, 407,
           0);
  }
  button(ru ? L"Отмена" : L"Cancel", bw, y + 91, button_w, 22, 408, 0);
  const WCHAR *first = ru ? L"С учетом регистра" : L"Match case";
  const WCHAR *second = ru ? L"Только слово целиком" : L"Match whole word only";
  if (unrelated) {
    first = ru ? L"Различать фон" : L"Use pattern";
    second = ru ? L"Только этот лист" : L"Current page";
  }
  control(L"BUTTON", first, BS_AUTOCHECKBOX, 0, x, bottom, bw - x - gap, 23,
          440);
  control(L"BUTTON", second, BS_AUTOCHECKBOX, 0, x, bottom + 26, bw - x - gap,
          23, 441);
  ShowWindow(window, SW_SHOWNORMAL);
  UpdateWindow(window);
  SetFocus(window);
  RedrawWindow(window, NULL, NULL,
               RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN | RDW_ERASE);
  pump();
  measure(index);
}
int wmain(int argc, WCHAR **argv) {
  if (argc != 3 && argc != 4)
    return 1;
  int trial = !wcscmp(argv[1], L"test") ? 1 : !wcscmp(argv[1], L"dev") ? 0 : -1;
  int count = _wtoi(argv[2]);
  if (trial < 0 || count < 1 || count > 36)
    return 1;
  if (argc == 4) {
    FILE *points = _wfopen(argv[3], L"r");
    if (!points)
      fail("replay");
    char buf[128];
    while (fgets(buf, sizeof(buf), points)) {
      if (nattempts >= MAX_REPLAYS)
        fail("replay capacity");
      Attempt *a = &attempts[nattempts++];
      if (sscanf(buf, "%d%d%d%d", &a->page, &a->index, &a->x, &a->y) != 4 ||
          a->page < 0 || a->page >= count)
        fail("replay record");
    }
    fclose(points);
  }
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  swprintf(fixture_class, 80, L"ShiroSearch_%lu", GetCurrentProcessId());
  WNDCLASSEXW cls = {0};
  cls.cbSize = sizeof(cls);
  cls.hInstance = instance;
  cls.lpfnWndProc = handle;
  cls.lpszClassName = fixture_class;
  cls.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
  if (!RegisterClassExW(&cls))
    fail("search class");
  FILE *output =
      fopen(argc == 4 ? "replay-controls.tsv" : "controls.tsv", "wb");
  FILE *events = argc == 4 ? fopen("events.tsv", "wb") : NULL;
  if (!output || (argc == 4 && !events))
    fail("output");
  for (int index = 0; index < count; index++) {
    form_search(trial, index);
    log_page(output, index);
    if (events)
      replay(events, index);
    else
      capture(index, 0);
    DestroyWindow(window);
    pump();
    DeleteObject(normal);
  }
  if (events)
    fclose(events);
  fclose(output);
  UnregisterClassW(fixture_class, instance);
  return 0;
}
