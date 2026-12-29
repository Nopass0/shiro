/* Extra synthetic Win32 panels. Reuse the frozen fixture's primitives for
 * creating, rendering and measuring controls without changing its evaluator. */
#define wmain original_dialog_main
#include "window_win32.c"
#undef wmain

static const Label settings[3][12] = {{{L"Format", L"Формат"},
                                       {L"Language", L"Язык"},
                                       {L"Paper", L"Бумага"},
                                       {L"Layout", L"Макет"},
                                       {L"Color", L"Цвет"},
                                       {L"Category", L"Категория"},
                                       {L"Visible", L"Видимый"},
                                       {L"Merge cells", L"Объединить"},
                                       {L"Borders", L"Границы"},
                                       {L"Flat", L"Плоский"},
                                       {L"Normal", L"Обычный"},
                                       {L"Hidden", L"Скрытый"}},
                                      {{L"Workspace", L"Область"},
                                       {L"Target", L"Цель"},
                                       {L"Location", L"Расположение"},
                                       {L"Size", L"Размер"},
                                       {L"Font", L"Шрифт"},
                                       {L"Style", L"Стиль"},
                                       {L"Underline", L"Подчеркнуть"},
                                       {L"Overline", L"Надчеркнуть"},
                                       {L"Margins", L"Отступы"},
                                       {L"Brief", L"Кратко"},
                                       {L"Extended", L"Расширенно"},
                                       {L"Plain", L"Простой"}},
                                      {{L"Package type", L"Тип пакета"},
                                       {L"Quantity", L"Количество"},
                                       {L"Unit", L"Единица"},
                                       {L"Month", L"Месяц"},
                                       {L"Priority", L"Приоритет"},
                                       {L"Region", L"Регион"},
                                       {L"Include date", L"Включить дату"},
                                       {L"Include time", L"Включить время"},
                                       {L"Keep notes", L"Оставить заметки"},
                                       {L"Compact", L"Сжато"},
                                       {L"Medium", L"Средний"},
                                       {L"Large", L"Крупный"}}};

static void render(int part, int index) {
  state = 0x8bc56531u ^ ((index + 3u + part * 513u) * 0x29923fbdu);
  int compact = part == 2 ? index % 3 != 1 : index % 4 == 3;
  lang = (index + index / 4) % 2;
  scale = (int[]){100, 110, 120, 125, 135}[pick(5)];
  int width = 465 + pick(175), x = 15 + pick(16);
  int top = 25 + pick(24);
  int step = compact ? 29 + pick(4) : 38 + pick(9);
  int height = top + 4 * step + 139;
  int font = 11 + pick(4);
  normal = CreateFontW(-px(font), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       index % 3 ? ANTIALIASED_QUALITY : NONANTIALIASED_QUALITY,
                       DEFAULT_PITCH | FF_DONTCARE,
                       part == 2 && index % 2 ? L"Arial" : L"Tahoma");
  if (!normal)
    fail("selection font");
  RECT rc = {0, 0, px(width), px(height)};
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  AdjustWindowRectEx(&rc, style, 0, WS_EX_DLGMODALFRAME);
  window = CreateWindowExW(WS_EX_DLGMODALFRAME, fixture_class, L"Shiro choices",
                           style, 10, 10, rc.right - rc.left,
                           rc.bottom - rc.top, NULL, NULL, instance, NULL);
  if (!window)
    fail("selection window");
  nitems = 0;
  int ids[6] = {0, 1, 2, 3, 4, 5};
  shuffle(ids, 6);
  int cap = 130 + pick(35);
  text_at(lang ? L"Параметры" : L"Settings", x, 2, width - 2 * x, 20, FALSE);
  int edit = pick(4);
  for (int j = 0; j < 4; j++) {
    int y = top + j * step, id = 200 + j;
    int span = width - 2 * x - cap - (j % 2 == 0 ? 74 : 0);
    const WCHAR *name = label(&settings[part][ids[j]]);
    WCHAR caption[64];
    swprintf(caption, 64, L"%ls:", name);
    text_at(caption, x, y, cap - 7, 22, index % 3 == 1);
    if (j == edit) {
      HWND child = control(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP,
                           WS_EX_CLIENTEDGE, x + cap, y, span, 21, id);
      mark(child, id, 0, "negative", name);
    } else {
      int kind = ((j + index) % 2 == 0) ? CBS_DROPDOWN : CBS_DROPDOWNLIST;
      HWND child = control(L"COMBOBOX", L"",
                           kind | CBS_HASSTRINGS | WS_VSCROLL | WS_TABSTOP, 0,
                           x + cap, y, span, 128, id);
      SendMessageW(child, CB_ADDSTRING, 0, (LPARAM)(lang ? L"Авто" : L"Auto"));
      SendMessageW(child, CB_ADDSTRING, 0,
                   (LPARAM)(lang ? L"Вручную" : L"Manual"));
      if (index % 4 || kind == CBS_DROPDOWNLIST)
        SendMessageW(child, CB_SETCURSEL, index % 2, 0);
      mark(child, id, 0, "select", name);
    }
    if (j % 2 == 0)
      button(lang ? L"Ещё" : L"More", x + cap + span + 7, y, 67, 22, 400 + j,
             0);
  }
  int classes[3] = {0, 1, 2}, modes[3] = {0, 1, 2};
  shuffle(classes, 3);
  shuffle(modes, 3);
  int y = top + 4 * step + 4;
  for (int col = 0; col < 2; col++) {
    int radio = col ^ (int)(index % 2);
    for (int i = 0; i < 3; i++) {
      int id = 500 + col * 10 + i;
      const WCHAR *name =
          label(&settings[part][radio ? 9 + modes[i] : 6 + classes[i]]);
      int align = (part == 2 && index % 4 == 1) ? 9 : 0;
      HWND child = control(L"BUTTON", name,
                           WS_TABSTOP | (i ? 0 : WS_GROUP) |
                               (radio ? BS_AUTORADIOBUTTON : BS_AUTOCHECKBOX),
                           0, x + col * (width / 2) + align, y + 24 * i,
                           width / 2 - 2 * x - align, 21, id);
      if (i == (index + col) % 3)
        SendMessageW(child, BM_SETCHECK, BST_CHECKED, 0);
      mark(child, id, 0, radio ? "radio" : "check", name);
    }
  }
  button(lang ? L"Назад" : L"Back", width - 206, y + 83, 86, 24, 601, 0);
  button(lang ? L"Далее" : L"Next", width - 108, y + 83, 86, 24, 602, 0);
  ShowWindow(window, SW_SHOWNORMAL);
  UpdateWindow(window);
  SetFocus(window);
  RedrawWindow(window, NULL, NULL,
               RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN | RDW_ERASE);
  pump();
  measure(index);
  for (int j = 0; j < nitems; j++) {
    Item *item = &items[j];
    if (!strcmp(item->role, "select")) {
      COMBOBOXINFO info = {0};
      info.cbSize = sizeof(info);
      if (!GetComboBoxInfo(item->handle, &info))
        fail("combo arrow bounds");
      RECT box = info.rcButton;
      MapWindowPoints(item->handle, window, (POINT *)&box, 2);
      if (box.left < item->rect.left || box.right > item->rect.right ||
          box.top < item->rect.top || box.bottom > item->rect.bottom ||
          box.right - box.left < 5 || box.bottom - box.top < 5)
        fail("invalid combo info");
      item->rect = box;
    }
  }
}
static void replay_panel(FILE *out, int index) {
  for (int j = 0; j < nattempts; j++) {
    Attempt a = attempts[j];
    if (a.page != index)
      continue;
    if (a.index < 0 || a.index >= nitems)
      fail("bad panel target");
    Item *item = &items[a.index];
    if (!strcmp(item->role, "negative"))
      fail("negative input");
    POINT point = {a.x, a.y};
    int ok = 0;
    HWND h = ChildWindowFromPointEx(window, point,
                                    CWP_SKIPINVISIBLE | CWP_SKIPDISABLED);
    if (h == item->handle && IsChild(window, h) &&
        PtInRect(&item->rect, point)) {
      int choice = !strcmp(item->role, "select");
      if (!choice)
        SendMessageW(h, BM_SETCHECK, BST_UNCHECKED, 0);
      MapWindowPoints(window, h, &point, 1);
      if (!PostMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON,
                        MAKELPARAM(point.x, point.y)) ||
          !PostMessageW(h, WM_LBUTTONUP, 0, MAKELPARAM(point.x, point.y)))
        fail("panel messages");
      pump();
      if (choice) {
        ok = !!SendMessageW(h, CB_GETDROPPEDSTATE, 0, 0);
        SendMessageW(h, CB_SHOWDROPDOWN, FALSE, 0);
      } else
        ok = SendMessageW(h, BM_GETCHECK, 0, 0) == BST_CHECKED;
      SetFocus(window);
      pump();
    }
    fprintf(out, "%d\t%d\t%d\t0\n", index, a.index, ok);
  }
}
int wmain(int argc, WCHAR **argv) {
  if (argc != 3 && argc != 4)
    return 1;
  int split = !wcscmp(argv[1], L"train")  ? 0
              : !wcscmp(argv[1], L"dev")  ? 1
              : !wcscmp(argv[1], L"test") ? 2
                                          : -1;
  int count = _wtoi(argv[2]);
  if (split < 0 || count <= 0 || count > 96)
    return 1;
  if (argc == 4) {
    FILE *in = _wfopen(argv[3], L"r");
    if (!in)
      fail("panel replay file");
    char row[120];
    while (fgets(row, sizeof(row), in)) {
      if (nattempts >= MAX_REPLAYS)
        fail("too many inputs");
      Attempt *a = &attempts[nattempts++];
      if (sscanf(row, "%d%d%d%d", &a->page, &a->index, &a->x, &a->y) != 4 ||
          a->page < 0 || a->page >= count)
        fail("panel replay row");
    }
    fclose(in);
  }
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  swprintf(fixture_class, 80, L"ShiroTestSelect_%lu", GetCurrentProcessId());
  WNDCLASSEXW cls = {0};
  cls.cbSize = sizeof(cls);
  cls.lpfnWndProc = handle;
  cls.hInstance = instance;
  cls.lpszClassName = fixture_class;
  cls.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
  if (!RegisterClassExW(&cls))
    fail("selection class");
  FILE *layout =
      fopen(argc == 4 ? "replay-controls.tsv" : "controls.tsv", "wb");
  FILE *events = argc == 4 ? fopen("events.tsv", "wb") : NULL;
  if (!layout || (argc == 4 && !events))
    fail("selection outputs");
  for (int i = 0; i < count; i++) {
    render(split, i);
    log_page(layout, i);
    if (events)
      replay_panel(events, i);
    else
      capture(i, 0);
    DestroyWindow(window);
    pump();
    DeleteObject(normal);
  }
  if (events)
    fclose(events);
  fclose(layout);
  UnregisterClassW(fixture_class, instance);
  return 0;
}
