/* Native fictional document review. Only the client of this process's
 * window is printed. No use of the desktop, user documents or system input.
 * Reuse the same control APIs and event recorder as the other fixtures.
 */
#define wmain old_fixture_main
#include "window_win32.c"
#undef wmain

static const WCHAR *const examples[3][10] = {
    {L"Смета показа", L"Редактор", L"Площадка", L"Версия", L"Оставить пометки",
     L"Показать смету", L"Буклет", L"Плакат", L"Уточнить", L"К эскизу"},
    {L"Карта выезда", L"Ответственный", L"Граница участка", L"Очередь",
     L"Прикрепить карту", L"Показать этапы", L"Разведка", L"Осмотр", L"Сверить",
     L"К заявке"},
    {L"Накладная", L"Получатель", L"Оформитель", L"Филиал", L"Включить скидку",
     L"Показать сборы", L"Поставка", L"Самовывоз", L"Согласовать",
     L"К реестру"}};
static const WCHAR *const controls[4][10] = {
    {L"Маршрутный лист", L"Диспетчер", L"Водитель", L"Пункт прибытия",
     L"Включить стоянки", L"Уточнить время", L"Туда", L"Обратно",
     L"Пересчитать", L"К рейсам"},
    {L"Ведомость выдачи", L"Хранитель", L"Сотрудник", L"Отделение",
     L"Показать остатки", L"Нужна подпись", L"Выдача", L"Возврат", L"Подобрать",
     L"К журналу"},
    {L"Отчёт за квартал", L"Проверяющий", L"Руководитель", L"Подразделение",
     L"Свернуть строки", L"Учесть премии", L"Итоги", L"Детали", L"Построить",
     L"К расчёту"},
    {L"Лист согласования", L"Исполнитель", L"Куратор", L"Очередность",
     L"Требуется печать", L"Внести поправки", L"Черновик", L"Оригинал",
     L"Обновить", L"К списку"}};

static WCHAR lines[4][48], prices[4][48];

static void render_form(int test, int index) {
  state = (test ? 0xe67149abu : 0x1f230c11u) ^ ((index + 29u) * 0x70cf6321u);
  const WCHAR *const *words = test ? controls[index % 4] : examples[index % 3];
  scale = (index / (test ? 4 : 3)) % 2 ? 125 : 100;
  int size = 15 + pick(4);
  int margin = 18 + pick(8);
  int width = 960, height = 540;
  int col = 354 + pick(42);
  int mirror = pick(2);
  int editor_x = mirror ? margin : col + 2 * margin;
  int editor_w = width - col - 3 * margin;
  int document_x = mirror ? width - margin - col : margin;
  normal = CreateFontW(-px(size), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE,
                       pick(2) ? L"Arial" : L"Tahoma");
  if (!normal)
    fail("paper font");
  RECT bounds = {0, 0, px(width), px(height)};
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  AdjustWindowRectEx(&bounds, style, 0, WS_EX_DLGMODALFRAME);
  window =
      CreateWindowExW(WS_EX_DLGMODALFRAME, fixture_class, L"Учебный документ",
                      style, 8, 8, bounds.right - bounds.left,
                      bounds.bottom - bounds.top, NULL, NULL, instance, NULL);
  if (!window)
    fail("paper window");
  nitems = last_command = 0;
  WCHAR title[140];
  int n = 100 + pick(800);
  swprintf(title, 140, L"%ls    /    № %d    /    2026", words[0], n);
  text_at(title, margin, 10, width - 2 * margin, 34, FALSE);
  control(L"STATIC", L"", SS_ETCHEDHORZ, 0, margin, 52, width - 2 * margin, 2,
          71);
  /* Read-only document with three similar expense lines. Use individual
   * text rows because older Wine EDIT paints some Cyrillic glyphs off line. */
  control(L"STATIC", L"", SS_ETCHEDFRAME, 0, document_x, 76, col, 378, 74);
  text_at(words[0], document_x + 16, 91, col - 32, 26, FALSE);
  text_at(L"За неделю с 12 по 18 мая", document_x + 16, 125, col - 32, 25,
          FALSE);
  /* The held-out split uses other thousands, digits and kopecks. The
   * order of the rows and the arithmetic total vary independently. */
  int first = test ? 1 + pick(7) : 1;
  int a = test ? 1 + pick(7) : 2;
  int b = test ? 1 + pick(7) : 4;
  while (b == a)
    b = 1 + pick(7);
  int c = test ? 1 + pick(9) : 8;
  while (c == a || c == b)
    c = 1 + pick(9);
  int hundreds[3] = {100 * a + 10 * b + c, 100 * a + 10 * c + b,
                     100 * b + 10 * c + a};
  if (test)
    shuffle(hundreds, 3);
  int cents = test ? 1 + pick(99) : 0;
  int total = 0;
  for (int i = 0; i < 4; i++) {
    int value = i == 3 ? total : (1000 * first + hundreds[i]) * 100 + cents;
    swprintf(prices[i], 48, L"%d %03d,%02d", value / 100000,
             (value / 100) % 1000, value % 100);
    total += value;
  }
  for (int i = 0; i < 4; i++) {
    int y = 174 + i * 34 + (i == 3 ? 11 : 0);
    swprintf(lines[i], 48, L"Дело %d-%lc", n + i, (wint_t)(L'А' + i));
    HWND item = control(L"STATIC", i == 3 ? L"Всего" : lines[i],
                        SS_NOPREFIX | SS_CENTERIMAGE | SS_LEFT, 0,
                        document_x + 16, y, 164, 29, 80 + i);
    HWND value =
        control(L"STATIC", prices[i], SS_NOPREFIX | SS_CENTERIMAGE | SS_RIGHT,
                0, document_x + col - 140, y, 120, 29, 90 + i);
    if (i < 3) {
      mark(item, 80 + i, 0, "text", lines[i]);
      mark(value, 90 + i, 0, "price", prices[i]);
    }
  }
  control(L"STATIC", L"", SS_ETCHEDHORZ, 0, document_x + 16, 278, col - 32, 2,
          75);
  text_at(L"Проверить перед выдачей.", document_x + 16, 342, col - 32, 24,
          FALSE);
  text_at(L"Учебная копия, без подписи.", document_x + 16, 369, col - 32, 24,
          FALSE);
  text_at(L"Страница 1 из 3", document_x + 16, 407, col - 32, 28, FALSE);
  text_at(L"Сведения для проверки", editor_x, 65, editor_w, 31, FALSE);
  int order[] = {1, 2, 3};
  shuffle(order, 3);
  int cap = 172 + pick(20);
  int step = 47 + pick(10);
  for (int row = 0; row < 3; ++row) {
    int item = order[row], y = 113 + row * step, id = 300 + item;
    WCHAR caption[90];
    swprintf(caption, 90, L"%ls:", words[item]);
    text_at(caption, editor_x, y, cap - 8, 28, index % 3 == 1);
    int x = editor_x + cap, w = editor_w - cap;
    if (item == 3) {
      HWND h =
          control(L"COMBOBOX", L"",
                  CBS_DROPDOWNLIST | WS_VSCROLL | CBS_HASSTRINGS | WS_TABSTOP,
                  0, x, y, w, 140, id);
      SendMessageW(h, CB_ADDSTRING, 0, (LPARAM)L"Север");
      SendMessageW(h, CB_ADDSTRING, 0, (LPARAM)L"Юг");
      SendMessageW(h, CB_SETCURSEL, index % 2, 0);
      mark(h, id, 0, "select", words[item]);
    } else {
      HWND h = control(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP,
                       WS_EX_CLIENTEDGE, x, y, w, 28, id);
      mark(h, id, 0, "edit", words[item]);
    }
  }
  for (int colidx = 0; colidx < 2; ++colidx) {
    int radio = colidx ^ (index % 2);
    int first = 4 + radio * 2;
    int reverse = pick(2);
    for (int k = 0; k < 2; ++k) {
      int item = first + (k ^ reverse);
      HWND h = control(L"BUTTON", words[item],
                       WS_TABSTOP | (k ? 0 : WS_GROUP) |
                           (radio ? BS_AUTORADIOBUTTON : BS_AUTOCHECKBOX),
                       0, editor_x + colidx * (editor_w / 2), 290 + 44 * k,
                       editor_w / 2 - 10, 30, 300 + item);
      if (k == (index + radio) % 2)
        SendMessageW(h, BM_SETCHECK, BST_CHECKED, 0);
      mark(h, 300 + item, 0, radio ? "radio" : "check", words[item]);
    }
  }
  int swapped = pick(2);
  for (int k = 0; k < 2; ++k) {
    int item = 8 + (k ^ swapped);
    button(words[item], editor_x + k * (editor_w / 2), 407, editor_w / 2 - 12,
           39, 300 + item, 1);
  }
  control(L"STATIC", L"", SS_ETCHEDHORZ, 0, margin, 473, width - 2 * margin, 2,
          72);
  text_at(L"Локальная копия", document_x, 486, col, 33, FALSE);
  text_at(L"Локальная копия", editor_x, 486, 196, 33, FALSE);
  text_at(L"Отправка отключена", editor_x + 206, 486, editor_w - 206, 33, TRUE);
  ShowWindow(window, SW_SHOWNORMAL);
  SetFocus(window);
  RedrawWindow(window, NULL, NULL,
               RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN | RDW_ERASE);
  pump();
  measure(index);
  for (int j = 0; j < nitems; ++j) {
    Item *item = &items[j];
    if (!strcmp(item->role, "select")) {
      COMBOBOXINFO info = {0};
      info.cbSize = sizeof(info);
      if (!GetComboBoxInfo(item->handle, &info))
        fail("paper dropdown");
      RECT box = info.rcButton;
      MapWindowPoints(item->handle, window, (POINT *)&box, 2);
      if (box.left < item->rect.left || box.right > item->rect.right ||
          box.top < item->rect.top || box.bottom > item->rect.bottom ||
          box.right - box.left < 5)
        fail("dropdown rectangle");
      item->rect = box;
    }
  }
}

static void exercise(FILE *out, int page_no) {
  for (int j = 0; j < nattempts; ++j) {
    Attempt a = attempts[j];
    if (a.page != page_no)
      continue;
    if (a.index < 0 || a.index >= nitems)
      fail("unknown attempt");
    Item *t = &items[a.index];
    if (!strcmp(t->role, "text") || !strcmp(t->role, "price"))
      fail("only controls accept input");
    POINT p = {a.x, a.y};
    int ok = 0, typed = 0;
    HWND h =
        ChildWindowFromPointEx(window, p, CWP_SKIPINVISIBLE | CWP_SKIPDISABLED);
    if (h == t->handle && IsChild(window, h) && PtInRect(&t->rect, p)) {
      int choice = !strcmp(t->role, "select");
      int field = !strcmp(t->role, "edit");
      int action = !strcmp(t->role, "button");
      if (!(choice || field || action))
        SendMessageW(h, BM_SETCHECK, BST_UNCHECKED, 0);
      last_command = 0;
      SetFocus(window);
      MapWindowPoints(window, h, &p, 1);
      if (!PostMessageW(h, WM_LBUTTONDOWN, MK_LBUTTON, MAKELPARAM(p.x, p.y)) ||
          !PostMessageW(h, WM_LBUTTONUP, 0, MAKELPARAM(p.x, p.y)))
        fail("local paper messages");
      pump();
      if (choice) {
        ok = !!SendMessageW(h, CB_GETDROPPEDSTATE, 0, 0);
        SendMessageW(h, CB_SHOWDROPDOWN, FALSE, 0);
      } else if (field) {
        ok = GetFocus() == h;
        if (ok) {
          SendMessageW(h, WM_CHAR, L'7', 1);
          WCHAR str[8] = {0};
          GetWindowTextW(h, str, 8);
          typed = wcscmp(str, L"7") == 0;
          SetWindowTextW(h, L"");
        }
      } else if (action) {
        ok = last_command == t->id;
      } else {
        ok = SendMessageW(h, BM_GETCHECK, 0, 0) == BST_CHECKED;
      }
      SetFocus(window);
      pump();
    }
    fprintf(out, "%d\t%d\t%d\t%d\n", page_no, a.index, ok, typed);
  }
}

int wmain(int argc, WCHAR **argv) {
  if (argc != 3 && argc != 4)
    return 1;
  int test = !wcscmp(argv[1], L"dev") ? 0 : !wcscmp(argv[1], L"test") ? 1 : -1;
  int count = _wtoi(argv[2]);
  if (test < 0 || count <= 0 || count > 32)
    return 1;
  if (argc == 4) {
    FILE *in = _wfopen(argv[3], L"r");
    if (!in)
      fail("cannot read points");
    char line[100];
    while (fgets(line, sizeof(line), in)) {
      if (nattempts >= MAX_REPLAYS)
        fail("too many attempts");
      Attempt *a = &attempts[nattempts++];
      if (sscanf(line, "%d%d%d%d", &a->page, &a->index, &a->x, &a->y) != 4 ||
          a->page < 0 || a->page >= count)
        fail("invalid attempt");
    }
    fclose(in);
  }
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  swprintf(fixture_class, 80, L"ShiroPaper_%lu", GetCurrentProcessId());
  WNDCLASSEXW k = {0};
  k.cbSize = sizeof(k);
  k.lpfnWndProc = handle;
  k.hInstance = instance;
  k.lpszClassName = fixture_class;
  k.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
  if (!RegisterClassExW(&k))
    fail("paper class");
  FILE *layout =
      fopen(argc == 4 ? "replay-controls.tsv" : "controls.tsv", "wb");
  FILE *events = argc == 4 ? fopen("events.tsv", "wb") : NULL;
  if (!layout || (argc == 4 && !events))
    fail("paper manifest");
  for (int i = 0; i < count; ++i) {
    render_form(test, i);
    log_page(layout, i);
    if (events)
      exercise(events, i);
    else
      capture(i, 0);
    DestroyWindow(window);
    pump();
    DeleteObject(normal);
  }
  if (!UnregisterClassW(fixture_class, instance) || fclose(layout) ||
      (events && fclose(events)))
    fail("paper shutdown");
  return 0;
}
