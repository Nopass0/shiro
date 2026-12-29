/* Local fictional dispatch board. No desktop capture, user files or input.
 * Rendered once, then evaluated offline on multiple photographed displays.
 */
#define wmain old_fixture_main
#include "window_win32.c"
#undef wmain

struct Form {
  const WCHAR *title, *prefix, *button1, *button2, *repeated;
};

static const struct Form examples[4] = {
    {L"Заявки на отгрузку", L"Склад", L"Открыть партию", L"К отбору",
     L"Проверено"},
    {L"Сводка по сметам", L"Смета", L"Сверить итог", L"Обновить",
     L"Согласовано"},
    {L"Обработка заказов", L"Точка", L"Список заказов", L"На склад",
     L"В работе"},
    {L"Учебная ведомость", L"Лист", L"Учесть скидку", L"В архив", L"Подписано"},
};
static const struct Form control_set[4] = {
    {L"Планирование поставок", L"Рейс", L"Выбрать адрес", L"К карте",
     L"Готово"},
    {L"Регистрация платежей", L"Счёт", L"Создать сводку", L"Печать",
     L"Отложено"},
    {L"Расписание дежурств", L"Пост", L"Расчёт часов", L"К списку", L"Принято"},
    {L"Карточки покупателей", L"Отдел", L"Найти покупку", L"Экспорт",
     L"Сверено"},
};
static WCHAR row_title[3][40], cost[3][40];

static void cell(int id, const WCHAR *s, const char *role, int x, int y, int w,
                 int h) {
  HWND item = control(L"STATIC", s, SS_NOPREFIX | SS_CENTER | SS_CENTERIMAGE, 0,
                      x, y, w, h, id);
  mark(item, id, 0, role, s);
}

static void board(int test, int index) {
  const struct Form *form = (test ? control_set : examples) + index;
  state = (test ? 0xea97bb01u : 0x7136cf2u) ^ (0x1e891007u * (index + 1u));
  int width = 672, height = 378;
  scale = index % 2 == 1 ? 125 : 100;
  int size = 23 + pick(3);
  normal = CreateFontW(-px(size), 0, 0, 0, index >= 2 ? FW_BOLD : FW_NORMAL,
                       FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
                       CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                       DEFAULT_PITCH | FF_DONTCARE,
                       (index == 0 || index == 3) ? L"Arial" : L"Tahoma");
  if (!normal)
    fail("font creation");
  RECT bounds = {0, 0, px(width), px(height)};
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  if (!AdjustWindowRectEx(&bounds, style, 0, WS_EX_DLGMODALFRAME))
    fail("client dimensions");
  window =
      CreateWindowExW(WS_EX_DLGMODALFRAME, fixture_class, L"Учебный журнал",
                      style, 8, 8, bounds.right - bounds.left,
                      bounds.bottom - bounds.top, NULL, NULL, instance, NULL);
  if (!window)
    fail("mock dispatch board");
  nitems = last_command = 0;
  cell(11, form->title, "title", 14, 10, 644, 44);
  control(L"STATIC", L"", SS_ETCHEDHORZ, 0, 15, 63, 642, 2, 12);
  int digits[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  shuffle(digits, 9);
  int a = digits[0], b = digits[1], c = digits[2];
  int numbers[] = {100 * a + 10 * b + c, 100 * a + 10 * c + b,
                   100 * b + 10 * a + c};
  int amounts[] = {100 * c + 10 * b + a, 100 * c + 10 * a + b,
                   100 * b + 10 * c + a};
  shuffle(numbers, 3);
  shuffle(amounts, 3);
  int first = digits[4] * 10 + digits[5], cents = digits[6] * 10 + digits[7];
  int absent = pick(3), offset = pick(9);
  int left = index % 2 == 0 ? 15 : 451;
  int right = 466 - left;
  for (int i = 0; i < 3; ++i) {
    int y = 80 + offset + i * 62;
    swprintf(row_title[i], 40, L"%ls %03d", form->prefix, numbers[i]);
    swprintf(cost[i], 40, L"%02d %03d,%02d", first, amounts[i], cents);
    cell(100 + i, row_title[i], "identifier", left, y, 206, 44);
    cell(110 + i, cost[i], "amount", 233, y, 206, 44);
    cell(120 + i, absent == i ? L"Черновик" : form->repeated, "status", right,
         y, 206, 44);
  }
  control(L"STATIC", L"", SS_ETCHEDHORZ, 0, 15, 267, 642, 2, 13);
  int reverse = pick(2);
  button(form->button1, reverse ? 350 : 20, 294, 302, 59, 141, 1);
  button(form->button2, reverse ? 20 : 350, 294, 302, 59, 142, 1);
  ShowWindow(window, SW_SHOWNORMAL);
  SetFocus(window);
  RedrawWindow(window, NULL, NULL,
               RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN | RDW_ERASE);
  pump();
  measure(index);
  RECT client;
  if (!GetClientRect(window, &client) || client.right != px(width) ||
      client.bottom != px(height))
    fail("board dimensions");
}

int wmain(int argc, WCHAR **argv) {
  if (argc != 3 || wcscmp(argv[2], L"4"))
    return 1;
  int test = !wcscmp(argv[1], L"dev") ? 0 : !wcscmp(argv[1], L"test") ? 1 : -1;
  if (test < 0)
    return 1;
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  swprintf(fixture_class, 80, L"ShiroPhotoBoard_%lu", GetCurrentProcessId());
  WNDCLASSEXW k = {0};
  k.cbSize = sizeof(k);
  k.lpfnWndProc = handle;
  k.hInstance = instance;
  k.lpszClassName = fixture_class;
  k.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
  if (!RegisterClassExW(&k))
    fail("window class");
  FILE *layout = fopen("controls.tsv", "wb");
  if (!layout)
    fail("layout file");
  for (int i = 0; i < 4; ++i) {
    board(test, i);
    log_page(layout, i);
    capture(i, 0);
    DestroyWindow(window);
    pump();
    DeleteObject(normal);
  }
  if (!UnregisterClassW(fixture_class, instance) || fclose(layout))
    fail("shutdown");
  return 0;
}
