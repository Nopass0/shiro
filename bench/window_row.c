/* Fictional dense list for manually testing Shiro's visible-row preview.
 * F2 adds a second identical reservation. F3 restores a unique reservation.
 * Does not read the desktop, synthesize input or touch any other window.
 */
#define wmain unused_controls_entry
#include "window_win32.c"
#undef wmain

static void cell(HWND list, int row, int col, const WCHAR *text, int add) {
  LVITEMW item = {.mask = LVIF_TEXT,
                  .iItem = row,
                  .iSubItem = col,
                  .pszText = (LPWSTR)text};
  if (add ? (int)SendMessageW(list, LVM_INSERTITEMW, 0, (LPARAM)&item) != row
          : !SendMessageW(list, LVM_SETITEMTEXTW, row, (LPARAM)&item))
    fail("cell");
}

static void number(HWND list, int n, int add, int duplicate) {
  int value = n == 13 || duplicate ? 54528
              : n == 12            ? 54529
              : n == 14            ? 54527
                                   : 54000 + (n * 281) % 479;
  WCHAR id[64];
  swprintf(id, 64, L"Резерв %05d", value);
  cell(list, n, 0, id, add);
}

int wmain(void) {
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_LISTVIEW_CLASSES};
  if (!InitCommonControlsEx(&ic))
    fail("list controls");
  WNDCLASSW wc = {.lpfnWndProc = handle,
                  .hInstance = instance,
                  .lpszClassName = L"QueueMonitor",
                  .hbrBackground = (HBRUSH)(COLOR_WINDOW + 1)};
  if (!RegisterClassW(&wc))
    fail("window class");
  scale = 100;
  normal =
      CreateFontW(-18, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                  OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                  DEFAULT_PITCH | FF_DONTCARE, L"Arial");
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  RECT rc = {0, 0, 1040, 738};
  if (!normal || !AdjustWindowRect(&rc, style, FALSE))
    fail("window shape");
  int left = GetSystemMetrics(SM_CXSCREEN) >= 1966 ? 920 : 0;
  int top = GetSystemMetrics(SM_CYSCREEN) >= 892 ? 122 : 0;
  window = CreateWindowExW(0, wc.lpszClassName, L"План службы доставки", style,
                           left, top, rc.right - rc.left, rc.bottom - rc.top,
                           NULL, NULL, instance, NULL);
  if (!window)
    fail("delivery window");
  HWND list = control(WC_LISTVIEWW, L"",
                      LVS_REPORT | LVS_NOSORTHEADER | LVS_SHOWSELALWAYS, 0, 0,
                      0, 1040, 738, 41);
  const WCHAR *head[] = {L"Документ",  L"Маршрут", L"Секция",
                         L"За смену",  L"Отдел",   L"Тип",
                         L"Обработка", L"Время",   L"Проверка"};
  int widths[] = {145, 130, 86, 107, 112, 113, 110, 102, 114};
  for (int i = 0; i < 9; i++) {
    LVCOLUMNW c = {.mask = LVCF_TEXT | LVCF_WIDTH,
                   .cx = widths[i],
                   .pszText = (LPWSTR)head[i]};
    if ((int)SendMessageW(list, LVM_INSERTCOLUMNW, i, (LPARAM)&c) != i)
      fail("column");
  }
  for (int n = 0; n < 146; n++) {
    number(list, n, 1, 0);
    const WCHAR *parts[] = {
        n % 3 ? L"Восток" : L"Север",   n % 3 ? L"Пятая" : L"Третья",
        n % 3 ? L"12 мест" : L"6 мест", n % 4 ? L"Склад" : L"Офис",
        n % 4 ? L"Короб" : L"Конверт",  n % 3 ? L"Готово" : L"Сборка",
        n % 3 ? L"17:30" : L"12:45",    n % 5 ? L"Пройдена" : L"Ожидает"};
    for (int j = 1; j < 9; j++)
      cell(list, n, j, parts[j - 1], 0);
  }
  ShowWindow(window, SW_SHOW);
  SetFocus(list);
  MSG msg;
  while (IsWindow(window) && GetMessageW(&msg, NULL, 0, 0) > 0) {
    if (msg.message == WM_KEYDOWN &&
        (msg.wParam == VK_F2 || msg.wParam == VK_F3)) {
      number(list, 27, 0, msg.wParam == VK_F2);
      continue;
    }
    TranslateMessage(&msg);
    DispatchMessageW(&msg);
  }
  DeleteObject(normal);
  return 0;
}
