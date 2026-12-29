/* Additional *development* frames only. Keep the locked challenge unchanged.
 * Build with the default ANSI entry point, -DUNICODE and no -municode.
 * This file writes no files and reads no desktop surfaces or other windows.
 */
#include "window_compare.c"

static void emit(int row, int col) {
  check_list();
  RECT rect;
  WCHAR text[64] = {0};
  if (row < 0) {
    HWND header = ListView_GetHeader(grid);
    HDITEMW title = {.mask = HDI_TEXT, .pszText = text, .cchTextMax = 64};
    if (!header || GetParent(header) != grid ||
        !SendMessageW(header, HDM_GETITEMW, col, (LPARAM)&title) ||
        !Header_GetItemRect(header, col, &rect))
      fail("owned header");
    MapWindowPoints(header, grid, (POINT *)&rect, 2);
  } else {
    if (!ListView_GetSubItemRect(grid, row, col, LVIR_BOUNDS, &rect))
      fail("owned item");
    /* LVIR_BOUNDS can include the full row for column zero. */
    if (col == 0)
      rect.right = rect.left + ListView_GetColumnWidth(grid, col);
    ListView_GetItemText(grid, row, col, text, 64);
  }
  char utf8[256] = {0};
  if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text, -1, utf8,
                           sizeof(utf8), NULL, NULL))
    fail("encoding");
  printf("CELL %d %d %ld %ld %ld %ld %s\n", row, col, rect.left, rect.top,
         rect.right, rect.bottom, utf8);
}

int main(void) {
  if (_setmode(_fileno(stdin), _O_BINARY) < 0 ||
      _setmode(_fileno(stdout), _O_BINARY) < 0)
    fail("pipes");
  SetProcessDPIAware();
  instance = GetModuleHandle(NULL);
  INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_LISTVIEW_CLASSES};
  if (!InitCommonControlsEx(&ic))
    fail("list view");
  swprintf(fixture_class, 80, L"ShiroCompareDev_%lu", GetCurrentProcessId());
  WNDCLASSW wc = {.lpfnWndProc = receive,
                  .hInstance = instance,
                  .lpszClassName = fixture_class,
                  .hbrBackground = (HBRUSH)(COLOR_WINDOW + 1)};
  if (!RegisterClassW(&wc))
    fail("class");

  char line[96];
  while (fgets(line, sizeof(line), stdin)) {
    int index, n, kind, stage;
    if (!strcmp(line, "Q\n"))
      break;
    if (sscanf(line, "D %d %d %d %d", &index, &n, &kind, &stage) != 4 ||
        index < 120 || index > 227 || (n != 16 && n != 36) || kind == STALE)
      fail("development input");
    begin(0, index, n, kind, stage, 0);
    check_list();
    if (n > 16 && !ListView_EnsureVisible(grid, pos + 1, FALSE))
      fail("bring development example into view");
    RECT r = {0};
    if (!GetClientRect(grid, &r) || r.right < 300 || r.bottom < 200 ||
        r.right > 960 || r.bottom > 720)
      fail("size");
    width = r.right;
    height = r.bottom;
    bytes = 4u * width * height;
    before = malloc(bytes);
    if (!before)
      fail("buffers");
    image();
    printf("SAMPLE %d %d %d %d\n", pos, columns[0], columns[1], columns[2]);
    for (int row = -1; row < n; ++row)
      for (int col = 0; col < 4; ++col)
        emit(row, col);
    finish();
    puts("END");
    fflush(stdout);
  }
  return 0;
}
