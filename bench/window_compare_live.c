/* A disposable window for the ignored native Watch test. No input injection,
 * screen reads, hooks or external data. Use invented development and fresh
 * records. The synthetic list's own mouse events can be read after each
 * decision. */
#include "window_compare.c"

enum { STATUS = WM_APP + 331, ARM, SAMPLE, GRADE, MUTATE };
static int scenario, armed, clicks, on_id, premature;
static DWORD start;
static unsigned int used;
static ULONG_PTR trace[64];

static LRESULT CALLBACK record(HWND h, UINT m, WPARAM w, LPARAM l) {
  if (!armed && (m == WM_LBUTTONDOWN || m == WM_LBUTTONUP))
    premature = 1;
  if (armed &&
      (m == WM_MOUSEMOVE || m == WM_LBUTTONDOWN || m == WM_LBUTTONUP)) {
    unsigned x = LOWORD(l), y = HIWORD(l);
    if (x < (unsigned)width && y < (unsigned)height) {
      if (used == sizeof(trace) / sizeof(*trace))
        fail("motion buffer");
      unsigned event = m == WM_MOUSEMOVE ? 1 : m == WM_LBUTTONDOWN ? 2 : 3;
      trace[used++] = ((ULONG_PTR)(GetTickCount() - start) << 24) |
                      (event << 20) | (y << 10) | x;
    }
  }
  return pointer(h, m, w, l);
}

static LRESULT CALLBACK live(HWND h, UINT m, WPARAM w, LPARAM l) {
  if ((m == WM_TIMER && w == 117) || m == WM_DESTROY) {
    PostQuitMessage(0);
    return 0;
  }
  /* Post-click interventions are separate from the hover-time test.
   * Dispatch after NM_CLICK returns, so comctl32 can finish its own update. */
  if (m == MUTATE && grid && armed && clicks == 1 && on_id) {
    if (scenario == 14)
      substitute();
    if (scenario == 15 || scenario == 16) {
      ListView_SetItemState(grid, -1, 0, LVIS_SELECTED | LVIS_FOCUSED);
      if (scenario == 15)
        ListView_SetItemState(grid, pos + 1, LVIS_SELECTED | LVIS_FOCUSED,
                              LVIS_SELECTED | LVIS_FOCUSED);
    }
    if (scenario == 17) {
      ListView_SetItemText(grid, pos, columns[0], L"Смета 46355");
      filled = 2;
    }
    RedrawWindow(grid, NULL, NULL, RDW_UPDATENOW | RDW_INVALIDATE);
    return 0;
  }
  if (grid && m == WM_NOTIFY && l) {
    NMHDR *msg = (NMHDR *)l;
    if (msg->hwndFrom == grid && msg->code == (UINT)NM_CLICK) {
      clicks++;
      /* The notification's iItem can be -1 for a non-leading column.
       * Grade the actual click point and the selected item separately. */
      LVHITTESTINFO hit = {.pt = ((NMITEMACTIVATE *)l)->ptAction};
      int row = (int)SendMessageW(grid, LVM_SUBITEMHITTEST, 0, (LPARAM)&hit);
      on_id = row == pos && hit.iSubItem == columns[0];
      if (scenario >= 14 && scenario <= 17 && !PostMessageW(h, MUTATE, 0, 0))
        fail("post-click interference");
    }
  }
  if (grid && m == STATUS) {
    int row = ListView_GetNextItem(grid, -1, LVNI_SELECTED);
    return (clicks << 8) | ((row == pos && on_id) ? 1 : 0) |
           (filled == 2 ? 2 : 0) | (row >= 0 ? 4 : 0) | (premature ? 8 : 0);
  }
  if (grid && m == ARM && !armed && scenario != 3) {
    start = GetTickCount();
    armed = 1;
    if (scenario == 4)
      test_mode = STALE;
    return 1;
  }
  if (m == SAMPLE)
    return w < used ? (LRESULT)trace[w] : 0;
  /* Grade each field once after the terminal event. Never expose labels,
   * coordinates, or any correctness signal while a choice is in progress. */
  static unsigned graded;
  if (grid && m == GRADE && armed && (clicks || filled == 2)) {
    unsigned i = (unsigned)(w >> 20);
    if (i >= 3 || (graded & (1u << i)))
      return 0;
    graded |= 1u << i;
    LVHITTESTINFO hit = {.pt = {(LONG)(w & 1023), (LONG)((w >> 10) & 1023)}};
    int row = (int)SendMessageW(grid, LVM_SUBITEMHITTEST, 0, (LPARAM)&hit);
    return row == pos && hit.iSubItem == columns[i];
  }
  return receive(h, m, w, l);
}

int main(int argc, char **argv) {
  if (argc != 2 || strlen(argv[1]) < 1 || strlen(argv[1]) > 2 ||
      strspn(argv[1], "0123456789") != strlen(argv[1]) ||
      sizeof(ULONG_PTR) != 8)
    return 2;
  scenario = atoi(argv[1]);
  if (scenario > 65)
    return 2;
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_LISTVIEW_CLASSES};
  if (!InitCommonControlsEx(&ic))
    fail("list view");
  swprintf(fixture_class, 80, L"ShiroCompareLive_%lu", GetCurrentProcessId());
  WNDCLASSW wc = {.lpfnWndProc = live,
                  .hInstance = instance,
                  .lpszClassName = fixture_class,
                  .hbrBackground = (HBRUSH)(COLOR_WINDOW + 1)};
  if (!RegisterClassW(&wc))
    fail("class");
  int index = 138, stage = scenario < 3 ? scenario : 0;
  if (scenario >= 5 && scenario <= 13) {
    const int series[] = {135, 137, 138};
    index = series[(scenario - 5) / 3];
    stage = (scenario - 5) % 3;
  } else if (scenario >= 18) {
    index = 260 + (scenario - 18) / 3;
    stage = (scenario - 18) % 3;
  }
  begin(0, index, 16, scenario == 3 ? 2 : 0, stage, 1);
  RECT r;
  if (!GetClientRect(grid, &r) || r.right < 300 || r.bottom < 200 ||
      r.right > 960 || r.bottom > 720)
    fail("size");
  width = r.right;
  height = r.bottom;
  if (!SetWindowLongPtrW(grid, GWLP_WNDPROC, (LONG_PTR)record) ||
      !SetWindowLongPtrW(window, GWL_STYLE,
                         WS_POPUP | WS_VISIBLE | WS_CLIPCHILDREN) ||
      !SetWindowPos(window, HWND_TOP, 48, 50, width, height,
                    SWP_FRAMECHANGED | SWP_SHOWWINDOW))
    fail("popup");
  SetForegroundWindow(window);
  SetFocus(grid);
  RedrawWindow(window, NULL, NULL,
               RDW_UPDATENOW | RDW_INVALIDATE | RDW_ALLCHILDREN);
  check_list();
  if (!SetTimer(window, 117, 60000, NULL) ||
      !SetWindowTextW(window, L"Shiro owned table"))
    fail("ready");
  MSG msg;
  while (GetMessageW(&msg, NULL, 0, 0) > 0) {
    TranslateMessage(&msg);
    DispatchMessageW(&msg);
  }
  return 0;
}
