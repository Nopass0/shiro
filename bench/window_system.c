/* Standalone exercise of common Win32 dialogs. Only windows created by this
 * process are measured. No global input, save/open command or screen grab.
 * Invoke via python -m bench.window_system to isolate the temporary directory.
 */
#define _UNICODE
#define COBJMACROS
#define _WIN32_WINNT 0x0601
#include <windows.h>

#include <commctrl.h>
#include <commdlg.h>
#include <dlgs.h>
#include <oleacc.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

enum { MAX_TARGETS = 64, MAX_CLICKS = 512 };
typedef struct {
  HWND child;
  const char *kind;
  int key, sub;
  RECT box;
} Target;
typedef struct {
  int page, index, x, y;
} Point;
static Target targets[MAX_TARGETS];
static Point attempts[MAX_CLICKS];
static int page, count, tries, replay, ru, done, busy;
static HWND owner, dialog, list_view;
static FILE *layout, *events;
static WCHAR folder[MAX_PATH], workdir[MAX_PATH], names[6][90];
static FILE *facts;
static unsigned wait_ticks, stable_ticks, initialized, probes, ready;
static ULONGLONG opened, waiting_ms;
static HANDLE pinned;
static BY_HANDLE_FILE_INFORMATION folder_id;
static UINT find_event;
static int notices;
static void fail(const char *stage) {
  fprintf(stderr, "common-dialog fixture: page %d, %s failed (%lu)\n", page,
          stage, GetLastError());
  exit(2);
}
static BOOL ours(HWND h) {
  DWORD pid = 0;
  if (!h || !IsWindow(h))
    return FALSE;
  DWORD thread = GetWindowThreadProcessId(h, &pid);
  return thread == GetCurrentThreadId() && pid == GetCurrentProcessId();
}
static int own_child(HWND h) { return ours(h) && IsChild(dialog, h); }
static int class_is(HWND h, const WCHAR *name) {
  WCHAR cls[80];
  return GetClassNameW(h, cls, 80) > 0 && !_wcsicmp(cls, name);
}
static void pump(void) {
  MSG m;
  while (PeekMessageW(&m, NULL, 0, 0, PM_REMOVE)) {
    TranslateMessage(&m);
    DispatchMessageW(&m);
  }
  GdiFlush();
}
enum { SURFACE = 8, PRINT_CLIENT = 16 };
/* Never ask for a screen DC. A window-local source DC must be unobscured,
 * entirely on one monitor and unchanged across the copy. Fail closed for a
 * minimized, clipped, transparent or covered dialog. */
static BOOL CALLBACK owned_child(HWND h, LPARAM context) {
  if (!IsWindowVisible(h))
    return TRUE;
  if (!own_child(h)) {
    *(int *)context = 0;
    return FALSE;
  }
  return TRUE;
}
static int visible_client(RECT *client, RECT *frame) {
  int exclusive = 1;
  EnumChildWindows(dialog, owned_child, (LPARAM)&exclusive);
  if (!exclusive)
    return 0;
  if (!ours(dialog) || GetAncestor(dialog, GA_ROOT) != dialog ||
      !IsWindowVisible(dialog) || IsIconic(dialog) ||
      (GetWindowLongW(dialog, GWL_EXSTYLE) &
       (WS_EX_LAYERED | WS_EX_TRANSPARENT)) ||
      !GetWindowRect(dialog, frame) || !GetClientRect(dialog, client))
    return 0;
  MapWindowPoints(dialog, HWND_DESKTOP, (POINT *)client, 2);
  HMONITOR monitor = MonitorFromRect(client, MONITOR_DEFAULTTONULL);
  MONITORINFO info = {0};
  RECT clip;
  info.cbSize = sizeof(info);
  if (!monitor || !GetMonitorInfoW(monitor, &info) ||
      !IntersectRect(&clip, &info.rcMonitor, client) ||
      !EqualRect(&clip, client))
    return 0;
  int limit = 4096;
  for (HWND other = GetWindow(dialog, GW_HWNDPREV); other;
       other = GetWindow(other, GW_HWNDPREV)) {
    if (--limit <= 0)
      return 0;
    if (!IsWindowVisible(other) || IsIconic(other))
      continue;
    RECT bounds;
    if (!GetWindowRect(other, &bounds) || IntersectRect(&clip, &bounds, client))
      return 0;
  }
  return 1;
}
static BOOL copy_surface(HDC dest, int width, int height) {
  RECT a, b, wa, wb;
  if (!visible_client(&a, &wa) || width != a.right - a.left ||
      height != a.bottom - a.top)
    return FALSE;
  HDC source = GetDCEx(dialog, NULL, DCX_WINDOW | DCX_CACHE | DCX_CLIPSIBLINGS);
  if (!source)
    return FALSE;
  BOOL ok = BitBlt(dest, 0, 0, width, height, source, a.left - wa.left,
                   a.top - wa.top, SRCCOPY);
  GdiFlush();
  ReleaseDC(dialog, source);
  return ok && visible_client(&b, &wb) && EqualRect(&a, &b) &&
         EqualRect(&wa, &wb);
}
static void snapshot(HWND subject, UINT flags, const WCHAR *stem) {
  RECT r;
  if (!ours(dialog) || !ours(subject) ||
      (subject != dialog && (!own_child(subject) || subject != list_view)) ||
      !GetClientRect(subject, &r))
    fail("client");
  int w = r.right, h = r.bottom;
  if (w < 100 || h < 60 || w > 2600 || h > 1500)
    fail("dimensions");
  BITMAPINFO info = {0};
  info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  info.bmiHeader.biWidth = w;
  info.bmiHeader.biHeight = -h;
  info.bmiHeader.biPlanes = 1;
  info.bmiHeader.biBitCount = 32;
  DWORD size = (DWORD)w * h * 4;
  HDC memory = CreateCompatibleDC(NULL);
  void *bits = NULL;
  HBITMAP native =
      CreateDIBSection(memory, &info, DIB_RGB_COLORS, &bits, NULL, 0);
  if (!native || !memory || !bits)
    fail("memory image");
  HGDIOBJ previous = SelectObject(memory, native);
  PatBlt(memory, 0, 0, w, h, WHITENESS);
  BOOL ok;
  if (flags == SURFACE) {
    ok = subject == dialog && copy_surface(memory, w, h);
  } else if (flags == PRINT_CLIENT) {
    SendMessageW(subject, WM_PRINTCLIENT, (WPARAM)memory,
                 PRF_CLIENT | PRF_ERASEBKGND | PRF_CHILDREN);
    ok = TRUE;
  } else {
    ok = PrintWindow(subject, memory, PW_CLIENTONLY | flags);
  }
  if (!ok) {
    if (flags == 0 && subject == dialog)
      fail("dialog print");
    SelectObject(memory, previous);
    DeleteObject(native);
    DeleteDC(memory);
    return;
  }
  GdiFlush();
  BITMAPFILEHEADER file = {0};
  file.bfType = 0x4d42;
  file.bfOffBits = sizeof(file) + sizeof(info.bmiHeader);
  file.bfSize = file.bfOffBits + size;
  WCHAR path[MAX_PATH + 30];
  swprintf(path, MAX_PATH + 30, L"%ls\\%ls%d.bmp", workdir, stem, page);
  FILE *fp = _wfopen(path, L"wb");
  if (!fp || fwrite(&file, sizeof(file), 1, fp) != 1 ||
      fwrite(&info.bmiHeader, sizeof(info.bmiHeader), 1, fp) != 1 ||
      fwrite(bits, 1, size, fp) != size || fclose(fp))
    fail("write fixture pixels");
  SelectObject(memory, previous);
  DeleteObject(native);
  DeleteDC(memory);
}
static void mark(HWND child, const char *kind, int key, int sub, RECT *region) {
  if (!own_child(child) || !IsWindowVisible(child) || !IsWindowEnabled(child))
    return;
  RECT box, client;
  if (!GetClientRect(dialog, &client))
    fail("client bounds");
  if (region) {
    box = *region;
    MapWindowPoints(child, dialog, (POINT *)&box, 2);
  } else {
    if (!GetWindowRect(child, &box))
      fail("child bounds");
    MapWindowPoints(HWND_DESKTOP, dialog, (POINT *)&box, 2);
  }
  if (box.left < 0 || box.top < 0 || box.right > client.right ||
      box.bottom > client.bottom || box.right - box.left < 6 ||
      box.bottom - box.top < 5)
    return;
  if (count >= MAX_TARGETS)
    fail("target limit");
  targets[count++] = (Target){child, kind, key, sub, box};
}
static int name_index(const WCHAR *item) {
  for (int i = 0; i < 6; i++) {
    if (!wcscmp(names[i], item))
      return i;
    size_t n = wcslen(names[i]);
    if (n >= 4 && wcslen(item) == n - 4 && !wcsncmp(names[i], item, n - 4))
      return i;
  }
  return -1;
}
static BOOL CALLBACK list_search(HWND h, LPARAM p) {
  (void)p;
  if (own_child(h) && class_is(h, WC_LISTVIEWW) && IsWindowVisible(h)) {
    int n = ListView_GetItemCount(h);
    if (n == 6)
      list_view = h;
    return TRUE;
  }
  return TRUE;
}
static HANDLE pin_directory(const WCHAR *path,
                            BY_HANDLE_FILE_INFORMATION *info) {
  if (path[0] != folder[0] || path[1] != L':' || path[2] != L'\\')
    return INVALID_HANDLE_VALUE;
  HANDLE opened = CreateFileW(
      path, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
      OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
      NULL);
  if (opened == INVALID_HANDLE_VALUE)
    return opened;
  if (!GetFileInformationByHandle(opened, info) ||
      !(info->dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
      (info->dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
    CloseHandle(opened);
    return INVALID_HANDLE_VALUE;
  }
  return opened;
}

static int same_directory(WCHAR *current) {
  if (current[0] == 0 || current[1] != L':' || current[2] != L'\\' ||
      _wcsnicmp(current, folder, 3))
    return 0;
  current[0] = folder[0];
  size_t n = wcslen(current);
  while (n > 3 && current[n - 1] == L'\\')
    current[--n] = 0;
  WCHAR canonical[MAX_PATH] = {0};
  DWORD got = GetLongPathNameW(current, canonical, MAX_PATH);
  if (!got || got >= MAX_PATH || _wcsicmp(canonical, folder))
    return 0;
  BY_HANDLE_FILE_INFORMATION id = {0};
  HANDLE h = pin_directory(canonical, &id);
  if (h == INVALID_HANDLE_VALUE)
    return 0;
  CloseHandle(h);
  return id.dwVolumeSerialNumber == folder_id.dwVolumeSerialNumber &&
         id.nFileIndexLow == folder_id.nFileIndexLow &&
         id.nFileIndexHigh == folder_id.nFileIndexHigh;
}

static int files_ready(void) {
  list_view = NULL;
  WCHAR current[MAX_PATH] = {0};
  LRESULT len =
      SendMessageW(dialog, CDM_GETFOLDERPATH, MAX_PATH, (LPARAM)current);
  if (len <= 0 || len > MAX_PATH || !same_directory(current)) {
    if (wait_ticks == 12)
      fprintf(stderr,
              "fixture: isolated directory pending, valid result=%d, "
              "length=%lld, expected length=%llu\n",
              len > 0 && len <= MAX_PATH, (long long)len,
              (unsigned long long)wcslen(folder));
    return 0;
  }
  EnumChildWindows(dialog, list_search, 0);
  if (!list_view) {
    if (wait_ticks == 12)
      fprintf(stderr, "fixture: cannot identify six test files in the local "
                      "list control\n");
    return 0;
  }
  int n = ListView_GetItemCount(list_view), seen = 0;
  if (n > 6)
    return 0;
  for (int i = 0; i < n; i++) {
    WCHAR value[180] = {0};
    LVITEMW part = {0};
    part.pszText = value;
    part.cchTextMax = 180;
    SendMessageW(list_view, LVM_GETITEMTEXTW, i, (LPARAM)&part);
    int match = name_index(value);
    if (match < 0) {
      if (wait_ticks == 12)
        fprintf(stderr, "fixture: unexpected list item\n");
      return 0;
    }
    seen |= 1 << match;
  }
  return seen == 63;
}
/* Return only a token from a fixed dictionary of common dialog resource
 * strings. No control text is persisted. This diagnostic runs in the test
 * process and is never supplied to the point scorer. */
static unsigned caption_mask(void) {
  const WCHAR *labels[] = {
      L"Образец", L"Что",         L"Найти",       L"Что найти", L"Поиск",
      L"Искать",  L"Заменить на", L"Чем",         L"Замена",    L"Заменить",
      L"На",      L"Find what",   L"Replace with"};
  unsigned mask = 0;
  if (page >= 2)
    return 0;
  for (HWND h = GetWindow(dialog, GW_CHILD); h; h = GetWindow(h, GW_HWNDNEXT)) {
    if (!own_child(h) || !IsWindowVisible(h) || !class_is(h, L"Static"))
      continue;
    WCHAR raw[96] = {0}, label[96] = {0};
    int length = GetWindowTextW(h, raw, 96);
    if (length <= 0 || length >= 95)
      continue;
    int k = 0;
    for (int i = 0; i < length; i++) {
      if (raw[i] != L'&' && raw[i] != L':')
        label[k++] = raw[i];
    }
    while (k && label[k - 1] == L' ')
      label[--k] = 0;
    for (size_t i = 0; i < sizeof(labels) / sizeof(labels[0]); i++) {
      if (!_wcsicmp(labels[i], label))
        mask |= 1u << i;
    }
  }
  return mask;
}
static void collect(void) {
  count = 0;
  int extensions = 0;
  if (page < 2) {
    mark(GetDlgItem(dialog, edt1), "entry", 0, 0, NULL);
    if (page == 1)
      mark(GetDlgItem(dialog, edt2), "entry", 1, 0, NULL);
    mark(GetDlgItem(dialog, chx1), "check", 0, 0, NULL);
    mark(GetDlgItem(dialog, chx2), "check", 1, 0, NULL);
    if (!page) {
      mark(GetDlgItem(dialog, rad1), "radio", 0, 0, NULL);
      mark(GetDlgItem(dialog, rad2), "radio", 1, 0, NULL);
    }
    mark(GetDlgItem(dialog, IDOK), "find", 0, 0, NULL);
  } else {
    HWND edit = GetDlgItem(dialog, edt1);
    HWND combo = GetDlgItem(dialog, cmb13);
    if (!own_child(edit) && own_child(combo)) {
      HWND box = FindWindowExW(combo, NULL, L"ComboBox", NULL);
      if (!box)
        box = combo;
      edit = FindWindowExW(box, NULL, L"Edit", NULL);
    }
    mark(edit, "entry", 2, 0, NULL);
    HWND types = GetDlgItem(dialog, cmb1);
    if (types) {
      RECT bounds;
      if (GetClientRect(types, &bounds)) {
        bounds.left = max(0, bounds.right - GetSystemMetrics(SM_CXVSCROLL));
        mark(types, "select", 0, 0, &bounds);
      }
    }
    for (int i = 0; i < 6; i++) {
      WCHAR value[180] = {0};
      LVITEMW part = {0};
      part.pszText = value;
      part.cchTextMax = 180;
      SendMessageW(list_view, LVM_GETITEMTEXTW, i, (LPARAM)&part);
      int token = name_index(value);
      if (token < 0)
        fail("foreign list entry");
      extensions += wcscmp(value, names[token]) == 0;
      RECT box = {0};
      if (ListView_GetItemRect(list_view, i, &box, LVIR_LABEL)) {
        RECT inside, clip;
        GetClientRect(list_view, &inside);
        if (IntersectRect(&clip, &inside, &box) && clip.right - clip.left >= 30)
          mark(list_view, "file", token, i, &clip);
      }
    }
    mark(GetDlgItem(dialog, IDOK), "primary", page - 2, 0, NULL);
  }
  mark(GetDlgItem(dialog, IDCANCEL), "cancel", 0, 0, NULL);
  if (!replay) {
    WCHAR caption[64] = {0};
    GetDlgItemTextW(dialog, IDCANCEL, caption, 64);
    int language = wcschr(caption, L'О') || wcschr(caption, L'о') ? 1 : 0;
    HDC dc = GetDC(dialog);
    POINT origin = {0, 0};
    if (page >= 2)
      MapWindowPoints(list_view, dialog, &origin, 1);
    fprintf(facts, "%d\t%d\t%d\t%d\t%ld\t%ld\t%u\t%u\t%llu\t%u\n", page,
            language, GetDeviceCaps(dc, LOGPIXELSX), extensions, origin.x,
            origin.y, probes, ready, (unsigned long long)waiting_ms,
            caption_mask());
    ReleaseDC(dialog, dc);
  }
  if (count < 2)
    fail("too few controls");
  for (int i = 0; i < count; ++i) {
    Target *item = &targets[i];
    RECT v = item->box;
    fprintf(layout, "%d\t%d\t%s\t%d\t%ld\t%ld\t%ld\t%ld\n", page, i, item->kind,
            item->key, v.left, v.top, v.right, v.bottom);
  }
}
static HWND target_at(POINT screen) {
  HWND h = dialog;
  for (int depth = 0; depth < 10; depth++) {
    POINT p = screen;
    ScreenToClient(h, &p);
    HWND next = ChildWindowFromPointEx(
        h, p, CWP_SKIPDISABLED | CWP_SKIPINVISIBLE | CWP_SKIPTRANSPARENT);
    if (next && next != h && own_child(next) && class_is(next, L"Button") &&
        (GetWindowLongW(next, GWL_STYLE) & BS_TYPEMASK) == BS_GROUPBOX) {
      // A group box is transparent in its interior. Wine's
      // RealChildWindowFromPoint may return the decorative group instead of the
      // underlying radio button.
      for (HWND sibling = GetWindow(h, GW_CHILD); sibling;
           sibling = GetWindow(sibling, GW_HWNDNEXT)) {
        RECT box;
        if (own_child(sibling) && IsWindowVisible(sibling) &&
            IsWindowEnabled(sibling) && class_is(sibling, L"Button") &&
            GetWindowRect(sibling, &box) && PtInRect(&box, screen) &&
            (GetWindowLongW(sibling, GWL_STYLE) & BS_TYPEMASK) != BS_GROUPBOX) {
          next = sibling;
          break;
        }
      }
    }
    if (!next || next == h || !own_child(next))
      break;
    h = next;
  }
  return h;
}
static int click(Target *t, int x, int y) {
  POINT where = {x, y};
  if (!PtInRect(&t->box, where))
    return 0;
  if (!strcmp(t->kind, "primary") || !strcmp(t->kind, "cancel"))
    return -1;
  ClientToScreen(dialog, &where);
  HWND child = target_at(where);
  if (child != t->child && page < 2) {
    POINT pt = {x, y};
    child = RealChildWindowFromPoint(dialog, pt);
  }
  if (child != t->child || !own_child(child))
    return 0;
  POINT point = where;
  ScreenToClient(child, &point);
  int previous = 0;
  if (!strcmp(t->kind, "check") || !strcmp(t->kind, "radio")) {
    previous = (int)SendMessageW(child, BM_GETCHECK, 0, 0);
    if (!strcmp(t->kind, "radio")) {
      CheckRadioButton(dialog, rad1, rad2, t->key ? rad1 : rad2);
      previous = BST_UNCHECKED;
    }
  }
  if (!strcmp(t->kind, "file")) {
    if (child != list_view)
      return 0;
    LVHITTESTINFO info = {0};
    info.pt = point;
    if (SendMessageW(child, LVM_HITTEST, 0, (LPARAM)&info) != t->sub)
      return 0;
    ListView_SetItemState(child, -1, 0, LVIS_SELECTED | LVIS_FOCUSED);
  }
  if (!strcmp(t->kind, "entry"))
    SetFocus(dialog);
  int old_notices = notices;
  LPARAM packed = MAKELPARAM(point.x, point.y);
  if (!PostMessageW(child, WM_LBUTTONDOWN, MK_LBUTTON, packed) ||
      !PostMessageW(child, WM_LBUTTONUP, 0, packed))
    fail("local dispatch");
  pump();
  if (!ours(dialog) || !own_child(child))
    fail("unexpected closure");
  if (!strcmp(t->kind, "entry")) {
    if (GetFocus() != child)
      return 0;
    WCHAR old[256], value[256];
    GetWindowTextW(child, old, 256);
    SendMessageW(child, EM_SETSEL, 0, -1);
    SendMessageW(child, WM_CHAR, L'7', 1);
    pump();
    GetWindowTextW(child, value, 256);
    SetWindowTextW(child, old);
    return !wcscmp(value, L"7");
  }
  if (!strcmp(t->kind, "check") || !strcmp(t->kind, "radio")) {
    int now = (int)SendMessageW(child, BM_GETCHECK, 0, 0);
    SendMessageW(child, BM_SETCHECK, previous, 0);
    return now != previous;
  }
  if (!strcmp(t->kind, "find"))
    return notices > old_notices;
  if (!strcmp(t->kind, "select")) {
    int visible = (int)SendMessageW(child, CB_GETDROPPEDSTATE, 0, 0);
    SendMessageW(child, CB_SHOWDROPDOWN, FALSE, 0);
    return !!visible;
  }
  if (!strcmp(t->kind, "file"))
    return (ListView_GetItemState(child, t->sub, LVIS_SELECTED) &
            LVIS_SELECTED) != 0;
  fail("unexpected role");
  return 0;
}
/* Independent read-only MSAA measurement. No control-ID lookup, ListView
 * messages, known filenames, cached target bounds or item indices from the
 * geometric scorer are used to derive a hint. No default action is invoked.
 * The accessibility scope is exactly the pinned folder's own list window. */
static int inspect_item(IAccessible *container, VARIANT id, FILE *out) {
  VARIANT role, state;
  VariantInit(&role);
  VariantInit(&state);
  int ok = 0;
  BSTR label = NULL;
  if (IAccessible_get_accRole(container, id, &role) != S_OK ||
      V_VT(&role) != VT_I4)
    goto leave;
  if (V_I4(&role) != ROLE_SYSTEM_LISTITEM) {
    ok = 1;
    goto leave;
  }
  if (IAccessible_get_accState(container, id, &state) != S_OK ||
      V_VT(&state) != VT_I4 ||
      IAccessible_get_accName(container, id, &label) != S_OK || !label)
    goto leave;
  UINT len = SysStringLen(label);
  LONG x, y, width, height;
  if (!len || len > 90 || wcscspn(label, L"\r\n\t") != len ||
      IAccessible_accLocation(container, &x, &y, &width, &height, id) != S_OK)
    goto leave;
  if (width < 1 || height < 1 || width > 8192 || height > 8192 || x < -99999 ||
      y < -99999 || x > 99999 || y > 99999)
    goto leave;
  RECT rect = {x, y, x + width, y + height}, client, inside;
  GetClientRect(list_view, &client);
  MapWindowPoints(HWND_DESKTOP, list_view, (POINT *)&rect, 2);
  int visible =
      IntersectRect(&inside, &client, &rect) && EqualRect(&inside, &rect) &&
      width > 8 && height > 5 &&
      !(V_I4(&state) & (STATE_SYSTEM_OFFSCREEN | STATE_SYSTEM_INVISIBLE |
                        STATE_SYSTEM_UNAVAILABLE | STATE_SYSTEM_PROTECTED));
  MapWindowPoints(list_view, dialog, (POINT *)&rect, 2);
  char utf8[400];
  if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, label, -1, utf8,
                           sizeof(utf8), NULL, NULL))
    goto leave;
  fprintf(out, "%d\t%d\t%ld\t%ld\t%ld\t%ld\t%s\n", page, visible, rect.left,
          rect.top, rect.right, rect.bottom, utf8);
  ok = 1;
leave:
  SysFreeString(label);
  VariantClear(&state);
  VariantClear(&role);
  return ok;
}
static void tree_probe(void) {
  if (!ours(dialog) || !own_child(list_view) || !IsWindowVisible(list_view))
    fail("tree scope");
  IAccessible *root = NULL;
  LONG n = 0, total = 0;
  int ok = 0;
  WCHAR path[MAX_PATH + 30];
  swprintf(path, MAX_PATH + 30, L"%ls\\tree%d.tsv", workdir, page);
  FILE *out = _wfopen(path, L"wb");
  if (!out)
    fail("tree observations");
  if (AccessibleObjectFromWindow(list_view, OBJID_CLIENT, &IID_IAccessible,
                                 (void **)&root) != S_OK ||
      !root)
    goto finish;
  if (IAccessible_get_accChildCount(root, &n) != S_OK || n <= 0 || n > 128)
    goto finish;
  VARIANT items[128];
  for (int i = 0; i < n; i++)
    VariantInit(&items[i]);
  if (AccessibleChildren(root, 0, n, items, &total) == S_OK && total == n) {
    ok = 1;
    for (int i = 0; i < n; i++) {
      VARIANT id = items[i];
      if (V_VT(&id) == VT_I4)
        ok &= inspect_item(root, id, out);
      else if (V_VT(&id) == VT_DISPATCH && V_DISPATCH(&id)) {
        IAccessible *child = NULL;
        if (IDispatch_QueryInterface(V_DISPATCH(&id), &IID_IAccessible,
                                     (void **)&child) == S_OK &&
            child) {
          VARIANT own;
          VariantInit(&own);
          V_VT(&own) = VT_I4;
          V_I4(&own) = CHILDID_SELF;
          ok &= inspect_item(child, own, out);
          IAccessible_Release(child);
        } else
          ok = 0;
      } else
        ok = 0;
    }
  }
  for (int i = 0; i < n; i++)
    VariantClear(&items[i]);
finish:
  if (root)
    IAccessible_Release(root);
  fprintf(out, "%s\t%ld\t%ld\n", ok ? "COMPLETE" : "UNAVAILABLE", n, total);
  fclose(out);
}
static void examine(void) {
  RedrawWindow(dialog, NULL, NULL,
               RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN | RDW_ERASE);
  pump();
  collect();
  if (!replay && page >= 2) {
    snapshot(dialog, SURFACE, L"surface");
  }
  snapshot(dialog, 0, replay ? L"again" : L"image");
  if (!replay && page >= 2) {
    /* Capture diagnostics for blank surfaces. Measured regions and
     * accessibility data never reach the action model. */
    snapshot(dialog, 2 /* PW_RENDERFULLCONTENT */, L"full");
    snapshot(list_view, 0, L"child");
    snapshot(list_view, PRINT_CLIENT, L"wmprint");
    tree_probe();
  }
  for (int j = 0; j < tries; j++)
    if (attempts[j].page == page) {
      Point a = attempts[j];
      if (a.index < 0 || a.index >= count)
        fail("bad click index");
      int ok = click(&targets[a.index], a.x, a.y);
      fprintf(events, "%d\t%d\t%d\n", page, a.index, ok);
    }
  done = 1;
  PostMessageW(dialog, WM_COMMAND, MAKEWPARAM(IDCANCEL, BN_CLICKED),
               (LPARAM)GetDlgItem(dialog, IDCANCEL));
}
/* A shell list can have all its items before the renderer supplies any
 * label ink. Use the full list region, never item rectangles or strings.
 * Check for eight high-contrast horizontal transitions on two scan lines.
 * This tolerates empty margins and ignores uniform fills and borders. */
static int list_rendered(void) {
  if (!ours(dialog) || !own_child(list_view))
    return 0;
  RECT frame, list;
  if (!GetClientRect(dialog, &frame) || !GetClientRect(list_view, &list))
    return 0;
  int w = frame.right, h = frame.bottom;
  MapWindowPoints(list_view, dialog, (POINT *)&list, 2);
  if (w < 100 || h < 60 || w > 2600 || h > 1500 || list.left < 0 ||
      list.top < 0 || list.right > w || list.bottom > h)
    return 0;
  BITMAPINFO info = {0};
  info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  info.bmiHeader.biWidth = w;
  info.bmiHeader.biHeight = -h;
  info.bmiHeader.biPlanes = 1;
  info.bmiHeader.biBitCount = 32;
  HDC dc = CreateCompatibleDC(NULL);
  void *pixels = NULL;
  HBITMAP bmp = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &pixels, NULL, 0);
  if (!dc || !bmp || !pixels)
    fail("list visibility probe");
  HGDIOBJ old = SelectObject(dc, bmp);
  PatBlt(dc, 0, 0, w, h, WHITENESS);
  BOOL valid = PrintWindow(dialog, dc, PW_CLIENTONLY | 2);
  GdiFlush();
  int rows = 0;
  if (valid)
    for (int y = list.top + 3; y < list.bottom - 3 && rows < 2; y++) {
      int edges = 0;
      const BYTE *line = (BYTE *)pixels + y * w * 4;
      for (int x = list.left + 4; x < list.right - 3; x++)
        if (abs((int)line[x * 4 + 1] - line[x * 4 - 3]) >= 48 && ++edges >= 8) {
          ++rows;
          break;
        }
    }
  SelectObject(dc, old);
  DeleteObject(bmp);
  DeleteDC(dc);
  return rows >= 2;
}
static UINT_PTR CALLBACK files_hook(HWND child, UINT message, WPARAM w,
                                    LPARAM l) {
  (void)w;
  (void)l;
  if (message == WM_INITDIALOG) {
    dialog = GetParent(child);
    if (!ours(dialog))
      fail("hook ownership");
    initialized = 1;
    opened = GetTickCount64();
    if (!SetTimer(child, 31, 30, NULL))
      fail("file watchdog");
  } else if (message == WM_TIMER && w == 31 && !busy && !done) {
    if (wait_ticks++ > 450)
      fail("isolated folder or list unavailable");
    if (!files_ready()) {
      stable_ticks = 0;
      return 0;
    }
    if (++stable_ticks < 2)
      return 0;
    ++probes;
    ready = list_rendered();
    if (!ready && probes == 1) {
      ListView_RedrawItems(list_view, 0, 5);
      RedrawWindow(list_view, NULL, NULL,
                   RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN |
                       RDW_ERASE | RDW_FRAME);
      GdiFlush();
    }
    waiting_ms = GetTickCount64() - opened;
    if (!ready && probes < 40 && waiting_ms < 1400)
      return 0;
    KillTimer(child, 31);
    busy = 1;
    examine();
  } else if (message == WM_NOTIFY && ((NMHDR *)l)->code == CDN_FILEOK) {
    SetWindowLongPtrW(child, DWLP_MSGRESULT, 1);
    return 1;
  }
  return 0;
}
static LRESULT CALLBACK receive(HWND h, UINT m, WPARAM w, LPARAM l) {
  if (m == find_event) {
    FINDREPLACEW *info = (FINDREPLACEW *)l;
    if (info->Flags & FR_FINDNEXT)
      notices++;
    return 0;
  }
  return DefWindowProcW(h, m, w, l);
}
static void create(int n) {
  page = n;
  done = 0;
  busy = 0;
  wait_ticks = 0;
  stable_ticks = 0;
  initialized = 0;
  probes = 0;
  waiting_ms = 0;
  ready = 0;
  if (page < 2) {
    WCHAR word[64] = L"Orbit", replacement[64] = L"";
    FINDREPLACEW probe = {0};
    probe.lStructSize = sizeof(probe);
    probe.hwndOwner = owner;
    probe.lpstrFindWhat = word;
    probe.wFindWhatLen = 64;
    probe.lpstrReplaceWith = replacement;
    probe.wReplaceWithLen = 64;
    if (ru)
      wcscpy(word, L"Маяк");
    probe.Flags = FR_DOWN;
    dialog = page == 0 ? FindTextW(&probe) : ReplaceTextW(&probe);
    if (!ours(dialog))
      fail("find dialog");
    ShowWindow(dialog, SW_SHOWNORMAL);
    pump();
    examine();
    pump();
    if (IsWindow(dialog))
      DestroyWindow(dialog);
  } else {
    WCHAR name[MAX_PATH + 32] = L"";
    if (!SetCurrentDirectoryW(folder))
      fail("select local directory");
    // A path ending in a directory separator is an invalid initial file
    // name on some Windows versions. Set only the directory, and keep
    // rejecting dialogs that did not actually open the pinned directory.
    OPENFILENAMEW settings = {0};
    settings.lStructSize = sizeof(settings);
    settings.hwndOwner = owner;
    settings.lpstrInitialDir = folder;
    settings.lpstrFile = name;
    settings.nMaxFile = MAX_PATH + 32;
    settings.lpstrFilter = ru ? L"Текстовые документы\0*.txt\0Все файлы\0*.*\0"
                              : L"Text files\0*.txt\0All files\0*.*\0";
    settings.Flags = OFN_ENABLEHOOK | OFN_EXPLORER | OFN_HIDEREADONLY |
                     OFN_NOCHANGEDIR | OFN_DONTADDTORECENT |
                     OFN_NONETWORKBUTTON;
    settings.lpfnHook = files_hook;
    if (page == 2 ? GetOpenFileNameW(&settings) : GetSaveFileNameW(&settings))
      fail("unexpected file commit");
    DWORD error = CommDlgExtendedError();
    if (!done || error) {
      fprintf(stderr,
              "fixture: file setup page=%d replay=%d initialized=%u "
              "ticks=%u stable=%u measured=%d CommDlgExtendedError=0x%08lx\n",
              page, replay, initialized, wait_ticks, stable_ticks, done, error);
      fail(!initialized ? "file initialization"
           : !done      ? "file closed early"
                        : "file cancellation");
    }
    if (!SetCurrentDirectoryW(workdir))
      fail("restore working directory");
  }
}
int wmain(int argc, WCHAR **argv) {
  if (argc != 2 && argc != 3)
    return 1;
  if (wcscmp(argv[1], L"en") && wcscmp(argv[1], L"ru"))
    return 1;
  ru = !wcscmp(argv[1], L"ru");
  replay = argc == 3;
  SetProcessDPIAware();
  SetThreadUILanguage(ru ? 0x419 : 0x409);
  HRESULT valid = OleInitialize(NULL);
  if (FAILED(valid))
    fail("OLE");
  DWORD length = GetCurrentDirectoryW(MAX_PATH, workdir);
  if (!length || length >= MAX_PATH - 20)
    fail("working directory");
  WCHAR temporary[MAX_PATH] = {0};
  DWORD required = GetFullPathNameW(L"fixture", MAX_PATH, temporary, NULL);
  if (!required || required >= MAX_PATH)
    fail("absolute directory");
  DWORD actual = GetLongPathNameW(temporary, folder, MAX_PATH);
  if (!actual || actual >= MAX_PATH)
    fail("canonical directory");
  pinned = pin_directory(folder, &folder_id);
  if (pinned == INVALID_HANDLE_VALUE)
    fail("pin isolated directory");
  const WCHAR *labels[6] = {L"Pivot 248", L"Pivot 284", L"Pivot 428",
                            L"Pivot 824", L"Pivot 482", L"Pivot 842"};
  const WCHAR *rus[6] = {L"Лотос 248", L"Лотос 284", L"Лотос 428",
                         L"Лотос 824", L"Лотос 482", L"Лотос 842"};
  for (int i = 0; i < 6; i++)
    swprintf(names[i], 90, L"%ls.txt", ru ? rus[i] : labels[i]);
  if (replay) {
    FILE *input = _wfopen(argv[2], L"r");
    if (!input)
      fail("input table");
    char line[100];
    while (fgets(line, sizeof(line), input)) {
      if (tries >= MAX_CLICKS)
        fail("too many clicks");
      Point *pt = &attempts[tries++];
      if (sscanf(line, "%d%d%d%d", &pt->page, &pt->index, &pt->x, &pt->y) !=
              4 ||
          pt->page < 0 || pt->page > 3)
        fail("input row");
    }
    fclose(input);
    events = fopen("events.tsv", "wb");
    if (!events)
      fail("events");
  }
  if (!replay) {
    facts = fopen("facts.tsv", "wb");
    if (!facts)
      fail("facts");
  }
  layout = fopen(replay ? "replay.tsv" : "layout.tsv", "wb");
  if (!layout)
    fail("layout");
  find_event = RegisterWindowMessageW(FINDMSGSTRINGW);
  WNDCLASSW wc = {0};
  wc.lpfnWndProc = receive;
  wc.hInstance = GetModuleHandleW(NULL);
  wc.lpszClassName = L"ShiroCommonDialogOwner";
  if (!RegisterClassW(&wc))
    fail("window class");
  owner = CreateWindowW(wc.lpszClassName, L"Local test", WS_OVERLAPPED, 120,
                        120, 640, 480, NULL, NULL, wc.hInstance, NULL);
  if (!owner)
    fail("owner");
  for (int n = 0; n < 4; n++)
    create(n);
  DestroyWindow(owner);
  if (events)
    fclose(events);
  if (facts)
    fclose(facts);
  fclose(layout);
  CloseHandle(pinned);
  OleUninitialize();
  return 0;
}
