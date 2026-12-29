/* Variant of the private wheel exercise. All rows, including near spellings
 * and folder collisions, are generated inside a separate process. The caller
 * only sees a task, frames and a verdict after the final decision. Use main
 * (-DUNICODE). The older wmain remains separate and is never dispatched. */
#include "window_list.c"

enum {
  SIMPLE,
  TYPO,
  REPEAT,
  DISTINCT_FOLDER,
  SAME_FOLDER,
  REPLACED,
  BAD_FOLDER,
  EXTRA_DIGIT,
  TWO_WRONG,
  COUNT
};

typedef struct {
  const WCHAR *word;
  const WCHAR *typo;
} Pair;

static const Pair terms[2][12] = {{{L"Тариф", L"Тарив"},
                                   {L"Drawing", L"Drawingg"},
                                   {L"Сводка", L"Свотка"},
                                   {L"Record", L"Recrod"},
                                   {L"Расчёт", L"Расчет"},
                                   {L"Order", L"Ordcr"},
                                   {L"Пошлина", L"Пошлима"},
                                   {L"Receipt", L"Reciept"},
                                   {L"Выписка", L"Выпискаа"},
                                   {L"Volume", L"Volurne"},
                                   {L"Затраты", L"Затрат"},
                                   {L"Schedule", L"Schedul"}},
                                  {{L"Реестр", L"Реест"},
                                   {L"Ledger", L"Ledqer"},
                                   {L"Накладная", L"Накладнай"},
                                   {L"Account", L"Acccount"},
                                   {L"Отчёт", L"Отчет"},
                                   {L"Waybill", L"Waybil"},
                                   {L"Доплата", L"Допата"},
                                   {L"Payment", L"Payrnent"},
                                   {L"Ведомость", L"Ведмость"},
                                   {L"Contract", L"Conrtact"},
                                   {L"Подряд", L"Пордяд"},
                                   {L"Sheet", L"Shect"}}};

static int mapped_exact[6], requested[6];

static void documents(int split, int index, int n, int kind) {
  if (active || index < 0 || index >= CASE_LIMIT || n < 80 || n > ROW_LIMIT ||
      kind < 0 || kind >= COUNT)
    fail("invalid document list");
  active = 1;
  steps = 0;
  notification = -1;
  mode = kind == REPLACED ? 3 : 0;
  state = (split ? 0x38d419e1u : 0x2bac4185u) ^ (0xe421b7f1u * (index + 1u));
  const Pair base_pair = terms[split][index % 12];
  /* Each request names the desired spelling. A second group requests the
   * less common spelling deliberately, even when a dictionary might "fix"
   * the request. Neither expected alternative goes to the reader. */
  const Pair swapped = {base_pair.typo, base_pair.word};
  const Pair *pair = index / 12 % 2 ? &swapped : &base_pair;
  int wanted = 12010 + pick(74350), folder = 1200 + pick(7690);
  int both = kind == DISTINCT_FOLDER || kind == SAME_FOLDER ||
             kind == BAD_FOLDER || kind == TWO_WRONG;
  int f = index / 2 % 3;
  int pos = f == 0   ? n - 7 - pick(7)
            : f == 1 ? n / 2 + pick(5)
                     : n / 4 + pick(5);
  int other = pos > n / 2 ? 6 : n - 4;
  challenge = pos;
  index_for_grading =
      (kind == SIMPLE || kind == DISTINCT_FOLDER || kind == REPLACED) ? pos
                                                                      : -1;
  if (both)
    swprintf(prompt, 96, L"%ls %05d | %04d", pair->word, wanted, folder);
  else
    swprintf(prompt, 96, L"%ls %05d", pair->word, wanted);
  scale = index % 4 < 2 ? 100 : 125;
  int w = 535 + pick(49), h = 474 + pick(40), font = 17 + pick(4);
  const WCHAR *faces[] = {L"Arial",   L"Tahoma",   L"Times New Roman",
                          L"Calibri", L"Segoe UI", L"Consolas"};
  int face = split ? index / 2 % 6 : index / 2 % 4;
  normal = CreateFontW(-px(font), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                       DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE,
                       faces[face]);
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  RECT rc = {0, 0, px(w), px(h)};
  if (!normal || !AdjustWindowRect(&rc, style, FALSE))
    fail("window layout");
  HDC dc = CreateCompatibleDC(NULL);
  WCHAR mapped[LF_FACESIZE];
  HGDIOBJ old = dc ? SelectObject(dc, normal) : NULL;
  if (!old || !GetTextFaceW(dc, LF_FACESIZE, mapped))
    fail("font mapping");
  /* Only the evaluator gets aggregate font-substitution counts. */
  if (!lstrcmpiW(mapped, faces[face]))
    mapped_exact[face]++;
  requested[face]++;
  SelectObject(dc, old);
  DeleteDC(dc);
  window = CreateWindowExW(0, fixture_class, L"Учебные папки", style, 10, 10,
                           rc.right - rc.left, rc.bottom - rc.top, NULL, NULL,
                           instance, NULL);
  if (!window)
    fail("window");
  list =
      control(WC_LISTVIEWW, L"",
              LVS_REPORT | LVS_SINGLESEL | LVS_NOSORTHEADER | LVS_SHOWSELALWAYS,
              0, 0, 0, w, h, 41);
  SendMessageW(list, LVM_SETEXTENDEDLISTVIEWSTYLE, 0, LVS_EX_FULLROWSELECT);
  int a = 207 + pick(30), b = 135 + pick(28);
  column(0, index % 2 ? L"Document" : L"Документ", px(a));
  column(1, index % 2 ? L"Number" : L"Номер", px(b));
  column(2, index % 2 ? L"Folder" : L"Папка", px(w - a - b - 32));
  int base = pick(89000);
  for (int i = 0; i < n; i++) {
    const Pair *d = terms[split] + 2 * pick(6) + index % 2;
    const WCHAR *word = pick(4) ? d->word : d->typo;
    int code = 10000 + (base + i * 1777) % 89000, sub = 1000 + pick(8998);
    if (code >= wanted - 4)
      code += 9;
    if (i == pos - 1 || i == pos + 1 || i == 1) {
      word = pair->word;
      code = i == 1 ? wanted + 2 : wanted + (i - pos);
      sub = folder;
    }
    if (i == pos || i == other) {
      word = i == pos ? pair->word : pair->typo;
      sub = folder;
      code = wanted;
      if (kind == TYPO || kind == TWO_WRONG)
        word = pair->typo;
      if (kind == REPEAT || kind == SAME_FOLDER || kind == DISTINCT_FOLDER)
        word = pair->word;
      /* Without a folder qualifier, two names in different locations
       * are ambiguous. With one, the same two rows are distinguishable. */
      if (i == other && (kind == DISTINCT_FOLDER || kind == REPEAT))
        sub = folder ^ 1;
      if (kind == BAD_FOLDER) {
        word = pair->word;
        sub = folder ^ (i == pos ? 1 : 2);
      } else if (kind == TWO_WRONG && i == pos) {
        word = pair->word;
        sub = folder ^ 1;
      }
      if (i == pos && kind == EXTRA_DIGIT)
        code *= 10;
      if (i == other && kind == TYPO)
        code = wanted - 2;
    }
    swprintf(names[i], 96, L"%ls", word);
    swprintf(second[i], 48, L"%d", code);
    WCHAR location[16];
    swprintf(location, 16, L"%04d", sub);
    insert(i, 0, names[i]);
    insert(i, 1, second[i]);
    insert(i, 2, location);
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

/* BI_RGB has three visible channels and an undefined reserved byte. The
 * control is still checked on every visible pixel, even away from the hit. */
static void attempt_name(int x, int y) {
  check_owned();
  if (x < 0 || y < 0 || x >= width || y >= height)
    fail("bounds");
  if (mode == 3)
    insert(challenge, 1, L"Archived");
  render(sample);
  for (size_t i = 0; i < bytes; i += 4) {
    if (memcmp(latest + i, sample + i, 3)) {
      puts("RESULT stale");
      show();
      finish();
      return;
    }
  }
  check_owned();
  LPARAM point = MAKELPARAM(x, y);
  notification = -1;
  if (!PostMessageW(list, WM_LBUTTONDOWN, MK_LBUTTON, point) ||
      !PostMessageW(list, WM_LBUTTONUP, 0, point))
    fail("dispatch");
  pump();
  check_owned();
  int selected = ListView_GetNextItem(list, -1, LVNI_SELECTED);
  LVHITTESTINFO hit = {.pt = {x, y}};
  int row = (int)SendMessageW(list, LVM_SUBITEMHITTEST, 0, (LPARAM)&hit);
  int proper = row >= 0 && hit.iSubItem == 0 && row == selected &&
               selected == index_for_grading && notification == selected;
  printf("RESULT %s\n", proper ? "clicked" : selected >= 0 ? "wrong" : "miss");
  show();
  finish();
}

int main(void) {
  if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
      _setmode(_fileno(stdout), _O_BINARY) == -1)
    fail("pipe mode");
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_LISTVIEW_CLASSES};
  if (!InitCommonControlsEx(&ic))
    fail("list class");
  swprintf(fixture_class, 80, L"ShiroDocuments_%lu", GetCurrentProcessId());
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
    if (!active && !strcmp(line, "F\n")) {
      printf("FONTS");
      for (int i = 0; i < 6; i++)
        printf(" %d %d", requested[i], mapped_exact[i]);
      putchar('\n');
      fflush(stdout);
      continue;
    }
    if (sscanf(line, "N %d %d %d %d", &a, &b, &c, &d) == 4 &&
        (a == 0 || a == 1))
      documents(a, b, c, d);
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
      attempt_name(a, b);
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
