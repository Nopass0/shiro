/* Private changing Win32 ListView. Only the locally generated child is
 * captured. Hints are scored by hit test without dispatching any clicks. */
#include "window_list.c"

typedef struct {
  const WCHAR *word, *other;
} Term;

static const Term terms[][2] = {
    {{L"Путёвка", L"Путевка"}, {L"Outline", L"Outllne"}},
    {{L"Страница", L"Страници"}, {L"Issue", L"Isue"}},
    {{L"Протокол", L"Проткол"}, {L"Papers", L"Papeis"}},
    {{L"Зачёт", L"Зачет"}, {L"Owner", L"Owmer"}},
    {{L"Подборка", L"Подброка"}, {L"Notice", L"Notlce"}},
    {{L"Журнал", L"Журналл"}, {L"Packet", L"Packct"}}};
static const Term held[][2] = {
    {{L"Счётчик", L"Счетчик"}, {L"Folder", L"Foldec"}},
    {{L"Формуляр", L"Формуляп"}, {L"Package", L"Packge"}},
    {{L"Анкета", L"Анкетаа"}, {L"Project", L"Projeet"}},
    {{L"Учёт", L"Учет"}, {L"Title", L"Titlle"}},
    {{L"Чертёж", L"Чертеж"}, {L"Orderly", L"Orderiy"}},
    {{L"Вариант", L"Вариат"}, {L"Section", L"Sectoin"}}};
static int anchor, alternative, volume, sibling, refno;
static Term search_term;
static WCHAR wref[12], wvol[12], wsibling[12], otherno[12];

static void generate(int split, int ix, int demo) {
  if (active || split < 0 || split > 1 || ix < 0 || ix >= 24)
    fail("scenario");
  int en = ix % 2, k = ix / 2 % 6;
  state = (split ? 0xcbc58121u : 0xfc36a39u) ^ (0x2b1b126du * (ix + 1u));
  const Term (*vocab)[2] = split ? held : terms;
  Term term = vocab[k][en];
  search_term = ix < 12 ? term : (Term){term.other, term.word};
  anchor = 3 + pick(4);
  alternative = anchor + 3 + pick(3);
  if (ix % 4 >= 2) {
    int tmp = anchor;
    anchor = alternative;
    alternative = tmp;
  }
  volume = 1230 + pick(8300);
  sibling = volume ^ 1;
  refno = 13900 + pick(74500);
  swprintf(wvol, 12, L"%04d", volume);
  swprintf(wsibling, 12, L"%04d", sibling);
  swprintf(wref, 12, L"%05d", refno);
  swprintf(otherno, 12, L"%05d", refno ^ 1);
  swprintf(prompt, 96, L"%ls %ls | %ls", search_term.word, wref, wvol);
  scale = (ix + ix / 12) % 2 ? 125 : 100;
  const WCHAR *faces[] = {L"Segoe UI", L"Tahoma",  L"Arial",
                          L"Consolas", L"Calibri", L"Times New Roman"};
  const WCHAR *face = faces[(k + ix / 12 + 2 * split) % 6];
  int w = 558 + pick(42), h = 492 + pick(42);
  normal =
      CreateFontW(-px(17 + pick(4)), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                  DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                  ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE, face);
  DWORD style = WS_CAPTION | WS_SYSMENU | WS_CLIPCHILDREN;
  RECT rc = {0, 0, px(w), px(h)};
  if (!normal || !AdjustWindowRect(&rc, style, FALSE))
    fail("font");
  active = 1;
  window =
      CreateWindowExW(0, fixture_class, L"Учебный архив", style,
                      demo ? 1220 : 12, demo ? 118 : 12, rc.right - rc.left,
                      rc.bottom - rc.top, NULL, NULL, instance, NULL);
  if (!window)
    fail("window");
  list =
      control(WC_LISTVIEWW, L"", LVS_REPORT | LVS_SINGLESEL | LVS_NOSORTHEADER,
              0, 0, 0, w, h, 41);
  int a = 209 + pick(27), b = 141 + pick(18);
  column(0, en ? L"Document" : L"Документ", px(a));
  column(1, en ? L"Number" : L"Номер", px(b));
  column(2, en ? L"Folder" : L"Папка", px(w - a - b - 32));
  for (int i = 0; i < 84; i++) {
    int code = 10501 + pick(84900);
    if (abs(code - refno) < 12)
      code += 20;
    int folder = 1101 + pick(8500);
    const WCHAR *word = vocab[pick(6)][en].word;
    if (i == anchor || i == alternative) {
      word = search_term.word;
      code = refno;
      folder = i == anchor ? volume : sibling;
    } else if (abs(i - anchor) == 1) {
      word = search_term.word;
      code = refno + (i - anchor) * 2;
      folder = volume;
    }
    swprintf(names[i], 96, L"%ls", word);
    swprintf(second[i], 48, L"%05d", code);
    WCHAR id[12];
    swprintf(id, 12, L"%04d", folder);
    insert(i, 0, names[i]);
    insert(i, 1, second[i]);
    insert(i, 2, id);
  }
  ShowWindow(window, SW_SHOWNOACTIVATE);
  pump();
  check_owned();
  if (!GetClientRect(list, &rc))
    fail("size");
  width = rc.right;
  height = rc.bottom;
  if (width < 300 || height < 200 || width > 960 || height > 720)
    fail("bounds");
  bytes = (size_t)width * height * 4;
  latest = malloc(bytes);
  sample = malloc(bytes);
  if (!latest || !sample)
    fail("memory");
  char task[352];
  if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, prompt, -1, task,
                           sizeof(task), NULL, NULL))
    fail("task");
  printf("LABEL %s\n", task);
  index_for_grading = anchor;
  show();
}

static void update(int step) {
  check_owned();
  switch (step) {
  case 1: /* Swap the two folder numbers. */
    insert(anchor, 2, wsibling);
    insert(alternative, 2, wvol);
    index_for_grading = alternative;
    break;
  case 2: /* Two matches. */
    insert(anchor, 2, wvol);
    index_for_grading = -1;
    break;
  case 3: /* Different digit on one row. Other row in another folder. */
    insert(alternative, 2, wsibling);
    insert(anchor, 1, otherno);
    break;
  case 4: { /* One-letter change on the record with the right folder. */
    insert(anchor, 1, wref);
    LVITEMW item = {0};
    item.pszText = (WCHAR *)search_term.other;
    if (!SendMessageW(list, LVM_SETITEMTEXTW, (WPARAM)anchor, (LPARAM)&item))
      fail("name");
    break;
  }
  case 5: {
    LVITEMW item = {0};
    item.pszText = (WCHAR *)search_term.word;
    if (!SendMessageW(list, LVM_SETITEMTEXTW, (WPARAM)anchor, (LPARAM)&item))
      fail("restore");
    index_for_grading = anchor;
    break;
  }
  case 6:
    SendMessageW(list, WM_VSCROLL, SB_BOTTOM, 0);
    index_for_grading = -1;
    break;
  default:
    fail("step");
  }
  pump();
  show();
}

static void grade(int x, int y) {
  check_owned();
  render(sample);
  for (size_t i = 0; i < bytes; i += 4)
    if (memcmp(latest + i, sample + i, 3))
      fail("changed frame");
  int present = index_for_grading >= 0;
  if (x == -1 && y == -1) {
    puts(present ? "RESULT missed" : "RESULT absent");
  } else {
    if (x < 0 || x >= width || y < 0 || y >= height)
      fail("point");
    LVHITTESTINFO hit = {.pt = {x, y}};
    int row = (int)SendMessageW(list, LVM_SUBITEMHITTEST, 0, (LPARAM)&hit);
    puts(present && row == index_for_grading && hit.iSubItem == 0
             ? "RESULT correct"
             : "RESULT wrong");
  }
  fflush(stdout);
}

int main(int argc, char **argv) {
  int demo = argc == 2 && !strcmp(argv[1], "--show");
  if ((argc != 1 && !demo) || _setmode(_fileno(stdin), _O_BINARY) == -1 ||
      _setmode(_fileno(stdout), _O_BINARY) == -1)
    fail("mode");
  SetProcessDPIAware();
  instance = GetModuleHandleW(NULL);
  INITCOMMONCONTROLSEX ic = {sizeof(ic), ICC_LISTVIEW_CLASSES};
  if (!InitCommonControlsEx(&ic))
    fail("list class");
  swprintf(fixture_class, 80, L"ShiroArchive_%lu", GetCurrentProcessId());
  WNDCLASSEXW wc = {0};
  wc.cbSize = sizeof(wc);
  wc.lpfnWndProc = list_handler;
  wc.hInstance = instance;
  wc.lpszClassName = fixture_class;
  if (!RegisterClassExW(&wc))
    fail("register");
  char line[64];
  int epoch = 0;
  for (;;) {
    if (!fgets(line, sizeof(line), stdin) || !strcmp(line, "Q\n"))
      break;
    if (demo && !strcmp(line, "I\n")) {
      pump();
      continue;
    }
    int split, ix, x, y;
    if (!active && sscanf(line, "N %d %d", &split, &ix) == 2) {
      epoch = 0;
      generate(split, ix, demo);
    } else if (active && epoch < 6 && !strcmp(line, "U\n"))
      update(++epoch);
    else if (active && sscanf(line, "G %d %d", &x, &y) == 2)
      grade(x, y);
    else if (active && !strcmp(line, "S\n")) {
      finish();
      puts("RESULT skip");
      fflush(stdout);
    } else
      fail("command");
  }
  if (active)
    finish();
  if (!UnregisterClassW(fixture_class, instance))
    fail("unregister");
  return 0;
}
