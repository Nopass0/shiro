// Standalone Windows mouse exercise. No RPC, automation IDs or shared game
// state. clang -std=c11 -O2 -municode blocks.c -lgdi32 -o ShiroBlocks.exe
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <windows.h>
#include <windowsx.h>

#define W 866
#define H 832
#define SKY RGB(72, 165, 245)
#define OPEN RGB(148, 162, 184)
#define FULL RGB(72, 197, 144)
#define REF RGB(242, 189, 86)
#define DARK RGB(17, 23, 38)
#define PANEL RGB(29, 39, 61)
#define INK RGB(236, 242, 255)
#define FAINT RGB(169, 187, 215)
#define TILE RGB(24, 32, 46)
#define GOLD RGB(252, 207, 116)
#define RED RGB(255, 150, 135)
#define MINT RGB(111, 229, 199)
#define IDLE_BADGE RGB(103, 139, 181)
#define SLIP_BADGE RGB(255, 126, 108)
#define MIN_HOLD_MS 155
static int puzzle = 1, n = 3, side = 88, seed = 37, drift, errors, done,
           attempts;
static int src[16], dst[16], placed[16], taken[16], holding = -1, hover = -1,
                                                    last = -1, moves;
static int boardx, boardy, partsx, partsy;
static POINT cursor, origin;
static uint32_t key;
static DWORD start, finish, grab;
static LARGE_INTEGER pressed_at, started_at;
static HFONT title, heading, body, small, big;
static HBITMAP art, buffer;
static HDC canvas, picture;
static int asset_number = 0, photo_ready = 0, inject_slip = 0, slipped = 0;

static DWORD since(LARGE_INTEGER origin_time, DWORD fallback) {
  LARGE_INTEGER end, frequency;
  if (origin_time.QuadPart && QueryPerformanceCounter(&end) &&
      QueryPerformanceFrequency(&frequency) && frequency.QuadPart > 0)
    return (DWORD)((end.QuadPart - origin_time.QuadPart) * 1000 /
                   frequency.QuadPart);
  return fallback;
}

static int short_drop(DWORD held) {
  return inject_slip && held < MIN_HOLD_MS;
}

// The private working photo exists only in this exercise process. Shiro sees
// the shuffled result via a screenshot. Never pass a filename to the solver.
static int load_photo(int number) {
  if (number < 1 || number > 99) return 0;
  wchar_t path[MAX_PATH];
  DWORD len = GetModuleFileNameW(NULL, path, MAX_PATH);
  if (!len || len >= MAX_PATH - 28) return 0;
  wchar_t *p = wcsrchr(path,L'\\');
  if (!p) return 0;
  wsprintfW(p+1,L"practice\\photo%02d.bmp",number);
  HBITMAP bmp = (HBITMAP)LoadImageW(NULL,path,IMAGE_BITMAP,0,0,LR_LOADFROMFILE|LR_CREATEDIBSECTION);
  if (!bmp) return 0;
  BITMAP bi;
  int result = 0;
  if (GetObject(bmp,sizeof(bi),&bi) && bi.bmWidth == 288 && bi.bmHeight == 288 && bi.bmBitsPixel == 24) {
    HDC temp=CreateCompatibleDC(picture);
    if (temp) {
      HGDIOBJ old=SelectObject(temp,bmp);
      result=BitBlt(picture,0,0,288,288,temp,0,0,SRCCOPY)!=0;
      SelectObject(temp,old);
      DeleteDC(temp);
    }
  }
  DeleteObject(bmp);
  return result;
}
static COLORREF swatches[4] = {RGB(240, 102, 119), RGB(68, 215, 208),
                               RGB(255, 194, 71), RGB(179, 139, 255)};
static uint32_t draw_random(void) {
  key ^= key << 13;
  key ^= key >> 17;
  key ^= key << 5;
  return key;
}
static void shuffle(int *p) {
  for (int i = 0; i < n * n; i++)
    p[i] = i;
  for (int i = n * n - 1; i > 0; i--) {
    int j = draw_random() % (i + 1), a = p[i];
    p[i] = p[j];
    p[j] = a;
  }
}
static void box(HDC dc, int x, int y, int w, int h, COLORREF c) {
  RECT r = {x, y, x + w, y + h};
  SetDCBrushColor(dc, c);
  FillRect(dc, &r, GetStockObject(DC_BRUSH));
}
static void circle(HDC dc, int x, int y, int radius, COLORREF c) {
  SetDCBrushColor(dc, c);
  Ellipse(dc, x - radius, y - radius, x + radius + 1, y + radius + 1);
}
static void poly(HDC dc, POINT *p, int m, COLORREF c) {
  SetDCBrushColor(dc, c);
  Polygon(dc, p, m);
}
static HFONT face(int h, int weight) {
  return CreateFontW(-h, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET,
                     OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                     DEFAULT_PITCH, L"Tahoma");
}
static void label(HDC dc, int x, int y, const wchar_t *s, HFONT font,
                  COLORREF c) {
  SetBkMode(dc, TRANSPARENT);
  SetTextColor(dc, c);
  SelectObject(dc, font);
  TextOutW(dc, x, y, s, lstrlenW(s));
}
static int mix(int a, int b, int fraction) {
  return (a * (256 - fraction) + b * fraction) >> 8;
}
static COLORREF blend(COLORREF a, COLORREF b, int f) {
  return RGB(mix(GetRValue(a), GetRValue(b), f),
             mix(GetGValue(a), GetGValue(b), f),
             mix(GetBValue(a), GetBValue(b), f));
}
static void landscape(void) {
  HDC dc = picture;
  COLORREF sky = RGB(25, 40, 96), horizon = RGB(248, 148, 112);
  switch (seed % 4) {
  case 0:
    sky = RGB(34, 79, 128);
    horizon = RGB(251, 192, 115);
    break;
  case 1:
    sky = RGB(45, 35, 108);
    horizon = RGB(255, 148, 136);
    break;
  case 2:
    sky = RGB(49, 93, 139);
    horizon = RGB(181, 239, 214);
    break;
  }
  for (int i = 0; i < 178; i++)
    box(dc, 0, i, 288, 1, blend(sky, horizon, i * 255 / 177));
  for (int i = 0; i < 80; i++) {
    int x = draw_random() % 288, y = draw_random() % 121;
    box(dc, x, y, 1 + i % 2, 1 + i % 2, RGB(255, 236, 209));
    if (i % 14 == 1) {
      box(dc, x - 2, y, 5, 1, INK);
      box(dc, x, y - 2, 1, 5, INK);
    }
  }
  int sun = 90 + draw_random() % 119, sy = 83 + draw_random() % 26;
  for (int r = 50; r >= 34; r--)
    circle(dc, sun, sy, r, blend(RGB(255, 211, 149), horizon, (r - 34) * 14));
  circle(dc, sun, sy, 33, RGB(255, 238, 171));
  for (int j = 0; j < 5; j++) {
    int y = sy + 8 + 5 * j;
    box(dc, sun - 34, y, 70, 2,
        blend(RGB(238, 154, 146), RGB(255, 193, 128), j * 43));
  }
  for (int i = 0; i < 7; i++) {
    int x = i * 53 - 16, y = 66 + draw_random() % 63;
    POINT m[] = {{x - 80, 185}, {x, y}, {x + 88, 186}};
    POINT lit[] = {{x, y},
                   {x + 88, 186},
                   {x + 33, 183},
                   {x + 21, y + 48},
                   {x + 14, y + 41}};
    POINT snow[] = {{x - 20, y + 29}, {x, y},           {x + 22, y + 27},
                    {x + 11, y + 21}, {x + 10, y + 28}, {x - 3, y + 13},
                    {x - 10, y + 27}};
    poly(dc, m, 3, blend(RGB(93, 89, 164), RGB(53, 59, 119), i * 33));
    poly(dc, lit, 5, blend(RGB(204, 131, 167), RGB(115, 97, 164), i * 30));
    poly(dc, snow, 7, RGB(238, 207, 219));
  }
  for (int y = 157; y < 288; y++)
    box(dc, 0, y, 288, 1,
        blend(RGB(109, 148, 184), RGB(28, 49, 111), (y - 157) * 255 / 130));
  for (int y = 157; y < 288; y += 2) {
    int w = (draw_random() % 42) + 6;
    int x = sun + (int)(draw_random() % 36) - 17;
    box(dc, x - w / 2, y, w, 1,
        blend(RGB(254, 195, 146), RGB(120, 92, 157), (y - 157) * 235 / 130));
    box(dc, draw_random() % 288, y, 4 + draw_random() % 32, 1,
        RGB(114, 161, 194));
  }
  for (int i = 0; i < 2; i++) {
    int x = 46 + i * 184, y = 178 + i * 28;
    POINT hull[] = {{x - 11, y}, {x + 14, y}, {x + 9, y + 5}, {x - 6, y + 5}};
    POINT sail[] = {{x - 1, y - 28}, {x - 1, y - 2}, {x - 12, y - 2}};
    POINT front[] = {{x + 1, y - 21}, {x + 1, y - 2}, {x + 10, y - 2}};
    poly(dc, hull, 4, DARK);
    poly(dc, sail, 3, RGB(253, 237, 208));
    poly(dc, front, 3, GOLD);
  }
  for (int i = 0; i < 70; i++) {
    int x = draw_random() % 288;
    int h = 14 + (int)(draw_random() % 44);
    int y = 228 + (128 - abs(x - 144)) / 3 + (int)(draw_random() % 42);
    COLORREF c = blend(RGB(11, 27, 53), RGB(31, 72, 93), draw_random() % 220);
    box(dc, x - 1, y - h, 3, h, c);
    for (int t = 0; t < 4; t++) {
      int w = (t + 2) * h / 17;
      POINT p[] = {{x - w, y - h * 3 / 5 + t * h / 5},
                   {x, y - h + t * h / 5},
                   {x + w, y - h * 3 / 5 + t * h / 5}};
      poly(dc, p, 3, c);
    }
  }
}
static void reset(void) {
  key = (uint32_t)seed * 2654435761U + 53;
  done = attempts = errors = drift = slipped = 0;
  holding = last = hover = -1;
  start = finish = 0;
  shuffle(src);
  if (puzzle)
    for (int i = 0; i < n * n; i++)
      dst[i] = i;
  else
    shuffle(dst);
  side = n == 2 ? 112 : (n == 3 ? 88 : 68);
  int width = (side + 16) * n - 10;
  partsx = 222 - width / 2 + (int)(draw_random() % 21) - 10;
  partsy = 627 - width / 2 + (int)(draw_random() % 13) - 6;
  boardx = 642 - width / 2 + (int)(draw_random() % 26) - 13;
  boardy = (puzzle ? 321 : 383) - width / 2 + (int)(draw_random() % 19) - 9;
  ZeroMemory(taken, sizeof(taken));
  ZeroMemory(placed, sizeof(placed));
  photo_ready = puzzle && load_photo(asset_number);
  if (!photo_ready) landscape();
}
static POINT pos(int grid, int i) {
  int gap = side + 16;
  POINT p = {(grid ? boardx : partsx) + i % n * gap,
             (grid ? boardy : partsy) + i / n * gap};
  return p;
}
static int hit(int grid, POINT p) {
  for (int i = 0; i < n * n; i++) {
    POINT q = pos(grid, i);
    if (p.x >= q.x && p.x < q.x + side + 6 && p.y >= q.y &&
        p.y < q.y + side + 6)
      return i;
  }
  return -1;
}
static void mark(HDC dc, int cx, int cy, int shape, int r, COLORREF c) {
  if (shape == 0)
    circle(dc, cx, cy, r, c);
  else if (shape == 1)
    box(dc, cx - r, cy - r, 2 * r + 1, 2 * r + 1, c);
  else if (shape == 2) {
    POINT p[] = {{cx, cy - r}, {cx + r, cy}, {cx, cy + r}, {cx - r, cy}};
    poly(dc, p, 4, c);
  } else {
    POINT p[] = {{cx, cy - r}, {cx + r, cy + r}, {cx - r, cy + r}};
    poly(dc, p, 3, c);
  }
}
static void tile(HDC dc, int x, int y, int id, COLORREF frame, int empty) {
  box(dc, x, y, side + 6, side + 6, frame);
  x += 3;
  y += 3;
  box(dc, x, y, side, side, TILE);
  if (puzzle) {
    if (!empty) {
      int k = 288 / n;
      StretchBlt(dc, x, y, side, side, picture, (id % n) * k, (id / n) * k, k,
                 k, SRCCOPY);
    } else {
      wchar_t buf[12];
      wsprintfW(buf, L"%02d", id + 1);
      label(dc, x + side / 2 - 10, y + side / 2 - 10, buf, body, FAINT);
    }
  } else {
    int cx = x + side / 2, cy = y + side / 2, r = side * 34 / 100,
        shape = id % 4;
    int col = ((id / 4) + (id % 4) + seed) % 4;
    mark(dc, cx, cy, shape, r, swatches[col]);
    if (empty)
      mark(dc, cx, cy, shape, r - (shape < 2 ? 6 : 8), TILE);
  }
}
static void draw(HDC dc) {
  SelectObject(dc, GetStockObject(NULL_PEN));
  SelectObject(dc, GetStockObject(DC_BRUSH));
  SetStretchBltMode(dc, COLORONCOLOR);
  box(dc, 0, 0, W, H, DARK);
  box(dc, 0, 0, W, 88, PANEL);
  label(dc, 28, 18,
        puzzle == 2 ? L"Мозаика   /   Без образца"
        : puzzle && photo_ready ? L"Мозаика   /   Фотография"
        : puzzle    ? L"Мозаика   /   Горное озеро"
                    : L"Карточки   /   Найди пару",
        title, INK);
  label(dc, 29, 55, L"Удерживай левую кнопку мыши и переноси фрагменты на поле",
        small, FAINT);
  wchar_t text[172];
  wsprintfW(text, L"%d × %d     •     № %d", n, n, seed);
  label(dc, 655, 31, text, heading, GOLD);
  // A visible status light in the same client coordinates in all three modes.
  box(dc, 460, 26, 20, 20, slipped ? SLIP_BADGE : IDLE_BADGE);
  if (slipped) {
    box(dc, 468, 29, 4, 9, PANEL);
    box(dc, 468, 40, 4, 3, PANEL);
    label(dc, 489, 28, L"Перенос не принят", small, RED);
  } else {
    box(dc, 464, 35, 12, 2, PANEL);
  }
  if (puzzle == 2 && done < n * n) {
    label(dc, 38, 126, L"Пазл без образца", heading, INK);
    box(dc, 36, 183, 364, 185, PANEL);
    label(dc, 60, 204, L"Восстанови картинку по фрагментам.", body, FAINT);
    label(dc, 60, 245, L"Сравнивай цвета и линии на стыках.", body, FAINT);
    label(dc, 60, 285, L"Детали не нужно поворачивать.", body, FAINT);
    label(dc, 60, 326, L"Картинка откроется в конце.", body, MINT);
  } else if (puzzle) {
    label(dc, 73, 101, L"Образец", heading, INK);
    box(dc, 73, 130, 294, 294, REF);
    BitBlt(dc, 76, 133, 288, 288, picture, 0, 0, SRCCOPY);
  } else {
    label(dc, 38, 120, L"Правила", heading, INK);
    label(dc, 38, 161, L"У каждой фигуры своя ячейка.", body, FAINT);
    label(dc, 38, 186, L"Совпасть должны и цвет, и форма.", body, FAINT);
    box(dc, 38, 239, 362, 143, PANEL);
    for (int i = 0; i < 4; i++) {
      mark(dc, 89 + i * 86, 309, i, 25, swatches[i]);
    }
    label(dc, 55, 350, L"Круг       Квадрат       Ромб       Треугольник",
          small, FAINT);
  }
  label(dc, 40, 432, L"Фрагменты", heading, INK);
  label(dc, 460, 107, L"Поле", heading, INK);
  wsprintfW(text, L"%d из %d", done, n * n);
  label(dc, 731, 109, text, body, MINT);
  for (int i = 0; i < n * n; i++) {
    POINT a = pos(0, i), b = pos(1, i);
    if (taken[i])
      box(dc, a.x, a.y, side + 6, side + 6, PANEL);
    else if (holding != i)
      tile(dc, a.x, a.y, src[i], SKY, 0);
    if (hover == i && holding >= 0)
      box(dc, b.x - 4, b.y - 4, side + 14, side + 14, GOLD);
    tile(dc, b.x, b.y, dst[i], placed[i] ? FULL : OPEN, !placed[i]);
  }
  int top = puzzle ? 528 : 579;
  box(dc, 445, top, 391, 797 - top, PANEL);
  label(dc, 467, top + 16,
        done == n * n  ? L"Собрано!"
        : holding >= 0 ? L"Перенос"
                       : L"Результат",
        heading, done == n * n ? MINT : INK);
  wsprintfW(text, L"%02d / %02d", done, n * n);
  label(dc, 465, top + 50, text, big, MINT);
  wsprintfW(text, L"Ошибок    %d", errors);
  label(dc, 640, top + 62, text, heading, errors ? RED : FAINT);
  for (int i = 0; i < n * n; i++) {
    int dx = 347 / (n * n);
    box(dc, 467 + dx * i, top + 110, dx - 3, 5,
        i < done ? MINT : RGB(63, 77, 103));
  }
  if (holding >= 0)
    wsprintfW(text, L"Захвачен фрагмент   %02d", holding + 1);
  else if (last >= 0)
    wsprintfW(text, L"Последняя ячейка   %02d", last + 1);
  else
    lstrcpyW(text, L"Ожидаю захват мышью");
  label(dc, 467, top + 136, text, body, FAINT);
  DWORD elapsed = start ? (finish ? finish : GetTickCount()) - start : 0;
  wsprintfW(text, L"Переносов   %d      Время   %lu,%03lu с", attempts,
            elapsed / 1000, elapsed % 1000);
  label(dc, 467, top + 172, text, body, INK);
  if (puzzle)
    label(dc, 467, top + 215, L"Время от захвата до последнего отпускания",
          small, FAINT);
  label(dc, 32, 804,
        L"F2    Фото         F4    Режим         F5    Размер         F6    Сдвиг         F7    Перемешать",
        small, FAINT);
  if (holding >= 0) {
    int x = cursor.x - side / 2 - 3, y = cursor.y - side / 2 - 3;
    box(dc, x - 4, y - 4, side + 14, side + 14, GOLD);
    tile(dc, x, y, src[holding], SKY, 0);
    circle(dc, cursor.x, cursor.y, 7, INK);
    circle(dc, cursor.x, cursor.y, 4, DARK);
  }
}

static LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
  POINT p = {GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
  switch (msg) {
  case WM_ERASEBKGND:
    return TRUE;
  case WM_PAINT: {
    PAINTSTRUCT ps;
    HDC dc = BeginPaint(h, &ps);
    draw(canvas);
    BitBlt(dc, 0, 0, W, H, canvas, 0, 0, SRCCOPY);
    EndPaint(h, &ps);
    return 0;
  }
  case WM_PRINTCLIENT:
    if (wp) {
      draw(canvas);
      BitBlt((HDC)wp, 0, 0, W, H, canvas, 0, 0, SRCCOPY);
    }
    return 0;
  case WM_KEYDOWN:
    if (wp == VK_ESCAPE && holding >= 0) {
      holding = hover = -1;
      ReleaseCapture();
      InvalidateRect(h, NULL, FALSE);
    }
    if (holding >= 0 || (lp & (1 << 30)))
      return 0;
    if (wp == VK_F2) {
      puzzle = 2;
      asset_number++;
      if (!load_photo(asset_number)) asset_number = 0;
      seed++;
      reset();
    } else if (wp == VK_F4) {
      puzzle = (puzzle + 2) % 3;
      reset();
    } else if (wp == VK_F5) {
      n = n == 4 ? 2 : n + 1;
      reset();
    } else if (wp == VK_F6) {
      slipped = 0;
      for (int i = 0; i < n * n; i++)
        if (!taken[i]) {
          for (int j = i + 1; j < n * n; j++)
            if (!taken[j]) {
              int a = src[i];
              src[i] = src[j];
              src[j] = a;
            }
        }
      partsx += drift ? -23 : 23;
      drift ^= 1;
    } else if (wp == VK_F7) {
      seed++;
      reset();
    } else
      break;
    InvalidateRect(h, NULL, FALSE);
    return 0;
  case WM_LBUTTONDOWN: {
    int i = hit(0, p);
    if (i >= 0 && !taken[i] && holding < 0) {
      holding = i;
      origin = cursor = p;
      hover = -1;
      moves = 0;
      slipped = 0;
      grab = GetTickCount();
      if (!QueryPerformanceCounter(&pressed_at))
        pressed_at.QuadPart = 0;
      if (!start) {
        start = grab;
        started_at = pressed_at;
      }
      SetCapture(h);
      InvalidateRect(h, NULL, FALSE);
    }
    return 0;
  }
  case WM_MOUSEMOVE:
    if (holding >= 0 && (wp & MK_LBUTTON)) {
      if (cursor.x != p.x || cursor.y != p.y)
        moves++;
      cursor = p;
      hover = hit(1, p);
      InvalidateRect(h, NULL, FALSE);
      UpdateWindow(h);
    }
    return 0;
  case WM_LBUTTONUP:
    if (holding >= 0) {
      int i = holding, j = hit(1, p);
      int ok = j >= 0 && !placed[j] && moves > 0 && src[i] == dst[j];
      DWORD now = GetTickCount();
      DWORD held = since(pressed_at, now - grab);
      DWORD elapsed = since(started_at, now - start);
      // A wrong target never gets the retry cue. Every short, otherwise
      // correct drag is rejected in slip mode, including another short retry.
      slipped = ok && short_drop(held);
      if (slipped)
        ok = 0;
      holding = hover = -1;
      ReleaseCapture();
      if (ok) {
        taken[i] = placed[j] = 1;
        last = j;
        if (++done == n * n)
          finish = now;
      } else if (i != hit(0, p))
        errors++;
      attempts++;
      printf("{\"seed\":%d,\"kind\":\"%s\",\"size\":%d,\"start\":[%ld,%ld],"
             "\"end\":[%ld,%ld],\"moves\":%d,\"held_ms\":%lu,\"elapsed_ms\":%"
             "lu,\"matches\":%d,\"errors\":%d,\"ok\":%d}\n",
             seed,
             puzzle == 2 ? "jigsaw"
             : puzzle    ? "puzzle"
                         : "cards",
             n, origin.x, origin.y, p.x, p.y, moves, held, elapsed,
             done, errors, ok);
      fflush(stdout);
      InvalidateRect(h, NULL, FALSE);
      UpdateWindow(h);
    }
    return 0;
  case WM_CAPTURECHANGED:
    if (holding >= 0) {
      holding = hover = -1;
      InvalidateRect(h, NULL, FALSE);
    }
    return 0;
  case WM_DESTROY:
    PostQuitMessage(0);
    return 0;
  }
  return DefWindowProcW(h, msg, wp, lp);
}
static int export_rgb(const wchar_t *file) {
  draw(canvas);
  GdiFlush();
  FILE *f = _wfopen(file, L"wb");
  if (!f)
    return 1;
  fprintf(f, "P6\n%d %d\n255\n", W, H);
  BITMAPINFO bi = {0};
  bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bi.bmiHeader.biWidth = W;
  bi.bmiHeader.biHeight = -H;
  bi.bmiHeader.biPlanes = 1;
  bi.bmiHeader.biBitCount = 32;
  bi.bmiHeader.biCompression = BI_RGB;
  BYTE *b = malloc((size_t)W * H * 4);
  if (!b || !GetDIBits(canvas, buffer, 0, H, b, &bi, DIB_RGB_COLORS)) {
    free(b);
    fclose(f);
    return 1;
  }
  for (int i = 0; i < W * H; i++) {
    fputc(b[4 * i + 2], f);
    fputc(b[4 * i + 1], f);
    fputc(b[4 * i], f);
  }
  free(b);
  return fclose(f) != 0;
}
int wmain(int argc, wchar_t **argv) {
  SetProcessDPIAware();
  if (argc > 1)
    seed = abs(_wtoi(argv[1]) % 9999);
  if (argc > 2)
    n = _wtoi(argv[2]);
  if (n < 2 || n > 4)
    return 2;
  if (argc > 3)
    puzzle =
        wcscmp(argv[3], L"jigsaw") == 0 ? 2 : wcscmp(argv[3], L"cards") != 0;
  if (argc > 4 && wcscmp(argv[4], L"rgb")) {
    asset_number = _wtoi(argv[4]);
    if (asset_number < 0 || asset_number > 99) return 2;
  }
  if (argc > 5 && !wcscmp(argv[5], L"slip")) inject_slip = 1;
  HDC main = GetDC(NULL);
  canvas = CreateCompatibleDC(main);
  picture = CreateCompatibleDC(main);
  art = CreateCompatibleBitmap(main, 288, 288);
  buffer = CreateCompatibleBitmap(main, W, H);
  ReleaseDC(NULL, main);
  if (!canvas || !picture || !art || !buffer)
    return 1;
  SelectObject(picture, art);
  SelectObject(canvas, buffer);
  SelectObject(picture, GetStockObject(NULL_PEN));
  SelectObject(picture, GetStockObject(DC_BRUSH));
  body = face(17, 400);
  small = face(15, 400);
  title = face(26, 700);
  heading = face(20, 700);
  big = face(40, 700);
  reset();
  if (asset_number && !photo_ready) return 3;
  if (argc > 4 && wcscmp(argv[4], L"rgb") == 0) {
    wchar_t file[60];
    for (n = 2; n <= 4; n++)
      for (puzzle = 0; puzzle <= 2; puzzle++) {
        for (int k = 0; k < 3; k++) {
          reset();
          wsprintfW(file, L"%s-%d-%d.ppm",
                    puzzle == 2 ? L"jigsaw"
                    : puzzle    ? L"puzzle"
                                : L"cards",
                    n, seed);
          if (export_rgb(file))
            return 2;
          seed++;
        }
      }
    return 0;
  }
  WNDCLASSW wc = {0};
  wc.lpfnWndProc = proc;
  wc.hInstance = GetModuleHandleW(NULL);
  wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
  wc.lpszClassName = L"ShiroBlockLab";
  RegisterClassW(&wc);
  DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
  RECT r = {0, 0, W, H};
  AdjustWindowRect(&r, style, FALSE);
  int w = r.right - r.left, h = r.bottom - r.top;
  int x = GetSystemMetrics(SM_CXSCREEN) - w - 8;
  if (x < 0)
    x = 0;
  HWND root = CreateWindowW(wc.lpszClassName, L"Мастерская · Задания мышью",
                            style, x, 0, w, h, NULL, NULL, wc.hInstance, NULL);
  if (!root)
    return 1;
  ShowWindow(root, SW_SHOW);
  UpdateWindow(root);
  MSG m;
  while (GetMessageW(&m, NULL, 0, 0) > 0) {
    TranslateMessage(&m);
    DispatchMessageW(&m);
  }
  DeleteDC(picture);
  DeleteDC(canvas);
  DeleteObject(art);
  DeleteObject(buffer);
  DeleteObject(title);
  DeleteObject(heading);
  DeleteObject(body);
  DeleteObject(small);
  DeleteObject(big);
  return 0;
}
