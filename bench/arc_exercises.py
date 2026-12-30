"""Authored classroom exercises with an independent reference implementation.

Files shared with the UI include test answers, but the solve request has
only examples and an input. The downloadable pack also includes blind files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def canvas(h, w, bg=0):
    return [[bg] * w for _ in range(h)]


def trail(h, w, c, ink):
    a = canvas(h, w)
    a[0][c] = ink
    out = canvas(h, w)
    for i in range(h):
        for j in range(c, w):
            band, offset = divmod(j - c, 3)
            if not offset:
                out[i][j] = ink
            elif i == (h - 1 if band % 2 == 0 else 0):
                out[i][j] = 4
    return a, out


def magnet(h, w, y, marks):
    a = canvas(h, w)
    b = canvas(h, w)
    a[y] = [5] * w
    b[y] = [5] * w
    for y1, x, c in marks:
        a[y1][x] = c
        b[y + (1 if y1 > y else -1)][x] = c
    return a, b


def patches(h, w, cells):
    a = canvas(h, w)
    b = canvas(h, w)
    for y, x, v, u, offset, color, pen in cells:
        for r in range(y, y + v):
            for s in range(x, x + u):
                a[r][s] = b[r][s] = color
        col = x + offset
        a[y][col] = b[y][col] = pen
        for r in range(y):
            b[r][col - 1 : col + 2] = [color, pen, color]
    return a, b


def bands(h, w, y, rows):
    a = canvas(h, w)
    out = canvas(h, w)
    for i, r in enumerate(rows):
        a[y + i] = list(map(int, r))
    for k in range(h):
        i = (k - y) % (1 + len(rows))
        if i < len(rows):
            out[k] = list(map(int, rows[i]))
    return a, out


def sets():
    return {
        "trail": [
            trail(6, 8, 1, 8),
            trail(7, 9, 0, 3),
            trail(8, 12, 1, 2),
            trail(11, 15, 2, 6),
            trail(9, 16, 0, 9),
        ],
        "magnet": [
            magnet(7, 7, 4, [(1, 2, 8), (0, 4, 3), (6, 1, 2)]),
            magnet(9, 8, 3, [(7, 6, 2), (5, 4, 8), (0, 6, 3), (1, 1, 2)]),
            magnet(10, 11, 6, [(0, 1, 8), (3, 6, 2), (9, 7, 3), (8, 9, 2), (3, 4, 3)]),
            magnet(
                13,
                15,
                5,
                [
                    (1, 11, 3),
                    (2, 0, 8),
                    (8, 4, 2),
                    (9, 11, 8),
                    (10, 14, 3),
                    (12, 2, 2),
                    (0, 6, 3),
                ],
            ),
            magnet(9, 14, 6, [(1, 1, 4), (4, 4, 6), (8, 5, 8), (8, 11, 4), (2, 9, 2)]),
        ],
        "patches": [
            patches(8, 8, [(4, 2, 3, 4, 1, 1, 4)]),
            patches(9, 11, [(2, 0, 5, 4, 2, 3, 2), (6, 6, 3, 5, 1, 8, 4)]),
            patches(9, 10, [(5, 2, 4, 7, 4, 2, 1)]),
            patches(
                12,
                17,
                [(8, 0, 3, 4, 1, 2, 4), (4, 5, 4, 5, 2, 1, 3), (7, 11, 5, 6, 4, 8, 2)],
            ),
            patches(12, 17, [(6, 1, 5, 6, 4, 4, 8), (9, 10, 3, 5, 1, 3, 2)]),
        ],
        "bands": [
            bands(9, 8, 1, ["00112200", "00033000"]),
            bands(10, 9, 4, ["030005050", "003050500", "000303000"]),
            bands(10, 10, 6, ["0000420000", "1004002001", "0000420000"]),
            bands(
                16,
                12,
                5,
                ["000080080000", "000303303000", "003008800300", "000033330000"],
            ),
            bands(15, 11, 8, ["01230321000", "03210123000", "00000888880"]),
        ],
    }


def files():
    for name, pairs in sets().items():
        all_pairs = [{"input": a, "output": b} for a, b in pairs]
        yield name, {"train": all_pairs[:3], "test": all_pairs[3:]}


def encode(task):
    return json.dumps(task, separators=(",", ":")) + "\n"


def pack(where):
    with ZipFile(where, "x", compression=ZIP_DEFLATED) as z:
        for name, t in files():
            z.writestr(f"solutions/{name}.json", encode(t))
            for row in t["test"]:
                del row["output"]
            z.writestr(f"blind/{name}.json", encode(t))
        z.writestr(
            "Readme.txt",
            """Ши́ро. Четыре упражнения с двумя заданиями в каждом.

Откройте раздел ARC. Нажмите «Вставить JSON», вставьте содержимое одного
файла из blind, нажмите «Открыть», затем «Решить». Вверху карточки ввода
смените «Задание 1» на «Задание 2» и повторите. Ответы для самостоятельной
проверки в solutions. Если открыть файл из solutions, кнопку «Показать ответ»
можно нажать уже в самом приложении. Эталон не отправляется в модель.
""".encode("utf-8-sig"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    if args.write:
        folder = Path("data/rules")
        folder.mkdir(parents=True, exist_ok=True)
        for name, task in files():
            (folder / (name + ".json")).write_text(encode(task))
    if args.zip:
        pack(args.zip)
    if not (args.write or args.zip):
        from shira.arc import Solver

        solver = Solver("models")
        for n, t in files():
            for q in t["test"]:
                r = solver.solve(t["train"], q["input"], budget_ms=1500)
                print(
                    n,
                    r["fourth"],
                    r["output"] == q["output"],
                    r["rule"],
                    r["elapsed_ms"],
                )
