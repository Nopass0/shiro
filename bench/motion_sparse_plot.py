"""Illustrate the 5 Hz rehearsal using aggregate counts and no game footage."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from bench.motion_drift_plot import group
from bench.motion_fresh_demo import (
    BG,
    FORE,
    GOLD,
    PALE,
    SEA,
    SKY,
    SOFT,
    STROKE,
    Page,
    number,
)


def graph(report):
    rates = report["rates"]
    hi, lo = rates["20"], rates["5"]
    d = lo["difference"]
    if not (
        d["full_active_exact"]
        > d["full_at_sparse_times"]
        > d["sparse_active_exact"]
        > 0
    ):
        raise ValueError("Expected the published sparse-frame diagnostic")
    s = hi["all"]["counts"]
    p = Page()
    p.txt(60, 52, "ШИ́РО    /    MINECRAFT JAVA     •     РАЗБОР ОШИБОК", 19, SEA, True)
    p.txt(1475, 52, "VPT    /    6 ЗНАКОМЫХ ЗАПИСЕЙ", 19, SOFT, True, "rm")
    p.txt(
        57, 115, "Что теряется при пяти кадрах в секунду?", 47, FORE, True, limit=1425
    )
    p.txt(
        59,
        177,
        f"{group(s['active'])} активный такт. Сравниваем семь клавиш и оба направления мыши вместе. В записи 20 тактов в секунду.",
        22,
        PALE,
        limit=1420,
    )
    p.box(60, 221, 729, 535)
    p.txt(91, 266, "Сколько раз совпало всё", 26, FORE, True)
    top = d["full_active_exact"]
    for i, (label, item, c) in enumerate(
        [
            ("Все кадры", top, SKY),
            ("Из них на тактах, доступных при 5 Гц", d["full_at_sparse_times"], GOLD),
            ("Подаём Ши́ро только 5 кадров в секунду", d["sparse_active_exact"], SEA),
        ]
    ):
        y = 330 + 96 * i
        p.txt(92, y, label, 21, PALE, limit=519)
        p.txt(747, y, group(item), 27, c, True, "rm")
        p.box(92, y + 26, 655, 16, STROKE, 4)
        p.box(92, y + 26, round(655 * item / top), 16, c, 4)
    p.line(91, 593, 757, 593)
    p.txt(92, 629, f"Из {group(d['difference'])} потерянных совпадений", 23, FORE, True)
    p.txt(
        92,
        673,
        f"{group(d['lost_opportunities'])} пришлись на такты без нового кадра.",
        22,
        GOLD,
        True,
    )
    p.txt(
        92,
        716,
        f"На свежих кадрах потеряли {d['lost_on_fresh']}, приобрели {d['gained_on_fresh']}.",
        21,
        PALE,
    )
    p.box(817, 221, 657, 535)
    p.txt(848, 266, "С каким тактом совпал поворот?", 25, FORE, True, limit=600)
    p.txt(848, 310, "F1 по горизонтали. Чем выше, тем точнее.", 20, PALE)
    x0 = 922
    for i in range(5):
        y = 579 - i * 54
        p.line(x0, y, 1442, y)
        p.txt(x0 - 12, y, number(i * 0.2, 1), 17, SOFT, anchor="rm")
    p.line(x0 + 4 * 65, 351, x0 + 4 * 65, 579, SOFT)
    for item, c, name, x in [(hi, SKY, "20 Гц", 890), (lo, SEA, "5 Гц", 1040)]:
        points = [
            (x0 + (r["label_offset_ticks"] + 4) * 65, 579 - round(r["yaw_f1"] * 270))
            for r in item["lag"]["offsets"]
        ]
        for a, b in itertools.pairwise(points):
            p.line(*a, *b, c, 4)
        for u, v in points:
            p.d.ellipse((u - 5, v - 5, u + 5, v + 5), fill=c)
        u, v = min(points, key=lambda xy: xy[1])
        p.d.ellipse((u - 10, v - 10, u + 10, v + 10), fill=BG, outline=c, width=3)
        p.d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=c)
        p.txt(x, 651, name, 20, c, True)
    for i in [-4, -2, 0, 2, 4]:
        p.txt(x0 + 65 * (i + 4), 602, f"{i:+d}" if i else "0", 18, SOFT, anchor="mm")
    p.txt(1441, 651, "Сдвиг метки, такты", 19, SOFT, anchor="rm")
    p.txt(
        849,
        706,
        "При 5 Гц лучше совпали действия 3 такта назад.",
        20,
        GOLD,
        True,
        limit=595,
    )
    p.line(60, 782, 1474, 782)
    p.txt(
        60,
        816,
        "Повтор размеченных видео. Сдвиг меток не измеряет время работы процессора или задержку окна игры.",
        21,
        SOFT,
        limit=1420,
    )
    return p.im


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    path = ap.parse_args().output
    with path.open("xb") as f:
        graph(json.loads(Path("reports/motion-sparse-dev.json").read_bytes())).save(
            f, format="PNG"
        )
