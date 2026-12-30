"""Test invariance to locations and sensitivity to cancelled invitations."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from shira.agenda import Head, Instruction, Unclear, extract, profiles
from shira.phrasing import EVENTS, NOUNS

PLACES = [
    "в павильоне",
    "у западной двери",
    "на сцене",
    "на втором этаже",
    "в соседней комнате",
    "в комнате за обеденным залом",
    "в старом корпусе",
    "для приезжей группы",
    "на деревянной террасе",
    "после общего обеда",
    "по итогам недели",
    "под дубом",
    "для всех желающих",
    "с ребятами из другой смены",
    "в помещении для тестирования",
    "через дорогу от регистрации",
    "в актовом зале",
    "по поводу следующего заказа",
]
CANCEL = [
    "отменили",
    "сегодня не будет",
    "не состоится",
    "срывается",
    "уже перенесли",
    "под вопросом",
    "уже не будет",
    "отложено",
    "предварительно",
    "обсуждается",
    "только один из вариантов",
    "придется отменить",
    "решили отменить",
    "надо перенести",
    "подтверждения нет",
    "нам не подходит",
    "вычеркнули",
    "подтвердить не удалось",
]


def test(head):
    s = Counter()
    group = {}
    for i, topic in enumerate(EVENTS):
        name = NOUNS[topic].split()[0]
        ins = Instruction("екатеринбург", topic, "remind", {})
        for day in ("", " завтра", " в пятницу"):
            part = f"{name}{day} в {10 + i}:50"
            for tag, values in [("plain", [""]), ("place", PLACES), ("cancel", CANCEL)]:
                for v in values:
                    body = part + " " + v + "."
                    row = "Проект «Екатеринбург». " + body
                    _t, x = next(profiles(body, topic, rich=head.rich))
                    p = float(head.probabilities(np.array([x], "f"))[0, 1])
                    score = group.setdefault(tag, {}).setdefault(
                        v, {"p": [], "accepted": 0}
                    )
                    score["p"].append(p)
                    try:
                        extract([row], ins, head)
                    except Unclear:
                        s[tag + "_blocked"] += 1
                    else:
                        s[tag + "_accepted"] += 1
                        score["accepted"] += 1
    for group_items in group.values():
        for item in group_items.values():
            item["p"] = round(mean(item["p"]), 4)
    return {"total": dict(s), "phrases": group}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--head", type=Path, default=Path("models/agenda_clock.npz"))
    a = p.parse_args()
    res = test(Head(a.head, "clock"))
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    print(res["total"])


if __name__ == "__main__":
    main()
