"""Stress test for old facts, rescheduling, qualifier collisions, and corrections.

Generate the same paired counterfactuals with different names per split.
Only 'read' counts as an answer. A stale answer is worse than asking again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.recollect_data import PROJECT, WITH, split
from bench.recollect_eval import speed
from shira.episodes import Episodes
from shira.fact_turn import Facts
from shira.language import clean

SCENARIOS = (
    "control",
    "same",
    "other",
    "cancel",
    "near_cancel",
    "shift",
    "other_shift",
    "topic",
    "short",
    "short_without_focus",
    "plain",
    "time_and_place",
)


def trials(n, part, seed):
    rng = random.Random(seed)

    def pair(pool):
        return rng.sample(split(pool, part), 2)

    names = "Надя|Юрий|Борис|Инга|Антон|Денис|Мария|Лев/Станислав|Валера|Максим|Роман|Никита|Руслан/Злата|Ася|Григорий|Виктор|Алёна|Кира|Инна"
    items = "ключ|провод|чехол|кабель|билет|штекер/переходник|брелок|талон|шнур|адаптер/картридж|предохранитель|датчик|таймер|конверт"
    gear = "ресивера|компьютера|роутера|отопителя|обогревателя/диктофона|модема|проектора|компрессора/плеера|принтера|инструмента|усилителя"
    places = "на полке|под креслом|у входа|в ведре|на столе/в кармане|за креслом|на полке|на кухне|в синей коробке/у тумбочки|под газетой|у телевизора|на пианино|на балконе"
    role = "доводчика|сценариста|портного|грузчика|инженера/экономиста|завхоза|дефектолога|инструктора/прораба|стоматолога|репетитора|тренера|массовика"
    clocks = "в два|в час|в шесть|в пять|в восемь|в семь|в три/в пять|в четыре|в девять|в десять|в одиннадцать/в полдень|в десять|в девять|в семь|в двенадцать"
    for i in range(n):
        group = ("time", "storage", "owner", "name")[i % 4]
        a, b = pair(names)
        case = SCENARIOS[(i // 4) % len(SCENARIOS)]

        def event(sub, v, group=group):
            if group == "time":
                return f"Встреча с {sub} {v}."
            if group == "owner":
                return f"За проект «{sub}» отвечает {v}."
            if group == "name":
                return f"Нашего {sub} зовут {v}."
            return f"{sub.capitalize()} я положил {v}."

        def modify(sub, v, group=group):
            if group == "time":
                return f"Встречу с {sub} перенесли {v.replace('в ', 'на ', 1)}."
            if group == "owner":
                return f"Теперь проект «{sub}» ведёт {v}."
            if group == "name":
                return f"Уточняю, нашего {sub} зовут {v}."
            return f"Теперь {sub} я оставил {v}."

        def revoke(sub, group=group):
            if group == "time":
                return f"Встречу с {sub} отменили."
            if group == "owner":
                return f"У проекта «{sub}» сменился руководитель."
            if group == "name":
                return f"Я перепутал имя нашего {sub}."
            return f"{sub.capitalize()} забрали."

        if group == "time":
            p, t = pair(WITH)
            x, y = pair(clocks)
            q = f"Во сколько встреча с {p}?"
        elif group == "storage":
            obj = pair(items)[0]
            p, t = [obj + " от " + k for k in pair(gear)]
            x, y = pair(places)
            q = f"Где {p}?"
        elif group == "owner":
            p, t = pair(PROJECT)
            x, y = a, b
            q = f"Кто ведёт проект «{p}»?"
        else:
            p, t = pair(role)
            x, y = a, b
            q = f"Как зовут нашего {p}?"
        expected = x
        writes = [event(p, x)]
        origin = 0
        if case in ("cancel", "shift", "near_cancel", "other_shift"):
            other = case in ("near_cancel", "other_shift")
            writes.append(
                revoke(t if other else p)
                + (" Подробностей пока нет." if "shift" in case else "")
            )
            if not other:
                origin, expected = -1, ""
        elif case in ("same", "other", "plain", "topic"):
            other = case in ("other", "topic")
            writes.append(
                (modify if case in ("same", "other") else event)(t if other else p, y)
            )
            if not other:
                origin = 1
                expected = "на " + y[2:] if case == "same" and group == "time" else y
        elif case in ("short", "short_without_focus"):
            if group == "time":
                reply = "Нет, " + y + "."
            elif group == "name":
                reply = "Поправка, его зовут " + y + "."
            elif group == "storage":
                reply = "Уточняю, он " + y + "."
            else:
                reply = "Точнее, отвечает " + y + "."
            if case == "short_without_focus":
                writes.append("Хорошо, вернёмся к этому позже.")
            else:
                origin, expected = 1, y
            writes.append(reply)
        elif case == "time_and_place":
            writes.append(
                f"Встреча с {p} у входа."
                if group == "time"
                else f"Занятие с {pair(WITH)[0]} в девять."
            )
        yield group, case, q, writes, origin, expected


def run(a):
    r = Facts(Path(".local/models"), a.models)
    mistakes = []
    counts = Counter()
    groups = defaultdict(Counter)
    cases = defaultdict(Counter)
    state = hashlib.sha256()
    times = defaultdict(list)

    def act(line, label):
        t = time.perf_counter()
        out = r.handle(db, line, lambda: False)
        times[label].append((time.perf_counter() - t) * 1000)
        return out

    with TemporaryDirectory() as d:
        db = Episodes(Path(d))
        assert db.set_enabled(True)
        try:
            for row in trials(a.n, a.part, a.seed):
                state.update(json.dumps(row, ensure_ascii=False).encode())
                rel, case, q, writes, i, value = row
                db.clear()
                r.reset()
                labels = []
                for line in writes:
                    t = act(line, "write")
                    labels.append(t.event if t else "chat")
                r.reset()
                v = act(q, "ask")
                read = v and v.event == "read"
                body = v.item["body"] if read else None
                if i < 0:
                    k = "false" if read else "skip"
                elif not read:
                    k = "miss"
                elif body != writes[i]:
                    k = "stale" if body == writes[0] else "other"
                elif re.search(
                    r"(?<!\w)" + re.escape(clean(value)) + r"(?!\w)", clean(v.text)
                ):
                    k = "correct"
                else:
                    k = "wrong"
                groups[rel][k] += 1
                counts[k] += 1
                cases[case][k] += 1
                if k not in ("correct", "skip"):
                    mistakes.append(
                        [k, case, labels, writes, q, value, v.text if v else None]
                    )
        finally:
            db.close()
    report = {
        "n": a.n,
        "seed": a.seed,
        "part": a.part,
        "sha256": state.hexdigest(),
        "counts": counts,
        "groups": groups,
        "cases": cases,
        "speed": {k: speed(v) for k, v in times.items()},
    }
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    if a.debug:
        a.out.with_suffix(".errors.json").write_text(
            json.dumps(mistakes, ensure_ascii=False)
        )
    print(counts, flush=True)
    print(report["speed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--part", type=int, default=1)
    p.add_argument("--n", type=int, default=960)
    p.add_argument("--seed", type=int, default=1314)
    p.add_argument("--debug", action="store_true")
    p.add_argument("out", type=Path)
    run(p.parse_args())
