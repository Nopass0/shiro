"""Bounded synthetic comparison. All user-like text stays in temporary SQLite."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil

from shira.episodes import Episodes, _tags, roots
from shira.semantic import Meaning

START = 1_609_459_200
INTERVAL = 35 * 60
K = 8
NEGATIVE = {
    "unknown_project": tuple(f"Кто организатор проекта Кедр{i:04}?" for i in range(8)),
    "unknown_topic": (
        "Какие модели холодильников мне нравятся?",
        "Где продаётся корм для морских свинок?",
        "Чем занимается пульмонолог?",
        "Обсуждали ли мы ремонт швейных машин?",
        "Какая страховка нужна стоматологу?",
        "Где можно добывать урановую руду?",
        "Кто преподавал мне высшую математику?",
        "Когда у меня сломалась соковыжималка?",
    ),
}
TOPICS = (
    (
        "После дождя высадим садовые цветы и обрежем кусты.",
        "Когда я собирался работать с саженцами на клумбе?",
    ),
    (
        "Выходим под парусом и отработаем повороты у причала.",
        "О каких прогулках на яхте мы говорили?",
    ),
    (
        "За шахматной доской потренируем дебют и сложный эндшпиль.",
        "Когда разыгрывали партии с ладьями и пешками?",
    ),
    (
        "Планируем велосипедную поездку по лесным тропам.",
        "Где обсуждали велопрогулку по бездорожью?",
    ),
    (
        "Поставлю дрожжевое тесто, испеку булочки для друзей.",
        "Какие у меня планы насчёт домашней выпечки?",
    ),
    (
        "Вечером тренировка в плавательном бассейне.",
        "Где я собирался учиться плаванию?",
    ),
    (
        "Проверим объективы фотоаппаратов и настроим экспозицию.",
        "Чем я буду снимать портреты?",
    ),
    (
        "На репетиции учим гитарные аккорды и переборы.",
        "Как я осваивал игру на струнном инструменте?",
    ),
    (
        "Через телескоп понаблюдаем за кольцами Сатурна.",
        "Где я хотел посмотреть на планеты ночного неба?",
    ),
    (
        "В мастерской слепим кружки на гончарном круге.",
        "Когда мы занимались керамикой и обжигом глины?",
    ),
    (
        "Возьму палатку, спальник и сухие дрова для костра.",
        "Что потребуется в походе с ночёвкой на природе?",
    ),
    (
        "Заказал билеты на спектакль с любимым актёром.",
        "Когда собирались в театр на постановку?",
    ),
    (
        "Бронирую место в купе, отправление со второго пути.",
        "О каких путешествиях на поезде шла речь?",
    ),
    (
        "В библиотеке обсудим новый роман и его персонажей.",
        "О чём шла беседа в книжном клубе?",
    ),
    (
        "Будем готовить сцену к концерту симфонического оркестра.",
        "Какие были планы насчёт классической музыки?",
    ),
    (
        "Собираю лыжи, ботинки и палки к началу зимы.",
        "Когда хотели покататься на снегу в горах?",
    ),
)
NAMES = (
    "Алексей",
    "Евгений",
    "Алла",
    "Дарья",
    "Ирина",
    "Василий",
    "Кирилл",
    "Руслан",
    "Антон",
    "Олег",
    "Михаил",
    "Нина",
    "Борис",
    "Виктор",
    "Игорь",
    "Вера",
    "Георгий",
    "Наталья",
    "Сергей",
    "Григорий",
    "Анна",
    "Лев",
    "Светлана",
    "Алина",
)
CITIES = (
    "Твери",
    "Казани",
    "Перми",
    "Омске",
    "Самаре",
    "Рязани",
    "Вологде",
    "Москве",
    "Уфе",
    "Брянске",
    "Пензе",
)
MARKS = (
    "Маяк",
    "Озеро",
    "Бриз",
    "Заря",
    "Берег",
    "Факел",
    "Луч",
    "Орион",
    "Полюс",
    "Алтай",
)
DAYS = (
    "понедельник",
    "вторник",
    "среду",
    "четверг",
    "пятницу",
    "субботу",
    "воскресенье",
)


def marker(i):
    return f"{MARKS[i // 10000]}{i % 10000:04}"


def person(i):
    return NAMES[(i * 19 + 13) % len(NAMES)]


def topic(i, groups):
    # Leave the last quarter without these topics: semantic queries have to
    # retrieve old material even when the recent window is scanned exactly.
    return (i * 7 + 5) % len(TOPICS) if 4 * i < 3 * groups else -1


def turns(i, groups):
    stamp = START + i * INTERVAL
    subject = topic(i, groups)
    middle = (
        TOPICS[subject][0]
        if subject >= 0
        else "Подготовим материалы для следующего заседания рабочей группы."
    )
    return (
        (
            f"Проект {marker(i)}. Площадка в {CITIES[i % len(CITIES)]}, организатор {person(i)}.",
            stamp,
        ),
        (middle + f" Помогает {person(i + 3)}.", stamp + 63),
        (
            f"На {DAYS[i % 7]} перенесли время сбора. Начинаем в {8 + i % 10} часов, транспорт уже заказан.",
            stamp + 138,
        ),
    )


def corpus(folder, groups, model):
    store = Episodes(folder, semantic=model)
    if not store.set_enabled(True):
        raise RuntimeError("consent")
    fts = sqlite3.connect(folder / "reference.sqlite3")
    fts.executescript("""
        PRAGMA cache_size=-1536; PRAGMA mmap_size=0; PRAGMA temp_store=MEMORY;
        PRAGMA max_page_count=16384;
        CREATE VIRTUAL TABLE reference USING fts5(words,content='');
    """)
    raw_bytes = compressed = written = 0
    t = time.perf_counter()
    for start in range(0, groups, 6):
        values, baseline = [], []
        for i in range(start, min(start + 6, groups)):
            for j, (text, stamp) in enumerate(turns(i, groups)):
                values.append((text, stamp))
                if j == 0 and i % 5 == 0:
                    values.append((text, stamp + 17))
                baseline.append(
                    (i * 3 + j + 1, " ".join(f"t{x:x}" for x in _tags(text)))
                )
                raw_bytes += len(text.encode())
        ids = store._batch(values)
        if len(ids) != len(values) or ids[-1] != baseline[-1][0]:
            raise RuntimeError(
                f"unexpected ingestion outcome at group {start}, {store.stats()}"
            )
        written += len(ids)
        fts.executemany("INSERT INTO reference(rowid,words) VALUES(?,?)", baseline)
        if start % 600 == 0:
            fts.commit()
        if start and start % 6000 == 0:
            print(
                json.dumps(
                    {
                        "groups_written": start,
                        "MiB": round(store.stats()["bytes"] / 2**20, 2),
                        "seconds": round(time.perf_counter() - t, 1),
                    }
                ),
                flush=True,
            )
    fts.commit()
    elapsed = time.perf_counter() - t
    compressed = store.db.execute("SELECT sum(length(body)) FROM turns").fetchone()[0]
    stats = store.stats()
    store.close()
    fts.close()
    return {
        "inputs": written,
        "distinct": stats["total"],
        "write_both_seconds": round(elapsed, 3),
        "utf8_unique_bytes": raw_bytes,
        "compressed_body_bytes": compressed,
        "episodes_bytes": stats["bytes"],
        "fts_index_only_bytes": (folder / "reference.sqlite3").stat().st_size,
    }


def queries(groups):
    sample = random.Random(370).sample(range(10, int(groups * 0.7)), 64)
    for i in sample:
        yield "direct", f"Кто организатор проекта {marker(i)}?", {3 * i + 1}, 0, groups
        yield (
            "linked",
            f"На какое время перенесли сбор по проекту {marker(i)}?",
            {3 * i + 3},
            0,
            groups,
        )
    for i in sample[:32]:
        begin, end = i - 8, i + 32
        valid = {3 * j + 1 for j in range(begin, end) if person(j) == person(i)}
        yield (
            "interval",
            f"Площадка проекта, организатор {person(i)}",
            valid,
            begin,
            end,
        )
    for i in range(groups - 8, groups):
        yield "recent", f"Кто организатор проекта {marker(i)}?", {3 * i + 1}, 0, groups
    for index, (_, q) in enumerate(TOPICS):
        yield "topic", q, index, 0, groups


def evaluate(folder, groups, model):
    fts = sqlite3.connect(folder / "reference.sqlite3")
    fts.executescript(
        "PRAGMA cache_size=-1536;PRAGMA mmap_size=0;PRAGMA temp_store=MEMORY;"
    )
    stores = {"lexical_groups": Episodes(folder)}
    if model:
        stores["episodes"] = Episodes(folder, semantic=model)
    main = stores["lexical_groups"]
    assert main.enabled
    results = defaultdict(lambda: defaultdict(list))
    performance = defaultdict(list)
    context_hits = defaultdict(lambda: defaultdict(list))

    def score(method, found, ms, task, expected):
        for rank, key in enumerate(found, 1):
            if task == "topic":
                match = (key - 1) % 3 == 1 and topic((key - 1) // 3, groups) == expected
            else:
                match = key in expected
            if match:
                break
        else:
            rank = 0
        results[method][task].append(rank)
        performance[method].append(ms)

    for task, query, expected, lo, hi in queries(groups):
        lower, upper = START + lo * INTERVAL, START + hi * INTERVAL
        t = time.perf_counter()
        ids = [r["id"] for r in main.records(limit=K, since=lower, until=upper)]
        score("last8", ids, 1000 * (time.perf_counter() - t), task, expected)
        t = time.perf_counter()
        words = " OR ".join(f"t{x:x}" for x in _tags(query))
        hits = [
            r[0]
            for r in fts.execute(
                "SELECT rowid FROM reference WHERE reference MATCH ? AND rowid>=? AND rowid<? "
                "ORDER BY bm25(reference) LIMIT ?",
                (words, lo * 3 + 1, hi * 3 + 1, K),
            )
        ]
        duration = time.perf_counter() - t
        ids = [r["id"] for r in main._rows(hits)]
        score("fts5", ids, 1000 * (time.perf_counter() - t), task, expected)
        t = time.perf_counter()
        expanded = {}
        for key in hits:
            if key not in expanded:
                expanded[key] = None
                for (other,) in main.db.execute(
                    "SELECT id FROM turns WHERE grp=(SELECT grp FROM turns WHERE id=?) AND stamp>=? AND stamp<? ORDER BY id",
                    (key, lower, upper),
                ):
                    expanded[other] = None
            if len(expanded) >= K:
                break
        ids = [r["id"] for r in main._rows(list(expanded)[:K])]
        score(
            "fts5_groups",
            ids,
            1000 * (time.perf_counter() - t + duration),
            task,
            expected,
        )
        for method, store in stores.items():
            t = time.perf_counter()
            ids = [r["id"] for r in store.records(query, K, since=lower, until=upper)]
            score(method, ids, 1000 * (time.perf_counter() - t), task, expected)
            # context() is what the generator actually receives. It has a
            # shorter budget, stricter threshold and no arbitrary time bounds.
            if task != "interval":
                evidence = store.context(query)
                if task == "topic":
                    hit = TOPICS[expected][0] in evidence
                else:
                    row = turns((next(iter(expected)) - 1) // 3, groups)
                    hit = row[0][0] in evidence and (
                        task != "linked" or row[2][0] in evidence
                    )
                context_hits[method][task].append(hit)
    negatives = {
        method: {
            name: [sum(bool(store.context(q)) for q in items), len(items)]
            for name, items in NEGATIVE.items()
        }
        for method, store in stores.items()
    }
    for s in stores.values():
        s.close()
    fts.close()
    out = {}
    for method, buckets in results.items():
        ranks = np.asarray([r for rs in buckets.values() for r in rs])
        out[method] = {
            "n": len(ranks),
            "hit1": int((ranks == 1).sum()),
            "hit8": int((ranks > 0).sum()),
            "mrr8": round(float(np.mean([1 / r if r else 0.0 for r in ranks])), 4),
            "hit8_by_task": {
                name: [sum(bool(r) for r in rs), len(rs)]
                for name, rs in buckets.items()
            },
            "read_ms_p50_p95": [
                round(float(np.percentile(performance[method], p)), 3) for p in (50, 95)
            ],
        }
    automatic = {
        method: {task: [sum(flags), len(flags)] for task, flags in by_task.items()}
        for method, by_task in context_hits.items()
    }
    return out, negatives, automatic


def measure(groups=60_000, base=Path(".local/models"), semantic=True):
    if not 128 <= groups <= 60_000:
        raise ValueError("128 to 60000 groups")
    proc = psutil.Process()
    before = proc.memory_info().rss
    model = (
        Meaning(base, threads=1)
        if semantic and (base / "semantic.onnx").is_file()
        else None
    )
    if model:
        model.encode([t[0] for i in range(8) for t in turns(i, groups)])
    warm = proc.memory_info().rss
    with tempfile.TemporaryDirectory(prefix="shiro-episodes-") as tmp:
        folder = Path(tmp)
        storage = corpus(folder, groups, model)
        assert storage["distinct"] == 3 * groups
        after_build = proc.memory_info().rss
        results, negatives, automatic = evaluate(folder, groups, model)
        after_read = proc.memory_info().rss
    return {
        "scope": "Synthetic user-only Russian turns. Index construction, reopen and read on one CPU; warm OS cache. No model responses or raw text saved in this report.",
        "groups": groups,
        "semantic": bool(model),
        "storage": storage,
        "topic_pairs_without_shared_stems": sum(
            not set(roots(a)) & set(roots(b)) for a, b in TOPICS
        ),
        "rss_bytes": {
            "initial": before,
            "after_encoder_warmup": warm,
            "after_build_close": after_build,
            "after_read_close": after_read,
        },
        "results": results,
        "negative_nonempty_context": negatives,
        "context_hits_360_chars": automatic,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--groups", type=int, default=60_000)
    p.add_argument("--lexical", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            measure(args.groups, semantic=not args.lexical),
            indent=2,
            ensure_ascii=False,
        )
    )
