"""Парная проверка двух способов продиктовать локальное имя и поле.

Команды вымышлены и обозначают только предложение до открытия документа.
Оценивается реальный разбор в Rust по исходной и распознанной строке.
Сопутствующих обращений к пользовательским папкам или вводу с микрофона нет.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.office_request_turns import chunks
from bench.office_spoken_eval import ID
from shira.hearing import Listener

SEED = 915367
MODES = ("calm", "neutral", "playful", "focused")
VALID = (
    ("Восток", "csv", "проверь", "доход"),
    ("Утро", "eml", "проверь", "возвраты"),
    ("Север", "xlsx", "проверь", "доставку"),
    ("Липа", "eml", "проверь", "сумму"),
    ("Парус", "xlsx", "пересчитай", "платежи"),
    ("Рассвет", "csv", "пересчитай", "заявки"),
    ("Река", "eml", "пересчитай", "количество"),
    ("Море", "eml", "пересчитай", "скидки"),
    ("Поле", "eml", "сверь", "объём"),
    ("Город", "xlsx", "сверь", "поставки"),
    ("Мост", "eml", "сверь", "расходы"),
    ("Берег", "csv", "сверь", "оплату"),
    ("Маяк", "csv", "проверь", "заказы и выручку"),
    ("Вишня", "eml", "проверь", "доход и расход"),
    ("Контур", "xlsx", "проверь", "поставки и остатки"),
    ("Росток", "eml", "проверь", "платежи и счета"),
    ("Первая смена", "eml", "проверь", "доставку"),
    ("Пятый отдел", "csv", "проверь", "итоги"),
    ("Новая линия", "eml", "проверь", "продажи"),
    ("Дом торговли", "xlsx", "проверь", "заявки"),
    ("Отдел продаж", "eml", "пересчитай", "расход"),
    ("Второй магазин", "csv", "пересчитай", "возвраты"),
    ("Три дома", "eml", "пересчитай", "поставки"),
    ("Белая ночь", "xlsx", "пересчитай", "остатки"),
    ("Июнь", "xlsx", "сверь", "сумму"),
    ("Сосна", "eml", "сверь", "доходы"),
    ("Свет", "csv", "сверь", "заявки"),
    ("Мир", "eml", "сверь", "продажи"),
    ("План", "eml", "проверь", "счета"),
    ("Сводка", "csv", "проверь", "выручку"),
    ("Грузы", "eml", "проверь", "остатки"),
    ("Луна", "xlsx", "проверь", "заказы"),
)
# Каждая строка задаёт название или команду для отказа и набор видимых вариантов.
# Нет подгонки списка после прослушивания и нет автоматического исправления имён.
BLOCK = (
    ("Восток", "csv", "проверь доход", "missing"),
    ("Июнь", "xlsx", "проверь заявки", "missing"),
    ("План", "eml", "проверь доставку", "missing"),
    ("Город", "eml", "проверь расходы", "missing"),
    ("Берег", "csv", "проверь платежи", "ambiguous"),
    ("Свет", "xlsx", "проверь сумму", "ambiguous"),
    ("Отчёт", "eml", "проверь итоги", "ambiguous"),
    ("Стёжка", "eml", "проверь оплату", "ambiguous"),
    ("Поле", "eml", "не проверяй возвраты", "negate"),
    ("Север", "csv", "не проверяй продажи", "negate"),
    ("Маяк", "xlsx", "проверь доход не сегодня", "negate"),
    ("Река", "eml", "проверь только не выручку", "negate"),
    ("Липа", "csv", "проверь расходы и отправь письмо", "extra"),
    ("Луна", "eml", "проверь заказы и удали таблицу", "extra"),
    ("Мост", "eml", "проверь счета и сохрани итог", "extra"),
    ("Вишня", "xlsx", "проверь доход и напиши ответ", "extra"),
    ("Море", "csv", "проверь пробег", "field"),
    ("Контур", "eml", "проверь дату", "field"),
    ("Утро", "eml", "проверь число отказов", "field"),
    ("Парус", "xlsx", "проверь вес груза", "field"),
    ("Дом торговли", "csv", "проверь заказы и", "partial"),
    ("Грузы", "xlsx", "проверь", "partial"),
    ("Сосна", "eml", "проверь итоги и итоги", "partial"),
    ("Рассвет", "eml", "проверь поставки и карандаши", "partial"),
    ("Росток", "csv", "сегодня недоступна", "talk"),
    ("Пятый отдел", "eml", "ждёт ответа", "talk"),
    ("Новость", "eml", "про проверки расходов", "talk"),
    ("Папка", "xlsx", "проверена вчера", "talk"),
    ("Первая смена", "csv", "проверь итоги если больше нуля", "condition"),
    ("Второй магазин", "eml", "проверь доход кроме воскресенья", "condition"),
    ("Луг", "eml", "проверь возвраты за май", "condition"),
    ("Обзор", "xlsx", "проверь сумму при наличии печати", "condition"),
)


def pair(i):
    if i < len(VALID):
        title, ext, verb, field = VALID[i]
        tail, case = f"{verb} {field}", "valid"
    else:
        title, ext, tail, case = BLOCK[i - len(VALID)]
    first = ("письмо", "Письмо") if ext == "eml" else ("таблицу", "Таблица")
    action = ("Выбери " + first[0], first[1])
    filenames = [
        f"{title} новый.{ext}",
        f"{title}.csv" if ext == "eml" else f"{title}.eml",
        f"{title} первый.{ext}",
        f"Черновик {title}.{ext}",
    ]
    if case != "missing":
        filenames.insert((i * 3) % 5, f"{title}.{ext}")
    if case == "ambiguous":
        if ext == "eml":
            filenames.append(f"{title.replace('ё', 'е')}.eml")
        else:
            filenames.append(f"{title}." + ("csv" if ext == "xlsx" else "xlsx"))
    assert len(set(filenames)) == len(filenames)
    expected = None
    if case == "valid":
        expected = [f"{title}.{ext}", "Сверь " + field.replace("ё", "е")]
    return {
        "index": i,
        "case": case,
        "seed": SEED + i,
        "mode": MODES[i % len(MODES)],
        "names": filenames,
        "expected": expected,
        "full": f"{action[0]} {title} и {tail}.",
        "short": f"{action[1]} {title}, {tail}.",
    }


def inputs():
    for i in range(len(VALID) + len(BLOCK)):
        rec = pair(i)
        # Порядок пар сбалансирован для медленных изменений нагрузки.
        for j in (i % 2, 1 - i % 2):
            variant = ("full", "short")[j]
            yield {
                **rec,
                "variant": variant,
                "text": rec[variant],
                "pcm": f"pair-{i:02}-{variant}.pcm",
            }


def synth(base: Path, output: Path):
    from scipy.signal import resample_poly

    from shira.mel_sampler import DesktopVoice

    speaker = DesktopVoice(base, threads=1)
    if speaker.identity != ID:
        raise ValueError("Для сравнения нужен cl15")
    output.mkdir(exist_ok=False)
    with (output / "samples.jsonl").open("x", encoding="utf8") as f:
        for rec in inputs():
            start = time.thread_time_ns()
            vec = np.concatenate(
                list(speaker.stream(rec["text"], mode=rec["mode"], seed=rec["seed"]))
            )
            raw = (
                np.rint(resample_poly(vec.astype(np.float32), 2, 3))
                .clip(-32768, 32767)
                .astype("<i2")
            )
            data = raw.tobytes()
            with (output / rec["pcm"]).open("xb") as stream:
                stream.write(data)
            row = rec | {
                "sha256": hashlib.sha256(data).hexdigest(),
                "duration_ms": round(len(raw) / 16),
                "synth_cpu_ms": round((time.thread_time_ns() - start) / 1e6, 2),
            }
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            print(row["index"], row["variant"], len(raw), flush=True)


def listen(base: Path, samples: Path, output: Path):
    ear = Listener(base, threads=1, with_events=False)
    with output.open("x", encoding="utf8") as f:
        rows = (samples / "samples.jsonl").read_text("utf8").splitlines()
        for rec, line in zip(inputs(), rows, strict=True):
            row = json.loads(line)
            pcm = (samples / rec["pcm"]).read_bytes()
            if (
                any(row[k] != v for k, v in rec.items())
                or row["sha256"] != hashlib.sha256(pcm).hexdigest()
                or len(pcm) > 2 * 180000
            ):
                raise ValueError("Текст или запись изменены")
            heard, cpu = chunks(base, ear, np.frombuffer(pcm, "<i2"))
            texts = [s["text"] for s in heard if s["event"] == "heard"]
            ok = (
                len(texts) == 1
                and sum(s["event"] == "voicing" for s in heard) == 1
                and not any(s["event"] in {"incomplete", "stop"} for s in heard)
            )
            sample = {
                **row,
                "heard": texts,
                "accepted": ok,
                "asr_ms": cpu,
                "control": row["text"].lower().replace(",", "").rstrip("."),
            }
            print(json.dumps(sample, ensure_ascii=False), file=f, flush=True)
            print(row["index"], row["variant"], texts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["synth", "listen"])
    p.add_argument("base", type=Path)
    p.add_argument("samples", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.stage == "synth":
        synth(args.base, args.samples)
    else:
        listen(args.base, args.samples, args.output)
