"""Compare two local text front ends. No audio or user input is required."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from shira.pronounce import SYMBOLS, Pronouncer
from shira.ru_front import RussianFront

ACCENT = Path(".local/models/accent.bin")


def reserved():
    """Independent lexical expectations, never imported by the speech package."""
    # Independently spelled counts with the noun inflection category. Cross
    # values with dimensions and units not paired in the development checks.
    counts = [
        ("31", "тридцать один", "тридцать одна", "тридцать одно", 0),
        ("42", "сорок два", "сорок две", "сорок два", 1),
        ("74", "семьдесят четыре", "семьдесят четыре", "семьдесят четыре", 1),
        ("96", "девяносто шесть", "девяносто шесть", "девяносто шесть", 2),
        ("111", "сто одиннадцать", "сто одиннадцать", "сто одиннадцать", 2),
        ("212", "двести двенадцать", "двести двенадцать", "двести двенадцать", 2),
        ("301", "триста один", "триста одна", "триста одно", 0),
        (
            "522",
            "пятьсот двадцать два",
            "пятьсот двадцать две",
            "пятьсот двадцать два",
            1,
        ),
    ]
    units = [
        ("мкс", 1, ("микросекунда", "микросекунды", "микросекунд")),
        ("min", 1, ("минута", "минуты", "минут")),
        ("₽", 0, ("рубль", "рубля", "рублей")),
        ("%", 0, ("процент", "процента", "процентов")),
        ("КБ", 0, ("килобайт", "килобайта", "килобайтов")),
        ("МГц", 0, ("мегагерц", "мегагерца", "мегагерц")),
    ]
    for raw, masc, fem, neuter, idx in counts:
        for tag, kind, forms in units:
            left = (masc, fem)[kind]
            yield "units", raw + tag, f"{left} {forms[idx]}.", False
        for stem, forms in (
            (fem, ("подсказка", "подсказки", "подсказок")),
            (neuter, ("изображение", "изображения", "изображений")),
            (masc, ("профиль", "профиля", "профилей")),
        ):
            yield "agreement", f"{raw} {forms[idx]}", f"{stem} {forms[idx]}.", False
    for raw, expected in [
        ("из 27", "из двадцати семи"),
        ("до 113", "до ста тринадцати"),
        ("до 82 кг", "до восьмидесяти двух килограммов"),
        ("от 3 до 7 мин", "от трёх до семи минут"),
        ("без 401 ₽", "без четырёхсот одного рубля"),
        ("около 14 млн", "около четырнадцати миллионов"),
        ("после 61 секунды", "после шестидесяти одной секунды"),
        ("свыше 3000", "свыше трёх тысяч"),
        ("до 1 900", "до одной тысячи девятисот"),
        ("до 71 мкс", "до семидесяти одной микросекунды"),
        ("на 8-й странице", "на восьмой странице"),
        ("29-я позиция", "двадцать девятая позиция"),
    ]:
        yield "case", raw, expected + ".", False
    for raw, expected in [
        ("2,75 м", "две целых семьдесят пять сотых метра"),
        ("0,001 с", "ноль целых одна тысячная секунды"),
        ("3.04 км", "три целых четыре сотых километра"),
        ("12,1%", "двенадцать целых одна десятая процента"),
        ("21,02 мс", "двадцать одна целая две сотых миллисекунды"),
        ("до 1,5 ГБ", "до одной целой пяти десятых гигабайта"),
        ("18:04", "восемнадцать ноль четыре"),
        ("04:00", "четыре часа"),
        ("в 11:52", "в одиннадцать пятьдесят два"),
        ("12, 25, 49", "двенадцать, двадцать пять, сорок девять"),
        ("−12 °C", "минус двенадцать градусов по цельсию"),
        ("код 05087", "код ноль пять ноль восемь семь"),
        ("12 005", "двенадцать тысяч пять"),
    ]:
        yield "numeric_notation", raw, expected + ".", False
    for raw, expected in [
        ("ОС и ОЗУ", "о эс и о зэ у"),
        ("ПКМ, ЛКМ", "пэ ка эм, эл ка эм"),
        ("Shift+F11", "шифт плюс эф одиннадцать"),
        ("Win+Alt+R", "вин плюс альт плюс ар"),
        ("РФ, т. п.", "эр эф, тому подобное"),
        ("USB и PDF", "ю эс би и пи ди эф"),
        ("c3-d5", "цэ три на дэ пять"),
        ("h1h7", "аш один на аш семь"),
        ("15×18", "пятнадцать на восемнадцать"),
        ("42% · 10 MiB", "сорок два процента, десять мебибайтов"),
        ("Задачи 7/23", "задачи семь из двадцати трёх"),
    ]:
        yield "notations", raw, expected + ".", False
    for raw, expected in (
        ("ШИ́РО", "ш+иро"),
        ("Shiro", "ш+иро"),
        ("ш+иро", "ш+иро"),
        ("пла́чу", "пл+ачу"),
        ("плачу́", "плач+у"),
        ("за́мок", "з+амок"),
        ("замо́к", "зам+ок"),
        ("му́ка", "м+ука"),
        ("мука́", "мук+а"),
        ("ст+оит", "ст+оит"),
        ("стои́т", "сто+ит"),
        ("всё", "всё"),
        ("ши́ро, ши́ро!", "ш+иро, ш+иро!"),
    ):
        yield (
            "accents",
            raw,
            expected if expected.endswith("!") else expected + ".",
            True,
        )


# Additional complete utterances held back until after the initial matrix.
# These are spoken transcripts, not prompts and canned replies for the app.
UTTERANCES = (
    ("Это Ши́ро, верно?", "это широ, верно?"),
    ("Запомни имя Ш+иро.", "запомни имя широ."),
    ("Широ, проверь 2 задачи.", "широ, проверь две задачи."),
    ("Нашла 1 кнопку.", "нашла одну кнопку."),
    ("Осталось 32 секунды.", "осталось тридцать две секунды."),
    ("Ещё 1 задание.", "ещё одно задание."),
    ("В папке 2 фотографии.", "в папке две фотографии."),
    ("Завершено 17 из 19.", "завершено семнадцать из девятнадцати."),
    ("Пауза на 31 мин.", "пауза на тридцать одну минуту."),
    ("Сигнал в 16:08.", "сигнал в шестнадцать ноль восемь."),
    ("Свободно 4,5 ГБ.", "свободно четыре целых пять десятых гигабайта."),
    ("Проверяю 12 МБ.", "проверяю двенадцать мегабайтов."),
    ("Готово уже 84%.", "готово уже восемьдесят четыре процента."),
    ("Остался 1%.", "остался один процент."),
    ("Задержка 37 мс.", "задержка тридцать семь миллисекунд."),
    ("Частота 48 кГц.", "частота сорок восемь килогерц."),
    ("Поставь 4-ю фигуру.", "поставь четвёртую фигуру."),
    ("На экране поле 9×9.", "на экране поле девять на девять."),
    ("Здесь 6 файлов.", "здесь шесть файлов."),
    ("Осталось около 9 секунд.", "осталось около девяти секунд."),
    ("Проверь 2 книги.", "проверь две книги."),
    ("В игре 1 комната.", "в игре одна комната."),
    ("Включи свет, пожалуйста!", "включи свет, пожалуйста!"),
    ("Один, два, три. Начнём?", "один, два, три. начнём?"),
)


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sentences(reader):
    return sum(
        reader.stress(raw).replace("+", "") == spoken for raw, spoken in UTTERANCES
    )


def speech(path=ACCENT):
    """Optional paired local synthesis and CTC only. Nothing is played or saved."""
    from bench.hearing import edit
    from shira.hearing import Listener
    from shira.language import clean
    from shira.speech import Voice

    speaker = Path("runs/timbre")
    models = Path(".local/models")
    voice = Voice(speaker, threads=1, accent=path)
    listener = Listener(models, threads=1, with_events=False)
    rows = {}
    for label, reader in (("before", Pronouncer(path)), ("after", RussianFront(path))):
        voice.reader = reader
        words = errors = empty = 0
        duration = 0.0
        for i, (raw, target) in enumerate(UTTERANCES):
            reference = clean(target).split()
            pcm = voice.synthesize(raw, style="neutral", seed=317 + i)
            heard = clean(listener.transcribe(pcm)).split() if len(pcm) else []
            duration += len(pcm) / 16000
            empty += int(not len(pcm))
            errors += edit(reference, heard)
            words += len(reference)
        rows[label] = {
            "words": words,
            "errors": errors,
            "wer": round(errors / words, 5),
            "empty": empty,
            "seconds": round(duration, 3),
        }
    return {
        "method": "Paired VITS / T-One. Same neutral style and seeds 317+i. Diagnostic only, not a test of the new student's speech or stress fidelity.",
        "n": len(UTTERANCES),
        "sha256": {
            p.name: _sha(p)
            for p in (speaker / "say.onnx", speaker / "wave.onnx", models / "tone.onnx")
        },
        **rows,
    }


def project():
    for path in [Path("data/voice_phrases.tsv"), Path("data/dialogue.tsv")]:
        rows = path.read_text(encoding="utf-8").splitlines()
        yield (
            path.name,
            [s.split("\t")[-1] for s in rows if s and not s.startswith("#")],
        )
    file = Path("assets/voice/lines.json")
    yield file.name, list(json.loads(file.read_text(encoding="utf-8")).values())
    # Static, authored Rust UI text only. No device, chat or history access.
    ui = set()
    for name in (
        "pages",
        "contacts",
        "contact_files",
        "arc",
        "chess",
        "archive",
        "reflex",
        "voxel",
        "windows",
        "studio",
    ):
        src = Path("src", name + ".rs")
        if not src.is_file():
            continue
        application = src.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
        for raw in re.findall(r'"([^"\\\r\n]{2,160})"', application):
            if re.search("[А-Яа-яёЁ]", raw) and "{" not in raw:
                ui.add(raw)
    yield "interface_literals", sorted(ui)


def _valid(text):
    return not text or (
        text[-1] in "!?."
        and set(text) <= SYMBOLS.keys()
        and "  " not in text
        and not re.search(r"\+(?![ауоыиэяюёе])|\s[.,:?!]", text)
    )


def timings(front, rows):
    for s in rows:
        front.stress(s)
    times = []
    for _ in range(3):
        for s in rows:
            t = time.thread_time_ns()
            front.stress(s)
            times.append((time.thread_time_ns() - t) / 1e3)
    return {
        "median_us": round(float(np.median(times)), 3),
        "p95_us": round(float(np.percentile(times, 95)), 3),
    }


def compare(path=ACCENT):
    base, front = Pronouncer(path), RussianFront(path)
    table = _sha(path) if path and path.is_file() else None
    groups = {}
    inputs = []
    for label, s, expected, accent in reserved():
        scores = groups.setdefault(label, Counter(n=0, before_exact=0, after_exact=0))
        scores["n"] += 1
        for name, reader in (("before", base), ("after", front)):
            out = reader.stress(s)
            if not accent:
                out = out.replace("+", "")
            scores[name + "_exact"] += int(out == expected)
        inputs.append(s)
    all_groups = sum(groups.values(), Counter())
    stats = {}
    rows = []
    for name, batch in project():
        before = [base.stress(s) for s in batch]
        after = [front.stress(s) for s in batch]
        rows.extend(batch)
        stats[name] = {
            "n": len(batch),
            "identical": sum(a == b for a, b in zip(before, after, strict=True)),
            "valid": sum(map(_valid, after)),
            "idempotent": sum(front.stress(t) == t for t in after),
            "over_128_before": sum(len(t) > 128 for t in before),
            "over_128_after": sum(len(t) > 128 for t in after),
            "max_chars_after": max(map(len, after), default=0),
        }
    return {
        "accent_sha256": table,
        "module_sha256": _sha(Path("shira/ru_front.py")),
        "metric": "Strict word order, punctuation and endings. Automatic accent marks ignored except for the accent group.",
        "reserved": groups,
        "total": all_groups,
        "secondary_utterances": {
            "n": len(UTTERANCES),
            "before_exact": _sentences(base),
            "after_exact": _sentences(front),
        },
        "project": stats,
        "warm_cpu": {
            "base": timings(base, inputs + rows),
            "new": timings(front, inputs + rows),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--speech",
        action="store_true",
        help="also check the local VITS and T-One path in RAM",
    )
    args = p.parse_args()
    data = compare()
    if args.speech:
        data["speech"] = speech()
    result = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
