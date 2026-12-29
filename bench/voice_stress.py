"""Restoring omitted Russian ё and contextual stress in desktop utterances."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from bench.voice_articulation import synthesize
from bench.voice_challenge import (
    Judge,
    canonical,
    paired,
    score,
    summarize,
    verified_count,
)
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_diction_data import PROMPTS
from bench.voice_opening import listen, load_voice
from shira.mel_diction import Diction, spelling
from shira.mel_stress import SHA256, lookup, normalize

# Reference texts mark just the target(s). Do not feed the correct accents
# to the voice. The grouping keeps broad pronunciation and local cases apart.
REDUCTIONS = (
    ("start", "focused", "Начнём с самого простого вопроса."),
    ("more", "curious", "Скажи, нам ещё долго ждать?"),
    ("accounts", "focused", "Покажу отчёты сразу за три месяца."),
    ("again", "neutral", "Сначала найдём нужный раздел."),
    ("arrive", "calm", "Когда придёт ответ, я сразу замечу."),
    ("shade", "playful", "Зелёный квадрат лучше оставить здесь."),
    ("bright", "joy", "Какая чудесная жёлтая бабочка!"),
    ("window", "neutral", "Перейдём к следующему окну."),
    ("night", "neutral", "Днём на улице очень светло."),
    ("case", "serious", "Мы ведём учёт по каждой строке."),
    ("summer", "curious", "А ты тоже ждёшь лето?"),
    ("prepare", "neutral", "Чуть позже вернёмся к этому вопросу."),
    ("view", "focused", "Видишь звёздочку над первой буквой?"),
    ("cat", "playful", "А где же твой котёнок?"),
    ("tea", "calm", "Я бы сейчас выпила тёплого чаю."),
    ("clock", "focused", "Запущу обратный отсчёт."),
    ("dark", "neutral", "Внизу останется тёмное поле."),
    ("floor", "playful", "Мы уже на четвёртом этаже!"),
    ("wait", "calm", "Давай подождём ещё немного."),
    ("say", "serious", "Это серьёзный вопрос."),
    ("step", "focused", "Перенесём эти данные в другое место."),
    ("scale", "neutral", "Примерно в трёх шагах от двери."),
    ("voice", "curious", "Слышишь, как звучит её голос?"),
    ("program", "focused", "Начну с проверки учётной записи."),
)
CONTEXT = (
    ("time", "neutral", "Мне пор+а заканчивать работу."),
    ("mail", "focused", "Проверяю рабочую п+очту."),
    ("kind", "curious", "Откуда здесь так+ая большая рамка?"),
    ("center", "neutral", "До с+амого кр+ая осталось совсем немного."),
    ("home", "calm", "Я уже д+ома. Можешь говорить."),
    ("sound", "serious", "Оценить тембр г+олоса по записи сложно."),
    ("file", "focused", "Теперь поменяю размер следующего окн+а."),
    ("year", "neutral", "С начала прошлого г+ода мы стали чаще общаться."),
    ("edge", "focused", "От этого п+оля до следующего два шага."),
    ("game", "neutral", "Начну с первой игр+ы в списке."),
    ("word", "curious", "Какой смысл у последнего сл+ова?"),
    ("list", "focused", "Отмечу три строк+и в самом низу."),
    ("morning", "neutral", "В семь утр+а начался дождь."),
    ("dinner", "neutral", "Давай созвонимся после шести в+ечера."),
    ("phone", "focused", "Сначала сохраню два +адреса."),
    ("letter", "calm", "Содержание нового письм+а меня удивило."),
    ("light", "neutral", "У большого б+ерега были лодки."),
    ("city", "neutral", "В центре старого г+орода было шумно."),
    ("tired", "calm", "Кажется, мы уст+али, пора отдохнуть."),
    ("begin", "playful", "На два п+оля вперёд, помнишь?"),
    ("run", "playful", "Бег+у, уже почти на месте!"),
    ("two", "neutral", "Я хочу сказать два сл+ова."),
    ("palette", "focused", "Сейчас мне нужны два цв+ета."),
    ("coast", "calm", "У самого б+ерега +острова виден песок."),
)
CONTROL = (
    "Открылись новые окна.",
    "Все письма остались на месте.",
    "Открыты все игры.",
    "Я вижу сразу все цвета.",
    "Покажи адреса получателей.",
    "У них разные голоса.",
    "Остались незнакомые слова.",
    "Слева видны высокие дома.",
    "Обе девушки читали новые письма.",
    "Он узнал самого себя на фотографии.",
    "Мы выбрали два разных адреса.",
    "Все внимательно слушают.",
    "Все правильно ответили на вопрос.",
    "Я уже написала про отчёт.",
    "Это мо+е решение.",
    "Вот все команды и все вопросы.",
    "Она перешла с бега на шаг.",
    "Как ты провёл выходные?",
    "Нужно проверить оба столбца.",
    "Мы рядом.",
    "Где лежат ключи?",
    "В+се знают о встрече.",
    "Заголовок пи́сьма на экране.",
    "Никто не спешит.",
)


def prompts():
    for kind, samples in (("restoration", REDUCTIONS), ("context", CONTEXT)):
        for name, style, sentence in samples:
            reference = [
                w
                for w in re.findall(r"[а-яё+]+", sentence.casefold())
                if "+" in w or "ё" in w
            ]
            raw = sentence.replace("+", "").replace("ё", "е").replace("Ё", "Е")
            yield kind, name, style, raw, reference


def compare(voice, table, items):
    voice.front.contextual = False  # Freeze the pre-agreement experiment.
    record = {}
    for name, index in (("previous", None), ("revised", table)):
        voice.front.readings = index
        rows = []
        for group, key, style, raw, ref in items:
            text = spelling(voice.front.stress(raw))
            words = re.findall(r"[а-яё+]+", text)
            rows.append(
                {
                    "case": key,
                    "group": group,
                    "stress": text,
                    "expected": ref,
                    "total": len(ref),
                    "correct": sum(w in words for w in ref),
                }
            )
        durations = []
        for i in range(20):
            for _, _, _, raw, _ in items:
                t = time.thread_time_ns()
                voice.front.stress(raw)
                durations.append((time.thread_time_ns() - t) * 1e-3)
        record[name] = {
            "rows": rows,
            "timing_us": np.percentile(durations, [50, 95]).round(2).tolist(),
            "controls": [voice.front.stress(raw) for raw in CONTROL],
        }
    return record


def omissions(source, reference, index):
    """Compare marked and dot-stripped texts, only where the source marks ё.

    The heterogeneous internet shards sometimes omit ё in the original.
    This score counts restored targets and leaves unmarked positions unknown.
    Supplemental control cases detect changes from е to ё where е is wanted.
    """
    table = json.loads(reference.read_text())["shards"]
    totals = {}
    for key in table:
        group = "mixed" if key.split("/")[0] in {"shards", "more"} else "authored"
        with np.load(source / key, allow_pickle=False) as z:
            examples = json.loads(z["manifest"].tobytes())["examples"]
        for row in examples:
            tag = group + "_" + row["split"]
            item = totals.setdefault(
                tag,
                {
                    "rows": 0,
                    "words": 0,
                    "marked": 0,
                    "recovered": 0,
                    "extra_changes": 0,
                },
            )
            marked = row["stress"].replace("+", "")
            flat = marked.replace("ё", "е")
            restored = normalize(flat, index).replace("+", "")
            if restored.replace("ё", "е") != flat:
                raise ValueError("normalizer changed unrelated letters")
            item["rows"] += 1
            item["words"] += len(re.findall("[а-яё]+", marked))
            item["marked"] += marked.count("ё")
            item["recovered"] += sum(
                a == b == "ё" for a, b in zip(marked, restored, strict=True)
            )
            item["extra_changes"] += sum(
                a == "е" and b == "ё" for a, b in zip(marked, restored, strict=True)
            )
    return totals


def run(args):
    items = list(prompts())
    table = lookup(args.models / "voice_stress.bin")
    if table is None or digest(args.models / "voice_stress.bin") != SHA256:
        raise ValueError("missing or changed restoration table")
    voice = load_voice(args.base, args.models)
    voice.diction = Diction.load(args.models / "voice_diction.npz", voice.identity)
    if not voice.diction:
        raise ValueError("missing pronunciation profile")
    found = compare(voice, table, items)
    for i, (a, b) in enumerate(
        zip(*[x["controls"] for x in found.values()], strict=True)
    ):
        if a != b:
            print("control", i, CONTROL[i], a, b)
    for key, r in found.items():
        print(key, r["timing_us"])
        for part in ["restoration", "context"]:
            rows = [x for x in r["rows"] if x["group"] == part]
            print(part, sum(x["correct"] for x in rows), sum(x["total"] for x in rows))
            if key == "revised":
                print([x for x in rows if x["correct"] != x["total"]])
    if found["previous"]["controls"] != found["revised"]["controls"]:
        raise ValueError("changed reading in control prompts")
    if args.text_only:
        return
    total = verified_count(
        [(name, text) for _, name, _, text, _ in items], args.source, args.reference
    )

    if {canonical(x) for x in PROMPTS} & {canonical(x[3]) for x in items}:
        raise ValueError("overlap with pronunciation training")
    judge = Judge()
    raw = {}
    for group in ("restoration", "context"):
        rows = {"previous": [], "revised": []}
        for j, (key, name, style, text, ref) in enumerate(items):
            if key != group:
                continue
            for label in list(rows)[:: 1 if j % 2 == 0 else -1]:
                voice.front.readings = table if label == "revised" else None
                x, times = synthesize(voice, text, style=style)
                listen(args.listen, f"{name}-{label}", x)
                score0 = score(judge, text, x)
                rows[label].append(
                    dict(case=name, text=text, style=style, **score0, **times)
                )
            print(
                group,
                name,
                [(r[-1]["errors"], r[-1]["errors_220"]) for r in rows.values()],
                flush=True,
            )
        raw[group] = {
            "summary": {k: summarize(r) for k, r in rows.items()},
            "rows": rows,
            "paired": paired(*rows.values()),
        }
    report = {
        "notes": "Authored reading targets, controlled transcription and timbre. No written stress marks or letter ё in the stimulus. No audio for controls, compare the resolved readings.",
        "source": voice.identity,
        "table": SHA256,
        "checked": total,
        "source_omissions": omissions(args.source, args.reference, table),
        "text": found,
        "paired": raw,
    }
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print({k: v["summary"] for k, v in raw.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--listen", type=Path)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_stress.json")
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
