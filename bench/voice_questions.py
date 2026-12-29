"""Train and evaluate Shiro's small cl15 question intonation controllers.

Question fragments sometimes recur within different utterances. Remove every
training fragment seen in validation before solving for any head. No text keys,
reference frames, audio, or speaker vectors are used by the client.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_articulation import synthesize
from bench.voice_challenge import (
    Judge,
    canonical,
    paired,
    score,
    summarize,
    verified_count,
)
from bench.voice_clock import BASE, ROOT, digest, entries
from bench.voice_emphasis import active, solve
from bench.voice_expression_eval import Turn
from bench.voice_quality import STEP, _level, _tracks
from shira.mel import letters
from shira.mel_clusters import Clusters
from shira.mel_questions import WEIGHTS, basis, segments

CHECK = {
    "surprised": [
        "Подожди, ты уже успел всё это прочитать?",
        "Ты правда нашёл эту кнопку за пару секунд?",
        "Здесь было ещё одно окно? Где оно теперь?",
        "Разве можно закончить такую сложную партию за пять ходов?",
        "Неужели мы уже дошли до самой последней страницы?",
        "Секунду. Ты сам это нарисовал?",
        "Это у тебя на кухне кто-то свистит?",
        "Ты серьёзно хочешь отдать мне свою ладью?",
    ],
    "playful": [
        "Ну что, кто первый найдёт зелёный квадрат?",
        "Спорим, я успею собрать эту картинку раньше тебя?",
        "Ты точно хочешь узнать, где я спрятала подсказку?",
        "Сколько раз ты обещал, что это последняя партия?",
        "А если я сразу пойду конём, что ты тогда сделаешь?",
        "Как думаешь, я уже догадалась? Давай проверим.",
        "Уступишь мне первое место хотя бы на минутку?",
        "Хочешь, я попробую угадать твоё любимое число?",
    ],
    "focused": [
        "Скажи, какую из этих двух таблиц сохранить?",
        "Ты уверен, что в договоре стоит правильная дата?",
        "Проверим ещё раз адрес перед отправкой?",
        "Это нужная папка? У неё нет имени.",
        "Сколько строк было в исходном документе?",
        "Уточни, пожалуйста, ты просил убрать только пустые ячейки?",
        "Нужно ли включить в отчёт расходы за прошлую неделю?",
        "Мы сверяем записи за январь или за февраль?",
    ],
    "curious": [
        "Ты помнишь, как звали капитана в твоей истории?",
        "Интересно, зачем ей сразу три одинаковых ключа?",
        "Где ты нашёл это старое фото? Покажешь мне?",
        "Ты видел, в каком порядке загораются эти лампочки?",
        "А что произойдёт, если потянуть за край окна?",
        "Как ты понял, что эта фраза встречается дважды?",
        "Ты часто слушаешь дождь перед сном?",
        "Мне показалось или кто-то позвонил в дверь?",
    ],
}

# The first comparison also informed how much spectral change to allow on
# brighter deliveries. These questions were reserved for the final version.
CONFIRM = {
    "surprised": [
        "Ты правда заметил эту точку с первого раза?",
        "Всю книгу за выходные? Как ты успел?",
        "Ты серьёзно полагаешь, что ключ лежал прямо перед нами?",
        "Неужели мы добрались до финала без подсказок?",
        "Это ты за ночь написал такую длинную историю?",
        "Подожди, у нас теперь две одинаковые фотографии?",
    ],
    "playful": [
        "А я могу начать первой хотя бы для разнообразия?",
        "Угадай, кто на этот раз нашёл выход из лабиринта?",
        "Хочешь узнать, сколько секунд мне понадобилось?",
        "Ну как, попробуем поставить новый рекорд?",
        "Ты точно готов сыграть со мной без форы?",
        "А если я сделаю вот так, сможешь повторить?",
    ],
    "focused": [
        "Покажи, с какой строки начинать проверку?",
        "Ты просил сохранить полную копию или только изменения?",
        "Тогда какой адрес указать в верхнем поле?",
        "Нужно перенести сюда все файлы? Даже скрытые?",
        "Уточни, пожалуйста, где хранится исходная таблица?",
        "У нас достаточно места на диске для второй копии?",
    ],
    "curious": [
        "Почему в правом углу мигает маленькая звезда?",
        "Сколько кусочков осталось в твоей мозаике?",
        "А ты помнишь, с чего начался этот спор?",
        "Покажешь, какую фотографию ты хотел распечатать?",
        "Как тебе удалось найти такую редкую книгу?",
        "Ты видел, какого цвета небо за окном?",
    ],
}

# The automatic group uses the same intent labels as Affect. No reactions
# or breath insertions are present in either side of the comparison.
STATES = {
    "playful": ("с азартом", "playful", 0.54, 0.71),
    "focused": ("сосредоточенно", "neutral", -0.07, 0.52),
    "curious": ("с любопытством", "neutral", 0.18, 0.63),
}


def state(style, i):
    s = {
        "style": style,
        "rate": 1.0,
        "expression": {"reactions": False, "breath": False},
    }
    if i % 2 and style in STATES:
        intent, delivery, tone, strength = STATES[style]
        s["expression"].update(
            intent=intent, delivery=delivery, tone=tone, strength=strength, nuance=True
        )
    return s


def descriptors(x):
    ref = max(float(np.percentile(_level(x), 90)), 1e-9)
    (f, rho, _, power, body, *_), _ = _tracks(x, ref)
    keep = (rho >= 0.65) & (body > ref * 0.05) & (body > power * 0.5)
    ms = np.flatnonzero(keep) * STEP
    pitch = f[keep]
    if len(pitch) < 3:
        raise ValueError("missing voiced speech")
    onset = np.median(pitch[ms <= ms[0] + 220])
    end = np.median(pitch[ms >= ms[-1] - 130])
    return {
        "early_hz": round(float(onset), 2),
        "end_hz": round(float(end), 2),
        "p95_hz": round(float(np.percentile(pitch, 95)), 2),
        "above_365_pct": round(float(100 * np.mean(pitch > 365)), 2),
    }


def evaluate(args):
    prompts = CONFIRM if args.confirm else CHECK
    cases = [(m, i, t) for m, lines in prompts.items() for i, t in enumerate(lines)]
    checked = verified_count(
        [(m + str(i), t) for m, i, t in cases],
        args.source,
        args.source / "cl15/report.json",
    )
    v = active(args.base, args.models)
    v.front.contextual = False  # Freeze readings for the original question study.
    v.clusters = Clusters.load(args.models / "voice_clusters.npz", v.identity)
    if v.clusters is None:
        raise ValueError("requires the cl15 cluster profile")
    judge = Judge()
    buckets = {"previous": [], "questions": []}
    out = {
        "source": v.identity,
        "split": "confirmation" if args.confirm else "development",
        "checked_rows": checked,
        "size": int(WEIGHTS.size),
        "summary": {},
        "by_style": {},
        "rows": buckets,
    }
    if args.listen:
        args.listen.mkdir(parents=True, exist_ok=True)
    for style, i, t in cases:
        s = state(style, i)
        for key in list(buckets)[:: 1 if i % 2 else -1]:
            v.questions = key == "questions"
            x, timing = synthesize(Turn(v, s), t)
            if args.listen:
                sf.write(
                    args.listen / f"{style}-{i}-{key}.wav", np.pad(x, (0, 6240)), 24000
                )
            row = {
                "style": style,
                "idx": i,
                "intent": s["expression"].get("intent"),
                "text": t,
                "spoken": v.front.stress(t),
                **score(judge, t, x),
                **descriptors(x),
                **timing,
            }
            buckets[key].append(row)
        print(
            style,
            i,
            [(rows[-1]["errors"], rows[-1]["errors_220"]) for rows in buckets.values()],
            flush=True,
        )
    for name, rows in buckets.items():
        out["summary"][name] = summarize(rows)
        for style in prompts:
            part = [x for x in rows if x["style"] == style]
            stats = summarize(part)
            for field in ("early_hz", "end_hz", "p95_hz", "above_365_pct"):
                stats["medians"][field] = round(
                    float(np.median([r[field] for r in part])), 2
                )
            out["by_style"].setdefault(style, {})[name] = stats
    out["paired"] = paired(buckets["previous"], buckets["questions"])
    return out


def extract(root):
    import torch

    from scripts.speech_shards import restore
    from shira.intonation import basis as comb
    from shira.intonation import hints

    torch.set_num_threads(1)
    table = comb("cpu")
    shards = json.loads((root / "cl15/report.json").read_text(encoding="utf8"))[
        "shards"
    ]
    for _, part, style, r in entries(root, shards):
        t = r["stress"]
        if "?" not in t or r["alignment"] < 0.66 or r["cer"] > 0.10:
            continue
        _, h, d = letters(t, r["dur"])
        mel = restore(r["mel"])
        if len(mel) % 2:
            mel = np.r_[mel, mel[-1:]]
        q = hints(
            (torch.from_numpy(mel[None]) + 2) * 0.5, torch.ones(1, len(mel), 1), table
        )[0].numpy()
        if ((q[:, 1] > 0.54) & (q[:, 2] > -0.5)).sum() < 7:
            continue
        plain = t.replace("+", "")
        for words, use, kind, geo in segments(plain, h, d, q):
            mask = (q[use, 1] > 0.52) & (q[use, 2] > -0.32)
            if mask.sum() < 7:
                continue
            yield canonical(words), part, style, kind, geo[mask], q[use[mask], :3]


def split(rows):
    held = {key for key, part, *_ in rows if part == "valid"}
    return [row for row in rows if row[1] == "valid" or row[0] not in held]


def fit(rows):
    rows = list(rows)
    accepted = split(rows)
    heads = []
    models = []
    for style in ("neutral", "curious"):
        sets = {}
        for part in ("train", "valid"):
            samples = [
                (k, kind, geo, q)
                for k, p, s, kind, geo, q in accepted
                if p == part and s == style
            ]
            X = np.concatenate([basis(kind, geo) for _, kind, geo, _ in samples])
            y = np.concatenate([q for *_, q in samples])
            sets[part] = (
                X,
                y[:, [0, 2]],
                y[:, 1].astype("d"),
                len(samples),
                len({k for k, *_ in samples}),
            )
        x, y, w, n, unique_train = sets["train"]
        v, target, weight, m, unique_valid = sets["valid"]
        beta = solve(x, y.astype("d"), w).round(5)

        def err(x, target=target, weight=weight):
            return (
                np.average(np.abs(target - x), axis=0, weights=weight).round(5).tolist()
            )

        heads.append(
            {
                "style": style,
                "train": n,
                "valid": m,
                "train_pairs": len(x),
                "valid_pairs": len(v),
                "unique_train": unique_train,
                "unique_valid": unique_valid,
                "constant_mae": err(np.median(y, 0)),
                "predicted_mae": err(v @ beta),
                "neutral_mae": err(v @ models[0]) if models else None,
            }
        )
        models.append(beta)
    W = np.array(models, dtype="f")
    return {
        "weights": W.astype("d").round(5).tolist(),
        "parameters": int(W.size),
        "max_abs_weight_error": float(np.max(np.abs(W - WEIGHTS))),
        "clauses_excluded": len(rows) - len(accepted),
        "heads": heads,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--report", type=Path)
    p.add_argument("--listen", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--fit", action="store_true")
    group.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    if args.fit:
        out = fit(extract(args.source))
    else:
        out = evaluate(args)
    out["manifest_sha256"] = digest(args.source / "cl15/report.json")
    default = "voice_questions.json"
    if args.fit:
        default = "voice_question_fit.json"
    elif args.confirm:
        default = "voice_question_confirm.json"
    dst = args.report or Path("reports") / default
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(
        json.dumps(
            out["heads" if args.fit else "summary"], indent=2, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
