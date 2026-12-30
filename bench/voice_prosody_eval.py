"""Audit a paired contour fit using out-of-corpus prompted Russian.

Only the unmodified speaker and source clock are shared between profiles. The
targeted audit perturbs the acoustic context after clock, pause and breathing
decisions, with identical first and second ASR windows for every treatment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io.wavfile import write

from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_flow_probe import voice
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_prosody import VERSION, Prosody
from bench.voice_turn_live import render
from shira import mel_stream as ms
from shira.mel_emphasis import SOURCE

MODES = {"A": (0.0, 0.0), "B": (1.0, 1.0), "C": (0.76, 0.84)}
ROWS = [
    ("garden", "playful", "Ух ты! На нашем кактусе вдруг распустился розовый цветок!"),
    (
        "coats",
        "neutral",
        "Я убрала шарфы в верхний ящик, а перчатки оставила на полке.",
    ),
    ("stove", "joy", "Ура, первая партия готова! Иди сюда, попробуй горячую булочку."),
    ("silk", "calm", "Закрой на минутку глаза. Чувствуешь, какой мягкий у пледа край?"),
    ("lake", "neutral", "Слушай, а откуда ты узнал про эту маленькую бухту?"),
    ("tip", "focused", "Отодвинь кружку от края стола. Ещё немного, и она упадёт."),
    (
        "oven",
        "joy",
        "Ой, я чуть не забыла про яблочный пирог! Скорее выключай духовку!",
    ),
    (
        "candy",
        "playful",
        "Нет, последнюю конфету я точно не брала. Хочешь проверить карманы?",
    ),
    ("ice", "calm", "Если двор покрыт льдом, давай пока прогуляемся вдоль набережной."),
    ("list", "neutral", "Сейчас в списке остались молоко, свежие груши и пачка риса."),
    (
        "snow",
        "surprised",
        "Ничего себе, сколько снега за ночь выпало! Как же мы отсюда выберемся?",
    ),
    ("pad", "neutral", "В среду надо будет заехать в мастерскую и забрать планшет."),
    (
        "box",
        "calm",
        "Проверь сначала коробочку с нитками. Я вчера видела там ещё две пуговицы.",
    ),
    (
        "walk",
        "playful",
        "Помнишь, как мы за грибами ходили? Вернулись с целой корзиной малины!",
    ),
    (
        "cold",
        "focused",
        "Слева открой настройки, прокрути чуть ниже и выбери размер букв.",
    ),
    ("meow", "playful", "Ты только глянь, кто опять спит на моей клавиатуре!"),
    ("tea", "joy", "Смотри, здесь и вишнёвое варенье есть! Давай заварим крепкий чай?"),
    (
        "yoga",
        "calm",
        "Устройся поудобнее и спокойно вдохни. Вот так, у тебя получается.",
    ),
    ("movie", "neutral", "Я бы посмотрела про путешествия, но ты ведь хотел комедию?"),
    ("blink", "focused", "Сохрани копию, пока в окне не пропала синяя кнопка."),
    (
        "food",
        "neutral",
        "В кастрюле осталась гречка с овощами. Подогреть тебе немного?",
    ),
    (
        "alarm",
        "serious",
        "Стоп! По лестнице сейчас лучше не спускаться, там работает бригада.",
    ),
    ("glove", "surprised", "Погоди, так это ты нашёл мою вторую варежку?"),
    ("paint", "joy", "Потрясающе! Даже узор на стекле получился с первого раза!"),
    (
        "chess",
        "neutral",
        "Если мы сейчас отдадим ладью, белый король останется без защиты.",
    ),
    (
        "essay",
        "calm",
        "Попробуй прочесть последние две строчки медленнее и дай себе время выдохнуть.",
    ),
    (
        "trip",
        "focused",
        "После моста держись правее, потом поверни в узкую улочку за аптекой.",
    ),
    (
        "chair",
        "neutral",
        "За большим креслом я отыскала пропавший от телевизора пульт.",
    ),
    ("tool", "focused", "Открой таблицу, выдели заголовки и закрепи верхнюю строку."),
    (
        "boots",
        "joy",
        "Наконец сняла эти тяжёлые ботинки! Теперь можно весь вечер ходить босиком.",
    ),
    (
        "eyes",
        "playful",
        "Ага, глаза у тебя закрыты, но я всё равно вижу, как ты улыбаешься!",
    ),
    ("beach", "calm", "Мне иногда хочется просто посидеть у моря и послушать волны."),
    ("van", "neutral", "Завтра днём обещают привезти новую мебель для прихожей."),
    (
        "delivery",
        "focused",
        "На всякий случай проверь номер квартиры в адресе доставки.",
    ),
    ("oops", "annoyed", "Снова перенос? Я уже третий раз меняю планы на выходные!"),
    (
        "dance",
        "playful",
        "А можно я выберу музыку? Обещаю, танцевать тебя никто не заставит.",
    ),
    (
        "letter",
        "neutral",
        "Вчера пришло письмо от издательства, которое мы обсуждали за обедом.",
    ),
    ("fly", "joy", "Слышишь? Это папин самолёт пролетает прямо над нашим домом!"),
    ("train", "calm", "До отправления ещё целый час. Хочешь, я пока побуду с тобой?"),
    ("mouse", "playful", "Хорошо, по рукам! Я ищу мышку, а ты разбираешь провода."),
    ("quiet", "calm", "Тише, она уже уснула. Давай поговорим об этом на кухне."),
    (
        "triples",
        "neutral",
        "Ключи в рюкзаке, билеты у тебя, зарядку я положила рядом с очками.",
    ),
    ("news", "joy", "А у меня для тебя чудесная новость. Мы всё-таки едем в горы!"),
    (
        "bridge",
        "focused",
        "Теперь поставь три блока вдоль стены и спрыгни на выступ слева.",
    ),
    (
        "done",
        "playful",
        "Ну как, готов признать, что я всё-таки обогнала тебя на финише?",
    ),
    ("dream", "calm", "Когда проснёшься, расскажешь мне, чем закончилась эта история?"),
    (
        "wonder",
        "surprised",
        "А разве мы собирались встречаться у вокзала? Я уже жду на площади.",
    ),
    (
        "relief",
        "neutral",
        "Фух, теперь все фотографии на месте. Осталось подписать альбом.",
    ),
]


@contextmanager
def revised(v, profile, mix, colour):
    """Isolate the acoustics while preserving the original delivery decisions."""
    condition = v.synth._condition
    letters = ms.letters
    stretch = ms.stretch
    inputs = {}

    def labels(text, *args):
        out = letters(text, *args)
        inputs.update(text=text.replace("+", ""), hints=out[1])
        return out

    def clock(d):
        inputs["spans"] = d.copy()
        return stretch(d)

    def modify(text, style, stop):
        inputs.clear()
        original = condition(text, style, stop)
        if original is None or stop() or not inputs:
            return original
        n, c, p, *rest = original
        c, p = profile.adjust(
            v.dialogue,
            style,
            inputs["text"],
            inputs["hints"],
            inputs["spans"],
            c,
            p,
            mix=mix,
            colour=colour,
        )
        return n, c, p, *rest

    with (
        patch.object(v.synth, "_condition", modify),
        patch.object(ms, "letters", labels),
        patch.object(ms, "stretch", clock),
    ):
        yield


def means(rows):
    metrics = [
        "f0_hz",
        "span_st",
        "hnr_db",
        "hnr_p10_db",
        "timbre",
        "within",
        "interharmonic_db",
        "weak_core_pct",
        "sibilant_hf_p90_db",
        "longest_pause_ms",
        "peak_dbfs",
        "p90_dbfs",
        "trailing_ms",
    ]
    scores = {}
    for k in metrics:
        values = [r[k] for r in rows if r[k] is not None]
        scores[k] = round(float(np.mean(values)), 5) if values else None
    errors = sum(r["errors"] for r in rows)
    shifted = sum(r["errors_220"] for r in rows)
    words = sum(r["words"] for r in rows)
    return {
        "cases": len(rows),
        "words": words,
        "errors": [errors, shifted],
        "wer_pc": round(50 * (errors + shifted) / words, 4),
        "last_220": sum(r["last_word_error_220"] for r in rows),
        "clicks": sum(r["clicks"] for r in rows),
        "clipped": sum(r["clipped_pct"] > 0 for r in rows),
        "means": scores,
    }


def deltas(ref, trial):
    """Bootstrap complete utterances including both shifts in the same cluster."""
    if len(ref) != len(trial) or not ref:
        raise ValueError("matched utterances required")
    if any(
        a["key"] != b["key"] or a["words"] != b["words"]
        for a, b in zip(ref, trial, strict=True)
    ):
        raise ValueError("mismatched prompts")
    rng = np.random.default_rng(563717)
    idx = rng.integers(0, len(ref), size=(5000, len(ref)))
    words = np.asarray([r["words"] for r in ref])
    metrics = {}
    for field in (
        "wer_pc",
        "f0_hz",
        "span_st",
        "hnr_db",
        "timbre",
        "within",
        "weak_core_pct",
        "longest_pause_ms",
    ):
        if field == "wer_pc":
            err = np.asarray(
                [
                    [r["errors"] + r["errors_220"] for r in subset]
                    for subset in (ref, trial)
                ]
            )
            diff = 50 * (err[1] - err[0])
            values = diff[idx].sum(1) / words[idx].sum(1)
            delta = diff.sum() / words.sum()
        else:
            both = np.asarray(
                [[r[field] for r in subset] for subset in (ref, trial)], float
            )
            diff = both[1] - both[0]
            ok = np.isfinite(diff)
            if not ok.any():
                continue
            values = rng.choice(diff[ok], (5000, ok.sum())).mean(1)
            delta = diff[ok].mean()
        metrics[field] = {
            "pairs": int(np.isfinite(diff).sum()),
            "delta": round(float(delta), 5),
            "ci95": np.percentile(values, [2.5, 97.5]).round(5).tolist(),
        }
    return metrics


def summary(records, profile, verified):
    expected = {(k, s, tag) for k, s, _ in ROWS for tag in MODES}
    seen = {(r["key"], r["s"], r["tag"]) for r in records}
    if seen != expected or len(seen) != len(records):
        raise ValueError("incomplete or duplicated audit")
    subset = {
        tag: sorted((r for r in records if r["tag"] == tag), key=lambda r: r["key"])
        for tag in MODES
    }
    prompt_tag = hashlib.sha256(
        json.dumps(ROWS, ensure_ascii=False).encode()
    ).hexdigest()
    return {
        "version": VERSION,
        "source": SOURCE,
        "profile": digest(profile),
        "prompts_sha256": prompt_tag,
        "checked_training_rows": verified,
        "controls": MODES,
        "arms": {tag: means(rows) for tag, rows in subset.items()},
        "paired": {
            tag: deltas(subset["A"], rows) for tag, rows in subset.items() if tag != "A"
        },
        "stability": {
            tag: hashlib.sha256("".join(r["hash"] for r in rows).encode()).hexdigest()
            for tag, rows in subset.items()
        },
    }


def run(args):
    prompts = [(s, t) for _, s, t in ROWS]
    n = verified_count(prompts, args.source, args.source / "cl15/report.json")
    v = voice(args.base)
    profile = Prosody.load(args.profile, v.identity)
    if not profile:
        raise ValueError("missing paired contour profile")
    judge = Judge(args.base)
    records = []
    args.work.mkdir(parents=True, exist_ok=True)
    for i, (key, style, text) in enumerate(ROWS):
        for tag, (mix, colour) in MODES.items():
            ctx = revised(v, profile, mix, colour) if tag != "A" else nullcontext()
            with ctx:
                y, info = render(v, (key, style, text, 1.0, {}))
            if i < args.listen:
                write(args.work / f"{key}-{tag}.wav", 24000, y.astype("<i2"))
            metrics = score(judge, text, y.astype("f") / 32768)
            records.append({"key": key, "s": style, "tag": tag, **info, **metrics})
        print(i + 1, key, flush=True)
    save(args.work / "details.json", records)
    return summary(records, args.profile, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--listen", type=int, default=0)
    args = parser.parse_args()
    result = run(args)
    save(args.work / "audit.json", result)
    for tag, summary_row in result["arms"].items():
        print(tag, summary_row)


if __name__ == "__main__":
    main()
