"""Post-vocoder transfer check for bench.voice_adapter_fit.

The default run compares both frozen candidates with the same fixed 64
texts and two ASR offsets. The parser used for training is absent here.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_challenge import Judge, score, verified_count
from bench.voice_clock import ROOT
from bench.voice_links import paired, save
from shira import mel_stream as ms
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

CASES = [
    ("garden", "neutral", "Во дворе растут два старых клёна."),
    ("road", "calm", "По дороге домой мы встретили соседа."),
    ("evening", "neutral", "Вечером на улице зажглись фонари."),
    ("sound", "curious", "Слышишь, как в соседней комнате смеются?"),
    ("switch", "focused", "Проверю, куда ведёт эта синяя кнопка."),
    ("rumble", "neutral", "Где-то рядом прогремел гром."),
    ("shore", "calm", "Ветер гнал волны к пустому берегу."),
    ("hearing", "serious", "Подожди, я не расслышала последнюю фразу."),
    ("mint", "playful", "Знаешь, чем тут пахнет? Кажется, мятой."),
    ("queue", "focused", "В очереди остались ещё три задачи."),
    ("west", "neutral", "К западу от города начинался лес."),
    ("marker", "focused", "Справа от курсора видны две точки."),
    ("book", "calm", "Она тихонько закрыла книгу и улыбнулась."),
    ("change", "serious", "Сумма за январь отличается на семь рублей."),
    ("feedback", "curious", "Хочешь попробовать сделать это по-другому?"),
    ("light", "joy", "Как здорово, что снова светит солнце!"),
    ("beach", "neutral", "На песке сохранились следы маленьких лап."),
    ("white", "focused", "Отмечу белую ячейку в конце строки."),
    ("same", "neutral", "Похоже, у них одно и то же название."),
    ("show", "playful", "А теперь покажи, что у тебя получилось!"),
    ("photo", "curious", "Ты помнишь, где мы сняли эту фотографию?"),
    ("trip", "neutral", "До станции оставалось ещё две остановки."),
    ("breeze", "calm", "Сквозь открытое окно дул прохладный ветер."),
    ("draft", "focused", "Вижу черновик с двумя вложениями."),
    ("lightning", "annoyed", "Опять погас экран! Придётся повторить."),
    ("word", "neutral", "Слово выделено жирным шрифтом."),
    ("caret", "focused", "Поставлю курсор между двумя буквами."),
    ("scan", "serious", "На этой странице ошибка в подписи."),
    ("title", "calm", "Можем придумать название вместе."),
    ("duet", "joy", "Смотри, наши ответы совпали!"),
    ("wet", "neutral", "Листья блестят после ночного дождя."),
    ("voice", "curious", "Чей голос ты слышал перед звонком?"),
    ("neighbour", "neutral", "Марина принесла корзину свежих яблок."),
    ("warning", "serious", "Тише, кажется, кто-то идёт по лестнице."),
    ("wrong", "calm", "Я ошиблась в одном числе. Сейчас исправлю."),
    ("entry", "focused", "Открою последнюю запись в журнале."),
    ("sink", "neutral", "За дверью слышался плеск воды."),
    ("slope", "playful", "Ой, да ты уже почти у вершины!"),
    ("dev", "neutral", "Второй вариант работает немного быстрее."),
    ("winter", "calm", "Лёгкий снег ложился на крыши домов."),
    ("holiday", "neutral", "На праздник испекли большой яблочный пирог."),
    ("copy", "focused", "Сохраню копию перед изменением данных."),
    ("missing", "curious", "Почему в середине списка пустая строчка?"),
    ("translate", "serious", "Я не уверена в точности перевода."),
    ("fine", "playful", "Ладно, на этот раз я тебя прощаю."),
    ("morning", "calm", "К утру небо над городом прояснилось."),
    ("spare", "neutral", "Запасной ключ лежал под ковриком."),
    ("angle", "focused", "В углу экрана появилась зелёная метка."),
    ("offer", "curious", "Как думаешь, нам хватит десяти минут?"),
    ("stairs", "neutral", "Четвёртый этаж оказался последним."),
    ("listen", "calm", "Если захочешь рассказать, я рядом."),
    ("edge", "focused", "Отступлю одну клетку от левого края."),
    ("plan", "neutral", "После короткой паузы мы начнём."),
    ("how", "curious", "А что именно мне нужно искать?"),
    ("year", "calm", "Под Новый год я получила открытку."),
    ("rate", "neutral", "Мы продолжаем без лишней спешки."),
    ("hello", "playful", "Привет, это снова Широ! Как прошла встреча?"),
    ("cat", "neutral", "Под скамейкой притаился чёрный котёнок."),
    ("child", "calm", "Случайно проснулся маленький ребёнок."),
    ("duck", "curious", "Какого цвета был последний утёнок?"),
    ("name", "neutral", "Если что, меня зовут Широ."),
    ("aunt", "calm", "Звонок от тёти я услышала во сне."),
    ("hot", "neutral", "Осторожнее, чашка ещё горячая."),
    ("stop", "focused", "Остановлю запись после следующего слова."),
]


def side(x):
    z = np.pad(x, ((1, 1), (0, 0)))
    return np.concatenate((z[:-2], x, z[2:]), 1)


def delta(w, ids, h, x, lens):
    def lin(x, key):
        z = x @ w[key + ".weight"].T + w[key + ".bias"]
        return z / (1 + np.exp(-np.clip(z, -40, 40)))

    t = w["embed.weight"][ids]
    d = np.asarray(lens, dtype="f")
    v = np.stack(
        (
            d / 10,
            np.log1p(d) - 2,
            np.exp(-d / 3),
            np.maximum(0.56 - d / 10, 0),
            np.maximum(d / 10 - 1.0, 0),
        ),
        1,
    )
    z = lin(np.concatenate((x[0], side(t), h, side(v)), 1), "input")
    for key in ("mid", "mix"):
        z = z + 0.73 * lin(side(z), key)
    return np.float32(0.44) * np.tanh(z @ w["output.weight"].T) * h[:, :1]


class Adapt:
    """Single-process instrumentation for a private, single-threaded bench."""

    def __init__(self, v, path, alpha=0.82):
        self.graph = v.synth.prior
        self.voice = v
        self.letters = ms.letters
        self.stretch = ms.stretch
        self.alpha = alpha
        with np.load(path, allow_pickle=False) as z:
            self.weights = dict(z)
        self.dt = 0.0

    def __enter__(self):
        self.voice.synth.prior = self
        ms.letters = self.spell
        ms.stretch = self.clock
        return self

    def __exit__(self, *_):
        self.voice.synth.prior = self.graph
        ms.letters = self.letters
        ms.stretch = self.stretch

    def spell(self, text):
        self.ids, self.hints = self.letters(text)
        return self.ids, self.hints

    def clock(self, spans):
        self.spans = spans
        return self.stretch(spans)

    def run(self, names, data):
        start = time.process_time()
        f = data["features"]
        revised = delta(self.weights, self.ids, self.hints, f, self.spans)
        data = {**data, "features": f + self.alpha * revised[None]}
        self.dt += time.process_time() - start
        return self.graph.run(names, data)


TAGS = ("base", "ctc9-1960", "care-990")


def summarize(raw, verified):
    results = {
        "source": SOURCE,
        "train_checked": verified,
        "strength": 0.82,
        "prompt_keys": [k for k, _, _ in CASES],
    }
    for name, rows in raw.items():
        keep = {}
        for k, style, t in CASES:
            r = rows[k]
            if (r["case"], r["style"], r["prompt"]) != (k, style, t):
                raise ValueError("changed prompt")
            keep[k] = r
        result = {
            key: sum(r[key] for r in keep.values())
            for key in (
                "words",
                "errors",
                "errors_220",
                "last_word_error_220",
                "clicks",
            )
        }
        for key in ("timbre", "within", "hnr_db", "span_st", "f0_hz", "overhead"):
            result[key] = round(
                float(
                    np.median([r[key] for r in keep.values() if r.get(key) is not None])
                ),
                5,
            )
        if name != "base":
            result["paired"] = paired(raw["base"], keep)
        results[name] = result
    return results


def run(args):
    verified = verified_count(
        [(key, t) for key, _, t in CASES], ROOT, ROOT / "cl15/report.json"
    )
    v = DesktopVoice(args.base, threads=1, links=False, numbers=False)
    if v.identity != SOURCE or not v.clusters:
        raise ValueError("cl15 with profiles required")
    v.fast_cpu = False
    judge = Judge()
    data = {name: {} for name in TAGS}
    files = {name: args.work / "speech" / (name + ".npz") for name in TAGS[1:]}
    list(v.stream("Пора продолжить."))

    def speak(text, style):
        return np.concatenate(list(v.stream(text, style=style))).astype("f") / 32768

    for k, style, t in CASES:
        for tag in TAGS:
            if tag == "base":
                x = speak(t, style)
                dt = 0.0
            else:
                with Adapt(v, files[tag]) as m:
                    x = speak(t, style)
                    dt = m.dt
            data[tag][k] = {
                "case": k,
                "style": style,
                "prompt": t,
                "overhead": 1000 * dt,
                **score(judge, t, x),
            }
            if args.pcm:
                folder = args.pcm / tag
                folder.mkdir(exist_ok=True, parents=True)
                sf.write(folder / (k + ".wav"), x, 24000)
        print(k, flush=True)
    summary = summarize(data, verified)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save(args.out, summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--work", type=Path, default=Path("runs/voice-reader"))
    p.add_argument("--pcm", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/voice_adapter.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
