"""Evaluate final glide-stop transitions and sibilants on unseen short phrases."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_links import paired, percentiles, save
from bench.voice_noise import Judge
from shira import mel_coda
from shira.language import clean
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

# Fixed before rendering. Interleave positions, speaking rates and styles.
DEVELOPMENT = (
    ("На карте есть ещё один безопасный путь.", "путь"),
    ("Подсвети нижнюю надпись.", "надпись"),
    ("Наконец удалось восстановить запись!", "запись"),
    ("Сверь адрес и укажи сетевой путь.", "путь"),
    ("Я могу прочитать красную надпись,", "надпись"),
    ("Оставлю только последнюю запись.", "запись"),
    ("Кажется, это слишком длинный путь.", "путь"),
    ("Вверху появилась неожиданная надпись!", "надпись"),
    ("Нажми эту кнопку и останови запись.", "запись"),
    ("Мы выбрали совсем другой путь!", "путь"),
    ("Под стрелкой я различаю светлую надпись.", "надпись"),
    ("Сначала прослушай мою запись,", "запись"),
    ("Рядом с мостом есть запасной путь.", "путь"),
    ("Слева от значка я убрала надпись.", "надпись"),
    ("Это старая голосовая запись.", "запись"),
    ("Дай мне секунду проверить полный путь.", "путь"),
    ("Увеличь рукописную надпись,", "надпись"),
    ("Получилось, я сохранила новую запись!", "запись"),
    ("Мимо дома идёт узкий обходной путь.", "путь"),
    ("Да, я уже заметила эту надпись.", "надпись"),
    ("Пожалуй, лучше запустить запись,", "запись"),
    ("Для этого файла нужен абсолютный путь.", "путь"),
    ("Помоги мне разобрать мелкую надпись.", "надпись"),
    ("Здесь стоит проверить дату и удалить запись.", "запись"),
)
TRANSFER = (
    ("Я вижу поблизости свободный путь.", "путь"),
    ("Удалось приблизить центральную надпись!", "надпись"),
    ("Перед звонком я включила запись.", "запись"),
    ("К морю есть прямой путь.", "путь"),
    ("Пожалуйста, найди жёлтую надпись.", "надпись"),
    ("Выдели мышкой верхнюю запись,", "запись"),
    ("Вот куда ведёт соседний путь!", "путь"),
    ("Посмотри на вторую надпись,", "надпись"),
    ("Я прослушала пробную запись.", "запись"),
    ("Покажи мне самый короткий путь.", "путь"),
    ("На упаковке я прочитала знакомую надпись.", "надпись"),
    ("Я отправлю тебе короткую запись.", "запись"),
    ("Лучше выберем более спокойный путь.", "путь"),
    ("Я вижу на стене странную надпись!", "надпись"),
    ("Пока оставим эту запись,", "запись"),
    ("Навигатор предложил новый путь.", "путь"),
    ("Поменяй цвет и передвинь надпись.", "надпись"),
    ("Нам пора остановить запись.", "запись"),
    ("Выдели мышкой исходный путь.", "путь"),
    ("Можно ещё раз взглянуть на эту надпись.", "надпись"),
    ("Ой, мы нашли пропавшую запись!", "запись"),
    ("На экране появился основной путь.", "путь"),
    ("Смотри, я нашла нужную надпись.", "надпись"),
    ("Верни на место последнюю запись.", "запись"),
)
STYLES = (
    "neutral",
    "focused",
    "joy",
    "playful",
    "calm",
    "serious",
    "curious",
    "annoyed",
)
TAGS = ("plain", "coda")


def samples(transfer=False):
    return [
        (
            STYLES[(i + 3 * transfer) % 8],
            s,
            k,
            (0.87, 1.0, 1.09, 1.16)[(i // 3 + i % 3) % 4]
            if transfer
            else (0.91, 1.0, 1.0, 1.13)[(i + i // 4) % 4],
        )
        for i, (s, k) in enumerate(TRANSFER if transfer else DEVELOPMENT)
    ]


def render(v, text, style, rate, active):
    params = {"style": style, "rate": rate, "continues": text.endswith(",")}
    mark = mel_coda.locate
    with patch.object(
        mel_coda, "locate", wraps=mark if active else lambda *a, **k: None
    ):
        start = time.process_time()
        stream = v.stream(text, **params)
        first = next(stream)
        startup = (time.process_time() - start) * 1000
        y = np.concatenate([first, *stream])
        cost = time.process_time() - start
    return y, {
        "duration": len(y) / 24,
        "cpu_first": startup,
        "cpu_rtf": cost * 24000 / len(y),
    }


def summarize(meta, groups, *, tags=TAGS, target="last_word_points"):
    out = {**meta}
    for tag, rows in groups.items():
        data = list(rows.values())
        out[tag] = {
            "sentences": len(data),
            **{
                k: int(sum(r[k] for r in data))
                for k in (
                    "words",
                    "errors",
                    "errors_220",
                    "clicks",
                    "break_count",
                    "frication_gaps",
                )
            },
            "clipped": sum(r["clipped_pct"] > 0 for r in data),
            "stem_misses": {
                s: sum(r["lost"] for r in data if r["word"] == s)
                for s in sorted({row["word"] for row in data})
            },
            **{
                k: percentiles(r[k] for r in data if r.get(k) is not None)
                for k in (
                    "timbre",
                    "within",
                    "hnr_db",
                    "duration",
                    "trailing_ms",
                    "cpu_first",
                    "cpu_rtf",
                )
            },
        }
    a, b = (groups[t] for t in tags)
    diff = np.array([(b[k]["lost"] - v["lost"]) / 2 for k, v in a.items()])
    rng = np.random.default_rng(64124)
    draw = 100 * rng.choice(diff, size=(10000, len(a))).mean(1)
    out["paired"] = {
        **paired(a, b),
        target: {
            "value": round(float(100 * diff.mean()), 4),
            "interval_95": np.percentile(draw, [2.5, 97.5]).round(4).tolist(),
        },
    }
    # Very short clips can lack enough active frames for CAM++.
    # Retain only pairs with the same metric measured on both sides.
    for key in ("timbre", "within"):
        values = np.array(
            [
                b[k][key] - v[key]
                for k, v in a.items()
                if b[k][key] is not None and v[key] is not None
            ]
        )
        if len(values):
            medians = np.median(rng.choice(values, size=(10000, len(values))), axis=1)
            out["paired"][key] = {
                "count": len(values),
                "value": round(float(np.median(values)), 5),
                "interval_95": np.percentile(medians, [2.5, 97.5]).round(5).tolist(),
            }
    return out


def main():
    import soundfile as sf

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--out", type=Path, default=Path("reports/voice_coda.json"))
    args = p.parse_args()
    v = DesktopVoice(args.base, threads=1)
    if v.identity != SOURCE or not v.clusters or not v.boundaries:
        raise ValueError("requires cl15 with all speech profiles")
    v.fast_cpu = False
    rows = samples(args.transfer)
    meta = {
        "panel": "transfer" if args.transfer else "development",
        "source": v.identity,
        "threads": 1,
        "block": 64,
        "asr": digest(args.asr / "tone.onnx"),
        "training_examples_checked": verified_count(
            [(style, text) for style, text, _, _ in rows],
            args.source,
            args.source / "cl15/report.json",
        ),
    }
    args.work.mkdir(parents=True, exist_ok=True)
    judge = Judge(args.asr)
    groups = {key: {} for key in TAGS}
    list(v.stream("Проверка звука."))
    for i, (style, text, word, rate) in enumerate(rows):
        hashes = set()
        for tag in TAGS if i % 2 else TAGS[::-1]:
            y, row = render(v, text, style, rate, tag == "coda")
            path = args.work / f"{i:02d}-{tag}.wav"
            sf.write(path, y, 24000, subtype="PCM_16")
            sha = digest(path)
            hashes.add(sha)
            row.update(score(judge, text, y.astype("f") / 32768))
            assert clean(text).split()[-1] == word
            row.update(
                text=text,
                style=style,
                rate=rate,
                word=word,
                lost=sum(row[k].split()[-1:] != [word] for k in ("hyp", "hyp_220")),
                sha256=sha,
            )
            groups[tag][str(i)] = row
            print(
                i, tag, word, row["lost"], row["errors"], row["errors_220"], flush=True
            )
        save(args.work / "raw.json", {"meta": meta, "groups": groups})
        if len(hashes) != 2:
            raise ValueError("expected a different terminal rendering")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, summarize(meta, groups))


if __name__ == "__main__":
    main()
