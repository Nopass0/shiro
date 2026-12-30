"""Counterfactual timing, articulation and tone at a two-part cardinal.

Use the desktop synth. Only the rejected broad control replaces the timing
rule inside the benchmark process. All conditions see the same expanded
text, user state and seed. Paired ASR offsets are two views of one turn.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_continuity import fbank, levels, mono, pitch_track, runs
from bench.voice_links import paired, percentiles, save
from bench.voice_noise import Judge
from shira import mel_numbers
from shira import mel_stream as ms
from shira.affect import Affect
from shira.language import clean
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice

RATE = 24000
PATTERN = re.compile(
    r"\b(двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто)"
    r" (один|два|три|четыре|пять|шесть|семь|восемь|девять)\b"
)
STYLES = (
    "neutral",
    "focused",
    "calm",
    "joy",
    "playful",
    "serious",
    "annoyed",
    "curious",
)
# Short real tasks with unfamiliar text on either side of a spoken number.
TRANSFER = (
    "Пересчитала, теперь 51.",
    "Давай откроем файл номер 25.",
    "Следующий адрес в списке, дом 81.",
    "Погляди, здесь написано 75!",
    "Счёт на табло 65.",
    "Подожди, у меня совсем другое число, 31.",
    "Можешь проверить ещё раз, у меня 45.",
    "Помню, мы с тобой договорились на 21.",
    "Наш маршрут, автобус номер 91.",
    "Посмотрела в справочнике, там 95.",
    "Сейчас на экране 61.",
    "Я тоже так думаю, 55.",
    "Значит, правильный вариант 35.",
    "Так, здесь придётся заменить 71.",
    "Давай возьмём для проверки 85.",
    "Сверила с таблицей, 41.",
    "Открываю документ 31.",
    "У меня ровно 51.",
    "Можно вписать сюда 65.",
    "Сравниваю с первым листом, не хватает 85.",
    "Записываю результат, 71.",
    "Кажется, им нужен код 95.",
    "Твоя любимая страница, 55.",
    "Сейчас у нас 21.",
    "Хорошо, тогда ставлю 41.",
    "Попробую поставить 35.",
    "Наконец все собрались, нас 25!",
    "Вижу прямоугольник с номером 61.",
    "Ближайшая отметка 91.",
    "Сохранила закладку на странице номер 45.",
    "Осталось набрать 81.",
    "В правом нижнем углу 75.",
)
# Single numbers recur for different styles. Keep them out of the number
# transfer panel. No implication of lexical independence for repeated digits.
ISOLATED = ("51.", "55.", "51!", "55!")


def context():
    state = Affect(Path("models"), clock=lambda: 0.0)
    a = state.ingest("расскажи мне забавную историю про двух котят и клубок", now=4.1)
    b = state.ingest(interrupted=True, now=10.6)
    c = state.ingest("сколько будет тридцать семь плюс восемнадцать", now=12.2)
    return [{k: row[k] for k in ("style", "expression", "rate")} for row in (a, b, c)]


def prompts(group):
    if group == "grid":
        a, b, c = context()
        return {
            str(i): (f"Получается {i}.", (a, b, c, c, b, c)[i % 6])
            for i in range(21, 100)
            if i % 10
        }
    if group == "styles":
        return {
            str(i): ("Получается 55.", options)
            for i, options in enumerate([{"style": s} for s in STYLES] + context())
        }
    if group == "transfer":
        return {
            f"{i:02}": (text, {"style": STYLES[(i * 5 + i // 8) % 8]})
            for i, text in enumerate(TRANSFER)
        }
    if group == "isolated":
        return {
            f"{i:02}": (text, {"style": style})
            for i, (text, style) in enumerate((t, s) for t in ISOLATED for s in STYLES)
        }
    raise ValueError("unknown panel")


def broad(t, s, r):
    """The first experiment shortened all final digits, including /s/ and /tɕ/."""
    plain = t.replace("+", "")
    y = original(t, s, r)
    scale = r / 1.09
    for m in PATTERN.finditer(plain):
        if y is s:
            y = s.copy()
        a, b = m.start(), m.end(1)
        z, e = m[1], m[2][0]

        def cap(i, val, y=y):
            y[i] = min(y[i], round(val * scale))

        if z.endswith("десят"):
            cap(b - 4, 8)
            cap(b - 3, 10)
            cap(b - 2, 10)
            cap(b - 1, 5)
        elif z.endswith("дцать"):
            cap(b - 3, 9)
            cap(b - 2, 6)
            cap(b - 1, 3)
        elif z.endswith("сто"):
            cap(b - 1, 7)
            cap(b - 2, 6)
        elif z.endswith("ок"):
            cap(b - 2, 8)
            cap(b - 1, 5)
        cap(b, 1 if e in "птч" else 2)
        cap(b + 1, 6 if e in "пт" else 8 if e in "дч" else 11)
        if a and plain[a - 1] == " ":
            cap(a - 1, 5)
        if plain[:a] == "получается ":
            cap(5, 13)
    return y


original = ms.initial_fricative


def audio_stats(x, plain, spans):
    """Locate the pause near the actual boundary, using the predicted clock."""
    hit = PATTERN.search(plain)
    if len(spans) != len(plain):
        raise ValueError("misaligned number")
    if hit is None:
        if re.search(r"\bкод (?:\w+ ){1,6}\w+[.!]?$", plain):
            # An identifier is read as separate digits by the front end.
            # Keep it in held-out ASR, omit non-existent tens from gap stats.
            return {
                "gap": None,
                "duration": round(len(x) / 24, 2),
                "pitch": None,
                "pitch_delta": None,
                "level_delta": None,
            }
        raise ValueError("expected one aligned compound")
    y = mono(x, RATE)
    level, threshold = levels(y)
    track = pitch_track(y, threshold)
    # Keep acoustic islands of at least 30 ms. Count brief closures too, to
    # avoid deciding from a threshold alone that a phoneme is a dropout.
    speech = [(a, b) for a, b in runs(level > max(level) - 30) if b - a >= 3]
    lo, mid, hi = [
        int(sum(spans[:i])) * 256 / 240 for i in (hit.start(), hit.end(1), hit.end())
    ]
    pauses = [
        10 * (c - b)
        for (_, b), (c, _) in itertools.pairwise(speech)
        if abs((b + c) / 2 - mid) < 18.5
    ]
    voiced = np.flatnonzero((track >= 120) & (track < 450)) + 2

    def voiced_stats(a, b):
        idx = voiced[(voiced >= a) & (voiced < b)]
        if len(idx) < 4:
            return None
        return np.median(track[idx - 2]), np.median(level[idx])

    head = voiced_stats(max(0, lo - 113), lo)
    phrase = voiced_stats(lo, hi)
    note = volume = None
    if head and phrase:
        note = 12 * np.log2(float(phrase[0]) / head[0])
        volume = float(phrase[1] - head[1])
    return {
        "gap": int(max([0, *pauses])),
        "duration": round(len(x) / 24, 2),
        "pitch": float(phrase[0]) if phrase else None,
        "pitch_delta": note,
        "level_delta": volume,
    }


def generate(voice, tag, text, options):
    voice.numbers = tag == "selected"
    capture = {}
    stretch, letters = ms.stretch, ms.letters

    def observe(d):
        capture["spans"] = d.tolist()
        return stretch(d)

    def read(t):
        capture["plain"] = t.replace("+", "")
        return letters(t)

    method = broad if tag == "broad" else original
    with (
        patch.object(ms, "stretch", observe),
        patch.object(ms, "letters", read),
        patch.object(ms, "initial_fricative", method),
    ):
        start = process_time()
        chunks = voice.stream(text, **options)
        first = next(chunks)
        before = process_time() - start
        pcm = np.concatenate([first, *chunks])
        cost = process_time() - start
    capture.update(cpu_first=before * 1000, cpu_rtf=cost * RATE / len(pcm))
    return pcm, capture


def render(base, root, group, work, *, cases=None):
    voice = DesktopVoice(base, threads=1)
    if voice.identity != SOURCE or not voice.clusters:
        raise ValueError("install cl15 and matching profiles")
    voice.fast_cpu = False
    list(voice.stream("Начинаем."))
    data = prompts(group) if cases is None else cases
    targets = {
        k: clean(voice.front.stress(s).replace("+", "")) for k, (s, _) in data.items()
    }
    checked = None
    if group in ("grid", "transfer") or cases is not None:
        checked = verified_count(
            [("", t) for t in targets.values()], root, root / "cl15/report.json"
        )
    tags = ("base", "selected", "broad") if group == "grid" else ("base", "selected")
    results = {tag: {} for tag in tags}
    for tag in tags:
        (work / tag).mkdir(parents=True, exist_ok=True)
    for i, (key, (text, opts)) in enumerate(data.items()):
        for tag in tags[:: (-1 if i % 2 else 1)]:
            pcm, info = generate(voice, tag, text, opts)
            if clean(info["plain"]) != targets[key]:
                raise ValueError("changed spoken text")
            path = work / tag / f"{key}.wav"
            sf.write(path, pcm, RATE, subtype="PCM_16")
            results[tag][key] = dict(
                text=text, options=opts, correct=targets[key], hash=digest(path), **info
            )
        print(group, key, flush=True)
    save(
        work / "raw.json",
        {"source": voice.identity, "train_checked": checked, "results": results},
    )


def assess(group, work, judge, *, cases=None):
    raw = json.loads((work / "raw.json").read_text(encoding="utf-8"))
    data = prompts(group) if cases is None else cases
    if raw["source"] != SOURCE or any(
        set(data) != set(rows) for rows in raw["results"].values()
    ):
        raise ValueError("invalid source or prompt count")
    for key, (text, opts) in data.items():
        cache = {}
        for tag, rows in raw["results"].items():
            v = rows[key]
            path = work / tag / f"{key}.wav"
            if v["hash"] != digest(path) or (v["text"], v["options"]) != (text, opts):
                raise ValueError("prompt or audio changed")
            x, s = sf.read(path, dtype="float32")
            if x.ndim != 1 or s != RATE:
                raise ValueError("need mono 24 kHz")
            if v["hash"] not in cache:
                cache[v["hash"]] = score(judge, v["correct"], x)
            v.update(cache[v["hash"]])
            v.update(audio_stats(x, v["plain"], v["spans"]))
            last = v["correct"].split()[-2:]
            v["miss"] = sum(v[name].split()[-2:] != last for name in ("hyp", "hyp_220"))
        print(
            group,
            key,
            [(g[key]["gap"], g[key]["miss"]) for g in raw["results"].values()],
            flush=True,
        )
        save(work / "scored.json", raw)
    return raw


def summarize(group):
    rows = list(group.values())
    fields = (
        "pitch",
        "pitch_delta",
        "level_delta",
        "gap",
        "duration",
        "cpu_first",
        "cpu_rtf",
        "hnr_db",
        "timbre",
    )
    result = {
        k: sum(v[k] for v in rows)
        for k in ("words", "errors", "errors_220", "miss", "clicks")
    }
    result["count"] = len(rows)
    result["measured"] = sum(v["gap"] is not None for v in rows)
    result["gap_180ms"] = sum(v["gap"] >= 180 for v in rows if v["gap"] is not None)
    result["clipped"] = sum(v["clipped_pct"] > 0 for v in rows)
    result["metrics"] = {
        k: percentiles(v[k] for v in rows if v[k] is not None) for k in fields
    }
    return result


def report(raw, group):
    data = raw["results"]
    a, b = data["base"], data["selected"]
    if a.keys() != b.keys():
        raise ValueError("unpaired results")
    changed = [k for k in a if a[k]["hash"] != b[k]["hash"]]
    result = {
        "train_checked": raw["train_checked"],
        "changed": len(changed),
        "paired": paired(a, b),
        "summary": {t: summarize(rows) for t, rows in data.items()},
        "both_timbre": sum(
            a[k]["timbre"] is not None and b[k]["timbre"] is not None for k in a
        ),
    }
    if group == "grid":
        if sorted(changed) != sorted(k for k in a if k[-1] in "15"):
            raise ValueError("unexpected changes in protected units")
        result["selected_digits"] = {
            str(unit): {
                t: summarize({k: v for k, v in rows.items() if int(k) % 10 == unit})
                for t, rows in data.items()
            }
            for unit in (1, 5, 7)
        }
        result["spot_55"] = {
            t: {
                k: rows["55"][k]
                for k in (
                    "gap",
                    "duration",
                    "pitch",
                    "pitch_delta",
                    "level_delta",
                    "miss",
                )
            }
            for t, rows in data.items()
        }
    if group == "styles":
        # Exact settings of the simulated interrupted reply. The grid uses a
        # range of settings, including the state *during* the interruption.
        result["after_interruption"] = {
            t: {
                k: rows["10"][k]
                for k in (
                    "gap",
                    "duration",
                    "pitch",
                    "pitch_delta",
                    "level_delta",
                    "timbre",
                    "miss",
                )
            }
            for t, rows in data.items()
        }
    return result


GROUPS = ("grid", "styles", "isolated", "transfer")


def continuity(base, work, camp):
    """Frozen, locally generated first turn. Compare full and active frames."""
    voice = DesktopVoice(base, threads=1, numbers=False)
    voice.fast_cpu = False
    text = "У нас в доме два котенка, и один из них очень любит играть с клубочком."
    pcm = np.concatenate(list(voice.stream(text, **context()[0])))

    def embed(x):
        y = mono(x, RATE)
        level, cut = levels(y)
        m = fbank(y)
        active = m[level[1 : len(m) + 1] > cut]
        return np.stack([camp.embed(m), camp.embed(active)])

    prompt = embed(pcm.astype("f") / 32768)
    panels = {}
    for group in ("styles", "transfer"):
        folder = work / group
        raw = json.loads((folder / "raw.json").read_text(encoding="utf-8"))["results"]
        keys = [
            k for k, v in raw["base"].items() if v["hash"] != raw["selected"][k]["hash"]
        ]
        rows = {}
        for tag in ("base", "selected"):
            values = []
            for k in keys:
                path = folder / tag / f"{k}.wav"
                if digest(path) != raw[tag][k]["hash"]:
                    raise ValueError("changed audio for timbre check")
                x, s = sf.read(path, dtype="float32")
                if s != RATE:
                    raise ValueError("expected mono 24 kHz")
                values.append(np.sum(embed(x) * prompt, axis=1))
            rows[tag] = np.stack(values).astype(np.float64)
        panels[group] = {
            "count": len(keys),
            "median": {
                k: np.median(v, axis=0).round(5).tolist() for k, v in rows.items()
            },
            "paired_median": np.median(rows["selected"] - rows["base"], 0)
            .round(5)
            .tolist(),
        }
        if group == "styles":
            panels[group]["after_interruption"] = {
                k: v[keys.index("10")].round(5).tolist() for k, v in rows.items()
            }
    return {"reference": text, "metrics": ["full", "active"], **panels}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_numbers.json"))
    args = p.parse_args()
    # Reproduce the first experiment on 1 and 5 independently from the
    # later open-syllable experiment in bench.voice_units.
    with patch.object(mel_numbers, "vowels", return_value=None):
        for g in GROUPS:
            render(args.base, args.source, g, args.work / g)
    judge = Judge()
    summary = {"source": SOURCE, "threads": 1, "block": 64}
    for g in GROUPS:
        summary[g] = report(assess(g, args.work / g, judge), g)
    summary["first_turn_cosines"] = continuity(args.base, args.work, judge.camp)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, summary)


if __name__ == "__main__":
    main()
