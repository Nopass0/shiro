"""Paired local test of verified partial replies, seams and barge-in.

The A/B test makes the same independent streaming calls in the same order,
except that A discards the packet hints. It starts the next packet as soon as
the previous one completes. There is no dialogue model, network or audio
device in this measurement. A separate probe uses the actual Audio queue.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import queue
import time
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from shira.mel_packet import Ending, terminal
from shira.mel_sampler import DesktopVoice
from shira.speakable import boundary

RATE = 24000
TAGS = ("independent", "packet")
CASES = {
    "river": (
        "curious",
        "А мы точно движемся в верном направлении, если река теперь осталась справа?",
    ),
    "ink": (
        "calm",
        "Я ненадолго увеличу эту надпись, чтобы тебе было удобнее читать.",
    ),
    "overlap": (
        "focused",
        "Обрати внимание на левый угол, где пока пусто, а затем передвинь туда светлый квадрат.",
    ),
    "game": (
        "playful",
        "У нас осталось совсем немного времени, зато теперь мы знаем короткий путь!",
    ),
    "talon": (
        "serious",
        "В отделении ещё нет свободных мест, поэтому сначала позвоним в регистратуру.",
    ),
    "shore": (
        "curious",
        "Как думаешь, мы успеем до заката, хотя путь вдоль берега заметно длиннее?",
    ),
    "letters": (
        "focused",
        "Я проверила все утренние письма, но ни в одном из них нет вложения.",
    ),
    "tiles": (
        "joy",
        "Почти все части рисунка уже на месте, а рыжий хвост оказался за деревом!",
    ),
    "folder": (
        "annoyed",
        "Ты опять закрыл окно с заказом, хотя я ещё не успела сохранить адрес.",
    ),
    "camera": (
        "neutral",
        "Поверни камеру немного левее, пока в кадре не появится вся рамка монитора.",
    ),
    "prelude": (
        "calm",
        "Я остановлю чтение сразу же, когда ты начнёшь говорить.",
    ),
    "reason": (
        "curious",
        "Почему ты выбрал этот ход, ведь можно было спокойно спасти ладью?",
    ),
    "bell": (
        "serious",
        "Я попробую сделать звук потише, иначе ты не услышишь дверной звонок.",
    ),
    "insist": (
        "annoyed",
        "Я уже дважды проверила расчёты, потому что первая сумма показалась мне странной.",
    ),
    "rain": (
        "playful",
        "Мы ещё успеем заскочить за хлебом, если дождь наконец перестанет лить.",
    ),
    "station": (
        "focused",
        "Выдели строки с номером станции, затем проверь время отправления поезда.",
    ),
    "phone": (
        "calm",
        "Сначала дождёмся ответа банка; потом можно зайти в магазин, если останется время.",
    ),
    "save": (
        "neutral",
        "Сначала сохраним отдельную копию; затем я выделю отличия на экране.",
    ),
    "cave": (
        "joy",
        "Мы нашли второй вход в пещеру! Теперь осталось найти выход.",
    ),
    "sky": (
        "curious",
        "Ты заметил две звезды над озером? Вчера там светилась только одна.",
    ),
    "face": (
        "serious",
        "Сейчас я вижу только твою руку. Передвинь лист поближе.",
    ),
    "address": (
        "calm",
        "Ты можешь продиктовать адрес. Я повторю его вслух.",
    ),
    "screen": (
        "neutral",
        "Нужно открыть список устройств, чтобы настроить громкость. Я покажу, где он находится.",
    ),
    "first": (
        "focused",
        "Я оставлю первый столбец на месте, а в соседнем выделю повторы. Проверим результат?",
    ),
}


TRANSFER = {
    "button": (
        "focused",
        "Я обведу нужную кнопку синим, чтобы ты сразу нашёл её на экране.",
    ),
    "level": (
        "playful",
        "Мы чуть не упустили золотой ключ, зато теперь можно открыть тайную дверь!",
    ),
    "interrupted": (
        "calm",
        "Я тут же перестану говорить, когда услышу твой голос.",
    ),
    "schedule": (
        "curious",
        "А ты успеешь добраться к началу, если автобус придёт на полчаса позже?",
    ),
    "book": (
        "neutral",
        "Я записала номер последней страницы, а ты пока можешь выбрать другую книгу.",
    ),
    "tactics": (
        "serious",
        "Не торопись забирать эту пешку, иначе белый конь нападёт на ферзя.",
    ),
    "playlist": (
        "annoyed",
        "Меня снова перебило объявление, хотя ты убавил громкость.",
    ),
    "view": (
        "joy",
        "Я нашла кусочек голубого неба, который идеально подходит к этой башне!",
    ),
    "delivery": (
        "focused",
        "Сравню время доставки в обоих письмах, затем покажу тебе разницу.",
    ),
    "road": (
        "curious",
        "Как ты нашёл это старое дерево, ведь я даже не отметила его на карте?",
    ),
    "headset": (
        "serious",
        "Я оставлю микрофон выключенным, пока ты не попросишь включить его снова.",
    ),
    "signal": (
        "calm",
        "Кажется, в коридоре что-то звякнуло, но я не уверена, что это было.",
    ),
    "island": (
        "playful",
        "Не знаю, как мы здесь оказались, зато посмотри на этих пингвинов!",
    ),
    "train": (
        "neutral",
        "Поезд уходит с соседней платформы, поэтому лучше перейти по мосту.",
    ),
    "price": (
        "annoyed",
        "Я уже в третий раз меняю сумму, потому что в таблице опять пропала запятая.",
    ),
    "glasses": (
        "joy",
        "Ну вот, очки лежали у тебя на столе, а мы искали их по всему дому!",
    ),
    "meter": (
        "focused",
        "Проверь, видно ли нижний край монитора, прежде чем двигать камеру, иначе я потеряю курсор.",
    ),
    "reserve": (
        "neutral",
        "Я успела сохранить оба варианта; затем мы сможем проверить разницу.",
    ),
    "stop": (
        "calm",
        "Я запомню, на чём мы остановились. Вернёмся к этому завтра.",
    ),
    "why": (
        "curious",
        "Видишь короткую стрелку? Почему она указывает на пустую клетку?",
    ),
    "careful": (
        "serious",
        "Здесь есть личные данные. Я закрою их перед показом.",
    ),
    "flag": (
        "joy",
        "Вот и последний флажок! Нам всё-таки удалось пройти эту трассу.",
    ),
    "resume": (
        "focused",
        "Я верну исходный размер окна, чтобы проверить остальные строки. Скажи, если мешаю.",
    ),
    "reading": (
        "calm",
        "Сейчас прочитаю начало письма, а ты в любой момент можешь меня остановить. Начнём?",
    ),
}


def fragments(text):
    parts = []
    while offset := boundary(text, initial=not parts):
        parts.append(text[:offset])
        text = text[offset:]
    if text.strip():
        parts.append(text)
    return parts


def probe(voice, base, *, samples=None):
    """Cancel at the first PCM callback with another fragment already queued."""
    from shira.audio_worker import Audio

    first, second = fragments(CASES["ink"][1])
    fresh = "Чтобы успеть к поезду, лучше выйти сейчас."
    events = queue.Queue()
    token = 0
    times = []
    pending = False
    started = 0.0
    clock = time.perf_counter
    cpu = time.process_time
    cold_cpu = 0.0

    def say(key, text, last=True):
        audio.request({"cmd": "speak", "token": key, "text": text, "last": last})

    def emit(e):
        nonlocal started, pending, cold_cpu
        events.put(e)
        if e["event"] == "pcm" and pending:
            pending = False
            say(token, second)
            started = clock()
            cold_cpu = cpu()
            # Reuse the token in half the trials. Only generation changes.
            audio.request({"cmd": "cancel", "token": replacement})
            say(replacement, fresh)
        elif e["event"] == "pcm" and started:
            times.append((1000 * (clock() - started), 1000 * (cpu() - cold_cpu)))
            started = 0.0

    def drain(expected):
        buffers = []
        while True:
            e = events.get(timeout=180)
            if e.get("token") != expected:
                raise ValueError("wrong token or error after cancellation")
            if e["event"] == "finished":
                if not buffers:
                    raise ValueError("missing replacement audio")
                return b"".join(buffers)
            if e["event"] != "pcm":
                raise ValueError("unexpected event")
            buffers.append(base64.b64decode(e["pcm"], validate=True))

    prefix = list(voice.stream(first, continues=True))
    edge = Ending()
    for pcm in prefix:
        edge.add(pcm)
    previous = edge.finish()
    if previous is None:
        raise ValueError("missing acoustic observation")
    reference_parts = [b"".join(pcm.tobytes() for pcm in prefix)]
    reference_parts.append(
        b"".join(
            pcm.tobytes()
            for pcm in voice.stream(second, prior_mark=",", previous=previous)
        )
    )
    with patch("shira.mel_sampler.DesktopVoice", return_value=voice):
        audio = Audio(base, Path("models"), emit)
        try:
            audio.request({"cmd": "warm"})
            if events.get(timeout=180)["event"] != "speaker":
                raise ValueError("voice startup failed")
            say(1, fresh)
            reference = drain(1)
            # Hold back the second text until the first PCM was received.
            begin = clock(), cpu()
            say(2, first, False)
            start = events.get(timeout=180)
            first_ms = 1000 * (clock() - begin[0])
            first_cpu_ms = 1000 * (cpu() - begin[1])
            if start.get("token") != 2 or start["event"] != "pcm":
                raise ValueError("waited for the second text")
            say(2, second)
            whole = base64.b64decode(start["pcm"], validate=True) + drain(2)
            if whole != b"".join(reference_parts):
                raise ValueError("worker changed verified fragment audio")
            say(2, fresh)
            if drain(2) != reference:
                raise ValueError("carried partial state across a finished answer")
            for i in range(6):
                token = 10 + 2 * i
                replacement = token + i % 2
                pending = True
                say(token, first, False)
                old = events.get(timeout=180)
                if old.get("token") != token or old["event"] != "pcm":
                    raise ValueError("could not start a partial reply")
                if drain(replacement) != reference or not events.empty():
                    raise ValueError(
                        "replacement differs from the standalone reference"
                    )
        finally:
            audio.close()
    if len(times) != 6:
        raise ValueError("missing replacement timing")
    if samples is not None:
        samples.mkdir(parents=True, exist_ok=True)
        for name, pcm in [("joined", whole), ("replacement", reference)]:
            with wave.open(str(samples / (name + ".wav")), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
    return {
        "cancelled": len(times),
        "reused_token": len(times) // 2,
        "exact_replacements": len(times),
        "queued_fragments_dropped": len(times),
        "first_before_next_text_ms": round(first_ms, 3),
        "first_before_next_text_cpu_ms": round(first_cpu_ms, 3),
        "joined_pcm_sha256": hashlib.sha256(whole).hexdigest(),
        "standalone_pcm_sha256": hashlib.sha256(reference).hexdigest(),
        "replacement_ms": np.round(times, 3)[:, 0].tolist(),
        "replacement_cpu_ms": np.round(times, 3)[:, 1].tolist(),
    }


def render(voice, style, text, packet):
    from bench.voice_boundaries import cuts
    from bench.voice_links import boundary_stats

    parts = []
    segments = fragments(text)
    if len(segments) < 2 or "".join(segments) != text:
        raise ValueError("expected a real verified boundary")
    chunks = []
    cpu = []
    clock = []
    start = time.perf_counter()
    origin = time.process_time()
    previous = None
    for i, s in enumerate(segments):
        kwargs = {}
        edge = None
        if packet:
            kwargs["continues"] = i + 1 < len(segments)
            kwargs["prior_mark"] = (
                terminal(segments[i - 1], "auto", None) if i else None
            )
            kwargs["previous"] = previous
            if kwargs["continues"] and terminal(s, "auto", None):
                edge = Ending()
        before = len(chunks)
        local = time.process_time()
        for pcm in voice.stream(s, style=style, **kwargs):
            cpu.append((time.process_time() - origin) * 1000)
            clock.append((time.perf_counter() - start) * 1000)
            chunks.append(pcm)
            if edge is not None:
                edge.add(pcm)
        previous = edge.finish() if edge is not None else None
        parts.append(
            {
                "text": s.strip(),
                "n": sum(map(len, chunks[before:])),
                "cpu_first": cpu[before] - (local - origin) * 1000,
            }
        )
    y = np.concatenate(chunks)
    x = y.astype("f") / 32768
    cuts(x, parts)
    at = np.cumsum([0] + [len(chunk) for chunk in chunks[:-1]]) / 24
    return y, {
        "parts": parts,
        "text": text,
        "style": style,
        "first": clock[0],
        "cpu_first": cpu[0],
        "cpu_required": max(cpu - at),
        "cpu_rtf": cpu[-1] * 24 / len(y),
        "duration": len(y) / 24,
        **boundary_stats(x, parts),
    }


def score_packets(judge, row, y):
    from bench.voice_challenge import score
    from bench.voice_continuity import fbank, mono

    x = y.astype("f") / 32768
    row.update(score(judge, row["text"], x))
    start = 0
    embeddings = []
    for p in row["parts"]:
        n = p["n"]
        embeddings.append(judge.camp.embed(fbank(mono(x[start : start + n], RATE))))
        start += n
    for p, a, b in zip(row["parts"][:-1], embeddings[:-1], embeddings[1:], strict=True):
        p["cosine"] = round(float(a @ b), 5)


def report(results, meta):
    from bench.voice_links import matching, paired, percentiles, summary

    groups = [results[t] for t in TAGS]
    row = {
        **meta,
        "cases": list(groups[0]),
        **{t: summary(g) for t, g in results.items()},
        "same_comma": matching(*groups),
        "paired": paired(*groups),
    }
    for key, group in results.items():
        markers = [p for r in group.values() for p in r["parts"][:-1]]
        row[key]["packet_cosine"] = percentiles(p["cosine"] for p in markers)
        row[key]["continuation_cpu_ms"] = percentiles(
            p["cpu_first"] for r in group.values() for p in r["parts"][1:]
        )
    # Aggregate inside each answer before resampling, so several cuts
    # in one turn cannot leak across bootstrap rows.
    per_answer = []
    for k in groups[0]:
        l, r = (g[k]["parts"][:-1] for g in groups)
        if [p["text"] for p in l] != [p["text"] for p in r]:
            raise ValueError("different text segmentation in paired trial")
        changes = [b["cosine"] - a["cosine"] for a, b in zip(l, r, strict=True)]
        per_answer.append(np.mean(changes))
    x = np.asarray(per_answer)
    draws = np.random.default_rng(3107).choice(x, size=(10000, len(x)))
    row["paired"]["packet_cosine"] = {
        "value": round(float(np.median(x)), 5),
        "ci95": np.round(np.percentile(np.median(draws, 1), [2.5, 97.5]), 5).tolist(),
    }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/voice_packet.json"))
    parser.add_argument("--source", type=Path, default=Path("runs/pod"))
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument(
        "--asr",
        type=Path,
        default=Path(".local/models"),
        help="directory containing the local T-One graph (original or packaged)",
    )
    args = parser.parse_args()
    voice = DesktopVoice(args.base, threads=1)
    if not (voice.boundaries and voice.clusters and voice.dialogue):
        raise ValueError("requires cl15 and matching profiles")
    voice.fast_cpu = False
    args.work.mkdir(parents=True, exist_ok=True)
    checks = probe(voice, args.base, samples=args.work if args.probe_only else None)
    print(checks, flush=True)
    if args.probe_only:
        (args.work / "probe.json").write_text(
            json.dumps(
                {
                    "source": voice.identity,
                    "threads": 1,
                    "block": 64,
                    "probe": checks,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return
    import soundfile as sf

    from bench.voice_challenge import verified_count
    from bench.voice_clock import digest
    from bench.voice_links import save
    from bench.voice_noise import Judge

    cases = TRANSFER if args.transfer else CASES
    meta = {
        "panel": "transfer" if args.transfer else "development",
        "source": voice.identity,
        "asr": digest(args.asr / "tone.onnx"),
        "training_examples_checked": verified_count(
            cases.values(), args.source, args.source / "cl15/report.json"
        ),
        "block": 64,
        "threads": 1,
        "cancel": checks,
    }
    judge = Judge(args.asr)
    results = {tag: {} for tag in TAGS}
    for tag in TAGS:
        (args.work / tag).mkdir(exist_ok=True)
    for i, (k, (style, t)) in enumerate(cases.items()):
        for tag in TAGS[::-1] if i % 2 else TAGS:
            path = args.work / tag / f"{k}.wav"
            y, row = render(voice, style, t, tag == "packet")
            sf.write(path, y, RATE, subtype="PCM_16")
            row["sha256"] = digest(path)
            score_packets(judge, row, y)
            results[tag][k] = row
            print(k, tag, row["errors"], row["errors_220"], flush=True)
        save(args.work / "raw.json", {"meta": meta, "results": results})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report(results, meta))


if __name__ == "__main__":
    main()
