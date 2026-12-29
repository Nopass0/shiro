"""Time actual local speech IPC, independent of a sound card.

The producer is the same executable and module used by the Rust client.
This script sends authored text only, never opens the microphone and
retains PCM only under an explicitly requested output directory.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

CASES = [
    ("hello", "neutral", "Привет, я Ши́ро. У меня всё готово. С чего начнём?"),
    (
        "office",
        "focused",
        "В первой таблице получилось сорок семь заказов. А теперь сверю их с письмом и приложу отчёт к черновику.",
    ),
    ("okay", "calm", "Угу, я с тобой. Продолжай, мне интересно."),
    ("race", "joy", "Ха-ха, вот это поворот! Я чуть не задела последние ворота."),
    (
        "interrupt",
        "neutral",
        "Подожди, я сама проверю, что там произошло. Кажется, я открыла не тот документ. Сейчас вернусь и исправлю.",
    ),
    ("doubt", "curious", "Хм, а что будет, если повернуть этот кусочек?"),
    ("short", "playful", "Поймала!"),
    (
        "focus",
        "serious",
        "Стой. На экране два одинаковых имени. Давай уточним, какой из файлов тебе нужен.",
    ),
    (
        "angle",
        "neutral",
        "Я вижу экран под углом, и заголовок перекрыт. Подвинь камеру чуть правее, пожалуйста.",
    ),
    (
        "numbers",
        "calm",
        "Нашла три письма за четверг и ещё одно за среду. Вложение есть только в последнем.",
    ),
    ("game", "playful", "Ах, у тебя получилось! Хочешь, я попробую сама?"),
    (
        "long",
        "neutral",
        "Открыла папку с отчётами за эту неделю, проверила даты и прочитала заголовки. Похоже, два файла называются одинаково, хотя внутри совершенно разные таблицы. Я выделю строку, в которой они расходятся.",
    ),
    ("mistake", "sad", "Ой, я поторопилась. Сейчас всё поправлю."),
    ("thanks", "joy", "Спасибо, что подсказал. Теперь я знаю, где искать."),
    (
        "plan",
        "focused",
        "Сначала разложу детали по цвету. Потом найду углы и только тогда перейду к середине.",
    ),
    ("silence", "calm", "Хорошо, помолчу."),
    (
        "people",
        "neutral",
        "Анна просила напомнить, что встреча начнётся в половине восьмого. Я ничего не отправляла.",
    ),
    (
        "hesitate",
        "curious",
        "Я вот думаю, туда ли мы идём. Хочешь сначала посмотреть карту?",
    ),
    ("unexpected", "playful", "Ого! Этого я точно не ожидала."),
    (
        "greeting",
        "neutral",
        "Я Ши́ро. Умею слушать и говорить одновременно. Перебивай меня, если что-то не так.",
    ),
]


# Incoming turns and application events only. The local affect head selects
# delivery, rate, tone and intent. The fixed replies isolate speech latency.
STIMULI = {
    "hello": {"text": "Широ, ты тут?"},
    "office": {"text": "Сверь отчёт и приложи к черновику.", "activity": "task"},
    "okay": {"text": "Мне сейчас тревожно, дай я расскажу."},
    "race": {"text": "Ура, мы победили!", "activity": "game", "outcome": "success"},
    "interrupt": {"text": "Ты ошиблась.", "outcome": "failure"},
    "doubt": {"text": "Интересно, куда пойдёт этот уголок?", "activity": "puzzle"},
    "short": {"activity": "game", "outcome": "success"},
    "focus": {"activity": "task", "outcome": "blocked"},
    "angle": {"text": "Что ты видишь с камеры?", "activity": "task"},
    "numbers": {"activity": "task", "outcome": "success"},
    "game": {"text": "Мы это сделали!"},
    "long": {"activity": "task", "outcome": "pending"},
    "mistake": {"text": "Опять эта ошибка!", "outcome": "failure"},
    "thanks": {"text": "Вложение во втором письме, вот здесь."},
    "plan": {"text": "Собери мозаику", "activity": "puzzle"},
    "silence": {"text": "Тише, пожалуйста.", "interrupted": True},
    "people": {"text": "Напомни, что сказала Анна."},
    "hesitate": {"text": "Как думаешь, мы точно не заблудились?"},
    "unexpected": {"text": "Я поставил мат в два хода!"},
    "greeting": {"text": "Привет, расскажи немного о себе."},
}


def delivery(controller, name, style, index):
    if controller is None:
        return {"style": style}
    result = controller.ingest(**STIMULI[name], now=float(9 * index))
    return {k: result[k] for k in ("expression", "style", "rate")}


def summary(row):
    arrivals, frames, rate = row["ms"], row["samples"], row["rate"]
    if not arrivals or rate not in (16_000, 24_000) or len(frames) != len(arrivals):
        raise ValueError("invalid audio events")
    duration = 0.0
    deficit = 0.0
    for timestamp, size in zip(arrivals, frames, strict=True):
        # Necessary and sufficient delay to play the prefix before this chunk
        # without starvation on an ideal continuous device clock.
        deficit = max(deficit, timestamp - arrivals[0] - duration)
        duration += size * 1000.0 / rate
    return {
        "first_ms": round(arrivals[0], 3),
        "duration_ms": round(duration, 3),
        "min_buffer_ms": round(deficit, 3),
        "rtf": round(arrivals[-1] / duration, 5),
    }


def quantify(rows):
    def q(key):
        seq = sorted(row[key] for row in rows)
        return [
            round(statistics.median(seq), 4),
            seq[(95 * len(seq) - 1) // 100],
            seq[-1],
        ]

    return {
        "rows": len(rows),
        "first_ms": q("first_ms"),
        "min_buffer_ms": q("min_buffer_ms"),
        "rtf": q("rtf"),
        "gaps_over_1ms": sum(x["min_buffer_ms"] > 1 for x in rows),
    }


def run(
    root,
    out,
    wine=False,
    repeat=1,
    audio=False,
    local=False,
    affect=False,
    base="base",
    gestures=False,
):
    if not 1 <= repeat <= 10:
        raise ValueError("repeat count out of range")
    cases = CASES
    if gestures:
        from shira.mel_gestures import COMMANDS

        cases = [(cue, "neutral", "Звук") for cue in COMMANDS]
    controller = None
    if affect:
        from shira.affect import Affect

        controller = Affect(root / "models", clock=lambda: 0.0)
        if controller.model is None:
            raise FileNotFoundError("affect.npz required for automatic expression")
    cmd = (["wine"] if wine else []) + [
        sys.executable if local else "runtime/python.exe",
        "-X",
        "utf8",
        "-B",
        "-u",
        "-m",
        "shira.audio_worker",
        "--base",
        str(base),
        "--models",
        "models",
    ]
    out.mkdir(parents=True, exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME", "RUNPOD_API_KEY")
    }
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    delivered = queue.SimpleQueue()
    t0 = time.perf_counter_ns()
    with subprocess.Popen(
        cmd, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:

        def consume():
            try:
                for line in child.stdout:
                    obj = json.loads(line)
                    if obj.get("event") == "pcm":
                        obj["data"] = base64.b64decode(obj.pop("pcm"), validate=True)
                    delivered.put((time.perf_counter_ns(), obj))
            finally:
                delivered.put(None)

        reader = threading.Thread(target=consume, daemon=True)
        reader.start()

        def receive():
            v = delivered.get(timeout=30)
            if v is None:
                raise RuntimeError("audio worker closed unexpectedly")
            if v[1].get("event") == "error":
                raise RuntimeError(v[1])
            return v

        def send(**opts):
            child.stdin.write(json.dumps(opts, ensure_ascii=False).encode() + b"\n")
            child.stdin.flush()

        try:
            send(cmd="warm")
            ready, info = receive()
            if info.get("event") != "speaker" or info["rate"] != 24000:
                raise RuntimeError("wrong voice in desktop build")
            load_ms = round((ready - t0) / 1e6, 2)
            print("voice", info["identity"], "load_ms", load_ms, flush=True)
            rows = []
            for i, (name, style, line) in enumerate(cases * repeat):
                if controller is not None and i % len(cases) == 0:
                    controller.reset()
                t = time.perf_counter_ns()
                if gestures:
                    state = ("greeting", "mistake", "race", "focus")[
                        i // len(cases) % 4
                    ]
                    request = {
                        "gesture": name,
                        **delivery(controller, state, style, i % len(cases)),
                    }
                else:
                    request = delivery(controller, name, style, i % len(cases))
                token = i + 1
                send(cmd="speak", text=line, **request, token=token)
                data = bytearray()
                row = {
                    "id": name,
                    "style": request["style"],
                    "delivery": request.get("expression"),
                    "speed": request.get("rate", 1),
                    "ms": [],
                    "samples": [],
                    "rate": 24000,
                }
                while True:
                    stamp, packet = receive()
                    if packet["token"] != token:
                        raise RuntimeError("stale pcm")
                    if packet["event"] == "finished":
                        break
                    block = packet["data"]
                    if not block or len(block) % 2 or packet["rate"] != row["rate"]:
                        raise RuntimeError("invalid PCM")
                    if not row["ms"]:
                        row["hint_ms"] = packet.get("reserve_ms", 0)
                    row["ms"].append(round((stamp - t) / 1e6, 3))
                    row["samples"].append(len(block) // 2)
                    data.extend(block)
                row["finished_ms"] = round((stamp - t) / 1e6, 3)
                row["pcm_sha256"] = hashlib.sha256(data).hexdigest()
                row.update(summary(row))
                rows.append(row)
                print(
                    name, row["first_ms"], row["min_buffer_ms"], row["rtf"], flush=True
                )
                if audio and i < len(cases):
                    with wave.open(str(out / (name + ".wav")), "wb") as w:
                        w.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                        w.writeframes(data)
            # Race two generations. Packets timestamped with the previous token
            # must be dropped by the client. The next utterance must complete.
            send(cmd="speak", token=token + 1, text=CASES[11][2])
            first = receive()[1]
            if first.get("event") != "pcm" or first["token"] != token + 1:
                raise RuntimeError("expected first chunk before interruption")
            at = time.perf_counter_ns()
            send(cmd="cancel", token=token + 2)
            send(cmd="speak", token=token + 2, text="Слушаю.")
            replacement_ms = None
            stale = 0
            while True:
                stamp, obj = receive()
                if obj["token"] != token + 2:
                    stale += 1
                    continue
                if obj["event"] == "finished":
                    break
                if replacement_ms is None:
                    replacement_ms = round((stamp - at) / 1e6, 3)
            if replacement_ms is None:
                raise RuntimeError("no replacement")
            report = {
                "identity": info["identity"],
                "clock": vars(time.get_clock_info("perf_counter")),
                "processor_limit": info.get("processor_limit"),
                "voice_threads": info.get("voice_threads"),
                "load_ms": load_ms,
                "warm": quantify(rows[1:]),
                "rows": rows,
                "cancelled": {
                    "superseded_packets": stale,
                    "replacement_ms": replacement_ms,
                },
            }
            (out / "playout.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n"
            )
            print(report["warm"], report["cancelled"], flush=True)
            send(cmd="quit")
            if child.wait(timeout=12):
                raise RuntimeError("worker failed")
        finally:
            if child.poll() is None:
                child.kill()
            reader.join(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", default="base")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--affect", action="store_true")
    p.add_argument("--gestures", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--wine", action="store_true")
    mode.add_argument("--local", action="store_true")
    run(**vars(p.parse_args()))
