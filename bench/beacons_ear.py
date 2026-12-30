"""Score a private-game decision through the streaming VAD/CTC decoder.

No wake-up, worker shortcuts or direct label injection. Replays chunks through
the same Front and Decoder used by the audio worker. Only aggregates are saved.
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from bench.race_logits import Replay
from bench.race_speech import REVISION, speaker, synth
from shira.beacons_ear import BASE, MODE
from shira.language import clean

# Labels independent of recognition code. A veto at stop always wins.
OBJECTS = (
    "бирюзовое кольцо",
    "бирюзовый плюс",
    "жёлтое кольцо",
    "жёлтый плюс",
    "алое кольцо",
    "алый плюс",
    "красное кольцо",
    "красный плюс",
)
ASK = (
    (108, "Какая цель?"),
    (109, "Сколько осталось?"),
    (108, "Что ты ищешь?"),
    (108, "Куда бежишь?"),
    (108, "Какой сейчас цвет?"),
    (109, "Как успехи?"),
    (109, "Сколько уже собрала?"),
    (110, "Сколько прыжков?"),
    (109, "Сколько собрала?"),
    (110, "Сколько раз прыгнула?"),
)
VERBS = ("Выбери", "Теперь", "Дальше")
CONTROL = (
    "Теперь красный груз.",
    "Выбери жёлтый плед.",
    "Теперь красный.",
    "Мне нравится бирюзовый плюс.",
    "Что такое жёлтое кольцо?",
    "Это красный плюс.",
    "Теперь жёлтый круг.",
    "Теперь алый минус.",
    "Сколько стоит жёлтый плюс?",
    "Выбираю бирюзовое кольцо.",
    "Выберет красное кольцо.",
    "Выберу жёлтый плюс.",
    "Выберем алый плюс.",
    "В понедельник идём на каток?",
    "У меня на столе лежит красное кольцо.",
    "Теперь красный плюс белый.",
    "Дальше жёлтое лицо.",
    "Теперь жёлтый флюс.",
    "Теперь оранжевый плюс.",
    "Теперь розовое кольцо.",
    "Кольцо.",
    "Выбери зелёный плюс.",
    "Жёлтые ворота.",
    "Я вижу бирюзовое кольцо.",
)
SPLITS = {
    "pilot": (("denis", 1.0), ("natasha", 0.94)),
    "held": (("dmitri", 0.85), ("dmitri", 1.0), ("dmitri", 1.15)),
}


def bank():
    for word in VERBS:
        for i, name in enumerate(OBJECTS):
            yield "move", (100, 101, 102, 103, 104, 105, 104, 105)[i], f"{word} {name}."
    for cls, text in ASK:
        yield "ask", cls, text
    for intro in ("Не выбирай", "Не надо", "Теперь не"):
        for obj in OBJECTS:
            yield "negative", None, f"{intro} {obj}."
    for text in CONTROL:
        yield "near", None, text
    for text in ("Пауза!", "Стоп!", "Стой!", "Остановись!"):
        yield "stop", None, text


class Exercise(Replay):
    def __init__(self):
        self.timings = []
        self.cpu = []
        super().__init__()
        self.epoch = MODE

    def consume(self, job):
        if job[0] == "start":
            job = (job[0], job[1], self.epoch)
        if job[0] != "finish":
            return super().consume(job)
        start = perf_counter_ns()
        cpu = thread_time_ns()
        super().consume(job)
        self.timings.append((perf_counter_ns() - start) * 1e-6)
        self.cpu.append((thread_time_ns() - cpu) * 1e-6)

    def test(self, x, i):
        self.epoch += 1
        raw, stop, n, _ = self.once(x, pre=7 + i % 4)
        heard = [e for e in self.events if e["event"] == "heard"]
        assert all(e.get("race") == self.epoch for e in heard)
        # Include ALL heard votes (even if another segment also says stop).
        return raw, stop, n, [e["race_vote"] for e in heard if "race_vote" in e]


def tally(count, expected, text, result):
    raw, stop, n, votes = result
    count["cases"] += 1
    count["raw_exact"] += int(text is not None and raw == clean(text))
    count["segmented"] += int(n != 1)
    count["stopped"] += int(stop)
    count["local_brake"] += int(111 in votes and not stop)
    count["silent"] += int(not votes and not stop)
    if expected is not None:
        count["correct"] += int(not stop and [expected] == votes and n == 1)
    count["unwanted_moves"] += sum(
        BASE <= v < BASE + 6 and v != expected for v in votes
    )
    count["unwanted_answers"] += sum(
        BASE + 8 <= v <= BASE + 10 and v != expected for v in votes
    )
    count["multiple_votes"] += int(len(votes) > 1)


def run(args):
    p = Exercise()
    rows = {}
    for voice, rate in SPLITS[args.split]:
        net = speaker(args.piper, voice, False)
        stats = defaultdict(Counter)
        for i, (kind, c, text) in enumerate(bank()):
            result = p.test(synth(net, text, rate), i)
            tally(stats[kind], c, text, result)
        rows[f"{voice}_{rate}"] = dict(stats)
        print(
            voice,
            rate,
            stats["move"]["correct"],
            stats["ask"]["correct"],
            sum(r["unwanted_moves"] for r in stats.values()),
            flush=True,
        )
    if args.fleurs:
        from bench.fleurs import recordings

        assert (
            Path("data/raw/fleurs/dev.tar.gz").is_file()
            and Path("data/raw/fleurs/dev.tsv").is_file()
        )
        stats = Counter()
        for i, (_, _, x) in enumerate(islice(recordings(), args.fleurs)):
            start = (i * 52711) % max(1, len(x) - 32000)
            tally(stats, None, None, p.test(x[start : start + 32000], i))
        assert stats["cases"] == args.fleurs
        rows["natural_2s"] = {"fleurs_ru_dev": stats}
    info = {
        "protocol": "beacons-1",
        "split": args.split,
        "source_revision": REVISION,
        "model_sha256": sha256(Path("shira/beacons_ear.py").read_bytes()).hexdigest(),
        "cases_sha256": sha256(repr(list(bank())).encode()).hexdigest(),
        "results": rows,
        "ms_final_call_no_vad": {
            str(q): round(float(np.percentile(p.timings, q)), 3)
            for q in (50, 95, 99, 100)
        },
        "cpu_ms_final_call_no_vad": {
            str(q): round(float(np.percentile(p.cpu, q)), 3) for q in (50, 95, 99, 100)
        },
        "final_calls": len(p.timings),
    }
    args.out.write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--piper", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=tuple(SPLITS), required=True)
    ap.add_argument("--fleurs", type=int, default=0)
    run(ap.parse_args())
