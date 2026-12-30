"""Оценки символов нейросети T-One для вымышленных команд.

Один проход стандартного VAD на каждой реплике. Нужны для воспроизводимых
экспериментов с декодированием адресов. Сигнал и данные микрофона не сохраняются.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.office_mail_verify import check
from bench.office_repair_data import Listener, chunks, synthesizer

from .grid_challenge import VOICES, fresh, neighbors
from .grid_speech import SPEAKERS, templates


class Trace(Listener):
    last = None

    def reset(self):
        if getattr(self, "turn_scores", None):
            self.last = np.concatenate(self.turn_scores).astype("<f2")
        super().reset()
        self.turn_scores = []
        self.score_limit = 27


def collect(source, dest, draw, ear, items):
    rows = {}
    meta = []
    for spec in items:
        pcm = draw(spec)
        check(
            pcm.dtype == np.dtype("<i2") and 4000 <= len(pcm) <= 400000,
            "Некорректный сигнал",
        )
        ear.last = None
        events, ms = chunks(source, ear, pcm)
        complete = [e["event"] for e in events] == ["voicing", "heard"]
        ok = complete and ear.last is not None
        raw = events[1]["text"] if complete else ""
        if ok:
            rows[f"x{spec['id']}"] = ear.last
        meta.append(
            {
                **spec,
                "time_ms": ms,
                "text_sha256": sha256(spec["text"].encode()).hexdigest(),
                "sha256": sha256(pcm.tobytes()).hexdigest(),
                "frames": len(ear.last) if ok else 0,
                "heard": raw,
                "complete": complete,
            }
        )
        if len(meta) % 20 == 0:
            print(len(meta), flush=True)
    with dest.open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(meta, ensure_ascii=False), **rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--asr", type=Path, required=True)
    p.add_argument("--piper", type=Path, required=True)
    p.add_argument("--speaker", choices=VOICES, required=True)
    suite = p.add_mutually_exclusive_group()
    suite.add_argument("--fresh", action="store_true")
    suite.add_argument("--neighbors", action="store_true")
    args = p.parse_args()
    who = args.speaker
    dest = args.folder / f"{who}.npz"
    check(not dest.exists(), "Архив уже существует")
    if who in SPEAKERS:
        draw = synthesizer(who, args.models, args.piper)
    else:
        from bench.race_queries import vits

        check(args.fresh, "Другие голоса предусмотрены для нового набора")
        emotionless = vits(int(who[-1]))

        def draw(spec):
            return emotionless(spec["text"], spec["scale"])

    ear = Trace(args.asr, threads=1, with_events=False)
    cases = neighbors if args.neighbors else fresh if args.fresh else templates
    items = cases(args.seed, who)
    collect(args.asr, dest, draw, ear, items)


if __name__ == "__main__":
    main()
