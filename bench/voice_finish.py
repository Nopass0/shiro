"""Verify the isolated initial Russian /fʲ/ in Shiro's slalom commentary.

The previously auditioned lines form one development set. Extra sentences
avoid both the cl15 training archive and the private character supplements.
Compare the same text, mode, speed, seed and model before and after timing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

DEVELOPMENT = (
    ("race", "neutral", "Финиш! Я прошла все шесть ворот!"),
    ("joy", "joy", "Финиш! Я прошла все шесть ворот!"),
    ("full", "neutral", "Финиш! Все шесть ворот пройдены."),
    ("win", "playful", "Финиш! Мы успели вовремя."),
    ("first", "focused", "Финиш уже близко."),
    ("last", "joy", "Финиш! Я успела первой!"),
    ("win2", "playful", "Финиш! Кто теперь чемпион?"),
    ("goal", "neutral", "Финиш будет у красной линии."),
    ("almost", "joy", "Финиш! А ты за мной?"),
    ("fast", "playful", "Финиш! Кто у нас победил?"),
    ("turn", "focused", "Финиш после поворота налево."),
)
CHECK = (
    ("red", "neutral", "Финиш! Я вижу красный флаг."),
    ("green", "focused", "Финиш за зелёным поворотом."),
    ("stream", "playful", "Финиш! Я обогнала тебя на секунду!"),
    ("river", "neutral", "Финиш на другом берегу."),
    ("late", "joy", "Финиш! И даже вовремя!"),
    ("sign", "calm", "Финиш справа от синей стрелки."),
    ("wall", "focused", "Финиш впереди за этой стеной."),
    ("both", "playful", "Финиш! А кто из нас первый?"),
    ("goal", "serious", "Финиш пока не видно."),
    ("where", "curious", "Финиш уже был?"),
    ("early", "surprised", "Финиш? Так быстро?"),
    ("mark", "neutral", "Финиш у самой кромки леса."),
    ("line", "joy", "Финиш! Мы на первом месте!"),
    ("blue", "focused", "Финиш около синего круга."),
    ("found", "playful", "Финиш! Вот и наш приз."),
    ("laps", "calm", "Финиш будет на втором круге."),
)


def run():
    from bench.voice_challenge import verified_count
    from bench.voice_clock import BASE, ROOT
    from bench.voice_diction import evaluate
    from bench.voice_emphasis import active
    from bench.voice_questions import state
    from shira import mel_stream
    from shira.mel_clusters import Clusters

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--listen", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/voice_finish.json"))
    args = p.parse_args()
    v = active(args.base, args.models)
    v.clusters = Clusters.load(args.models / "voice_clusters.npz", v.identity)
    if v.clusters is None or v.front.readings is None:
        raise ValueError("requires cl15 articulation profiles")
    cases = []
    for group, lines in (("development", DEVELOPMENT), ("check", CHECK)):
        for i, (key, mode, t) in enumerate(lines):
            cases.append(
                (
                    group,
                    group + "-" + key,
                    "финиш",
                    t,
                    state(mode, i if group == "check" else 0),
                )
            )
    checked = verified_count(
        [(k, t) for k, _, t in CHECK], args.source, args.source / "cl15/report.json"
    )
    original = mel_stream.initial_fricative

    def activate(on):
        mel_stream.initial_fricative = (
            original if on else (lambda text, spans, rate: spans)
        )

    with patch.object(mel_stream, "initial_fricative", original):
        data = dict(
            source=v.identity,
            verification=checked,
            notes="Same word in new contexts. Only the check set was withheld when choosing the duration floor. T-One scores are reported both from the first generated sample and after a 220 ms lead-in. Unmarked Russian input.",
            **evaluate(v, cases, args.listen, "fricative", activate),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
