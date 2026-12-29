"""Record only public ASR token traces, for timing causal prefill while a user speaks."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

QUERIES = (
    "Объясни почему в горах чайник закипает быстрее.",
    "Как вежливо напомнить знакомому про обещанную встречу?",
    "Расскажи мне забавную историю про двух котят и клубок.",
    "Почему в большой комнате звук голоса слышен иначе?",
    "Придумай название для маленького магазинчика растений.",
    "Посоветуй что приготовить на ужин из картошки и сыра.",
    "Почему после дождя иногда пахнет землёй?",
    "Подскажи как аккуратно вымыть стекло без разводов.",
    "Какая разница между картой местности и фотографией?",
    "Почему по утрам бывает так трудно встать с кровати?",
    "Объясни простыми словами как работает компас.",
    "Как написать короткое поздравление для лучшего друга?",
    "Расскажи как свет меняет окраску предметов вечером.",
    "Скажи зачем людям нужны дорожные указатели.",
    "Почему перелётные птицы летят клином?",
    "Предложи несколько идей для рассказа о лесном озере.",
    "Каким образом на воде появляются круглые волны?",
    "Объясни почему в мороз видно дыхание.",
    "Как лучше всего научиться печатать сразу двумя руками?",
    "Что можно придумать с остатками цветной бумаги?",
    "Расскажи интересный факт про подсолнухи.",
    "Какой заголовок подойдёт статье о летней поездке за город?",
    "Придумай короткий слоган для магазина керамических кружек.",
    "Почему облака разных форм движутся с разной скоростью?",
)


def record(base, models, folder):
    from bench.race_speech import speaker, synth
    from shira.duplex import BLOCK, Decoder, Front
    from shira.hearing import Listener

    out = []

    def observe(e):
        if e["event"] in ("voicing", "partial", "heard", "ended", "stop", "incomplete"):
            entries.append([ms, e["event"], e.get("text", "")])

    net = Listener(base, 1, with_events=False)
    decoder = Decoder(net, observe)
    front = Front(base, models, observe, decoder.consume, lambda *args: None)
    for i, voice in enumerate(("denis", "natasha", "dmitri")):
        gen = speaker(folder, voice, False)
        for j, text in enumerate(QUERIES[i::3]):
            entries = []
            front.reset()
            rate = (1.0, 0.92, 1.06, 1.0)[(j + i) % 4]
            pcm = synth(gen, text, rate)
            samples = np.pad(pcm, (8192, 16000))
            for k in range(0, len(samples) - BLOCK + 1, BLOCK):
                ms = (k + BLOCK) // 16
                front.packet(samples[k : k + BLOCK])
            front.end()
            print(voice, j, entries[-1] if entries else None, flush=True)
            out.append(
                {
                    "voice": voice,
                    "query": text,
                    "rate": rate,
                    "duration": len(pcm) / 16,
                    "events": entries,
                }
            )
    return out


def main(args):
    if args.mode == "record":
        traces = record(args.base, args.models, args.voices)
        args.traces.write_text(
            json.dumps(traces, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
        )
        return
    traces = json.loads(args.traces.read_text(encoding="utf8"))
    from bench.prefix_compare import measure

    start = time.perf_counter()
    measure(traces, args)
    print("elapsed", round(time.perf_counter() - start, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "measure"))
    p.add_argument("traces", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--voices", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--root", type=Path, default=Path(".local/gguf"))
    p.add_argument("--output", type=Path, default=Path("runs/first_word/prefix.json"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--length", type=int, default=19)
    p.add_argument("--realtime", action="store_true")
    main(p.parse_args())
