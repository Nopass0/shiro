"""Evaluate live Affect state transitions through cl15 with authored replies.

This isolates the voice. The Russian answers are test inputs, not transcripts
of an autonomous Windows session or evidence for a language benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_articulation import synthesize
from bench.voice_challenge import Judge, score, summarize, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_reactions_eval import Trace
from shira.affect import Affect
from shira.mel_dialogue import Dialogue
from shira.mel_expression import Expression
from shira.mel_profile import VoiceProfile
from shira.mel_reactions import Reactions
from shira.mel_sampler import DesktopVoice, interpretation

# Independent scenarios, ordered events within each scenario, actual Affect
# clock and learned text classification. Each tuple ends in a scripted reply.
SCENARIOS = {
    "calling": [
        ("Широ", {}, "Я слушаю. Ты хотел мне что-то показать?"),
        ("Широ", {}, "Да, я на связи. Показывай."),
    ],
    "praise": [("Какая ты умница", {}, "Ой, спасибо. Я правда старалась.")],
    "hurt": [("Ты бесполезная", {}, "Мне стало обидно. Скажи, что именно я упустила.")],
    "frustration": [
        (
            "Опять не сработало",
            {},
            "Опять эта ошибка! Попробую разобраться, в чём причина.",
        )
    ],
    "support": [
        (
            "У меня ничего не получается",
            {},
            "Не спеши. Мы можем начать с одной маленькой детали.",
        )
    ],
    "care": [("Мне грустно", {}, "Я тебя слышу. Хочешь, я побуду рядом?")],
    "alert": [("Там пожар!", {}, "Отойди на безопасное расстояние и вызови помощь.")],
    "planning": [
        (
            "Проверь две таблицы",
            {"activity": "task"},
            "Сравню даты и найду расхождения в суммах.",
        ),
        ("", {"outcome": "pending"}, "Осталась последняя строка. Там есть пометка."),
        ("", {"tick": True}, "Я ещё здесь. Проверяю запись за пятницу."),
        ("", {"outcome": True}, "Теперь всё сходится. Спасибо за терпение."),
    ],
    "puzzle": [
        (
            "Помоги собрать картинку",
            {"activity": "puzzle"},
            "Хм, у этих двух деталей одинаковая тень.",
        ),
        ("", {"outcome": False}, "Ой, я перепутала верх и низ. Попробую ещё раз."),
        ("Давай снова", {"activity": "puzzle"}, "Сверю рисунок вдоль левого края."),
        (
            "",
            {"outcome": True},
            "Смотри, получилось! На картинке оказался маленький маяк.",
        ),
    ],
    "chess": [
        (
            "Давай сыграем в шахматы",
            {"activity": "game"},
            "А давай сыграем! Хочешь начать первым?",
        ),
        ("", {"outcome": True}, "Ха-ха, а этот ход ты точно не ожидал!"),
    ],
    "files": [
        (
            "Открой папку с письмами",
            {"activity": "task"},
            "Посмотрю, когда пришло последнее письмо.",
        ),
        ("", {"outcome": "blocked"}, "Здесь две похожие папки. Скажи, какую открыть."),
        ("", {"interrupted": True}, "Хорошо, я остановилась. Ничего не меняю."),
    ],
    "recovery": [
        (
            "Сравни номера",
            {"activity": "task"},
            "Сверю номер в таблице с номером в письме.",
        ),
        ("", {"outcome": False}, "Один знак не совпал. Прочитаю его ещё раз."),
        ("", {"outcome": True}, "Вот теперь верно. Я нашла пропущенную цифру."),
    ],
    "joke": [
        (
            "Расскажи шутку",
            {},
            "Хи-хи, твой кот только что дописал за меня целое письмо!",
        )
    ],
    "warm": [
        (
            "Огромное спасибо за помощь!",
            {},
            "Рада, что мы всё успели. У тебя отлично получилось.",
        )
    ],
    "achievement": [
        ("Мы победили!", {}, "Да! Ты нашёл выход из самого трудного положения.")
    ],
}


def events(models):
    for scene, turns in SCENARIOS.items():
        actor = Affect(models, clock=lambda: 0)
        if not actor.model:
            raise ValueError("missing affect classifier")
        now = 0.0
        for i, (user, opts, reply) in enumerate(turns):
            now += 9.0 if opts.get("tick") else 2.5
            state = (
                actor.tick(now)
                if opts.get("tick")
                else actor.ingest(user, now=now, **opts)
            )
            yield f"{scene}-{i + 1}", user, opts, reply, state


class Turn:
    def __init__(self, voice, state):
        self.voice = voice
        self.state = state
        self.synth = voice.synth

    def stream(self, text, mode=None, seed=None):
        return self.voice.stream(
            text,
            style=self.state["style"],
            rate=self.state["rate"],
            expression=self.state["expression"],
            seed=seed,
        )


def run(args):
    voice = DesktopVoice(args.base, threads=1, calibrated=False, fluent=False)
    source = voice.identity
    folder = args.models
    voice.profile = VoiceProfile.load(folder / "voice_profile.npz", source)
    voice.dialogue = Dialogue.load(folder / "voice_dialogue.npz", source)
    voice.reactions = Reactions.load(folder / "voice_reactions.npz", source)
    adapter = Expression.load(folder / "voice_expression.npz", source)
    if not all((voice.profile, voice.dialogue, voice.reactions, adapter)):
        raise ValueError("missing compatible voice profile")
    cases = list(events(folder))
    n = verified_count(
        [(name, text) for name, _, _, text, _ in cases], args.source, args.reference
    )
    if args.listen:
        args.listen.mkdir(parents=True, exist_ok=True)
    listener = Judge()
    trace = Trace(voice.synth)
    rows = {"previous": [], "expression": []}
    for i, (name, request, opts, text, state) in enumerate(cases):
        kind, _ = interpretation(state["style"], 0, state["expression"])
        context = {
            k: state[k] for k in ("style", "rate", "energy", "valence", "focus", "cue")
        }
        context.update(
            {
                k: state["expression"][k]
                for k in ("intent", "delivery", "strength", "tone")
            }
        )
        for k in list(rows)[:: 1 if i % 2 == 0 else -1]:
            voice.expression = adapter if k == "expression" else None
            trace.intro = None
            x, timing = synthesize(Turn(voice, state), text)
            if args.listen:
                sf.write(args.listen / f"{name}-{k}.wav", np.pad(x, (0, 4800)), 24000)
            metrics = score(listener, text, x)
            rows[k].append(
                {
                    "case": name,
                    "request": request,
                    "event": opts,
                    "text": text,
                    "state": context,
                    "voice": kind,
                    "vocal_opening": trace.intro is not None,
                    "mixed": voice.synth.settings.get("acting_code") is not None,
                    **timing,
                    **metrics,
                }
            )
        a, b = (r[-1] for r in rows.values())
        print(
            name,
            kind,
            context["intent"],
            [(item["errors"], item["errors_220"], item["f0_hz"]) for item in (a, b)],
            flush=True,
        )
        if a["voice"] != b["voice"] or a["vocal_opening"] != b["vocal_opening"]:
            raise AssertionError("voice adapter changed the reaction policy")
    summary = {
        k: {
            **summarize(v),
            "blends": sum(r["mixed"] for r in v),
            "openings": sum(r["vocal_opening"] for r in v),
            "late_if_started_immediately": sum(
                r["required_ms"] > r["first_ms"] + 0.01 for r in v
            ),
        }
        for k, v in rows.items()
    }
    report = {
        "source": source,
        "training_rows_checked": n,
        "affect": digest(folder / "affect.npz"),
        "profiles": {
            k: digest(folder / f"voice_{k}.npz")
            for k in ("profile", "dialogue", "reactions", "expression")
        },
        "states": len(SCENARIOS),
        "intents": len({s["expression"]["intent"] for *_, s in cases}),
        "notes": "Authored replies on live Affect transitions. Tests only speech and cue decisions. Each scenario starts a new state. No recognizer feedback or external service. At most one explicit nonverbal opening for a turn. No prerecorded body speech.",
        "threads": 1,
        "sample_rate": 24000,
        "summary": summary,
        "rows": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--listen", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_expression_eval.json")
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
