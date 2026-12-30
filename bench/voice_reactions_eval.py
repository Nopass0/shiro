"""Check actual paired desktop streams with and without a gesture decoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.hearing import edit
from bench.voice_articulation import asr, median, synthesize, timing
from bench.voice_challenge import Judge, score, summarize, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_continuity import levels, mono, pitch_track
from shira.language import clean
from shira.mel_dialogue import Dialogue
from shira.mel_profile import VoiceProfile
from shira.mel_reactions import KINDS, Reactions, select
from shira.mel_sampler import DesktopVoice
from shira.vocos import HOP, RADIUS

# All cases were written after choosing the candidate profile and network.
PROMPTS = (
    ("playful", "Ха-ха, ", "ты опять спрятал моего ферзя в углу доски!"),
    ("joy", "Ха-ха! ", "Я даже успела поймать последний кубик!"),
    ("playful", "Ха-ха, ", "так вот кто всё это время нажимал на пробел!"),
    ("playful", "Хи-хи, ", "я заметила твою маленькую хитрость."),
    ("joy", "Хи-хи! ", "Получилось открыть сундук с первого раза!"),
    ("playful", "Хи-хи, ", "похоже, твой кот тоже хочет поиграть."),
    ("neutral", "Хм, ", "в этой таблице одна и та же дата указана дважды."),
    (
        "curious",
        "Хм, ",
        "если поменять местами красный и синий фрагменты, что получится?",
    ),
    ("calm", "Хм… ", "Может, я просто неправильно поняла, что ты хотел сказать?"),
    ("playful", "Хм, ", "а я уже начала догадываться, что ты задумал."),
    ("playful", "Хм! ", "Ты уверен, что сможешь выиграть ещё раз?"),
    ("playful", "Хм, ", "мне почему-то кажется, что ты прячешь подсказку."),
    ("calm", "Ой, ", "я случайно закрыла список. Сейчас верну его на место."),
    ("calm", "Ой, ", "погоди минутку, я не расслышала последнее предложение."),
    ("calm", "Ой! ", "Прости, не хотела отвлекать тебя от работы."),
    ("calm", "Ах, ", "как хорошо иногда никуда не торопиться."),
    ("calm", "Ах, ", "какая красивая мелодия доносится из соседней комнаты."),
    ("calm", "Ах… ", "Мне так нравится этот утренний свет на фотографии."),
    ("surprised", "Ах! ", "Посмотри, тут за деревьями спряталась маленькая лиса!"),
    ("surprised", "Ах, ", "так это был твой лучший результат?"),
    ("surprised", "Ах! ", "Вот почему исчезли все подписи под картинками!"),
    ("neutral", "Угу, ", "запомнила, что тебе удобнее работать вечером."),
    ("calm", "Угу. ", "Я тебя слышу, рассказывай дальше."),
    ("playful", "Угу, ", "можно и так! Но мне больше нравится зелёный."),
)
GUARDS = (
    ("serious", "Ха-ха, у адресата изменилась фамилия."),
    ("focused", "Хи-хи, в списке есть такой заголовок."),
    ("calm", "Ха-ха, я сейчас не хочу смеяться."),
    ("playful", "Я вижу два знака. Ха-ха, ты опять спрятался."),
    ("joy", "«Ха-ха, привет!»"),
    ("joy", "Ха-ха, не смешно. Я ошиблась."),
    ("playful", "Ха-ха, это слово написано в кавычках."),
    ("joy", "Хи-хи, там пожар!"),
    ("playful", "Ха хаус начинается с двух букв."),
    ("neutral", "Хмель растёт во дворе."),
    ("calm", "Ойкнула от неожиданности."),
    ("curious", "Угу, я проверю расписание."),
    ("annoyed", "Хм, опять приходится начинать сначала."),
    ("playful", "Ха-ха!"),
    ("playful", "Ха-ха, мн+е нравится этот цвет."),
    ("playful", "Прочитай «хи-хи» вслух."),
)


class Trace:
    """Observe the plan without changing scheduling or model predictions."""

    def __init__(self, stream):
        self.original = stream._condition
        self.intro = None
        stream._condition = self.capture

    def capture(self, *args):
        result = self.original(*args)
        if result is not None and len(result) > 4 and result[4] is not None:
            if self.intro is not None:
                raise AssertionError("repeated gesture")
            self.intro = result[4]
        return result


def junction(x, at):
    sig = mono(x, 24000)
    level, threshold = levels(sig)
    track = pitch_track(sig, threshold)
    voiced = np.flatnonzero(np.isfinite(track) & (track >= 120) & (track < 450))
    hop = round(at * HOP / 240 - 2)
    before = voiced[(hop - 55 <= voiced) & (voiced < hop)][-12:]
    after = voiced[(hop <= voiced) & (voiced < hop + 55)][:12]
    if min(len(before), len(after)) < 4:
        return None
    a, b = [float(np.median(track[i])) for i in (before, after)]
    left, right = [float(np.percentile(level[j], 80)) for j in (before, after)]
    return {
        "before_hz": round(a, 2),
        "after_hz": round(b, 2),
        "step_st": round(float(12 * np.log2(b / a)), 3),
        "step_db": round(right - left, 3),
        "unvoiced_ms": 10 * int(after[0] - before[-1] - 1),
    }


def check_pair(x, y, intro):
    shift = intro.shift * HOP
    if len(y) - len(x) != shift:
        raise AssertionError("duration does not match predicted shift")
    # Past the vocal reaction, attack and Vocos' entire lookbehind, all
    # subsequent acoustic frames are identical. Allow PCM16 kernel rounding.
    start = (max(intro.attack, intro.cut) + RADIUS + 2) * HOP
    if start >= len(x):
        raise AssertionError("test needs longer spoken content")
    delta = x[start:] - y[start + shift :]
    worst = int(np.rint(np.max(np.abs(delta)) * 32768))
    if worst > 2:
        raise AssertionError("unexpected change outside the opening")
    return worst


def aggregate(rows):
    marks = [r["junction"] for r in rows if r["junction"] is not None]
    return {
        **summarize(rows),
        "content_words": sum(r["content_words"] for r in rows),
        "content_errors": sum(r["content_errors"] for r in rows),
        "max_tail_lsb": max(r["tail_lsb"] for r in rows),
        "late_if_started_immediately": sum(
            r["required_ms"] > r["first_ms"] + 0.01 for r in rows
        ),
        "junctions": len(marks),
        "absolute_step_st": median(abs(r["step_st"]) for r in marks),
        "absolute_step_db": median(abs(r["step_db"]) for r in marks),
        "unvoiced_ms": median(r["unvoiced_ms"] for r in marks),
    }


def paired_marks(records):
    common = [
        (a["junction"], b["junction"])
        for a, b in zip(records["plain"], records["expressive"], strict=True)
        if a["junction"] is not None and b["junction"] is not None
    ]
    result = {"count": len(common)}
    if common:
        for field in ("step_st", "step_db", "unvoiced_ms"):
            x, y = np.asarray([[abs(a[field]), abs(b[field])] for a, b in common]).T
            result[field] = {
                "medians": [median(x), median(y)],
                "decreased": int(np.sum(y < x)),
                "increased": int(np.sum(y > x)),
            }
    return result


def run(args):
    voice = DesktopVoice(args.base, threads=1, calibrated=False, connected=False)
    folder = args.models
    identity = voice.identity
    voice.profile = VoiceProfile.load(folder / "voice_profile.npz", identity)
    voice.dialogue = Dialogue.load(folder / "voice_dialogue.npz", identity)
    reactions = Reactions.load(folder / "voice_reactions.npz", identity)
    if not (voice.profile and voice.dialogue and reactions):
        raise ValueError("voice profiles do not match")
    trace = Trace(voice.synth)
    judge = Judge()
    prompts = [(style, head + text) for style, head, text in PROMPTS]
    train_count = verified_count(prompts + list(GUARDS), args.source, args.reference)
    if args.listen:
        args.listen.mkdir(parents=True, exist_ok=True)
    records = {"plain": [], "expressive": []}
    seen = set()
    for i, (kind, opening, text) in enumerate(PROMPTS, 1):
        full = opening + text
        cue = select(full, kind)
        if not cue:
            raise AssertionError("missing gesture policy")
        seen.add(cue)
        pair = {}
        intro = None
        for name in list(records)[:: 1 if i % 2 else -1]:
            trace.intro = None
            voice.reactions = reactions if name == "expressive" else None
            pair[name] = synthesize(voice, full, kind)
            if name == "expressive":
                intro = trace.intro
        if intro is None:
            raise AssertionError("missing gesture plan")
        worst = check_pair(pair["plain"][0], pair["expressive"][0], intro)
        for name, (x, times) in pair.items():
            at = intro.cut if name == "plain" else len(intro.mel)
            if args.listen:
                sf.write(
                    args.listen / f"{i:02}-{name}.wav", np.pad(x, (0, 4800)), 24000
                )
            hypothesis = asr(judge.listener, np.pad(x[at * HOP :], (5280, 0)))
            target = clean(text).split()
            records[name].append(
                {
                    "index": i,
                    "style": kind,
                    "text": full,
                    "cue": cue,
                    "opening_frames": at,
                    "tail_lsb": worst,
                    "junction": junction(x, at),
                    "content_hyp": hypothesis,
                    "content_words": len(target),
                    "content_errors": edit(target, hypothesis.split()),
                    **times,
                    **score(judge, full, x),
                }
            )
        print(i, cue, worst, flush=True)
    if seen != set(KINDS):
        raise AssertionError("one or more gestures were not evaluated")
    controls = []
    voice.reactions = reactions
    for style, text in GUARDS:
        trace.intro = None
        times = synthesize(voice, text, style)[1]
        if trace.intro is not None:
            raise AssertionError("unexpected gesture")
        controls.append(times)
    report = {
        "source": identity,
        "training_rows": train_count,
        "profiles": {
            s: digest(folder / f"voice_{s}.npz")
            for s in ("dialogue", "profile", "reactions")
        },
        "guard_cases": [list(row) for row in GUARDS],
        "guard_hits": 0,
        "guard_speed": timing(controls),
        "sample_rate": 24000,
        "threads": 1,
        "summary": {k: aggregate(v) for k, v in records.items()},
        "paired_marks": paired_marks(records),
        "rows": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--listen", type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_reactions_eval.json")
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
