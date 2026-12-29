"""Score Russian diminutives at the very end of a synthesized segment."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

from bench.voice_challenge import verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_diction import evaluate
from bench.voice_opening import load_voice
from shira import mel_rhythm
from shira.language import clean
from shira.mel_diction import Diction
from shira.mel_release import Release
from shira.mel_stress import lookup

PROMPTS = (
    ("neutral", "У нас живёт полосатый котёнок."),
    ("curious", "Куда спрятался наш котёнок?"),
    ("playful", "Ой, смотри, совсем крошечный котёнок!"),
    ("calm", "Слышишь, в углу сопит котёнок?"),
    ("neutral", "На картинке спит котёнок."),
    ("joy", "Теперь у нас есть котёнок!"),
    ("calm", "Как мягко ступает котёнок."),
    ("focused", "На столе ещё один котёнок."),
    ("neutral", "Эту книгу читал ребёнок."),
    ("curious", "А как зовут тебя, ребёнок?"),
    ("playful", "Ты радуешься совсем как ребёнок!"),
    ("calm", "Осторожно, рядом спит ребёнок."),
    ("neutral", "Вот как это видит ребёнок."),
    ("joy", "Я смеюсь как ребёнок!"),
    ("calm", "С такой задачей справится и ребёнок."),
    ("focused", "Рисунок сделал маленький ребёнок."),
    ("neutral", "На воде качается утёнок."),
    ("curious", "А куда поплыл последний утёнок?"),
    ("playful", "Какой забавный утёнок!"),
    ("calm", "За камышом прячется утёнок."),
    ("neutral", "Вижу только перья. А где утёнок?"),
    ("joy", "Смотри, вылупился утёнок!"),
    ("calm", "Совсем уже большой утёнок."),
    ("focused", "В центре рисунка утёнок."),
    ("neutral", "На поляну вышел лисёнок."),
    ("curious", "Куда смотрит этот оленёнок?"),
    ("playful", "Вот такой хитрый поросёнок!"),
    ("calm", "У дороги заснул телёнок."),
    ("neutral", "Рядом со мной сидел слонёнок."),
    ("joy", "Ух ты, живой цыплёнок!"),
    ("calm", "Через дорогу пробежал лосёнок."),
    ("focused", "В правом углу львёнок."),
)


def cases():
    for j, (sty, t) in enumerate(PROMPTS):
        m = re.search(r"\b[а-яё]+ёнок(?=[.?!])", t, re.IGNORECASE)
        word = clean(m[0])
        yield "check", f"c{j}", word, t, {"style": sty, "rate": 1.0, "expression": None}


def save(args, data, voice, total):
    report = {
        "source": voice.identity,
        "profiles": {
            k: digest(args.models / f"voice_{k}.npz")
            for k in (
                "profile",
                "dialogue",
                "reactions",
                "expression",
                "diction",
                "release",
            )
        },
        "readings": digest(args.models / "voice_stress.bin"),
        "training_rows_checked": total,
        "sample_rate": 24000,
        "threads": 1,
        "notes": "Terminal words only. Identical graph, profile, stress and text under both conditions. Previous applies the former extra vowel cue to all hard boundaries. Plain retains it at internal boundaries only. Recognition is an imperfect proxy for articulation.",
        **data,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    for k, r in report["check"]["summary"].items():
        print(k, r, flush=True)


def model(args):
    v = load_voice(args.base, args.models)
    v.diction = Diction.load(args.models / "voice_diction.npz", v.identity)
    v.word_release = Release.load(args.models / "voice_release.npz", v.identity)
    v.front.readings = lookup(args.models / "voice_stress.bin")
    if v.diction is None or v.word_release is None or v.front.readings is None:
        raise ValueError("missing matching voice profiles")
    return v


def run(args):
    v = model(args)
    old = re.compile(r"\b[а-я]+ёнок(?=[.!?])")
    interior = mel_rhythm.DIMINUTIVE
    total = verified_count(
        [(k, t) for k, (_, t) in enumerate(PROMPTS)], args.source, args.reference
    )

    def version(enabled):
        mel_rhythm.DIMINUTIVE = interior if enabled else old

    with patch.object(mel_rhythm, "DIMINUTIVE", old):
        data = evaluate(v, list(cases()), args.listen, "plain", version)
    save(args, data, v, total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--listen", type=Path)
    p.add_argument("--report", type=Path, default=Path("reports/voice_diminutive.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
