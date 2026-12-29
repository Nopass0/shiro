"""Compare two cl15 desktop streams on Russian speech and internal boundaries.

The evaluation uses the shipped automatic speech path with fixed style labels.
Text is authored for the test, with no recorded prompts or external tools.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bench.playout import CASES
from bench.voice_articulation import synthesize
from bench.voice_challenge import Judge, score, summarize, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_link import Clock, group, transitions
from shira.mel_dialogue import Dialogue
from shira.mel_profile import VoiceProfile
from shira.mel_reactions import Reactions, select
from shira.mel_sampler import DesktopVoice

DEVELOPMENT = (
    ("words", "neutral", "Я поняла. Сейчас посмотрю. А вот и письмо."),
    ("retry", "calm", "Почти готово. Нет, подожди. Я пропустила один адрес."),
    ("cat", "playful", "Ой, смотри! Тут котёнок. Он уснул на твоей клавиатуре."),
    ("relief", "joy", "Получилось! Я успела. Смотри, всё на месте."),
    ("support", "calm", "Я рядом. Не спеши. Скажи, когда захочешь продолжить."),
    *[r for r in CASES if r[0] in ("hello", "greeting", "people")],
)

CHECK = (
    ("shiro", "neutral", "Это Ши́ро. Я пока проверяю подписи. Подожди минутку."),
    ("meet", "joy", "Привет! Я Ши́ро. Хочешь, я покажу тебе, что умею?"),
    (
        "called",
        "calm",
        "Меня зовут Широ. Я запомнила, что по вечерам тебе удобнее говорить тихо.",
    ),
    (
        "shiro_work",
        "serious",
        "Я Широ. Сейчас на экране нет открытых документов. Начнём с папки?",
    ),
    ("mail", "neutral", "Антон ждёт один ответ. Я оставила для тебя черновик."),
    ("missing", "focused", "В списке лишний адрес. Мы добавили один адрес дважды."),
    (
        "date",
        "calm",
        "Давай сверим даты. Договор от восьмого марта, а счёт от второго апреля.",
    ),
    (
        "ordinal",
        "neutral",
        "Здесь пусто. Листай дальше. После пятого письма есть вложение.",
    ),
    ("delay", "serious", "Сначала сохрани работу. Только потом можно закрывать окно."),
    ("word", "curious", "Сначала я заметила пятно. А потом поняла, что это остров."),
    ("duck", "playful", "Какой маленький утёнок! Смотри, он один поплыл к мосту."),
    ("kitten", "calm", "Под столом спрятался котёнок. Слышишь, как он мурлычет?"),
    ("chess", "joy", "Смотри! Ферзь свободен. Теперь можно поставить мат."),
    ("not_now", "annoyed", "Опять не туда. Погоди. Я хочу ещё раз проверить этот ход."),
    (
        "forget",
        "sad",
        "Мне жаль. Я забыла напомнить тебе про звонок. Давай запишем время.",
    ),
    ("chance", "curious", "Дашь подсказку? Скажи хотя бы, с какой стороны начинать."),
    ("quiet", "calm", "Я подожду. Возвращайся, когда будешь готов. Никуда не спешим."),
    (
        "lost",
        "neutral",
        "Окно закрылось. Сейчас найду его. Кажется, оно просто свёрнуто.",
    ),
    ("surprise", "surprised", "Серьёзно? Один ход? Как ты это сделал?"),
    (
        "cloud",
        "playful",
        "Нашла! Видишь маленькое облако? Вот там и прятался последний кусочек.",
    ),
    (
        "formula",
        "focused",
        "Формула верна. Ошибка в сумме. Сравню две последние строки.",
    ),
    (
        "save",
        "serious",
        "Я остановилась. Файл не изменился. Скажи, если нужно сделать копию.",
    ),
    (
        "breath",
        "neutral",
        "Я обвела место, где заканчивается первая дорожка. Теперь поверни камеру чуть влево. Видишь, за деревьями начинается вторая?",
    ),
    (
        "report",
        "neutral",
        "Всё готово. Я сверила даты и суммы, а потом нашла два одинаковых письма. Одно из них отправили вчера, второе пришло только сегодня.",
    ),
)


class Turn:
    def __init__(self, voice):
        self.voice = voice
        self.synth = voice.synth

    def stream(self, text, mode, seed=None):
        return self.voice.stream(text, style=mode, seed=seed)


def measure(rows):
    return {
        **summarize(rows),
        "junctions": group([m for r in rows for m in r["junctions"]]),
        "late_if_started_immediately": sum(
            r["required_ms"] > r["first_ms"] + 0.01 for r in rows
        ),
    }


def paired(rows):
    out = []
    for a, b in zip(rows["plain"], rows["flow"], strict=True):
        pre, post = a["junctions"], b["junctions"]
        if not pre or [v["kind"] for v in pre] != [v["kind"] for v in post]:
            continue
        out.extend(zip(pre, post, strict=True))
    report = {"n": len(out)}
    for k in ("step_st", "step_db", "unvoiced_ms"):
        if out:
            x, y = np.array([[abs(r[k]), abs(s[k])] for r, s in out]).T
            report[k] = {
                "medians": np.median([x, y], axis=1).round(3).tolist(),
                "decreased": int(np.sum(x > y)),
                "increased": int(np.sum(y > x)),
            }
    return report


def run(args):
    if args.no_balance:

        def off(plain, spans, q):
            return np.zeros(2 * len(q), "f")

        with patch("shira.mel_dialogue.balance", off):
            return compare(args)
    return compare(args)


def compare(args):
    voice = DesktopVoice(args.base, threads=1, calibrated=False, fluent=False)
    folder = args.models
    source = voice.identity
    voice.profile = VoiceProfile.load(folder / "voice_profile.npz", source)
    voice.dialogue = Dialogue.load(folder / "voice_dialogue.npz", source)
    voice.reactions = Reactions.load(folder / "voice_reactions.npz", source)
    if not all([voice.profile, voice.dialogue, voice.reactions]):
        raise ValueError("compatible profiles required for this comparison")
    train = verified_count([(s, t) for _, s, t in CHECK], args.source, args.reference)
    clock = Clock(voice.synth)
    judge = Judge()
    if args.listen:
        args.listen.mkdir(parents=True, exist_ok=True)
    report = {
        "source": source,
        "profile_hashes": {
            s: digest(folder / f"voice_{s}.npz")
            for s in ("profile", "reactions", "dialogue")
        },
        "training_rows_checked_against_check_only": train,
        "sample_rate": 24000,
        "balance": not args.no_balance,
        "threads": 1,
        "notes": "Paired style-only turns. No event or intent override. Text is authored in both groups. Only the check group was held out during development. Speech recognition uses normalized input without combining accents. 220 ms in the ASR retry and 200 ms of silence at the end of listening copies are excluded from timing and acoustic measurements.",
    }
    for part, cases in [("development", DEVELOPMENT), ("check", CHECK)]:
        rows = {"plain": [], "flow": []}
        for i, (name, style, text) in enumerate(cases):
            if select(text, style):
                raise ValueError("junction clock needs unshifted speech")
            ref = "".join(
                ch for ch in unicodedata.normalize("NFC", text) if ch != "\u0301"
            )
            for key in list(rows)[:: 1 if i % 2 == 0 else -1]:
                voice.connected = key == "flow"
                clock.records.clear()
                x, times = synthesize(Turn(voice), text, style)
                if args.listen:
                    sf.write(
                        args.listen / f"{name}-{key}.wav", np.pad(x, (0, 4800)), 24000
                    )
                rows[key].append(
                    {
                        "case": name,
                        "style": style,
                        "text": text,
                        "junctions": transitions(x, clock.records),
                        **score(judge, ref, x),
                        **times,
                    }
                )
            print(
                part,
                name,
                [(rows[k][-1]["errors"], rows[k][-1]["errors_220"]) for k in rows],
                flush=True,
            )
        report[part] = {
            "summary": {key: measure(r) for key, r in rows.items()},
            "paired": paired(rows),
            "rows": rows,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf8",
        )
        print(json.dumps(report[part]["paired"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--listen", type=Path)
    parser.add_argument("--no-balance", action="store_true")
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_rhythm.json")
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
