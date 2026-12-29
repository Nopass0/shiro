"""Paired measurements on new dialogue and paragraph-length speech.

Synthesize the complete client stream. Record frame locations by observing
the prior's ordinary letter indices in the benchmark, without modifying them.
Each benchmark text is checked against all original cl15 training examples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_articulation import synthesize
from bench.voice_challenge import Judge, paired, score, summarize, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_continuity import levels, mono, pitch_track
from shira.articulation import lead
from shira.mel_dialogue import Dialogue
from shira.mel_profile import VoiceProfile
from shira.mel_sampler import DesktopVoice

# One expression per turn. The long cases also force at least one 112-character
# context rollover. No recording or reference text is used during synthesis.
DIALOGUE = (
    ("joy", "Ура, мы победили! Пойдём отмечать?"),
    ("playful", "Ого, а ты быстро учишься! Научишь меня так же?"),
    ("playful", "Ага, попался! Опять решил спрятаться в углу?"),
    ("calm", "Можешь закрыть глаза. Я тихонько дочитаю эту историю."),
    ("surprised", "Ой, какой пушистый! Как зовут твоего котёнка?"),
    ("annoyed", "Ну вот, опять опоздала! Теперь придётся ждать до вечера."),
    ("joy", "Смотри, мы успели вовремя! А я уже волновалась."),
    ("serious", "Остановись на минуту. Мне кажется, в письме перепутали адреса."),
    ("curious", "Правда? Мне тоже интересно, откуда он об этом узнал."),
    ("neutral", "Привет, меня зовут Широ. Чем займёмся сегодня вечером?"),
    ("focused", "Я открыла папку с фотографиями. Здесь три одинаковых снимка."),
    ("playful", "А картинка неплохая! Смотри, здесь даже радуга видна."),
    ("calm", "Можем вернуться к этому позже. Я пока подожду."),
    ("serious", "Сумма внизу не совпадает с итогом. Проверю остальные строки."),
    ("annoyed", "Как же я это пропустила! Ладно, ещё один раз."),
    ("neutral", "Фонари за окном уже погасли. В комнате стало совсем темно."),
    ("joy", "Ура! Нашлось последнее письмо, теперь список полный."),
    ("playful", "Да ладно, я пошутила. Конечно, давай ещё одну партию!"),
    ("calm", "Хорошо, я побуду рядом. Скажи, когда захочешь продолжить."),
    ("focused", "Записала встречу на четверг. Осталось уточнить номер комнаты."),
    ("curious", "Ты слышал эту мелодию раньше? Я пытаюсь вспомнить, где её играли."),
    ("neutral", "Пока мы искали дорогу, пошёл снег. Следы стали почти незаметными."),
    ("annoyed", "Опять всё исчезло. Попробую открыть старую копию."),
    ("sad", "Жаль, что ты уходишь. Я хотела показать тебе ещё кое-что."),
    ("joy", "Неужели всё готово? Здорово, тогда можно отдохнуть!"),
    ("surprised", "Ого, здесь целый город! Сколько времени ты его строил?"),
    ("playful", "Ага, вот ты где! Я тебя повсюду искала."),
    ("focused", "Я отметила важные письма. Сначала посмотри на самое верхнее."),
    ("serious", "Предупреждаю, это займёт несколько минут. У тебя есть время?"),
    ("neutral", "Ветер стих. На воде остались только мелкие круги от дождя."),
    ("calm", "Я здесь. Говори потише, если тебе так спокойнее."),
    ("joy", "Ура, она поехала! Теперь надо научиться поворачивать."),
)
PARAGRAPHS = (
    (
        "playful",
        "Вот и моя очередь. Давай начнём с самого интересного! Видишь маленькую деталь у края картинки? Если повернуть её вправо, получится крыша дома.",
    ),
    (
        "focused",
        "Я собрала документы за прошлую неделю. В двух таблицах отличаются даты, а в третьей не сходится сумма. Начну с первой и отмечу строки, которые нужно проверить.",
    ),
    (
        "neutral",
        "К вечеру на берегу стало тихо. Прямо перед нами стоял старый маяк, и наверху уже горел свет. Вдалеке послышался гул мотора, затем из тумана выплыла лодка.",
    ),
    (
        "serious",
        "Проверим ещё раз, кому адресовано это сообщение. В списке два человека с одинаковой фамилией. Если выбрать неправильный адрес, письмо попадёт к другому человеку.",
    ),
    (
        "calm",
        "Послушай, как за окном шумят деревья. Мы можем просто посидеть здесь, никуда не торопясь. А если захочешь поговорить, расскажи мне, как прошёл твой день.",
    ),
    (
        "joy",
        "У нас получилось! Я даже не ожидала, что мы справимся так быстро. Помнишь, сколько времени ушло в прошлый раз? А теперь осталось убрать лишние детали и сохранить картинку.",
    ),
    (
        "annoyed",
        "Погоди, я случайно открыла вторую копию. Обидно, ведь я уже всё проверила! Сейчас закрою лишнее окно, найду нужную версию и начну с того места, где остановилась.",
    ),
    (
        "curious",
        "Интересно, почему здесь столько разных ключей? Один подходит к двери, второй открывает маленький ящик в углу. А третий, кажется, от того самого сундука под лестницей.",
    ),
)


class Clock:
    def __init__(self, net):
        self.original = net.prior
        self.condition = net._condition
        self.records = []
        net._condition = self.capture
        net.prior = self

    def run(self, outputs, inputs):
        self.idx = inputs["indices"][0]
        return self.original.run(outputs, inputs)

    def capture(self, text, style, stop):
        result = self.condition(text, style, stop)
        if result is not None:
            plain = lead(text).replace("+", "")
            n = result[0]
            spans = np.bincount(self.idx[:n], minlength=len(plain))
            assert int(spans.sum()) == n
            self.records.append((plain, spans, len(result) > 3))
        return result


def positions(records):
    """Locate sentence breaks, distinguishing decoder windows from punctuation."""
    offset = 0
    for index, (plain, spans, _) in enumerate(records):
        end = offset + np.cumsum(spans)
        for i, c in enumerate(plain[:-1]):
            if c not in ".!?" or plain[i + 1] != " ":
                continue
            frame = (end[i] - spans[i] + end[i + 1]) * 0.5
            yield float(frame), c, False
        offset = int(end[-1]) - 1
        if index + 1 < len(records):
            yield float(offset), plain[-1], True


def transitions(pcm, records):
    sig = mono(pcm, 24000)
    level, threshold = levels(sig)
    f = pitch_track(sig, threshold)
    voiced = np.flatnonzero(np.isfinite(f) & (f >= 120) & (f < 450))
    out = []
    for location, c, seam in positions(records):
        hop = round(location * 256 / 240 - 2)
        left = voiced[(hop - 65 <= voiced) & (voiced < hop)][-16:]
        right = voiced[(hop <= voiced) & (voiced < hop + 65)][:16]
        if min(len(left), len(right)) < 5:
            continue
        hz1, hz2 = float(np.median(f[left])), float(np.median(f[right]))
        out.append(
            {
                "kind": c,
                "rollover": seam,
                "ms": round(location * 256 / 24, 2),
                "left_hz": round(hz1, 2),
                "right_hz": round(hz2, 2),
                "step_st": round(12 * np.log2(hz2 / hz1), 3),
                "step_db": round(
                    float(np.median(level[right]) - np.median(level[left])), 3
                ),
                "unvoiced_ms": int(right[0] - left[-1] - 1) * 10,
            }
        )
    return out


def group(junctions):
    out = {}
    for label, items in {
        "all": junctions,
        "declarative": [r for r in junctions if r["kind"] in ".!"],
        "question": [r for r in junctions if r["kind"] == "?"],
        "rollover": [r for r in junctions if r["rollover"]],
    }.items():
        if not items:
            continue
        out[label] = {
            "n": len(items),
            **{
                k: np.percentile(np.abs([r[k] for r in items]), [50, 90])
                .round(3)
                .tolist()
                for k in ("step_st", "step_db", "unvoiced_ms")
            },
        }
    return out


def summary(rows):
    return {
        **summarize(rows),
        "junctions": group([q for r in rows for q in r["junctions"]]),
        "breaths": sum(r["breaths"] for r in rows),
    }


def contrast(a, b):
    # Keep whole utterances together when resampling paragraph junctions.
    result = paired(a, b)
    rand = np.random.default_rng(182)
    for field in ("step_st", "step_db", "unvoiced_ms"):
        diff = []
        for x, y in zip(a, b, strict=True):
            u, v = x["junctions"], y["junctions"]
            if not u or len(u) != len(v):
                continue
            diff.append(
                np.mean(
                    [abs(j[field]) - abs(i[field]) for i, j in zip(u, v, strict=True)]
                )
            )
        if diff:
            values = rand.choice(diff, (5000, len(diff))).mean(axis=1)
            result[field] = {
                "n": len(diff),
                "mean": round(float(np.mean(diff)), 4),
                "interval": np.percentile(values, [2.5, 97.5]).round(4).tolist(),
            }
    return result


def run(args):
    all_cases = DIALOGUE + PARAGRAPHS
    count = verified_count(all_cases, args.source, args.reference)
    agent = DesktopVoice(args.base, threads=1, calibrated=False)
    agent.profile = VoiceProfile.load(args.profile, agent.identity)
    adapter = Dialogue.load(args.dialogue, agent.identity)
    if not adapter or not agent.profile:
        raise ValueError("matching graphs and profiles required")
    judge = Judge()
    clock = Clock(agent.synth)
    records = {"profile2": [], "profile3": []}
    if args.listen:
        args.listen.mkdir(parents=True, exist_ok=True)
    for i, (style, text) in enumerate(all_cases):
        for name in list(records)[:: 1 if i % 2 else -1]:
            agent.dialogue = adapter if name == "profile3" else None
            clock.records.clear()
            x, t = synthesize(agent, text, style)
            marks = transitions(x, clock.records)
            if args.listen:
                sf.write(
                    args.listen / f"{i + 1:02}-{name}.wav", np.pad(x, (0, 4800)), 24000
                )
            r = score(judge, text, x)
            records[name].append(
                {
                    "index": i + 1,
                    "style": style,
                    "text": text,
                    "junctions": marks,
                    "breaths": sum(b for _, _, b in clock.records),
                    **t,
                    **r,
                }
            )
        print(i + 1, style, len(marks), flush=True)
    report = {
        "training_rows": count,
        "source": agent.identity,
        "profile2": digest(args.profile),
        "profile3": digest(args.dialogue),
        "sample_rate": 24000,
        "threads": 1,
        "rows": records,
    }
    for key, sl in (
        ("dialogue", slice(0, len(DIALOGUE))),
        ("long", slice(len(DIALOGUE), None)),
        ("all", slice(None)),
    ):
        a, b = [x[sl] for x in records.values()]
        report[key] = {
            "profile2": summary(a),
            "profile3": summary(b),
            "paired": contrast(a, b),
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(report["all"], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--profile", type=Path, default=Path("models/voice_profile.npz"))
    p.add_argument("--dialogue", type=Path, default=Path("models/voice_dialogue.npz"))
    p.add_argument("--report", type=Path, default=Path("reports/voice_link.json"))
    p.add_argument("--listen", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
