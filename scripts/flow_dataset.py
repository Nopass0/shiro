"""A non-overlapping Russian speech syllabus plus one private synthetic prompt.

Produces text, durations for bucketing, and the reference in a private NPZ.
No development utterances or acoustic recordings are copied to the runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import zstandard
from scipy.signal import resample_poly

from bench.nano import EVAL, UNSEEN
from scripts.acoustic_extend import clip
from scripts.get_data import CORPORA, digest
from shira.language import clean
from shira.pronounce import Pronouncer

PROBE = [
    "Я, кажется, поняла, в чём дело. Видишь вот этот кусочек? Его надо чуть-чуть повернуть.",
    "Ты пока рассказывай, я слушаю. Кажется, я нашла нужную строчку!",
    "Можно я ещё одну детальку поставлю, а потом ты попробуешь сам?",
    "Смотри, оказывается, письмо лежало во входящих, прямо под твоим ответом.",
    "Я Широ, приятно познакомиться. Расскажи, как тебя зовут?",
    "У тебя там чайник, что ли, закипел? Слышишь этот свист?",
    "Нет, я всё-таки на тебя немного сержусь.",
    "Слушай, давай остановимся на минутку и подумаем, как это исправить.",
]
BEGINS = [
    "Смотри, тут",
    "Ой, тут",
    "Я вижу, тут",
    "В самом верху",
    "А знаешь, что там? Там",
    "Подожди, там",
    "А у тебя там",
    "Слева",
    "Справа от меня",
    "Если присмотреться, там",
    "Вот тут",
    "Чуть ниже",
    "В правом углу",
    "А в середине",
    "За этим окошком",
]
OBJECTS = [
    "зелёное поле",
    "маленькая кнопка",
    "ещё одна стрелочка",
    "несколько новых писем",
    "другая фотография",
    "пара похожих картинок",
    "совсем другая папка",
    "полоска синего цвета",
    "маленький остров",
    "пустое окно",
    "тоненькая линия",
    "знакомая надпись",
    "ещё одно сообщение",
    "серая точка",
    "маленький чёрный квадратик",
    "опять открыта почта",
    "всё ещё идёт загрузка",
    "следующее задание",
    "фигура другого цвета",
    "очень симпатичный кот",
    "не хватает кусочка",
]
REQUESTS = [
    "Хочешь, я",
    "Давай я",
    "А что, если я",
    "Может, я",
    "Ты не против, если я",
    "А ты пока отдохни, я",
    "Секунду, я",
    "Мне кажется, я",
    "Я кое-что придумала. Я",
    "Сейчас",
    "Ладно, тогда я",
    "Если хочешь, я",
    "Ничего, я",
    "Нет, погоди, я",
    "Знаешь что? Я",
    "Я сначала",
    "Не переживай, я",
]
VERBS = [
    "попробую ещё раз",
    "перепроверю этот ответ",
    "покажу стрелкой",
    "дочитаю до конца",
    "открою соседнюю вкладку",
    "посмотрю внимательнее",
    "соберу картинку",
    "нажму вот сюда",
    "расскажу, что я нашла",
    "поправлю подпись",
    "запомню, как это делается",
    "включу звук",
    "найду твой рисунок",
    "подвину эту деталь вправо",
    "разберусь сама",
    "выделю эту строчку",
    "посмотрю в другую сторону",
    "поищу в переписке",
    "покажу тебе другой способ",
    "верну всё на место",
    "сделаю чуть потише",
    "проверю ещё одну идею",
    "найду начало письма",
    "послушаю, что там за звук",
    "поищу с другого края",
    "помогу тебе с письмами",
    "продолжу собирать",
    "объясню, как я догадалась",
    "обведу карандашом",
    "повторю чуть медленнее",
]
TAIL = [
    "",
    " Видишь?",
    " Ты заметил?",
    " Интересно, правда?",
    " Посмотри.",
    " И что теперь?",
]


def authored():
    for line in Path("data/voice_phrases.tsv").read_text("utf8").splitlines():
        if line and not line.startswith("#"):
            style, text = line.split("\t")
            yield int(style), text, "authored"
    for line in Path("data/dialogue.tsv").read_text("utf8").splitlines():
        if line and not line.startswith("#"):
            _, style, _, text = line.split("\t")
            yield int(style == "bright"), text, "dialogue"
    for file in ("affect", "affect_expression"):
        for line in Path("data", file + ".tsv").read_text("utf8").splitlines():
            if line.startswith("train\t"):
                _, _, options = line.split("\t")
                for part in options.split("|"):
                    x = part.strip()
                    if x and x[-1] not in ".?!":
                        x += (
                            "?"
                            if re.match(
                                r"(?i)^(что|зачем|кто|где|откуда|сколько|почему|ка[кя])\b",
                                x,
                            )
                            else "."
                        )
                    yield 0, x, "turns"


def variations(rng):
    rows = []
    for beginning in BEGINS:
        for item in OBJECTS:
            rows.append((0, beginning + " " + item + "." + rng.choice(TAIL), "screen"))
    for j, beginning in enumerate(REQUESTS):
        for verb in VERBS:
            rows.append(
                (0, beginning + " " + verb + ("?" if j < 5 else "."), "actions")
            )
    rng.shuffle(rows)
    yield from rows


def books(path):
    """Read short prose examples as phonetic material only."""
    for key in ("text", "dialog"):
        p = path / CORPORA[key][-2]
        if not digest(p, CORPORA[key][-1]):
            raise ValueError("need pinned text sources from scripts.get_data")
        with zstandard.open(p, "rt", encoding="utf8") as source:
            for line in source:
                obj = json.loads(line)
                if key == "text":
                    candidates = [obj.get("output"), obj.get("instruction")]
                else:
                    candidates = [r.get("content") for r in obj["messages"][:2]]
                for item in candidates:
                    if not item:
                        continue
                    match = re.search(
                        r"(?:^|(?<=[.?!])\s+)([А-ЯЁ][а-яё, -]{23,89}[.?!])(?:$|\s)",
                        item,
                    )
                    if match:
                        yield 0, match[1], key
                        break


def forms(s):
    return clean(s).replace(" ", "")


def target_size(t, rate):
    letters = sum(c in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя" for c in t)
    breaks = sum(c in ".,?!" for c in t)
    # Time estimate for duration grouping, never used as a target label.
    need = (0.24 + 0.072 * letters + 0.017 * t.count(" ") + 0.16 * breaks) * rate
    return min(704, max(144, round(need * 93.75 / 16) * 16))


def run(folder, output, count=6000, seed=2143, anchor="pick04-3"):
    prep = Pronouncer(Path(".local/models/accent.bin"))
    rng = random.Random(seed)
    reserved = [forms(t) for t in EVAL + UNSEEN + PROBE]

    def order(x):
        return hashlib.sha256(("ru-sound/" + str(seed) + "/" + x).encode()).hexdigest()

    seen = set()
    data = []

    def add(label, text, source):
        short = forms(text)
        if (
            not 12 <= len(short) <= 80
            or len(text.split()) < 3
            or not re.fullmatch(r"[А-Яа-яёЁ,. \-—?!]+", text)
            or ".." in text
        ):
            return
        if short in seen or any(
            t in short or (len(short) >= 22 and short in t) for t in reserved
        ):
            return
        if re.search(
            r"(?i)\b(?:шира|васильевич|нейронка|(?:в|за)?мок|замка|замки|стоит|мука|муку|плачу|атлас|белки|стрелки|копии|должно|пишут|пропасть|вина|почитать)\b",
            text,
        ):
            return
        stressed = prep.stress(text)
        if not stressed or len(stressed) > 128 or re.search(r"[а-яё]{18}", stressed):
            return
        seen.add(short)
        data.append(
            {
                "id": order(short)[:20],
                "text": text,
                "stress": stressed,
                "style": label,
                "source": source,
            }
        )

    for row in authored():
        add(*row)
    prior = data[:]
    special = [r for r in prior if r["source"] in {"authored", "dialogue"}]
    rest = [r for r in prior if r["source"] == "turns"]
    web = list(books(Path("data/raw")))
    # Sample both public sources without depending on file order.
    rng.shuffle(web)
    for item in variations(rng):
        add(*item)
    for row in web:
        add(*row)
        if len(data) >= max(2500, count):
            break
    rest += data[len(prior) :]
    rng.shuffle(rest)
    data = (special + rest)[:count]
    for k, r in enumerate(data):
        r["frames"] = target_size(r["stress"], rng.uniform(0.935, 1.08))
        r["seed"] = rng.randrange(1, 2**30)
        r["split"] = "valid" if int(r["id"][:8], 16) % 25 == 0 else "train"
    assert len({r["id"] for r in data}) == len(data)
    assert not set(map(forms, EVAL + UNSEEN + PROBE)) & {forms(r["text"]) for r in data}
    source, i = anchor.rsplit("-", 1)
    pcm, ref = clip(folder, source, int(i))
    x = resample_poly(pcm.mean(axis=1), 1, 2)
    ref_voice = np.clip(np.rint(x * 32767), -32767, 32767).astype("<i2")
    desc = {
        "speech": data,
        "reference": prep.stress(ref),
        "anchor": anchor,
        "seed": seed,
    }
    raw = json.dumps(desc, ensure_ascii=False, separators=(",", ":")).encode()
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output, manifest=np.frombuffer(raw, dtype="u1"), voice=ref_voice
    )
    print(
        "rows",
        len(data),
        Counter(r["source"] for r in data),
        Counter(r["split"] for r in data),
    )
    print(
        "estimated seconds",
        round(sum(r["frames"] for r in data) / 93.75),
        "bytes",
        output.stat().st_size,
    )
    print("hash", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path, default=Path("data/raw/voice2/batches.npz"))
    p.add_argument("--count", type=int, default=6000)
    p.add_argument("--seed", type=int, default=2143)
    p.add_argument("--anchor", default="pick04-3")
    run(**vars(p.parse_args()))
