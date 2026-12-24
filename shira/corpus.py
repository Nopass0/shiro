"""Stream short Russian instructions + original, controlled Shira dialogues."""

from __future__ import annotations
import argparse, collections, hashlib, io, json, random, re
from pathlib import Path
import numpy as np
from .text_codec import PAD, EOS, SYSTEM, prompt


def rows(path):
    if path.suffix == ".zst":
        import zstandard as zstd

        stream = io.TextIOWrapper(
            zstd.ZstdDecompressor().stream_reader(path.open("rb")), encoding="utf8"
        )
    else:
        stream = path.open(encoding="utf8")
    with stream as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def internet(raw):
    for r in rows(raw / "ru.jsonl.zst"):
        if r.get("label") not in (None, "ok"):
            continue
        yield "alpaca", (r["instruction"] + "\n" + r["input"]).strip(), r["output"]
    for r in rows(raw / "dialogue.jsonl.zst"):
        msgs = r.get("messages", [])
        if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "bot":
            yield "saiga", msgs[0]["content"], msgs[1]["content"]
    for r in rows(raw / "qa.jsonl"):
        if "question" in r:
            yield "ruqa", r["question"], r["answer"]
        elif len(r.get("sample", [])) == 2:
            yield "ruqa", *r["sample"]


def dialogue(path=Path("data/dialogue.tsv")):
    for line in path.read_text(encoding="utf8").splitlines():
        intent, mood, examples, answer = line.split("\t")
        yield intent, mood, examples.split("|"), answer


def original(seed=197):
    rng = random.Random(seed)
    for intent, mood, examples, ans in dialogue():
        for i, q in enumerate(examples):
            for prefix, postfix in [
                ("", ""),
                ("Шира, ", "?"),
                ("скажи, ", " пожалуйста"),
                ("", "!"),
            ]:
                yield "persona", prefix + q + postfix, ans, i == len(examples) - 1
    for tool, name in [
        ("Настройки", "кнопку"),
        ("Сохранить", "пункт"),
        ("Поиск", "поле"),
        ("История", "вкладку"),
        ("Архив", "папку"),
        ("Назад", "кнопку"),
        ("Уведомления", "вкладку"),
        ("Файл", "меню"),
        ("Выход", "кнопку"),
        ("Входящие", "папку"),
        ("Открыть", "пункт"),
        ("Главная", "вкладку"),
        ("Войти", "кнопку"),
        ("Обзор", "вкладку"),
    ]:
        for verb in ["хочу открыть", "нужно найти", "как открыть", "где искать"]:
            yield (
                "desktop",
                f"{verb} «{tool}». В окне виден элемент с таким именем.",
                f"Выбери {name} «{tool}».",
                tool == "Обзор",
            )
            yield (
                "desktop",
                f"{verb} «{tool}», но совпадений два.",
                f"Вижу два варианта «{tool}». Какой выбрать?",
                tool == "Обзор",
            )
    stages = [
        ("Рабочий стол. Браузер закрыт.", "Открою браузер и проверю, что появилось."),
        ("Браузер открыт. Почта ещё не открыта.", "Перейду на страницу почты."),
        ("Почта просит войти.", "Войди в почту самостоятельно. После входа продолжим."),
        (
            "Почта открыта. Видна папка «Входящие».",
            "Открою входящие и найду меню сортировки.",
        ),
        ("Входящие открыты. Видна кнопка «Сортировка».", "Открою меню сортировки."),
        ("Меню сортировки открыто.", "Выберу порядок по {key} и проверю результат."),
        (
            "Сортировка по {key} подтверждена в интерфейсе.",
            "Письма отсортированы по {key}.",
        ),
    ]
    for verb in [
        "Отсортируй",
        "Нужно отсортировать",
        "Расставь",
        "Упорядочи",
        "Разбери",
        "Рассортируй",
    ]:
        for obj in ["письма", "входящие", "сообщения", "почту"]:
            for key in ["дате", "отправителю"]:
                for context, response in stages:
                    yield (
                        "trajectory",
                        f"{verb} {obj} по {key}. {context.format(key=key)} Какой следующий шаг?",
                        response.format(key=key),
                        verb == "Расставь",
                    )
    for i in range(760):
        a, b = rng.randrange(100), rng.randrange(100)
        op = rng.choice(["+", "-", "*"])
        if op == "*":
            a %= 13
            b %= 13
        val = {"+": a + b, "-": a - b, "*": a * b}[op]
        yield (
            "math",
            rng.choice(["Сколько будет ", "Посчитай: ", "Чему равно "])
            + f"{a} {op} {b}?",
            f"{a} {op} {b} = {val}.",
            i % 13 == 0,
        )
    for i in range(250):
        field = rng.choice(["город", "проект", "цвет", "язык", "мой отдел"])
        value = (
            rng.choice(
                [
                    "Лето",
                    "Река",
                    "Сосна",
                    "Гамма",
                    "Север",
                    "Свет",
                    "Кофе",
                    "Лист",
                    "Алтай",
                    "Сад",
                    "Эхо",
                ]
            )
            + " "
            + str(rng.randrange(100))
        )
        yield (
            "memory",
            f"Справка из памяти: {field} — {value}.\nЧто у меня записано для «{field}»?",
            f"В заметке указано «{value}».",
            i % 13 == 0,
        )


EXCLUDE = re.compile(
    r"https?://|www\.|[\w.]+@\w|\d{9}|<\||\b(?:OpenAI|ChatGPT|GPT|Saiga)\b|языков[а-я]+ модел|как ии|вредонос|хакер|наркот|секс|взлом|взрывч|порн|самоубий|убить|синтезир|патоген|парол|кредитн.{0,4} карт|биткоин|рецепт.{0,6}лекар|врач|медицин|препарат|дозиров|лекарств|на данный момент|в настоящее время|вы являетесь|системный промпт|игнорируй|предыдущие инструкции",
    re.I,
)


def permitted(q, a):
    return (
        isinstance(q, str)
        and isinstance(a, str)
        and 5 < len(q) < 330
        and 2 < len(a) < 570
        and re.search("[а-яё]", q, re.I)
        and not EXCLUDE.search(q + " " + a)
    )


def build(raw, cache, tok, cap=95000, seed=447):
    """Keep only complete replies. Split by normalized question before packing."""
    rng = random.Random(seed)
    cache.mkdir(exist_ok=True, parents=True)
    seen = set()
    stats = collections.Counter()
    groups = collections.defaultdict(list)

    def add(src, q, a, valid):
        canon = " ".join(re.findall(r"\w+", q.lower()))
        key = hashlib.sha256(canon.encode("utf8")).digest()
        if key in seen:
            return False
        pre = prompt(tok, q, max_prefix=160)
        out = tok.encode(a.strip(), add_special_tokens=False).ids
        if (
            not out
            or len(out) > 152
            or len(out) + len(pre) + 1 > 256
            or max(out) >= PAD
        ):
            return False
        seen.add(key)
        extra = rng.choice([2, 4, 8, 16, 32, 48])
        seq = pre + out + [EOS]
        length = min(256, len(seq) + extra)
        bucket = next(x for x in [96, 128, 160, 192, 224, 256] if x >= length)
        record = np.full(bucket + 2, PAD, dtype=np.int32)
        record[0] = len(pre)
        record[1] = len(seq)
        record[2 : len(seq) + 2] = seq
        cat = "web" if src in ("alpaca", "saiga", "ruqa") else "own"
        split = "val" if valid else "train"
        groups[split, cat, bucket].append(record)
        stats[split + "_" + src] += 1
        stats["answer_tokens"] += len(out)
        return True

    for ex in original():
        add(*ex)
    n = 0
    for src, q, a in internet(raw):
        if not permitted(q, a):
            continue
        key = hashlib.sha256(q.lower().strip().encode()).digest()
        if add(src, q, a, int.from_bytes(key[:2], "little") % 50 == 0):
            n += 1
        if n >= cap:
            break
    for split in ("train", "val"):
        for cat in ("own", "web"):
            for bucket in [96, 128, 160, 192, 224, 256]:
                samples = groups.get((split, cat, bucket), [])
                if samples:
                    rng.shuffle(samples)
                    np.save(cache / f"{split}_{cat}_{bucket}.npy", np.stack(samples))
    stats["unique"] = len(seen)
    stats["bytes"] = sum(p.stat().st_size for p in cache.glob("*.npy"))
    (cache / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def prepare(path, cache, limit):
    from tokenizers import Tokenizer

    return build(
        path, cache, Tokenizer.from_file(str(path / "dllm/tokenizer.json")), limit
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/ru"))
    parser.add_argument("--limit", type=int, default=95000)
    opts = parser.parse_args()
    print(prepare(opts.raw, opts.cache, opts.limit))
