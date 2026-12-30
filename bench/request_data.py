"""Prepare a reproducible token-only request corpus and a frozen second view.

The held sets are *only* consulted to ban their keys. No held targets enter
the training data. Store arrays outside the tracked work tree.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from bench.command_sets import cases, token_key
from bench.recollect_data import DIGEST, HF
from shira.examples import KEYS
from shira.plan_data import wording
from shira.plan_tokens import Goal
from shira.router import normalized
from shira.semantic import Meaning

G = Goal
SOURCE = Path(__file__).with_name("request_phrases.tsv")
CONTEXTS = {
    "social",
    "transport",
    "datetime",
    "recommendation",
    "iot",
    "general",
    "qa",
    "cooking",
    "takeaway",
    "weather",
    "music",
    "news",
}
INTRO = (
    (
        "",
        "",
        "",
        "Широ",
        "пожалуйста",
        "Широ пожалуйста",
        "пора",
        "слушай",
        "можно",
        "давай",
        "можешь",
        "мне надо",
        "тогда",
        "будь добра",
        "а сейчас",
        "нужно",
        "попробуй",
        "так",
        "ещё раз",
        "хочу попросить",
        "теперь",
        "вот сейчас",
        "я хочу",
    ),
    ("", "ну давай", "Широ", "если удобно", "окей", "можно ещё", "сможешь"),
)
OUTRO = (
    (
        "",
        "",
        "",
        "пожалуйста",
        "на компьютере",
        "если можешь",
        "прямо сейчас",
        "для меня",
        "тут",
        "там",
        "скорее",
        "на этот раз",
        "мне",
        "снова",
        "если получится",
        "быстро",
    ),
    ("", "", "сейчас пожалуйста", "мне пожалуйста", "вот здесь", "в этот раз"),
)
EXAMPLES = (
    (
        "помоги",
        "мм",
        "тут",
        "здесь",
        "теперь",
        "мне",
        "аккуратно",
        "просто",
        "для начала",
        "пожалуйста",
        "сейчас",
        "вот",
        "сразу",
        "быстро",
        "для меня",
        "там",
    ),
    ("после этого", "тоже", "ещё", "кстати", "сегодня"),
)
COMMENT = (
    (
        "расскажи как {cmd}",
        "почему нельзя {cmd}",
        "что будет если {cmd}",
        "как сделать так чтобы {cmd}",
        "помнишь ты сказала {cmd}",
        "кто предложил {cmd}",
        "видел надпись {cmd}",
        "фраза {cmd} написана с ошибкой",
        "он попросил {cmd}",
        "объясни что значит {cmd}",
        "там в инструкции {cmd}",
        "мы вчера обсуждали {cmd}",
        "что означает {cmd}",
        "как произнести {cmd}",
        "я сказал {cmd} а он не услышал",
        "в сообщении было {cmd}",
        "ты понимаешь слова {cmd}",
        "переведи выражение {cmd}",
    ),
    (
        "мне интересно что значит {cmd}",
        "сосед написал {cmd}",
        "если сказать {cmd} что будет",
        "о чём речь в инструкции {cmd}",
        "вопрос по поводу {cmd}",
        "что такое {cmd}",
    ),
)
DENIAL = (
    (
        "не {cmd}",
        "сейчас не {cmd}",
        "прошу не {cmd}",
        "только не {cmd}",
        "не стоит {cmd}",
        "не нужно {cmd}",
        "больше не {cmd}",
        "пока не {cmd}",
        "не надо {cmd}",
        "запрещаю {cmd}",
        "{cmd} не нужно",
        "{cmd} не надо",
        "{cmd} пока не стоит",
        "{cmd} запрещено",
        "я передумал не {cmd}",
        "ты не должна {cmd}",
        "обойдёмся без {cmd}",
    ),
    (
        "не хочу чтобы ты {cmd}",
        "сегодня не {cmd}",
        "нельзя {cmd}",
        "{cmd} я не просил",
        "{cmd} не хочу",
        "не планирую {cmd}",
    ),
)
PRESENT = (
    (
        "что не так с {cmd}",
        "система пишет {cmd}",
        "{cmd} уже есть",
        "{cmd} было недавно",
        "мне нравится {cmd}",
        "{cmd} это удобно",
        "я знаю про {cmd}",
        "расскажи о {cmd}",
        "раньше тут было {cmd}",
        "тут написано {cmd}",
        "{cmd} это не вопрос",
    ),
    ("можно подробнее про {cmd}", "изучаю {cmd}", "спасибо за {cmd}"),
)
# These targets are descriptive phrases. Use them to create non-requests
# sharing almost all vocabulary with an action.
SUBJECTS = [
    "кнопка",
    "ввод в поле",
    "нажатие на клавишу",
    "почта",
    "письмо",
    "черновик письма",
    "черновик",
    "таблица",
    "папка",
    "файл",
    "выбор в списке",
    "прокрутка",
    "вкладка",
    "графа",
    "поиск в тексте",
    "сортировка",
    "память",
    "поиск в интернете",
    "запоминание",
    "редактирование",
    "буфер обмена",
    "пауза",
    "блокнот",
    "калькулятор",
    "проводник",
    "браузер",
    "письма",
    "запись в память",
    "сочетание клавиш",
    "шахматы",
    "окно",
    "команда",
    "экран",
    "голос",
    "воспроизведение звука",
    "игра",
    "запоминание имён",
    "новый навык",
    "два клика",
    "сигнал",
]


def phrases():
    out = {}
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        name, train, valid = line.split("\t")
        out[G[name]] = train.split("|"), valid.split("|")
    assert set(out) == set(G)
    return out


def external(part):
    import pyarrow.parquet as pq

    from scripts.get_vision import download

    p = Path("data/raw/massive") / (part + ".parquet")
    download(HF + "/" + part + "/0000.parquet", p, DIGEST[part])
    table = pq.read_table(p, columns=["utt", "scenario"])
    meta = json.loads(table.schema.metadata[b"huggingface"])
    names = meta["info"]["features"]["scenario"]["names"]
    return [
        t
        for t, idx in zip(
            table["utt"].to_pylist(), table["scenario"].to_pylist(), strict=True
        )
        if names[idx] in CONTEXTS
    ]


def generate(valid, templates):
    i = int(valid)
    rng = random.Random(17019 + i)

    def build(label):
        if not valid and rng.random() < 0.27:
            return wording(rng, label, False)
        return rng.choice(templates[label][i]).format(
            k=rng.choice(KEYS), x="метка", y="указание"
        )

    def decorate(cmd):
        if rng.random() < 0.43:
            # Never add an adverb into a quoted slot.
            words = cmd.split()
            if len(words) > 1:
                words.insert(rng.randrange(1, len(words)), rng.choice(EXAMPLES[i]))
                cmd = " ".join(words)
        return " ".join((rng.choice(INTRO[i]), cmd, rng.choice(OUTRO[i]))).strip()

    for label, pair in templates.items():
        for pattern in pair[i]:
            yield pattern.format(k="Enter", x="метка", y="указание"), label, "seed"
    for _ in range(3000 if valid else 36000):
        label = rng.choice(list(G))
        yield decorate(build(label)), label, "positive"
    for _ in range(950 if valid else 8500):
        goal = rng.choice([x for x in G if x not in (G.CHAT, G.STOP, G.WAIT)])
        cmd = build(goal)
        if rng.random() < 0.2:
            cmd = rng.choice(PRESENT[i]).format(cmd=rng.choice(SUBJECTS))
        else:
            template = rng.choice(DENIAL[i] if rng.random() < 0.56 else COMMENT[i])
            cmd = template.format(cmd=cmd)
        yield rng.choice(("", "", "", "Широ ", "смотри ")) + cmd, G.CHAT, "counter"
    for text in external("validation" if valid else "train"):
        yield text, G.CHAT, "massive"


def disjoint():
    inputs = cases()
    reserved = [q for samples in inputs.values() for _, q in samples]
    seen_ids = {token_key(s) for s in reserved}
    seen_names = {normalized(s) for s in reserved}
    counts = Counter()
    templates = phrases()
    rows = []
    for valid in (True, False):
        for text, goal, origin in generate(valid, templates):
            key = token_key(text)
            label = normalized(text)
            if not label or key in seen_ids or label in seen_names:
                counts["excluded_or_duplicate"] += 1
                continue
            seen_ids.add(key)
            seen_names.add(label)
            counts[("dev_" if valid else "train_") + origin] += 1
            rows.append((key, label, int(goal), valid, origin))
    rows.sort(key=lambda row: len(row[1]))
    return rows, counts


def prepare(path, model):
    rows, counts = disjoint()
    keys, texts, goals, split, origin = zip(*rows, strict=True)
    ids = (
        np.frombuffer(b"".join(keys), dtype="<i8")
        .reshape(len(rows), -1)
        .astype(np.int16)
    )
    frozen = Meaning(model)
    print(len(ids), counts, flush=True)
    vectors = []
    for i in range(0, len(rows), 128):
        vectors.append(frozen.encode(texts[i : i + 128]).astype(np.float16))
        if i % 6400 == 0:
            print("encoded", i, flush=True)
    names = np.array(
        [0 if x == "massive" else 1 if x == "counter" else 2 for x in origin],
        dtype=np.uint8,
    )
    whole = np.concatenate(vectors)
    assert np.isfinite(whole).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=ids, labels=goals, dev=split, source=names, features=whole)
    info = {
        "counts": dict(counts),
        "queries": len(keys),
        "ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "embedding_sha256": hashlib.sha256(whole.tobytes()).hexdigest(),
        "phrases_sha256": hashlib.sha256(
            SOURCE.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "external": {"train": DIGEST["train"], "validation": DIGEST["validation"]},
        "feature_dtype": "float16",
    }
    path.with_suffix(".json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path(".local/models"))
    ap.add_argument("--output", type=Path, default=Path("runs/relay/requests.npz"))
    args = ap.parse_args()
    prepare(args.output, args.base)
