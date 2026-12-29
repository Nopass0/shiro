"""Fit aggregate evidence using leave-one-prompt-out examples.

Only public prompts, data from training splits and deliberately different
queries are used for fitting. Do not feed the dev and audit sets to training.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np

from bench.answer_fit import TABLE
from shira.answer_bank import cards
from shira.answer_select import HIDDEN, Families, Select
from shira.optim import optimizer
from shira.reply_match import Verifier, matrix, normalize, view
from shira.semantic import Meaning

REPLACE = {
    "солнце": "озеро",
    "небо": "лицо",
    "звёзды": "облака",
    "океан": "дождь",
    "закат": "туман",
    "солнечный": "лунный",
    "звезды": "фонари",
    "луна": "планета",
    "радуга": "молния",
    "снег": "сахар",
    "лед": "корабль",
    "земл": "планет",
    "ветер": "дождь",
    "гром": "шторм",
    "лето": "утро",
    "звук": "свет",
    "эхо": "жужжание",
    "камера": "корабль",
    "вакуум": "тоннель",
    "компьютер": "автомобиль",
    "создать": "переименовать",
    "браузер": "почтовый клиент",
    "созда": "удал",
    "файл": "снимок",
    "буфер": "скорость",
    "нужен": "настроить",
    "включить": "выключить",
    "открыть": "закрыть",
    "показать": "убрать",
    "вкладку": "программу",
    "папку": "ярлык",
    "вложение": "шаблон",
    "файла": "города",
    "новую": "последнюю",
    "расширени": "размер",
    "диска": "ноутбука",
    "микрофон": "наушники",
    "кэш": "роутер",
    "закрытую": "новую",
    "отличается": "связано",
    "успехи": "планы",
    "дубликаты": "пропуски",
    "шахмат": "автомобил",
    "конь": "слон",
    "ходить": "страдать",
    "ладья": "король",
    "дебюта": "эндшпиля",
    "слалома": "бокса",
    "начала": "конца",
    "цвет": "поворот",
    "команду": "фразу",
    "на трассе": "на льду",
    "начале": "конце",
    "ходы": "цвета",
    "голос": "камера",
    "цвета": "размеры",
    "оперативная": "виртуальная",
    "трассе": "столе",
    "прыгать": "свистеть",
    "время": "повороты",
    "игре": "книге",
    "ворот": "ножниц",
    "таблиц": "экзамен",
    "ставить": "получать",
    "выгрузками": "днями",
    "письм": "приложени",
}
OFF_TOPIC = (
    "на телефоне",
    "на айфоне",
    "на мотоцикле",
    "на велосипеде",
    "в макос",
    "в линуксе",
    "вчера",
    "на следующей неделе",
    "после ремонта",
    "при сбое",
    "на фото",
    "на моей фотографии",
    "по английски",
    "в этом файле",
    "в сказке",
    "в другом городе",
    "в старой программе",
    "вчера днём",
    "в твоем отчете",
    "на андроиде",
    "когда я закрыл программу",
    "и зачем нужна мышь",
    "и что будет завтра",
)


def training_questions(tags, qs, src, seed):
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    lines = []
    seen = set()

    def add(s, target=-1, exclude=-1, weight=1.0):
        s = normalize(s)
        if s in seen or (s in qs and target < 0) or len(s) < 6:
            return
        seen.add(s)
        lines.append((s, target, exclude, weight))

    for i, s in enumerate(qs):
        add(s, tags[i], i, 1.9)
        for word, other in REPLACE.items():
            if re.search(r"\b" + word + r"\b", s):
                add(re.sub(r"\b" + word + r"\b", other, s), weight=2.4)
        add(s + " " + rng.choice(OFF_TOPIC), weight=1.3)
        if len(s.split()) > 4:
            off = rng.choice(
                (
                    "могу ли я узнать",
                    "кто знает",
                    "интересно а",
                    "буду рада узнать",
                    "а вот",
                    "скажи пожалуйста",
                    "всё таки",
                )
            )
            add(off + " " + s, tags[i], i, 1.3)
        if len(s.split()) >= 4:
            words = s.split()
            j = rng.randrange(1, len(words))
            if len(words[j]) > 5:
                w = words[j]
                offset = rng.randrange(1, len(w) - 1)
                words[j] = w[:offset] + w[offset + 1 :]
                add(" ".join(words), tags[i], i, 1.1)
    items = pq.read_table(src, columns=["id", "question"]).to_pylist()
    ru = [r["question"] for r in items if r["id"].startswith("russian")]
    for question in rng.sample(ru, 720):
        add(question, weight=0.6)
    return lines


def features(encoder, weights, src, seed):
    samples = list(cards(TABLE))
    qs = [t for _, _, ex in samples for t in ex]
    tags = [i for i, (_, _, ex) in enumerate(samples) for _ in ex]
    families = Families([samples[k][0] for k in tags], qs)
    pair = Verifier(weights)
    with np.load(weights, allow_pickle=False) as index:
        bank = index["prompts"]
    lines = training_questions(tags, qs, src, seed)
    phrases = matrix([k[0] for k in lines], encoder)
    xs = []
    ys = []
    weights = []
    for (s, target, skip, w), emb in zip(lines, phrases, strict=True):
        rows = families.features(
            view(s), emb, bank, pair, active=True, skip=skip, full=True
        )
        for idx, x in rows:
            xs.append(x)
            ys.append(idx == target)
            weights.append(w if idx == target or target < 0 else 0.72)
    return (
        np.asarray(xs, np.float32),
        np.asarray(ys, np.float32),
        np.asarray(weights, np.float32),
        len(lines),
    )


def train(x, y, weights, out, seed, epochs):
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    mu = x.mean(0)
    sd = x.std(0).clip(min=0.008)
    inputs = torch.tensor(((x - mu) / sd).clip(-4, 4))
    labels = torch.tensor(y)
    factors = torch.tensor(weights * np.where(y == 1, 1.35, 1.0), dtype=torch.float32)
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1)
    )
    opt = optimizer("shira", model.parameters(), lr=0.009)
    curve = []
    for i in range(epochs + 1):
        if i % 10 == 0:
            with torch.no_grad():
                pred = model(inputs).flatten()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    pred, labels, weight=factors
                )
                curve.append(round(float(loss), 7))
        if i == epochs:
            break
        for ix in torch.randperm(len(y)).split(384):
            pred = model(inputs[ix]).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                pred, labels[ix], weight=factors[ix]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    w, b, r, p = [v.detach().numpy() for v in model.parameters()]
    np.savez(out, center=mu, scale=sd, w=w, b=b, read=r[0], bias=p)
    logits = Select(out).scores(x)
    return {
        "seed": seed,
        "epochs": epochs,
        "parameters": sum(v.numel() for v in model.parameters()),
        "positives": int(y.sum()),
        "rows": len(y),
        "loss_every_10": curve,
        "optimizer": "shira",
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "size": out.stat().st_size,
        "train_recall_above_1.5": int(((logits >= 1.5) & (y == 1)).sum()),
        "train_bad_above_1.5": int(((logits >= 1.5) & (y == 0)).sum()),
    }


def run(args):
    seed = 41027
    with np.load(args.model / "answer_match.npz", allow_pickle=False) as d:
        if d["digest"].item() != hashlib.sha256(TABLE.read_bytes()).hexdigest():
            raise ValueError("index mismatch")
    x, y, w, n = features(
        Meaning(args.base), args.model / "answer_match.npz", args.tydi, seed
    )
    result = train(x, y, w, args.model / "answer_select.npz", seed, 90)
    result.update(
        {
            "input_questions": n,
            "source": hashlib.sha256(args.tydi.read_bytes()).hexdigest(),
        }
    )
    print(result)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--model", type=Path, default=Path("models"))
    p.add_argument(
        "--tydi",
        type=Path,
        default=Path("data/raw/tydiqa/train-00000-of-00001.parquet"),
    )
    p.add_argument("--report", type=Path, default=Path("reports/answer_select.json"))
    run(p.parse_args())
