"""Обучение двухстороннего рекуррентного разметчика инструкций Ши́ро."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shira.office_request import LEXICON, encode, predict
from shira.optim import ShiraStep

TRAIN = (
    ("заказы", "число заявок", "количество заказов", "заказов", "заявки по почте"),
    ("объём", "объем поставок", "штуки", "общий объём", "объём по позициям"),
    ("сумму", "итоговую сумму", "выручку", "сумму в рублях", "сумму из письма"),
    ("сводку", "сводку из письма", "отчёт", "краткий обзор", "сводку для уточнения"),
    ("черновик", "ответ", "черновик ответа", "ответ на письмо", "ответ для директора"),
    ("записку", "записку в Word", "справку", "файл DOCX", "записку для меня"),
)
HELD = (
    ("заказы по реестру", "количество заявок"),
    ("объём по строкам", "весь объём"),
    ("стоимость", "общую выручку"),
    ("обзор из вложения", "отчет по проекту"),
    ("черновой ответ", "черновик для проверки"),
    ("записку в ворде", "справку для коллег"),
)
YES = (
    (
        "сверь {}",
        "пересчитай {}",
        "оставь {}",
        "проверь {}",
        "включи {}",
        "сравни {}",
        "мне нужны {}",
        "учти {}",
        "{}",
        "не забудь {}",
    ),
    (
        "открой {}",
        "покажи {}",
        "прочти {}",
        "хочу {}",
        "нужна {}",
        "посмотри {}",
        "нужен {}",
        "ещё {}",
        "не забудь {}",
    ),
    (
        "подготовь {}",
        "напиши {}",
        "нужен {}",
        "сделай {}",
        "и {}",
        "составь {}",
        "сохрани {}",
        "не забудь {}",
    ),
    (
        "подготовь {}",
        "создай {}",
        "сделай {}",
        "оформи {}",
        "нужна {}",
        "сохрани {}",
        "еще {}",
        "не забудь {}",
    ),
)
NO = (
    (
        "не сверяй {}",
        "пропусти {}",
        "без {}",
        "исключи {}",
        "{} не нужны",
        "{} не включай",
        "{} не учитывай",
        "кроме {}",
    ),
    (
        "без {}",
        "не показывай {}",
        "пропусти {}",
        "не открывай {}",
        "{} не нужна",
        "{} не нужна мне",
        "{} не показывай",
    ),
    (
        "без {}",
        "не пиши {}",
        "не делай {}",
        "{} не нужен",
        "{} не надо",
        "не готовь {}",
        "{} не делай",
        "не создавай {}",
    ),
    (
        "не создавай {}",
        "без {}",
        "{} не нужна",
        "не делай {}",
        "не сохраняй {}",
        "не готовь {}",
        "{} не пиши",
    ),
)
OPEN = (
    "",
    "Широ, ",
    "В учебной почте ",
    "Разбери учебную смену и ",
    "Из учебного письма ",
    "В браузере найди последнее письмо. ",
    "Из вложения ",
)
JOIN = (", ", ". ", ", затем ", ", а ", "; ", " потом ", " и ", " а ", " ")
START = 518293


def sample(rng, held):
    set_ = HELD if held else TRAIN
    selected = rng.randint(1, 7)
    groups = []

    def include(bit, sentence, positive):
        groups.append((sentence, set(bit), positive))

    terms = [rng.choice(set_[i]) for i in range(6)]
    for use in (True, False):
        ids = [
            i
            for i in range(3)
            if bool(selected & (1 << i)) == use and (use or rng.random() < 0.40)
        ]
        rng.shuffle(ids)
        while ids:
            take = rng.randint(1, len(ids))
            subset, ids = ids[:take], ids[take:]
            items = rng.choice((" и ", ", ", " плюс ", " ")).join(
                terms[i] for i in subset
            )
            include(subset, rng.choice((YES if use else NO)[0]).format(items), use)
    for i in range(3, 6):
        if rng.random() < 0.31:
            continue
        positive = bool(rng.randint(0, 1))
        template = rng.choice((YES if positive else NO)[i - 2])
        include([i], template.format(terms[i]), positive)
    if rng.random() < 0.48:
        include(
            [],
            rng.choice(
                (
                    "книгу сохрани",
                    "сохрани таблицу",
                    "запиши новый XLSX",
                    "сделай книгу",
                )
            ),
            True,
        )
    if rng.random() < 0.27:
        groups = [g for g in groups if not g[1].intersection((3, 4, 5))]
        subset = rng.sample([3, 4, 5], rng.choice([2, 3]))
        value = bool(rng.randint(0, 1))
        stem = (
            rng.choice(("подготовь {}", "сделай {}", "открой {}", "добавь {}", "{}"))
            if value
            else rng.choice(("без {}", "не надо {}", "{} не делай", "не готовь {}"))
        )
        include(subset, stem.format(" и ".join(terms[i] for i in subset)), value)
    rng.shuffle(groups)
    words, target = [], []
    prefix = rng.choice(OPEN)
    sentence = ""
    for idx, (segment, ids, positive) in enumerate(groups):
        piece = (prefix if idx == 0 else rng.choice(JOIN)) + segment
        sentence += piece
        tokens = encode(piece)
        for token in tokens:
            assert token > 6 or token - 1 in ids, (token, ids, piece)
            words.append(token)
            target.append(int(positive) if token <= 6 else -1)
    assert encode(sentence) == words
    return sentence, words, target


def data(seed, size, held):
    rng = random.Random(seed)
    records = [sample(rng, held) for _ in range(size)]
    length = max(len(w) for _, w, _ in records)
    x = torch.zeros((size, length), dtype=torch.int64)
    y = torch.full_like(x, -1)
    for j, (_, words, target) in enumerate(records):
        x[j, : len(words)] = torch.tensor(words)
        y[j, : len(words)] = torch.tensor(target)
    return records, x, y


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(len(LEXICON) + 2, 14, padding_idx=0)
        self.encoder = nn.RNN(14, 22, batch_first=True, bidirectional=True, bias=False)
        self.head = nn.Linear(44, 2)

    def forward(self, x):
        return self.head(self.encoder(self.words(x))[0])

    def export(self):
        values = {
            "embedding": self.words.weight.detach().numpy(),
            "output": self.head.weight.detach().numpy(),
            "offset": self.head.bias.detach().numpy(),
        }
        for ending in ("", "_reverse"):
            values["input" + ending] = (
                getattr(self.encoder, "weight_ih_l0" + ending).detach().numpy()
            )
            values["hidden" + ending] = (
                getattr(self.encoder, "weight_hh_l0" + ending).detach().numpy()
            )
            values["bias" + ending] = np.zeros(22, dtype=np.float32)
        return values


def evaluate(logits, y):
    matches = logits.argmax(-1) == y
    prob = torch.softmax(logits, -1).amax(-1)
    passed = (matches | (y < 0)).all(1)
    confident = ((prob >= 0.92) | (y < 0)).all(1)
    return {
        "total": len(y),
        "correct": int(passed.sum()),
        "abstain": int((~confident).sum()),
        "confident_wrong": int((~passed & confident).sum()),
        "tokens": int((y >= 0).sum()),
        "missed": int((~matches & (y >= 0)).sum()),
    }


def train(path):
    torch.manual_seed(START)
    torch.set_num_threads(1)
    train, x, y = data(START, 9800, False)
    _, valid, ref = data(START + 1, 1400, False)
    net = Reader()
    optimizer = ShiraStep(net.parameters(), lr=0.006)
    log = []
    key = None
    for epoch in range(1, 19):
        for ix in torch.randperm(len(x)).split(80):
            z = net(x[ix])
            loss = nn.functional.cross_entropy(
                z.flatten(0, 1), y[ix].flatten(), ignore_index=-1
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        with torch.no_grad():
            info = evaluate(net(valid), ref)
            info["epoch"] = epoch
            log.append(info)
            print(info, flush=True)
            rank = (8 * info["confident_wrong"] + info["abstain"], info["missed"])
            if key is None or rank < key:
                key = rank
                saved = {k: v.copy() for k, v in net.export().items()}
                state = {k: v.clone() for k, v in net.state_dict().items()}
                best = epoch
    net.load_state_dict(state)
    held, tx, ty = data(START + 3, 1400, True)
    with path.open("xb") as f:
        np.savez_compressed(f, **saved)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with torch.no_grad():
        out = net(tx)
        scores = evaluate(out, ty)
        for row, (_, words, _) in enumerate(held[:256]):
            if not np.allclose(
                out[row, : len(words)].softmax(-1).numpy(),
                predict(words, saved),
                atol=2e-5,
            ):
                raise ValueError("Разный выход PyTorch и NumPy")
    print(scores, flush=True)
    return {
        "seed": START,
        "optimizer": "ShiraStep",
        "weights": sum(p.numel() for p in net.parameters()),
        "sha256": digest,
        "train_samples": len(train),
        "validation": log,
        "best_epoch": best,
        "heldout": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = train(args.weights)
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(result, indent=2), file=f)
