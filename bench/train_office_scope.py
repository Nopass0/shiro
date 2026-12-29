"""Локальный контекст выбора нескольких групп заголовков.

Для каждого заголовка сеть отвечает на вопрос, входит ли он в запрос.
Слова названий и геометрия экрана при обучении этой головы недоступны.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from bench.train_office_choice import fit, role_data
from integrations.office.choices import clauses, context, predict
from integrations.office.scope import role_code, scope

# P, N, E после подстановки дают глаголы. Значения
# положительных и отрицательных групп подставляются независимо.
TEMPLATES = (
    "{a}",
    "{a} нужны",
    "{x} не нужны",
    "P {a}",
    "E {x}",
    "не N {x}",
    "{x} не N",
    "без {x} P {a}",
    "P {a} без {x}",
    "нужны {a}, но не {x}",
    "{x} пропусти. {a} нужны",
    "E {x}. P {a}",
    "E {x}, а {a} нужны",
    "{x} не N, а {a} P",
    "{a} нужны. {x} не N",
    "мне нужны {a}. E {x}",
    "{a}. не N {x}",
    "P {a}, но E {x}",
    "сначала P {a}, потом E {x}",
    "сначала E {x}, потом P {a}",
    "P {a} и P {b}",
    "E {x} и E {y}",
    "P {a}, не N {x}",
    "E {x}, P {a}",
    "P {a}, кроме {x}",
    "P {a}, без {x}, P {b}",
    "E {x}. P {a}. E {y}",
    "{a} нужны, а {x} не нужны",
    "{a} нужны, а {x} E",
    "{x} не нужны, а {a} нужны",
    "не N {x}, только {a}",
    "не {x}, а {a}",
    "только {a}, но без {x}",
    "E {x}, зато P {a}",
)
DEV = (
    "{a} нужны, но {x} не нужны",
    "{a} нужны. Без {x} P {b}",
    "только {a}. E {x}",
    "не N {x}. нужны {a}",
    "E {x}, но {a} нужны",
    "мне нужны {a}. {x} не нужны",
    "{a} P. не N {x}",
    "P {a}, а не N {x}",
    "E {x}. {a} нужны",
    "{x} не нужны. {a} P",
    "без {x} P {a} и P {b}",
    "P {a} и P {b} кроме {x}",
)


def lists(seed, n, test=False, limit=5):
    rng = random.Random(seed)
    options = DEV if test else TEMPLATES
    for _ in range(n):
        template = rng.choice(options)
        slots = [v for v in "abxy" if "{" + v + "}" in template]
        sizes = {v: 1 for v in slots}
        for _ in range(rng.randint(len(slots), limit) - len(slots)):
            sizes[rng.choice(slots)] += 1
        order = sorted(slots, key=lambda v: template.index("{" + v + "}"))
        answers = [v in "ab" for v in order for _ in range(sizes[v])]
        text = template
        for key, count in sizes.items():
            sep = rng.choice([", ", ", ", " и ", " плюс "])
            tail = rng.choice([" и ", ", ", " плюс "])
            group = []
            for _ in range(count):
                term = rng.choice(
                    [
                        "статус",
                        "объем груза",
                        "пункт 01",
                        "процент",
                        "проект",
                        "выпуск",
                        "план смены",
                        "заказы",
                    ]
                )
                group.append(term)
            chain = group[0] if count == 1 else sep.join(group[:-1]) + tail + group[-1]
            text = text.replace("{" + key + "}", chain)
        text = text.replace("P", rng.choice(["покажи", "отметь", "сверь", "выбери"]))
        text = text.replace("N", rng.choice(["бери", "трогай", "выбирай", "включай"]))
        text = text.replace("E", rng.choice(["пропусти", "игнорируй", "исключи"]))
        text = rng.choice(["", "мне ", "давай ", "пожалуйста "]) + text
        seq, codes, groups = clauses(text)
        assert len(groups) == len(answers), text
        yield seq, codes, groups, answers


def features(seq, codes, g):
    return scope([role_code(s, c) for s, c in zip(seq, codes, strict=True)], g)


def samples(cases, feature):
    xx = []
    yy = []
    spans = []
    for seq, codes, groups, answers in cases:
        spans.append(len(yy))
        for g in groups:
            xx.append(feature(seq, codes, g))
        yy.extend(answers)
    return np.stack(xx), np.asarray(yy, "f"), np.asarray(spans)


def stats(weights, test):
    x, y, starts = test
    p = predict(weights, "role", x)
    high, low = p > 0.93, p < 0.07
    wrong = (high & (y == 0)) | (low & (y == 1))
    uncertain = ~(high | low)

    def any_hit(mask):
        return np.logical_or.reduceat(mask, starts)

    return {
        "phrases": len(starts),
        "exact": int((~any_hit(wrong | uncertain)).sum()),
        "abstain": int(any_hit(uncertain).sum()),
        "wrong": int((any_hit(wrong) & ~any_hit(uncertain)).sum()),
        "overselect": int((any_hit(high & (y == 0)) & ~any_hit(uncertain)).sum()),
        "groups": len(y),
        "certain_wrong": int(wrong.sum()),
        "unsure": int(uncertain.sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--initial", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1402791)
    ap.add_argument("--epochs", type=int, default=7)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    with np.load(a.initial, allow_pickle=False) as source:
        prior = {k: source[k] for k in source.files}
    fit_old = role_data(472093, 6400, False, feature=features)
    dev_old = role_data(472094, 700, True, feature=features)
    more = samples(lists(a.seed, 6400, limit=6), features)
    test = list(lists(a.seed + 1, 1200, True, limit=8))
    valid = samples(test, features)
    old_valid = (*dev_old, np.arange(len(dev_old[1])))
    train = tuple(
        np.concatenate([a, b]) for a, b in zip(fit_old, more[:2], strict=True)
    )
    dev = tuple(np.concatenate([a, b]) for a, b in zip(dev_old, valid[:2], strict=True))
    first = stats(prior, samples(test, lambda _, c, g: context(c, g)))
    print("До", first, flush=True)
    weights, metrics = fit(train, dev, a.epochs, "role")
    for key, data in prior.items():
        if key.startswith("pair"):
            weights[key] = data
    np.savez_compressed(a.out, **weights)
    with np.load(a.out, allow_pickle=False) as d:
        exported = {k: d[k] for k in d.files}
    last = stats(exported, valid)
    print("После", last, stats(exported, old_valid), flush=True)
    report = {
        "seed": a.seed,
        "optimizer": "ShiraStep",
        "lr": 0.005,
        "epochs": a.epochs,
        "torch": torch.__version__,
        "old_sha256": hashlib.sha256(a.initial.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
        "prior": first,
        "dev": last,
        "short_dev_groups": stats(exported, old_valid),
        "fit": metrics,
    }
    a.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
