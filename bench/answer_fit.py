"""Train a small answer-equivalence model and index public prompts.

Development entries never enter gradient updates or the embedding index. The
news test and independently authored transfer set can be scored afterwards.
"""

import argparse
import hashlib
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from bench.reply_match import encode_pairs
from shira.answer_bank import AnswerBank, cards
from shira.memory import Memory
from shira.reply_match import HIDDEN, Verifier, matrix
from shira.semantic import Meaning

TABLE = Path("data/answers.tsv")

GROUPS = [
    (
        "где пройдёт {event}",
        "где будет {event}",
        "в каком месте состоится {event}",
        "в каком месте пройдёт {event}",
        "где состоится {event}",
    ),
    (
        "когда будет {event}",
        "во сколько состоится {event}",
        "когда начнётся {event}",
        "во сколько начнётся {event}",
        "на какое время назначено событие {event}",
    ),
    (
        "кто будет вести событие {event}",
        "кто ведёт {event}",
        "кто проводит {event}",
        "кто отвечает за {event}",
        "кто организует {event}",
    ),
    (
        "сколько стоит {event}",
        "какая цена у события {event}",
        "сколько надо заплатить за {event}",
        "какова стоимость события {event}",
    ),
    (
        "когда закончится {event}",
        "до скольки будет идти {event}",
        "в какое время заканчивается {event}",
        "когда завершится {event}",
    ),
]
EVENTS = (
    "выставка",
    "презентация",
    "турнир",
    "обсуждение",
    "экскурсия",
    "урок",
    "спектакль",
    "лекция",
    "зачёт",
    "дегустация",
    "концерт",
    "семинар",
    "собрание",
    "слёт",
    "фестиваль",
    "форум",
    "конкурс",
    "занятие",
)
NEGATIVES = (
    ("почему небо синее", "почему море синее"),
    ("почему солнце на закате красное", "почему луна красная"),
    ("почему снег белый", "почему молоко белое"),
    ("где сегодня встречаемся", "где мы вчера встречались"),
    ("как поменять имя файла", "как поменять имя папки"),
    ("как включить камеру", "как отключить камеру"),
    ("когда закрывается магазин", "когда открывается магазин"),
    ("как проверить звук", "как проверить скорость звука"),
    ("почему горит свет", "почему мигает свет"),
    ("как передать файл", "как сохранить файл"),
    ("сколько стульев в комнате", "сколько столов в комнате"),
    ("когда у лены день рождения", "когда у лены свадьба"),
    ("почему молчит колонка", "почему не молчит колонка"),
    ("как создать папку", "как создать папку на телефоне"),
    ("как в винде сделать скриншот", "как в линуксе сделать скриншот"),
    ("как найти ширину строки", "как найти высоту строки"),
)


def pairs(data, encoder, seed):
    rng = np.random.default_rng(seed)
    groups = [list(qs) for _, _, qs in data]
    event_groups = []
    for e in EVENTS:
        event_groups.extend(
            [[s.format(event=e) for s in patterns] for patterns in GROUPS]
        )
    groups += event_groups
    prompts = [item for g in groups for item in g]
    vectors = matrix(prompts, encoder)
    system = {s: i for i, g in enumerate(groups) for s in g}
    assert len(system) == len(prompts)
    negatives = set()
    for i, text in enumerate(prompts):
        neighbors = np.argsort(-(vectors @ vectors[i]))
        selected = [prompts[k] for k in neighbors if system[prompts[k]] != system[text]]
        for other in selected[:5]:
            negatives.add(tuple(sorted((text, other))))
        for other in rng.choice(selected, 2, replace=False):
            negatives.add(tuple(sorted((text, str(other)))))
    items = [(a, b, 1) for g in groups for a, b in combinations(g, 2)]
    items += [(a, b, -1) for a, b in sorted(negatives | set(NEGATIVES))]
    return encode_pairs(items, encoder)


def fit(x, y, sample, out, prompts, digest, seed, epochs):
    import torch

    from shira.optim import optimizer

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mu = x.mean(axis=0)
    sd = x.std(axis=0).clip(min=0.03)
    arr = torch.tensor(((x - mu) / sd).clip(-5, 5))
    labels = torch.tensor(y, dtype=torch.float32)
    weights = torch.tensor(sample, dtype=torch.float32)
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1)
    )
    opt = optimizer("shira", model.parameters(), lr=0.008)
    losses = []
    for step in range(epochs + 1):
        if step % 10 == 0:
            with torch.no_grad():
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(arr).flatten(), labels, weight=weights
                )
                losses.append(round(float(loss), 7))
        if step == epochs:
            break
        for subset in torch.randperm(len(arr)).split(512):
            pred = model(arr[subset]).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                pred, labels[subset], weight=weights[subset]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    w, b, r, p = [v.detach().numpy() for v in model.parameters()]
    np.savez(
        out,
        center=mu,
        scale=sd,
        w=w,
        b=b,
        read=r[0],
        bias=p,
        prompts=prompts,
        digest=np.array(digest),
    )
    return {
        "seed": seed,
        "epochs": epochs,
        "optimizer": "shira",
        "loss_every_10": losses,
        "parameters": sum(a.numel() for a in model.parameters()),
        "rows": len(y),
    }


def verify_news(path, classifier):
    from sklearn.metrics import roc_auc_score

    with np.load(path, allow_pickle=False) as d:
        x, y = d["x"], d["y"]
    score = classifier.score(x)
    return {
        "rows": len(y),
        "precise": int((y == 1).sum()),
        "cosine_auc": round(float(roc_auc_score(y == 1, x[:, 0])), 6),
        "learnt_auc": round(float(roc_auc_score(y == 1, score)), 6),
        "cosine_unrelated_auc": round(
            float(roc_auc_score(y[y != 0] == 1, x[y != 0, 0])), 6
        ),
        "learnt_unrelated_auc": round(
            float(roc_auc_score(y[y != 0] == 1, score[y != 0])), 6
        ),
        "thresholds": [
            {
                "cut": k,
                "correct": int(((score >= k) & (y == 1)).sum()),
                "near": int(((score >= k) & (y == 0)).sum()),
                "bad": int(((score >= k) & (y == -1)).sum()),
            }
            for k in (0, 1, 2.6, 4.5)
        ],
    }


def check(path, bank):
    total = good = accepted = negative = correct_negative = 0
    errors = []
    times = []
    for line in path.read_text("utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        goal, text = line.split("\t")
        race = goal.startswith("race.") or goal == "-race"
        not_expected = goal in {"-", "-race"}
        start = time.perf_counter_ns()
        hit = bank.find(text, race=[3, 1, 0, 1, 1, 60] if race else None)
        times.append((time.perf_counter_ns() - start) / 1e6)
        total += 1
        accepted += int(bool(hit))
        negative += int(not_expected)
        if hit and hit.key == goal:
            good += 1
        elif not hit and not_expected:
            correct_negative += 1
        else:
            errors.append(
                [goal, text, hit.key if hit else "", hit.verified if hit else None]
            )
    return {
        "n": total,
        "positive": total - negative,
        "exact": good,
        "false": accepted - good,
        "rejected_negative": correct_negative,
        "negative": negative,
        "ms": np.percentile(times, [50, 95, 100]).round(4).tolist(),
        "errors": errors,
    }


def run(a):
    seed = 194358
    encoder = Meaning(a.base)
    data = list(cards(TABLE))
    path = a.models / "answer_match.npz"
    digest = hashlib.sha256(TABLE.read_bytes()).hexdigest()
    report = {}
    if not a.score:
        pre = time.time()
        texts = [t for _, _, qs in data for t in qs]
        index = matrix(texts, encoder)
        print("Index", index.shape, flush=True)
        qx, qy = pairs(data, encoder, seed)
        with np.load(a.cache / "train.npz", allow_pickle=False) as d:
            x, y = d["x"], d["y"]
        # Strict and non-equivalent pairs use binary labels. Unsure pairs
        # receive lower weight. On-domain collisions count most.
        weights = np.r_[np.where(y == 0, 0.13, 0.45), np.where(qy == 1, 1.65, 2.5)]
        labels = np.r_[
            np.where(y == 0, 0.20, (y == 1).astype(float)), (qy == 1).astype(float)
        ]
        a.models.mkdir(parents=True, exist_ok=True)
        fitlog = fit(np.vstack((x, qx)), labels, weights, path, index, digest, seed, 90)
        fitlog.update(
            {
                "news": len(x),
                "question_pairs": len(qy),
                "question_positive": int((qy == 1).sum()),
                "cards": len(data),
                "phrases": len(texts),
                "seconds": round(time.time() - pre, 3),
            }
        )
        report.update(
            {
                "training": fitlog,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "index_sha256": digest,
                "size": path.stat().st_size,
            }
        )
        print(fitlog, flush=True)
    else:
        report = json.loads(a.report.read_text("utf8"))
        if (
            report["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            or digest != report["index_sha256"]
        ):
            raise ValueError("frozen weights or prompts changed")
    memory = Memory()
    bank = AnswerBank(a.models, encoder, memory)
    if a.score:
        report["news_test"] = verify_news(a.cache / "test.npz", Verifier(path))
        print(report["news_test"], flush=True)
    for fname in a.test:
        result = check(fname, bank)
        report[fname.stem] = result
        print(fname, {k: v for k, v in result.items() if k != "errors"}, flush=True)
    memory.close()
    a.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--report", type=Path, default=Path("reports/answers.json"))
    parser.add_argument("--cache", type=Path, default=Path("runs/reply"))
    parser.add_argument("--test", type=Path, nargs="*", default=[])
    parser.add_argument("--score", action="store_true")
    run(parser.parse_args())
