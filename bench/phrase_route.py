"""Train the message intent reader on generated instructions with real negatives."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shira.phrase_input import (
    HIDDEN,
    MAX_TOKENS,
    Classifier,
    can_start,
    plain,
    route_input,
)
from shira.phrasing import ACTS, EVENTS, PAPERS, NOUNS, DAYS
from shira.semantic import Meaning

STARTS = (
    "составь сообщение",
    "напиши ответ",
    "сформулируй текст",
    "сформулируй просьбу",
    "придумай ответ",
    "как мне написать",
    "составь письмо",
    "подготовь сообщение",
    "подскажи как написать",
    "нужно написать",
    "напиши короткое сообщение",
    "нужен текст",
    "помоги составить письмо",
    "набросай ответ",
    "помоги сформулировать ответ",
    "как ответить",
    "как вежливо сообщить",
    "помоги ответить",
    "помоги написать",
    "как сказать",
    "предложи вариант ответа",
    "составь текст письма",
    "составь уведомление",
    "составь краткий ответ",
    "сформулируй сообщение",
    "хочу ответить",
    "нужен черновик письма",
    "дай вариант ответа",
    "как предложить",
)
AUDIENCE = (
    "",
    "",
    "",
    "",
    "начальнику",
    "другу",
    "заказчику",
    "коллегам",
    "руководителю",
    "коллеге",
    "команде",
    "клиенту",
    "человеку",
    "на работу",
    "приятелю",
)
SUFFIXES = (
    "",
    "",
    "",
    "",
    "",
    "если можно покороче",
    "с извинениями",
    "без приветствия",
    "на ты",
    "кратко",
    "на вы",
    "официально",
    "спасибо",
    "вежливо",
    "в конце поблагодари",
    "покороче",
    "уточни удобно ли",
)
DEV_STARTS = (
    "подскажи как ответить",
    "набросай текст письма",
    "придумай мне сообщение",
    "напиши пожалуйста ответ",
    "черновик ответа",
    "как деликатно сообщить",
    "можешь составить ответ",
    "предложи вариант сообщения",
)


def synth(seed=714, repeat=78):
    r = random.Random(seed)
    train = {}
    dev = {}

    def sample(sentence):
        day = r.choice(DAYS)
        if day and day not in DAYS[1:4]:
            day = "в " + day
        clock = r.choice(
            (
                "в полдень",
                "в десять",
                "вечером",
                "утром",
                "в девять",
                "",
                f"в {r.randrange(7, 22)}:{r.randrange(60):02d}",
            )
        )
        when = r.choice(("", clock, day, day + " " + clock))
        duration = r.choice(
            (
                "на пять минут",
                "на полчаса",
                "на тридцать минут",
                "на час",
                "минут на десять",
                "",
                f"на {r.randrange(1, 60)} минут",
            )
        )

        def noun(values):
            return r.choice(NOUNS[r.choice(values)].split()[:5]).replace("ё", "е")

        return (
            sentence.replace("@", noun(EVENTS))
            .replace("#", noun(PAPERS))
            .replace("+", when)
            .replace("%", duration)
        )

    lines = Path("data/phrase_intent.tsv").read_text(encoding="utf8").splitlines()
    seen = Counter()
    for row in lines:
        if not row.strip() or row[0] == "#":
            continue
        label, sentence = row.split("\t")
        seen[label] += 1
        # Hold sentence families out for validation, once per intent.
        val = seen[label] % 8 == 0
        for _ in range(repeat):
            start = r.choice(DEV_STARTS if val else STARTS)
            base = sample(sentence)
            text = " ".join(
                [
                    start,
                    r.choice(AUDIENCE),
                    r.choice(("", "", "что", "что", "про то что")),
                    base,
                    r.choice(SUFFIXES),
                ]
            )
            s = route_input(plain(text))
            (dev if val else train)[s] = ACTS.index(label)
    for s in dev:
        train.pop(s, None)
    return train, dev


def real_negative(data):
    from shira.corpus import internet

    stats = Counter()
    rows = []
    for source, query, _ in internet(data):
        q = plain(query)
        if not q or len(q) < 9:
            continue
        if can_start(q):
            stats["held_start"] += 1
            continue
        if not (
            any(
                u in q
                for u in (
                    "письм",
                    "сообщен",
                    "ответ",
                    "опозд",
                    "встреч",
                    "отчет",
                    "позвон",
                    "созвон",
                    "звонок",
                    "договор",
                    "подтвер",
                    "напом",
                )
            )
            or any(
                q.startswith(u)
                for u in (
                    "как написать",
                    "напиши ",
                    "составь ",
                    "напиши мне",
                    "как мне ",
                    "помоги ",
                    "подскажи ",
                )
            )
        ):
            continue
        rows.append(route_input(q))
        stats[source] += 1
    return sorted(set(rows)), dict(stats)


class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Linear(312, HIDDEN)
        self.cross = nn.Linear(3 * HIDDEN, HIDDEN)
        self.last = nn.Linear(HIDDEN * 2, len(ACTS))

    def forward(self, x, mask):
        h = self.emb(F.dropout(x, p=0.1, training=self.training)) * mask
        z = F.pad(h, (0, 0, 1, 1))
        z = F.relu(self.cross(torch.cat((z[:, :-2], h, z[:, 2:]), 2))) * mask
        v = torch.cat((z.sum(1) / mask.sum(1), z.amax(1)), 1)
        return self.last(F.dropout(v, p=0.16, training=self.training))

    def export(self, path):
        def w(proj):
            return proj.weight.detach().numpy().T

        def b(proj):
            return proj.bias.detach().numpy()

        np.savez_compressed(
            path,
            acts=np.array(ACTS),
            emb=w(self.emb),
            emb_b=b(self.emb),
            ctx=w(self.cross),
            bias=b(self.cross),
            out=w(self.last),
            out_b=b(self.last),
        )


@torch.no_grad()
def validate(infer, train, val):
    model = train.eval()
    out = torch.cat([infer(x) for x in val.split(96)])
    confidence, pred = out.softmax(1).max(1)
    gold = val[:, -1]
    correct = pred.eq(gold)
    accept = (pred != 0) & (confidence >= 0.8)
    train.train()
    return dict(
        exact=int(correct.sum()),
        right=int((correct & accept).sum()),
        wrong=int((~correct & accept).sum()),
        other=int((gold == 0).sum()),
        n=len(gold),
        macro=round(
            float(
                np.mean(
                    [correct[gold == k].float().mean().item() for k in range(len(ACTS))]
                )
            ),
            5,
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=1280)
    p.add_argument("--seed", type=int, default=320)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--algorithm", choices=("adam", "shira"), default="shira")
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--batch", type=int, default=88)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    a.output.mkdir(parents=True, exist_ok=True)
    train, val = synth()
    other, sources = real_negative(a.raw)
    for q in other[:3600]:
        if q not in val and q not in train:
            train[q] = 0
    print(
        "internet",
        sources,
        len(other),
        "train",
        len(train),
        "dev",
        len(val),
        flush=True,
    )
    enc = Meaning(a.base)
    tok = enc.tok

    def encode(data):
        rows = []
        for q, g in data.items():
            ids = tok.encode(q).ids
            if len(ids) > MAX_TOKENS:
                continue
            rows.append(ids + [0] * (MAX_TOKENS - len(ids)) + [g])
        return torch.tensor(rows, dtype=torch.int64)

    tx, vx = encode(train), encode(val)
    # Only the IDs are cached between steps. Gather the frozen shared table.
    table = torch.from_numpy(np.asarray(enc.table).copy()).float() * torch.from_numpy(
        np.asarray(enc.scale).copy()
    )
    net = Project()
    if a.algorithm == "shira":
        from shira.optim import ShiraStep

        opt = ShiraStep(net.parameters(), lr=a.lr)
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)

    def infer(batch):
        idx = batch[:, :-1]
        n = int((idx != 0).sum(1).max())
        idx = idx[:, :n]
        return net(table[idx], (idx > 0).float().unsqueeze(-1))

    start = time.perf_counter()
    best = (-1,)
    report = dict(
        training=len(tx),
        development=len(vx),
        external_available=sources,
        seed=a.seed,
        method=a.algorithm,
        lr=a.lr,
        batch=a.batch,
        weights=sum(v.numel() for v in net.parameters()),
        dev=[],
    )
    for i in range(1, a.steps + 1):
        x = tx[torch.randint(0, len(tx), (a.batch,))]
        gold = x[:, -1]
        pred = infer(x)
        loss = F.cross_entropy(pred, gold)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.param_groups[0]["lr"] = a.lr * min(
            1.0, 0.1 + i / 50, 0.12 + 2.8 * (1 - i / a.steps)
        )
        opt.step()
        if i in (1, 40, 80, a.steps) or i % 120 == 0:
            stats = validate(infer, net, vx)
            print(
                i,
                round(time.perf_counter() - start, 2),
                round(loss.item(), 4),
                stats,
                flush=True,
            )
            row = dict(step=i, loss=round(loss.item(), 6), **stats)
            report["dev"].append(row)
            key = (stats["right"] - 3 * stats["wrong"], stats["exact"])
            if key > best:
                net.export(a.output / "phrase_route.npz")
                report["best"] = i
                best = key
            (a.output / "log.json").write_text(json.dumps(report, indent=2) + "\n")
    with np.load(a.output / "phrase_route.npz", allow_pickle=False) as z:
        cl = Classifier(z, enc)
    counts = Counter()
    for k, gold in val.items():
        act, conf = cl.predict(k)
        if act == gold:
            counts["exact"] += 1
        if act != 0 and conf >= 0.8:
            counts["right" if act == gold else "wrong"] += 1
    print(dict(counts))


if __name__ == "__main__":
    main()
