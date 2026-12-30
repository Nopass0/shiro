"""Train an overwrite-aware quote reader with a virtual no-longer-true position.

The 36 and 75 attributed dialogues are never used as training examples,
but their error categories motivated these synthetic task families.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from bench import recollect_data as d
from bench.recollect_match import BASE, RAW, encode, stats
from bench.recollect_pairs import Example, patterns, phrases, pick, situation
from bench.span_export import export
from bench.span_train import Inputs, SpanNet, make_batches, optimizer
from shira.fact_evidence import decide, insert, predict
from shira.language import clean
from shira.optim import state_bytes
from shira.span_reader import Reader

KINDS = ("name", "owner", "time", "place", "home", "pet", "storage", "likes")
CUES = (
    "точнее|знаешь|ой|да, поправка|не так|всё же|нет, ошиблась|наконец-то|кстати|хотя нет|просто скажу|насчёт вчерашнего|нее|ничего себе|получается",
    "запутался я|подожди минуту|вышло иначе|недавно выяснилось|тут такая новость",
    "если верить блокноту|а к слову|всё сдвинулось|чуток иначе|слушай сюда",
)
SUBORD = (
    "потому что так удобнее|об этом мне написали днём|хотя я не сразу понял|так сказали в чате|оказалось всё проще|теперь понятно|мы проверили|у меня всё|договорились заранее",
    "всё в силе|так решили |этого не ожидали|курьер в курсе",
    "так получилось|я запомнил это недавно|у нас всё по плану|всем сообщили",
)
ABSENT = (
    "остальное неизвестно|замены пока нет|я ещё не знаю подробностей|дальше посмотрим|новое значение сообщу завтра|а решение не приняли",
    "уточню позже|пока жду новостей|не договорились ещё",
    "ничего взамен|новостей не обещали|пока без вариантов",
)
CLOCK = (
    "в девять десять|в шесть пятнадцать|в восемь сорок|в три тридцать|в семь тридцать утра|без четверти три|в половину пятого|в пять вечера|в десять утра|в четверть восьмого|в шесть часов вечера",
    "в девять двадцать|в половине седьмого|без пяти семь|в три часа дня|в семь сорок вечера",
    "в десять пятнадцать|в четверть девятого|без десяти два|в полдевятого|в семь часов утра",
)
EXTRA = {
    "name": (
        "напомни, как зовут *|а имя ~|как всё-таки зовут *",
        "у ~ на самом деле имя @|* кстати зовут @|выяснилось, что * зовут @|у ~ всё же имя @",
        "я неверно записал имя ~|имя ~ уточняем|* зовут по-другому",
    ),
    "owner": (
        "кто курирует *|кто взял на себя *|кто отвечает за *",
        "за * взялся @|@ теперь отвечает за *|за * у нас теперь отвечает @|у нас за * отвечает @",
        "за * пока никто не отвечает|у ~ сменился ответственный|* больше никто не ведёт",
    ),
    "time": (
        "во сколько начнётся %|когда же у нас %|а к какому часу %",
        "% начинается @|у нас % @|пишут, что % @|% пройдёт всё же @|у нас % намечается @",
        "* перенесли|* отменили|* не проводим|дата ~ неизвестна|* передвинули",
    ),
    "place": (
        "где у нас намечается %|а где проходит %|куда идти на *",
        "% будет проходить @|% теперь будет @|* проведём @|место ~ теперь @",
        "* отложили|* отменили|место ~ поменялось|место ~ ещё не определено",
    ),
    "home": (
        "где сейчас живёт %|в каком городе у нас %",
        "% сейчас живёт @|% у нас теперь живёт @|% на самом деле живёт @|% постоянно проживает @",
        "где теперь живёт %, непонятно|% там уже не живёт|место жительства ~ изменилось",
    ),
    "pet": (
        "напомни, как мы зовём *|как в итоге назвали *|какая у ~ кличка",
        "у ~ кличка @|решили назвать * @|* всё-таки назвали @|теперь * зовут @",
        "* переименовали|~ решили звать иначе|кличку ~ я перепутал",
    ),
    "storage": (
        "где оставили *|куда всё же убрали *|* теперь где искать",
        "% теперь лежит @|теперь * оставили @|* я оставила @|* в итоге убрали @|* мы наконец нашли @",
        "* я переставил|* отнесли в другое место|* унесли|* я больше не нахожу",
    ),
    "likes": (
        "какой напиток больше всего нравится ~|что % любит больше всего",
        "% сказал, что любит @|% обычно выбирает @|% обожает @|% говорит, что любит @",
        "у ~ изменились вкусы|% это больше не пьёт|любимый напиток ~ теперь другой",
    ),
}


def utterance(r, part):
    kind = r.choice(KINDS)
    q, t, drop = EXTRA[kind] if not part else patterns(kind, part)
    if not part and r.random() < 0.45:
        q = patterns(kind, part)[0]
    sub, val, key = situation(r, part, kind)

    def fill(phr, topic):
        g, a, _ = d.forms(topic)
        return pick(r, phr).replace("%", topic).replace("*", a).replace("~", g)

    query = fill(q, sub)
    if kind == "time" and r.random() < 0.54:
        val = pick(r, CLOCK[part])
    near = r.random() < 0.32
    if near:
        for _ in range(7):
            other, _, _ = situation(r, part, kind)
            if clean(other) != clean(sub) and not set(clean(other).split()) >= set(
                clean(sub).split()
            ):
                sub = other
                break
        else:
            return
    void = r.random() < 0.39
    form = fill(drop if void else t, sub)
    label = (
        "near_void"
        if near and void
        else "near"
        if near
        else "cancel"
        if void
        else "yes"
    )
    if r.random() < 0.69:
        form = pick(r, CUES[part]) + r.choice([", ", ", ", ". "]) + form
    if r.random() < 0.62:
        form += r.choice([". ", ", "]) + pick(r, (ABSENT if void else SUBORD)[part])
    if r.random() < 0.44:
        query = (
            pick(
                r,
                (
                    "итак|напомни|подскажи ещё|кстати|а|ты помнишь|вот|скажи тогда|правильно ли я понял"
                    if not part
                    else "напомни ещё раз|если помнишь|скажи пожалуйста|поможешь вспомнить"
                ),
            )
            + ", "
            + query
        )
    if r.random() < 0.35:
        query = clean(query)
        form = " ".join(
            re.sub("[.,?!«»—]", " ", form.lower().replace("ё", "е")).split()
        )
        val = val.lower().replace("ё", "е")
    else:
        query = query[0].upper() + query[1:] + "?"
        form = form[0].upper() + form[1:] + "."
    if form.startswith("@"):
        val = val[0].upper() + val[1:]
    text = form.replace("@", val)
    if label == "yes" and text.count(val) != 1:
        return
    return Example(query, text, val if label == "yes" else "", kind, label, key)


def samples(n, part, seed):
    rng = random.Random(seed)
    keys = set()
    while len(keys) < n:
        sample = utterance(rng, part) if rng.random() < 0.65 else phrases(rng, part)
        if not sample:
            continue
        index = (clean(sample.query), clean(sample.text))
        if index not in keys:
            keys.add(index)
            yield sample


def batches(tok, rows):
    items = encode(tok, rows)
    out = []
    for w, (l, r), ex in items:
        target = (
            (l + 1, r + 1)
            if l
            else (w.start, w.start)
            if ex.label == "cancel"
            else (0, 0)
        )
        out.append((insert(tok, w), target, ex))
    return out


def objective(y, batch, mix=0.28):
    """Normalize over complete decisions, not independent start/end categories."""
    target = torch.tensor([p for _, p, _ in batch], dtype=torch.long)
    j = torch.arange(y.shape[0])
    shift = torch.tensor([w.start for w, _, _ in batch])
    plain = F.cross_entropy(y.transpose(1, 2).flatten(0, 1), target.flatten())
    if mix == 0:
        return plain
    length = y.shape[1]
    ids = torch.arange(length)
    grid = y[:, :, None, 0] + y[:, None, :, 1]
    delta = ids[None, None, :] - ids[None, :, None]
    # Special symbols can only pair with themselves. Do not include [SEP],
    # padding, question words, or an interval ending before it starts.
    mask = (ids[None, :, None] > shift[:, None, None]) & (delta >= 0) & (delta < 44)
    mask = mask & (
        ids[None, None, :]
        < torch.tensor([len(w.ids) - 1 for w, _, _ in batch])[:, None, None]
    )
    z = grid.masked_fill(~mask, -torch.inf).flatten(1).logsumexp(1)
    normalizer = torch.stack([z, grid[j, 0, 0], grid[j, shift, shift]], 1).logsumexp(1)
    exact = grid[j, target[:, 0], target[:, 1]]
    return plain * (1 - mix) + mix * (normalizer - exact).mean() * 0.5


def metrics(preds, cut):
    out = Counter()
    for e, p in preds:
        if p.changed >= cut:
            bucket = "revoked" if e.label == "cancel" else "block_" + e.label
        elif p.hit and p.hit.score >= cut and p.hit.boundary > 0.35:
            bucket = (
                ("exact" if clean(p.hit.quote(e.text)) == clean(e.value) else "partial")
                if e.value
                else "false_" + e.label
            )
        else:
            bucket = "miss" if e.value else "stale" if e.label == "cancel" else "skip"
        out[bucket] += 1
    return dict(sorted(out.items()))


def summarize(pred):
    return {str(k): metrics(pred, k) for k in (0.5, 2, 4, 6)}


@torch.inference_mode()
def report(model, inputs, data):
    model.eval()
    pred = []
    for batch in make_batches(data, 32, 198):
        logits = model(*inputs.batch([w for w, _, _ in batch])).numpy()
        for (w, _, e), y in zip(batch, logits, strict=True):
            pred.append((e, decide(e.text, w, y)))
    return summarize(pred)


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    out = a.work
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    inputs = Inputs(BASE)
    data = batches(inputs.tok, samples(a.n, 0, a.seed))
    test = batches(inputs.tok, samples(a.dev, 1, a.seed + 1))
    state = load_file(str(a.start))
    net = SpanNet(RAW, adapter="adapter.weight" in state)
    net.load_state_dict(state)
    opt = optimizer(net, a.optim, a.lr)
    log = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "init_sha256": hashlib.sha256(a.start.read_bytes()).hexdigest(),
        "params": sum(p.numel() for p in net.parameters()),
        "train": stats(data),
        "dev": stats(test),
        "epochs": [],
    }
    print(log, flush=True)
    steps = math.ceil(len(data) / a.batch) * a.epochs
    best = -1e10
    step = 0
    for epoch in range(1, a.epochs + 1):
        net.train()
        scores = []
        for batch in make_batches(data, a.batch, a.seed + epoch):
            step += 1
            lr = (
                a.lr
                * min(1.0, step / max(30, 0.09 * steps))
                * (1.0 - 0.89 * step / steps)
            )
            for group, ratio in zip(opt.param_groups, (1.0, 1.3), strict=True):
                group["lr"] = lr * ratio
            opt.zero_grad(set_to_none=True)
            logits = net(*inputs.batch([r[0] for r in batch]))
            loss = objective(logits, batch, a.mix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            scores.append(float(loss.detach()))
            if step in (1, 10, 50) or not step % 100:
                print(
                    step,
                    steps,
                    round(float(np.mean(scores[-60:])), 5),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        dev = report(net, inputs, test)
        c = Counter(dev["2"])
        score = (
            c["exact"]
            + c["revoked"]
            - sum(
                v * (3 if k.startswith("block_") else 4)
                for k, v in c.items()
                if k.startswith(("false_", "block_")) or k == "partial"
            )
        )
        if score > best:
            best = score
            save_file(net.state_dict(), str(out / "best.safetensors"))
            log["best"] = epoch
        row = {
            "epoch": epoch,
            "step": step,
            "dev": dev,
            "loss": round(float(np.mean(scores)), 5),
            "seconds": round(time.perf_counter() - start, 2),
        }
        log["epochs"].append(row)
        log["state_bytes"] = state_bytes(opt)
        print("epoch", epoch, row["loss"], row["dev"]["2"], row["seconds"], flush=True)
        (out / "train.json").write_text(json.dumps(log, indent=2) + "\n")
    export(out / "best.safetensors", out, RAW)
    reader = Reader(BASE, out / "q7")
    log["q7"] = summarize([(e, predict(reader, e.query, e.text)) for _, _, e in test])
    (out / "train.json").write_text(json.dumps(log, indent=2) + "\n")
    print("q7", log["q7"]["2"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument(
        "--start", type=Path, default=Path("runs/recollect/p1/best.safetensors")
    )
    p.add_argument("--n", type=int, default=25700)
    p.add_argument("--dev", type=int, default=1600)
    p.add_argument("--seed", type=int, default=25691)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--mix", type=float, default=0.28)
    p.add_argument("--lr", type=float, default=4.1e-5)
    p.add_argument("--optim", choices=("adam", "shira", "packed"), default="shira")
    train(p.parse_args())
