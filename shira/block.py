"""Short, shifted denoising blocks over a reusable, strictly causal prefix.

Every noisy group can see its own group and a clean prefix ending BEFORE
the repeated anchor. Positions are shifted by one like the original LM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from .diffusion import Adapter, Denoiser, verify_base
from .optim import optimizer, state_bytes
from .text_codec import EOS, PAD, prompt
from .train_text import Buckets, atomic_json

BLANK = 151662


def pack(records, rng, k):
    x = records[:, 2:]
    b, n = x.shape
    # Clean row 0:n. All answer blocks are attached in parallel.
    ends = records[:, 1]
    starts = records[:, 0]
    span = math.ceil(max(ends - starts) / k) * k
    positions = np.arange(n)[None, :].repeat(b, 0)
    xp = np.arange(span)
    out = starts[:, None] + xp
    block = xp // k
    anchor = starts[:, None] + block * k - 1
    noise = np.minimum(1.0, rng.uniform(0.14, 1.44, (b, span // k)))
    hide = rng.random((b, span)) < noise[:, block]
    hide[:, k - 1 :: k] = True
    labels = np.take_along_axis(x, out.clip(max=n - 1), axis=1)
    target = hide & (out < ends[:, None])
    target[:, 0] = True
    hide |= target
    noisy = np.where(hide | (out >= ends[:, None]), BLANK, labels)
    prev = np.roll(noisy, 1, axis=1)
    prev[:, ::k] = np.take_along_axis(x, anchor[:, ::k].clip(max=n - 1), axis=1)
    query = np.concatenate([x, prev], axis=1)
    pos = np.concatenate([positions, out - 1], axis=1)
    allowed = np.zeros((b, 1, n + span, n + span), bool)
    allowed[:, 0, :n, :n] = np.tri(n, dtype=bool)
    allowed[:, 0, n:, :n] = np.arange(n)[None, None, :] < anchor[:, :, None]
    allowed[:, 0, n:, n:] = block[None, :] == block[:, None]
    row, col = np.nonzero(target)
    return query, pos, allowed, row, col + n, labels[row, col], col % k


def objective(m, records, rng, k):
    x, pos, allowed, r, c, t, offset = [
        torch.as_tensor(a, device=m.device) for a in pack(records, rng, k)
    ]
    h = m(x, positions=pos, attention=allowed)[r, c]
    z = F.linear(h, m.emb)
    ce = F.cross_entropy(z.float(), t, reduction="none")
    w = 1.0 / (0.86 + offset * 0.13)
    loss = (ce * w).sum() / w.sum()
    with torch.no_grad():
        first = offset == 0
        hit = z.argmax(-1) == t
        stats = torch.stack(
            [
                ce.sum(),
                hit.sum(),
                first.sum(),
                (hit & first).sum(),
                (ce * first).sum(),
                torch.tensor(len(ce), device=t.device),
            ]
        )
    return loss, stats


@torch.no_grad()
def validate(m, val, k):
    rng = np.random.default_rng(127)
    output = {}
    for cat in ["own", "web"]:
        acc = sum(objective(m, val.get(cat, rng, 6), rng, k)[1] for _ in range(12))
        ce, hit, first, right, cefirst, total = acc.tolist()
        output[cat] = dict(
            nll=round(ce / total, 6),
            accuracy=round(hit / total, 6),
            tokens=int(total),
            anchor_accuracy=round(right / first, 6),
            anchor_nll=round(cefirst / first, 6),
        )
    output["score"] = round(
        0.25 * output["own"]["nll"] + 0.75 * output["web"]["nll"], 6
    )
    return output


@torch.no_grad()
def generate(m, tokenizer, q, k=6, length=48, rate=2):
    pre = prompt(tokenizer, q)
    ans = []
    for _ in range(math.ceil(length / k)):
        current = [BLANK] * k
        for _ in range(math.ceil(k / rate)):
            p = pre + ans
            ids = torch.tensor([p + current[:-1]], device=m.device)
            allow = torch.tril(
                torch.ones(
                    ids.shape[1], ids.shape[1], dtype=torch.bool, device=m.device
                )
            )
            allow[-k:, -k:] = True
            out = m(ids, attention=allow[None, None])[0, -k:]
            logits = F.linear(out, m.emb).float()
            logits[..., :][..., PAD + 1 : EOS] = -torch.inf
            logits[..., EOS + 1 :] = -torch.inf
            conf, tokens = logits.softmax(-1).max(-1)
            order = [i for i, x in enumerate(current) if x == BLANK]
            if not order:
                break
            scores = conf.cpu().tolist()
            pick = sorted(order, key=lambda i: -scores[i])[:rate]
            for i in pick:
                current[i] = int(tokens[i].item())
        ans.extend(current)
        if EOS in ans or PAD in ans:
            break
    n = next((i for i, x in enumerate(ans) if x >= PAD), len(ans))
    return tokenizer.decode(ans[:n], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("data/raw/causal"))
    p.add_argument("--cache", type=Path, default=Path("data/cache/ru"))
    p.add_argument("--out", type=Path, default=Path("runs/block"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--init", type=Path)
    p.add_argument("--optimizer", default="shira")
    p.add_argument("--lr", type=float, default=0.000145)
    p.add_argument("--steps", type=int, default=14500)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--own", type=float, default=0.055)
    p.add_argument("--seed", type=int, default=310)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--demo-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(3)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    verify_base(a.base, block=True)
    train = Buckets(a.cache, "train")
    val = Buckets(a.cache, "val")
    adapter = (
        Adapter.open(a.init, a.device, True)
        if a.init
        else Adapter(a.rank, a.device, modules=("qkv", "out", "down"))
    )
    m = Denoiser(
        a.base,
        adapter,
        a.device,
        torch.bfloat16 if a.device == "cuda" else torch.float32,
    )
    opt = optimizer(a.optimizer, adapter.parameters(), a.lr)
    info = dict(
        mode="shifted",
        k=a.k,
        seed=a.seed,
        lr=a.lr,
        optimizer=a.optimizer,
        batch=a.batch,
        own_prob=a.own,
        trainable=sum(p.numel() for p in adapter.parameters()),
        data=json.loads((a.cache / "stats.json").read_text()),
        history=[],
    )
    best = float("inf")
    start = time.monotonic()
    for step in range(a.steps + 1 if not a.demo_only else 0):
        if step % a.every == 0 or step == a.steps:
            metrics = validate(m, val, a.k)
            if not math.isfinite(metrics["score"]):
                raise FloatingPointError("bad metrics")
            info["history"].append(
                dict(step=step, seconds=round(time.monotonic() - start, 3), **metrics)
            )
            if metrics["score"] < best:
                best = metrics["score"]
                info["best_step"] = step
                adapter.save(a.out / "best.safetensors", block=True)
                info["sha256"] = hashlib.sha256(
                    (a.out / "best.safetensors").read_bytes()
                ).hexdigest()
            info["max_allocated"] = (
                torch.cuda.max_memory_allocated() if a.device == "cuda" else None
            )
            info["opt_bytes"] = state_bytes(opt)
            atomic_json(info, a.out / "training.json")
            print("VALID", json.dumps(info["history"][-1]), flush=True)
            if step == a.steps:
                break
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1.0, (step + 1) / min(140, max(1, a.steps // 12)))
            * (0.13 + 0.87 * math.cos(0.5 * math.pi * step / a.steps) ** 2)
        )
        batch = train.get("own" if rng.random() < a.own else "web", rng, a.batch)
        opt.zero_grad(set_to_none=True)
        loss, _ = objective(m, batch, rng, a.k)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            adapter.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if step < 4 or (step + 1) % 100 == 0:
            print(
                "step",
                step + 1,
                round(float(loss.detach()), 4),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    if not a.demo_only:
        m.adapter = Adapter.open(a.out / "best.safetensors", a.device, True)
    tok = Tokenizer.from_file(str(a.base / "tokenizer.json"))
    demos = []
    for q in [
        "Привет, как тебя зовут?",
        "Что ты умеешь?",
        "Чему равно 5 + 7?",
        "Назови столицу Франции.",
        "Как открыть вкладку в браузере?",
        "Как сортировать входящие?",
        "Как работает фотосинтез?",
        "Что такое оперативная память?",
        "Зачем нужен вентилятор?",
        "Посоветуй мне что-нибудь на ужин.",
    ]:
        ans = generate(m, tok, q, a.k, 60)
        demos.append(dict(query=q, response=ans))
        print(q, ans, flush=True)
    atomic_json(demos, a.out / "examples.json")


if __name__ == "__main__":
    main()
