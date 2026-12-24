"""Train a local Russian dialogue adapter by masked-token reconstruction."""

from __future__ import annotations
import argparse, hashlib, math, json, time, os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from .diffusion import Adapter, Denoiser, verify_base
from .text_codec import MASK, PAD, denoise
from .optim import optimizer, state_bytes


class Buckets:
    def __init__(self, cache, split):
        self.files = {}
        for cat in ["own", "web"]:
            arr = [
                np.load(f, mmap_mode="r", allow_pickle=False)
                for f in sorted(cache.glob(f"{split}_{cat}_*.npy"))
            ]
            if not arr:
                raise ValueError(f"Missing {split} {cat} cache")
            prob = np.array([len(x) for x in arr], float)
            self.files[cat] = arr, prob / prob.sum()

    def get(self, cat, rng, batch):
        arr, prob = self.files[cat]
        data = arr[rng.choice(len(arr), p=prob)]
        return data[rng.integers(0, len(data), batch)].astype(np.int64)


def corrupt(records, rng, device):
    raw = records[:, 2:]
    n = raw.shape[1]
    indices = np.arange(n)[None, :]
    eligible = indices >= records[:, 0:1]
    real = indices < records[:, 1:2]
    # Visible PAD tokens teach the right boundary. A random extra masked suffix
    # prevents leaking exact response lengths through the training layout.
    use = indices < np.minimum(n, records[:, 1:2] + rng.integers(1, 41, (len(raw), 1)))
    prob = np.minimum(1, rng.uniform(0.08, 1.17, (len(raw), 1)))
    hide = (rng.random(raw.shape) < prob) & eligible & use
    for i in np.where(~(hide & real).any(1))[0]:
        hide[i, rng.integers(records[i, 0], records[i, 1])] = True
    x = np.where(hide, MASK, raw)
    pos = np.nonzero(hide)

    def tensor(a):
        return torch.as_tensor(a, device=device)

    return (
        tensor(x),
        tensor(use),
        tuple(tensor(i) for i in pos),
        tensor(raw[pos]),
        tensor(real[pos]),
    )


def objective(net, records, rng, active=True):
    x, use, idx, targets, real = corrupt(records, rng, net.device)
    h = net(x, visible=use, adapter_on=active)[idx]
    logits = F.linear(h, net.emb)
    ce = F.cross_entropy(logits.float(), targets, reduction="none")
    importance = torch.where(real, 1.0, 0.12)
    loss = (ce * importance).sum() / importance.sum()
    with torch.no_grad():
        stats = torch.stack(
            [
                (ce * real).sum(),
                ((logits.argmax(-1) == targets) & real).sum(),
                real.sum(),
                (ce * (~real)).sum(),
                (~real).sum(),
            ]
        ).float()
    return loss, stats


@torch.no_grad()
def validate(net, buckets, batch, rounds, active=True):
    rng = np.random.default_rng(3126)
    out = {}
    for cat in ["own", "web"]:
        totals = torch.zeros(5, device=net.device)
        for _ in range(rounds):
            _, stats = objective(net, buckets.get(cat, rng, batch), rng, active)
            totals += stats
        ce, hits, count, pad_loss, pads = totals.tolist()
        out[cat] = dict(
            nll=round(ce / count, 6),
            accuracy=round(hits / count, 6),
            tokens=int(count),
            pad_nll=round(pad_loss / max(1, pads), 5),
        )
    out["score"] = round(0.3 * out["own"]["nll"] + 0.7 * out["web"]["nll"], 6)
    return out


def atomic_json(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
    os.replace(tmp, path)


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    device = a.device
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    if device.startswith("cuda") and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 training unavailable")
    verify_base(a.base)
    trainset = Buckets(a.cache, "train")
    valset = Buckets(a.cache, "val")
    adapter = (
        Adapter.open(a.init, device) if a.init else Adapter(a.rank, device, a.modules)
    )
    net = Denoiser(a.base, adapter, device, dtype)
    opt = optimizer(a.optimizer, adapter.parameters(), a.lr)
    log = dict(
        trainable=sum(p.numel() for p in adapter.parameters()),
        seed=a.seed,
        rank=adapter.rank,
        lr=a.lr,
        optimizer=a.optimizer,
        modules=adapter.modules_used,
        device=torch.cuda.get_device_name() if device.startswith("cuda") else "cpu",
        batch=a.batch,
        own_prob=a.own,
        steps=a.steps,
        data=json.loads((a.cache / "stats.json").read_text()),
        history=[],
    )
    valbatch = min(a.batch, 8)
    print("ADAPTER", log["device"], log["trainable"], flush=True)
    best = 1e12
    started = time.monotonic()
    tokens = 0
    patience = 0
    trainlog = torch.zeros(3, device=net.device)
    for step in range(a.steps + 1):
        elapsed = time.monotonic() - started
        last = step == a.steps or elapsed >= a.seconds
        if step % a.every == 0 or last:
            val = validate(net, valset, valbatch, a.val_rounds)
            if not math.isfinite(val["score"]):
                raise FloatingPointError("invalid validation score")
            metrics = dict(
                step=step,
                seconds=round(time.monotonic() - started, 2),
                processed=tokens,
                **val,
            )
            if step:
                ce, hits, num = trainlog.tolist()
                metrics["train_nll"] = round(ce / max(num, 1), 6)
                trainlog.zero_()
            if val["score"] + 1.0e-5 < best:
                adapter.save(a.out / "best.safetensors")
                best = val["score"]
                log["best_step"] = step
                log["sha256"] = hashlib.sha256(
                    (a.out / "best.safetensors").read_bytes()
                ).hexdigest()
                patience = 0
            else:
                patience += 1
            log["history"].append(metrics)
            log["opt_bytes"] = state_bytes(opt)
            log["max_allocated"] = (
                torch.cuda.max_memory_allocated() if device.startswith("cuda") else None
            )
            atomic_json(log, a.out / "training.json")
            print("VALID", json.dumps(metrics), flush=True)
            if last or patience >= a.patience:
                break
        ratio = step / max(1, a.steps - 1)
        warmup = min(1, (step + 1) / max(1, min(120, a.steps // 12)))
        lr = a.lr * warmup * (0.125 + 0.875 * math.cos(math.pi * 0.5 * ratio) ** 2)
        opt.param_groups[0]["lr"] = lr
        rec = trainset.get("own" if rng.random() < a.own else "web", rng, a.batch)
        opt.zero_grad(set_to_none=True)
        loss, stats = objective(net, rec, rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            adapter.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        trainlog += stats[:3]
        tokens += len(rec) * (rec.shape[1] - 2)
        if step < 3 or (step + 1) % 100 == 0:
            print(
                "step",
                step + 1,
                "nll",
                round(float(loss.detach()), 4),
                "s",
                round(time.monotonic() - started, 2),
                flush=True,
            )
    if a.demo:
        tok = Tokenizer.from_file(str(a.base / "tokenizer.json"))
        net.adapter = Adapter.open(a.out / "best.safetensors", device)
        examples = []
        for question in [
            "Привет, как тебя зовут?",
            "Что ты умеешь?",
            "Чему равно 5 + 7?",
            "Назови столицу Франции.",
            "Как открыть вкладку в браузере?",
            "Как сортировать входящие?",
            "Как работает фотосинтез?",
            "Что такое оперативная память?",
        ]:
            answer, trace = denoise(net, tok, question, length=48, steps=28)
            examples.append(dict(query=question, response=answer, steps=len(trace)))
        atomic_json(examples, a.out / "examples.json")
    return log


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("data/raw/dllm"))
    p.add_argument("--cache", type=Path, default=Path("data/cache/ru"))
    p.add_argument("--out", type=Path, default=Path("runs/chat"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--init", type=Path)
    p.add_argument("--rank", type=int, default=12)
    p.add_argument("--modules", nargs="+", default=["qkv", "out", "down"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=147)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--val-rounds", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.00016)
    p.add_argument("--optimizer", default="shira")
    p.add_argument("--seconds", type=float, default=10800)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--own", type=float, default=0.12)
    p.add_argument("--demo", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(args())
