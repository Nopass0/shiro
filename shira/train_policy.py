import argparse, random, time, json, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .examples import intent_data, pointer_data
from .language import OPS, FEATURE_COUNT
from .optim import optimizer, state_bytes
from .policy import Policy


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(4096, 48, padding_idx=0)
        self.intent = nn.Sequential(
            nn.Linear(48, 80), nn.ReLU(), nn.Linear(80, len(OPS))
        )
        self.ref = nn.Sequential(
            nn.Linear(FEATURE_COUNT, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, ids, x, mask):
        pooled = (
            self.embed(ids).sum(1) / (ids != 0).sum(1, keepdim=True).clamp_min(1).sqrt()
        )
        return self.intent(pooled), self.ref(x).squeeze(-1).masked_fill(~mask, -1e4)


def datasets(cache, n, raw, device):
    result = {}
    for i, (split, size) in enumerate(
        [("train", n), ("val", max(500, n // 6)), ("test", max(700, n // 5))]
    ):
        f = cache / f"policy-{split}-{size}-atlas{int(bool(raw))}-v1.npz"
        if not f.is_file():
            print("building", split, size, flush=True)
            ids, op = intent_data(size * 2, 518 + i, i > 0)
            X, y, mask, count = pointer_data(size, 933 + i, split, raw)
            np.savez(f, ids=ids, op=op, X=X, y=y, mask=mask, count=count)
        with np.load(f) as d:
            result[split] = [
                torch.as_tensor(d[k], device=device)
                for k in ("ids", "op", "X", "y", "mask")
            ] + [int(d["count"])]
    return result


@torch.no_grad()
def evaluate(net, data):
    ids, op, x, y, mask, count = data
    out, loc = net(ids, x, mask)
    acc = lambda preds, labels: float((preds.argmax(-1) == labels).float().mean())
    return dict(
        intent_acc=acc(out, op),
        pointer_acc=acc(loc, y),
        atlas_acc=acc(loc[:count], y[:count]) if count else None,
        synthetic_acc=acc(loc[count:], y[count:]),
        atlas_examples=count,
        examples=len(y),
        loss=float(F.cross_entropy(out, op) + F.cross_entropy(loc, y)),
    )


def train(data, steps, batch, device, name, lr, seed, folder):
    torch.manual_seed(seed)
    random.seed(seed)
    net = Network().to(device)
    opt = optimizer(name, net.parameters(), lr)
    ids, op, x, y, mask, count = data["train"]
    history = []
    start = time.perf_counter()
    best = float("inf")
    checkpoint = folder / f"{name}-{lr}-{seed}.npz"
    for step in range(steps + 1):
        if step in (0, steps) or step % max(1, steps // 8) == 0:
            net.eval()
            metrics = evaluate(net, data["val"])
            net.train()
            history.append(dict(step=step, **metrics))
            if metrics["loss"] < best:
                with checkpoint.with_suffix(".tmp").open("wb") as f:
                    np.savez(
                        f,
                        **{
                            k: v.detach().cpu().numpy()
                            for k, v in net.state_dict().items()
                        },
                    )
                os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
                best = metrics["loss"]
        if step == steps:
            break
        a = torch.randint(len(ids), (batch,), device=device)
        b = torch.randint(len(y), (batch,), device=device)
        out, loc = net(ids[a], x[b], mask[b])
        loss = F.cross_entropy(out, op[a]) + F.cross_entropy(loc, y[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    record = dict(
        seed=seed,
        optimizer=name,
        lr=lr,
        parameters=sum(p.numel() for p in net.parameters()),
        seconds=round(time.perf_counter() - start, 3),
        optimizer_bytes=state_bytes(opt),
        history=history,
        validation_loss=best,
        file=checkpoint.name,
    )
    print(
        name,
        seed,
        lr,
        "seconds",
        record["seconds"],
        "val",
        min(history, key=lambda a: a["loss"]),
        flush=True,
    )
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/policy"))
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--atlas", type=Path, default=Path("data/raw/windows.json"))
    p.add_argument("--synthetic-only", action="store_true")
    p.add_argument("--samples", type=int, default=18000)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=160)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=[23, 62, 100])
    p.add_argument(
        "--configs",
        nargs="+",
        default=[
            "shira:0.004",
            "adamw:0.004",
            "unprojected:0.004",
            "sgd:0.08",
            "adafactor:0.02",
        ],
    )
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.cache.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    data = datasets(a.cache, a.samples, None if a.synthetic_only else a.atlas, a.device)
    results = []
    for seed in a.seeds:
        for config in a.configs:
            name, lr = config.split(":")
            results.append(
                train(data, a.steps, a.batch, a.device, name, float(lr), seed, a.out)
            )
            (a.out / "trials.json").write_text(json.dumps(results, indent=1) + "\n")
    best = min(results, key=lambda x: x["validation_loss"])
    weights = a.out / best["file"]
    net = Network().to(a.device)
    with np.load(weights) as w:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
    test = evaluate(net.eval(), data["test"])
    ids, op, x, y, mask, count = data["test"]
    policy = Policy(weights)
    with torch.no_grad():
        out, loc = net(ids[:200], x[:200], mask[:200])
        np.testing.assert_allclose(
            policy.predict(ids[:200].cpu().numpy()),
            out.softmax(-1).cpu().numpy(),
            atol=2e-5,
        )
        np.testing.assert_allclose(
            np.where(
                mask[:200].cpu().numpy(), policy.rank(x[:200].cpu().numpy()), -1e4
            ),
            loc.cpu().numpy(),
            atol=2e-5,
        )
    print("winner", best["file"], test)
    (a.out / "policy.npz").write_bytes(weights.read_bytes())
    (a.out / "policy.json").write_text(
        json.dumps(
            dict(
                trials=results,
                winner=best["file"],
                test=test,
                train_size=a.samples,
                train_atlas=data["train"][-1],
                batch=a.batch,
                device=a.device,
                threads=a.threads,
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
