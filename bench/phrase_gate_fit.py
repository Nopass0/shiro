"""Three-way intent gate trained on lexical and contextual views. Held scaffolds."""

from pathlib import Path
import argparse, json, hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from bench.phrase_gate_data import synthesize
from bench.phrase_sentences import batch_vectors
from bench.phrase_route import real_negative
from shira.semantic import Meaning
from shira.row_clock import RowClock


def encode(encoder, prompts, folder):
    key = hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:16]
    f = folder / (key + ".npy")
    if not f.exists():
        c = batch_vectors(encoder, prompts)
        chunks = []
        for i in range(0, len(prompts), 64):
            ids = encoder.tokenize(prompts[i : i + 64])
            x = encoder.table[ids].astype("f") * encoder.scale[ids]
            mask = (ids != 0)[:, :, None]
            valid = np.maximum(mask.sum(1) - 2, 1)
            # Remove the constant contribution of CLS and SEP tokens.
            x[:, 0] = 0
            x[np.arange(len(x)), valid[:, 0] + 1] = 0
            chunks.append(((x * mask).sum(1) / valid).astype("f"))
        np.save(f, np.stack((c, np.concatenate(chunks)), axis=1))
    return torch.from_numpy(np.load(f, allow_pickle=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--seed", type=int, default=32109)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.dir.mkdir(parents=True, exist_ok=True)
    train = synthesize(a.seed)
    val = synthesize(a.seed + 15, 1400, dev=True)
    external, lookup = real_negative(Path("data/raw"))
    for q in external[3600:5600]:
        train.setdefault(q, 0)
    for q in external[7600:8250]:
        val.setdefault(q, 0)
    for s in val:
        train.pop(s, None)
    inputs = list(train) + list(val)
    gold = torch.tensor([*train.values(), *val.values()])
    n = len(train)
    print(
        len(train),
        len(val),
        torch.bincount(gold[:n]).tolist(),
        torch.bincount(gold[n:]).tolist(),
        flush=True,
    )
    enc = Meaning(a.base)
    x = encode(enc, inputs, a.dir)
    key = hashlib.sha256("\n".join(inputs).encode()).hexdigest()[:16]
    np.savez(a.dir / "labels.npz", y=gold.numpy(), n=n, key=key)
    center = x[:n].mean(0)
    x = F.normalize(x - center, dim=-1)
    all_runs = []
    for variant in ("lexical", "context", "joint"):
        for method in ("row", "adam"):
            torch.manual_seed(871)
            z = (
                x[:, 1]
                if variant == "lexical"
                else x[:, 0]
                if variant == "context"
                else x.flatten(1)
            )
            net = nn.Sequential(
                nn.Linear(z.shape[1], 48), nn.ReLU(), nn.Dropout(0.2), nn.Linear(48, 3)
            )
            opt = (RowClock if method == "row" else torch.optim.AdamW)(
                net.parameters(), lr=0.009
            )
            run = dict(
                variant=variant,
                optimizer=method,
                train=n,
                valid=len(val),
                updates=[],
                weights=sum(p.numel() for p in net.parameters()),
            )
            best = 999999
            for i in range(1, 801):
                idx = torch.randint(n, (160,))
                out = net(F.dropout(z[idx], p=0.08, training=True))
                loss = F.cross_entropy(out, gold[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if i in (1, 40, 80, 160, 240, 400, 600, 800):
                    net.eval()
                    with torch.no_grad():
                        y = net(z[n:]).softmax(-1)
                        conf, top = y.max(-1)
                    net.train()
                    v = gold[n:]
                    cm = torch.bincount(v * 3 + top, minlength=9).view(3, 3)
                    wrong = (v != top) & (top != 0) & (conf >= 0.8)
                    miss = (v != 0) & ((v != top) | (conf < 0.8))
                    score = int(wrong.sum() * 6 + miss.sum())
                    run["updates"].append(
                        dict(
                            i=i,
                            cm=cm.tolist(),
                            miss=int(miss.sum()),
                            wrong=int(wrong.sum()),
                        )
                    )
                    if score < best:
                        best = score
                        run["chosen"] = i
                        np.savez_compressed(
                            a.dir / f"{variant}-{method}.npz",
                            center=center.numpy(),
                            mode=variant,
                            inp=net[0].weight.detach().numpy().T,
                            b1=net[0].bias.detach().numpy(),
                            out=net[3].weight.detach().numpy().T,
                            b2=net[3].bias.detach().numpy(),
                        )
            run["optimizer_bytes"] = sum(
                t.numel() * t.element_size()
                for v in opt.state.values()
                for t in v.values()
                if isinstance(t, torch.Tensor)
            )
            print(
                variant,
                method,
                run["chosen"],
                next(r for r in run["updates"] if r["i"] == run["chosen"]),
                flush=True,
            )
            all_runs.append(run)
            (a.dir / "runs.json").write_text(json.dumps(all_runs, indent=2) + "\n")


if __name__ == "__main__":
    main()
