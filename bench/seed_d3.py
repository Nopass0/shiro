"""Paired command intent trials at fixed seeds. D3 is never needed at runtime."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from shira.language import hash_ids
from shira.optim import optimizer
from shira.policy import Policy
from shira.train_policy import Network, datasets


def challenge():
    for line in Path("bench/commands.tsv").read_text(encoding="utf8").splitlines():
        op, text = line.split("\t")
        for q in text.split("|"):
            yield op, q


def prior():
    with np.load("data/cache/d3/initial.npz") as f:
        x = f["vectors"]
        words = f["words"]
    digest = hashlib.sha256(x.tobytes()).hexdigest()
    if digest != "04addac82182539d33d70b429d45442e2ce6212699da105e7f71132be0ac0e2c":
        raise ValueError("D3 slice changed")
    x -= x.mean(0)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    u, s, v = np.linalg.svd(x, full_matrices=False)
    h = u[:, 3:51] * s[3:51]
    h /= h.std()
    scores = np.zeros((4096, 48), np.float32)
    count = np.zeros(4096, np.int32)
    for word, vector in zip(words, h):
        indices = [i for i in hash_ids(word) if i > 0]
        np.add.at(scores, indices, vector)
        np.add.at(count, indices, 1)
    scores /= np.sqrt(np.maximum(1, count))[:, None]
    return scores, count, digest


def study():
    torch.set_num_threads(2)
    data = datasets(Path("data/cache"), 18000, True, "cpu")
    x, y = data["train"][:2]
    val, yval = data["val"][:2]
    scores, counts, digest = prior()
    results = []
    winner = None
    for seed in [23, 62, 100, 250, 780]:
        for method in ["random", "d3", "shuffled"]:
            torch.manual_seed(seed)
            net = Network()
            if method != "random":
                v = scores.copy()
                if method == "shuffled":
                    v[counts > 0] = np.random.default_rng(seed).permutation(
                        v[counts > 0], axis=0
                    )
                with torch.no_grad():
                    e = net.embed.weight
                    mask = counts > 0
                    e[mask] = (e[mask] + torch.tensor(v[mask]) * 1.6) / (
                        1.0 + 1.6**2
                    ) ** 0.5
            opt = optimizer("adafactor", net.parameters(), 0.01)

            def predict(ids):
                return net.intent(
                    net.embed(ids).sum(1)
                    / (ids != 0).sum(1, keepdim=True).clamp_min(1).sqrt()
                )

            best = 1.0e9
            for step in range(301):
                if step % 20 == 0:
                    with torch.no_grad():
                        z = predict(val)
                        cost = float(F.cross_entropy(z, yval))
                        if cost < best:
                            best = cost
                            idx = step
                            acc = float((z.argmax(-1) == yval).float().mean())
                            state = {
                                n: t.detach().numpy().copy()
                                for n, t in net.state_dict().items()
                                if not n.startswith("ref.")
                            }
                if step >= 300:
                    break
                ix = torch.randint(len(x), (160,))
                loss = F.cross_entropy(predict(x[ix]), y[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            row = dict(
                seed=seed,
                method=method,
                val_best_step=idx,
                validation_loss=best,
                validation_accuracy=acc,
            )
            print(row, flush=True)
            results.append(row)
            if winner is None or winner[0] > best:
                winner = (best, row, state)
    _, row, state = winner
    model = Policy("models/policy.npz")
    base = sum(model.intent(q)[0].op == op for op, q in challenge())
    model.w.update(state)
    np.savez("runs/policy/d3.npz", **model.w)
    outcomes = [
        dict(query=q, expected=op, predicted=model.intent(q)[0].op)
        for op, q in challenge()
    ]
    test_x, test_y = data["test"][:2]
    report = dict(
        source="seamon67/D3-Omni-Mini",
        initial_embedding_sha256=digest,
        word_count=1069,
        token_rows=1218,
        used_buckets=int((counts > 0).sum()),
        selection="lowest validation CE over 5 paired seeds and 3 initializers. Separate hand-written queries evaluated only on the winner and existing model.",
        mean={
            m: np.mean([r["validation_accuracy"] for r in results if r["method"] == m])
            for m in ["random", "d3", "shuffled"]
        },
        winner=row,
        template_accuracy=float(
            np.mean(model.predict(test_x.numpy()).argmax(-1) == test_y.numpy())
        ),
        challenge_baseline=base,
        challenge_correct=sum(a["expected"] == a["predicted"] for a in outcomes),
        challenge_size=len(outcomes),
        trials=results,
        challenge=outcomes,
    )
    Path("reports/ablation/d3.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(report["mean"], report["winner"], report["challenge_correct"], base)


if __name__ == "__main__":
    study()
