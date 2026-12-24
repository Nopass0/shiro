"""A calibrated ESC-10 specialist with an additional rejection class for speech."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .events import GROUPS, choose, features
from .ocr import session
from .optim import optimizer


def prepare(dest):
    import soundfile as sf
    from scipy.signal import resample_poly

    from bench.ambient import GROUPS as categories
    from bench.fleurs import recordings
    from scripts.sound_data import ROOT

    model = session(".local/models/yamnet.onnx", 1)
    rows = []

    def add(x, fold, label):
        y, h = model.run(["output_0", "output_1"], {"waveform": x})
        rows.append((fold, label, y, h))

    for row in csv.DictReader((ROOT / "index.csv").open()):
        x, rate = sf.read(ROOT / row["filename"], dtype="float32")
        x = resample_poly(x, 160, 441).astype(np.float32)
        add(x, int(row["fold"]), list(categories).index(row["category"]))
    for i, (_, _, pcm) in enumerate(recordings()):
        if len(pcm) >= 80000:
            add(pcm[:80000].astype(np.float32) / 32768, 1 + i % 5, 10)
    fold, target, y, h = map(np.stack, zip(*rows))
    np.savez(dest, fold=fold, target=target, y=y, h=h)
    print("extracted", y.shape, h.shape, flush=True)


def run():
    torch.manual_seed(43)
    torch.set_num_threads(1)
    loc = Path("data/cache/ambient.npz")
    if not loc.exists():
        prepare(loc)
    with np.load(loc) as z:
        fold, t, y, h = [z[k] for k in ("fold", "target", "y", "h")]
    train = fold < 4
    x = features(y, h)
    X = torch.from_numpy(
        np.concatenate(
            [
                x[train],
                np.repeat(
                    features(y[train].mean(1), h[train].mean(1))[:, None, :], 4, 1
                ),
            ],
            1,
        ).reshape(-1, x.shape[-1])
    )
    target = torch.from_numpy(np.repeat(t[train], 14)).long()
    probs = 1.0 / np.bincount(target.numpy())[target.numpy()] ** 0.68
    probs = torch.tensor(probs)
    rng = torch.Generator().manual_seed(86)

    def measure(mask, w):
        result = []
        for pred, emb, g in zip(y[mask], h[mask], t[mask]):
            k, p, _ = choose(pred.mean(0), emb.mean(0), w)
            valid = (
                (k in GROUPS[g]) if g < 10 else (k in (0, 1, 2, 3, 4, 5, 12, 63, 65))
            )
            win = [choose(a, b, w)[0] for a, b in zip(pred, emb)]
            hit = sum(s in GROUPS[g] for s in win) if g < 10 else 0
            result.append(
                (
                    int(g),
                    int(valid),
                    int(hit),
                    int(k in [69, 283, 20, 400, 94, 44, 341, 333, 292, 288]),
                )
            )
        a = np.asarray(result)
        env = a[a[:, 0] < 10]
        neg = a[a[:, 0] == 10]
        return dict(
            events=len(env),
            correct=int(env[:, 1].sum()),
            speech=len(neg),
            false_event_on_speech=int(neg[:, 3].sum()),
            correct_windows=int(env[:, 2].sum()),
            windows=10 * len(env),
            at_least_one=int((env[:, 2] > 0).sum()),
            by_id=[int(env[env[:, 0] == k, 1].sum()) for k in range(10)],
        )

    hist = []
    best = -1
    for name, lr in [("shira", 0.017), ("adamw", 0.018)]:
        torch.manual_seed(43)
        net = torch.nn.Linear(X.shape[1], 11)
        opt = optimizer(name, net.parameters(), lr)
        rng.manual_seed(86)
        for i in range(1301):
            if i % 100 == 0:
                w = dict(
                    matrix=net.weight.detach().numpy().copy(),
                    offset=net.bias.detach().numpy().copy(),
                )
                rep = measure(fold == 4, w)
                hist.append(dict(opt=name, step=i, **rep))
                score = (
                    rep["correct"]
                    + 0.035 * rep["correct_windows"]
                    - rep["false_event_on_speech"]
                )
                if score > best:
                    best = score
                    win = w
                    row = hist[-1]
            if i == 1300:
                break
            sel = torch.multinomial(probs, 96, replacement=True, generator=rng)
            loss = F.cross_entropy(
                net(F.dropout(X[sel], p=0.25, training=True)),
                target[sel],
                label_smoothing=0.02,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    np.savez("models/events.npz", **win)
    rep = dict(
        train=int(train.sum()),
        validation=int((fold == 4).sum()),
        validation_best=row,
        history=hist,
        test=measure(fold == 5, win),
        parameters=int(sum(v.size for v in win.values())),
    )
    Path("reports/events_model.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(row, rep["test"])


if __name__ == "__main__":
    run()
