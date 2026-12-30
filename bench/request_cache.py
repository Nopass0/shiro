"""Cache command scores for routing studies without executing actions."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.command_sets import cases, initial
from bench.request_negatives import controls, info
from shira.goals import query_ids
from shira.plan_tokens import Goal, Scene, State
from shira.request_net import Request
from shira.router import Router
from shira.semantic import Meaning


def build(base, models, folder, transfer):
    frozen = Meaning(base)
    host = Router(models, frozen, request=False)
    seen = cases()
    data = controls()
    samples = [(k, Goal.CHAT, q, State()) for k, group in data.items() for q in group]
    if transfer:
        samples = []
    for key in (
        ("transfer", "controls", "games_transfer")
        if transfer
        else ("hold", "games_hold")
    ):
        samples.extend((key, g, t, initial(g)) for g, t in seen[key])
    if not transfer:
        for line in Path("bench/commands.tsv").read_text(encoding="utf-8").splitlines():
            code, queries = line.split("\t")
            for text in queries.split("|"):
                samples.append(
                    (
                        "legacy",
                        Goal[code],
                        text,
                        State(scene=Scene.WINDOW, target=True, payload=True),
                    )
                )
    queries = [s[2] for s in samples]
    embeddings = []
    legacy = []
    print("rows", len(samples), flush=True)
    for i, (_, _, t, state) in enumerate(samples):
        original = host.interpret(t, state)
        embeddings.append(original.vector)
        legacy.append([int(original.goal), float(original.score)])
        if i % 1000 == 0:
            print("cached", i, flush=True)
    v = np.array(embeddings, dtype=np.float32)
    ids = np.asarray([query_ids(t) for t in queries], dtype=np.int64)
    folder.mkdir(parents=True, exist_ok=True)
    group = "transfer" if transfer else "dev"
    np.savez(folder / f"{group}.npz", ids=ids, features=v, legacy=legacy)
    rows = [(key, int(goal), text) for key, goal, text, _ in samples]
    (folder / f"{group}.json").write_text(
        json.dumps(
            {"rows": rows, "sources": info(data) if not transfer else {}},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def score(folder, root, tags, transfer=False):
    key = "transfer" if transfer else "dev"
    with np.load(folder / f"{key}.npz", allow_pickle=False) as f:
        q = f["ids"]
        x = f["features"]
        legacy = f["legacy"]
    records = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))["rows"]
    output = {}
    names = np.array([k for k, _, _ in records])
    goals = np.array([g for _, g, _ in records])
    for name in tags:
        if name == "legacy":
            pred = legacy[:, 0].astype(int)
        else:
            model = Request(root / name / "request.npz")
            y = model.forward(q, x)
            output[name] = y
            pred = y.argmax(-1)
        out = []
        for domain in dict.fromkeys(names):
            m = names == domain
            out.append(f"{domain}:{int((pred[m] != goals[m]).sum())}/{int(m.sum())}")
        print(name, " ".join(out))
    if output:
        np.savez(folder / f"{key}_scores.npz", **output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--root", type=Path, default=Path("runs/relay/request"))
    p.add_argument("--cache", type=Path, default=Path("runs/relay/probes"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--transfer", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    if a.rebuild:
        build(a.base, a.models, a.cache, a.transfer)
    score(a.cache, a.root, a.tags, a.transfer)
