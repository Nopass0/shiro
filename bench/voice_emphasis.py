"""Fit two stress-aware F0/energy regressors and test complete CPU synthesis.

No new reference audio is fetched. Re-training needs the original, private
mel shards with the checksums and train/valid assignment of cl15.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.voice_articulation import synthesize
from bench.voice_challenge import Judge, paired, score, summarize, verified_count
from bench.voice_clock import BASE, ROOT, digest, entries
from bench.voice_opening import load_voice
from shira.mel import letters
from shira.mel_diction import Diction
from shira.mel_emphasis import SOURCE, WEIGHTS, basis, nearest
from shira.mel_expression import progress
from shira.mel_release import Release
from shira.mel_stress import lookup

# Prompts written after locking both contours. Use the same words for both
# labels so that lexical identity cannot by itself account for the contrast.
PROMPTS = (
    ("meter", "Да ты только погляди на этот счёт!"),
    ("room", "Мы снова в той самой комнате!"),
    ("second", "Кто же мог такое придумать?"),
    ("corner", "А вот и недостающий уголок картины!"),
    ("table", "Сумма в каждой строке теперь совпадает!"),
    ("night", "Все фонари в парке зажглись одновременно."),
    ("exit", "Так вот где был второй выход!"),
    ("news", "Там новое письмо от знакомого художника."),
    ("train", "Этот поезд пришёл на минуту раньше."),
    ("late", "Вот и дождались ответа! Наконец-то!"),
    ("panel", "Панель снова на прежнем месте!"),
    ("book", "На последней странице кто-то нарисовал звезду."),
    ("puzzle", "Здесь каждая деталь имеет значение!"),
    ("calendar", "Всё решится уже завтра утром."),
    ("sky", "Ты это видишь? Снег пошёл!"),
    ("turn", "Дай мне сделать ещё один ход!"),
    ("boat", "На воде вдруг показалась красная лодка."),
    ("screen", "Надпись на экране стала совсем другой!"),
    ("friend", "Ты опять сделал это за меня!"),
    ("gift", "В коробке оказался целый набор красок!"),
    ("bird", "Послушай, кто поёт у нас за окном!"),
    ("show", "Мне уже прислали приглашение на выставку."),
    ("note", "Что за странная записка? Она была на столе."),
    ("story", "Я до сих пор не верю, что это правда!"),
)


def solve(x, y, w):
    """Five IRLS steps minimize a pseudo-Huber loss plus ridge penalty."""
    beta = np.zeros((x.shape[1], y.shape[1]))
    for _ in range(5):
        for k, scale in enumerate((0.85, 0.32)):
            s = w / np.sqrt(1 + np.square((x @ beta[:, k] - y[:, k]) / scale))
            beta[:, k] = np.linalg.solve(
                (x.T * s) @ x + 12 * np.eye(x.shape[1]), (x.T * s) @ y[:, k]
            )
    return beta


def extract(root):
    import torch

    from scripts.speech_shards import restore
    from shira.intonation import basis as pitch_basis
    from shira.intonation import hints

    torch.set_num_threads(1)
    table = pitch_basis("cpu")
    shards = json.loads((root / "cl15/report.json").read_text("utf8"))["shards"]
    rows = {"perfjoy": [], "perfannoyed": []}
    for group, part, _, row in entries(root, shards):
        if group not in rows:
            continue
        t = row["stress"]
        _, h, d = letters(t, row["dur"])
        mel = restore(row["mel"])
        if len(mel) % 2:
            mel = np.r_[mel, mel[-1:]]
        q = hints(
            (torch.from_numpy(mel[None]) + 2) * 0.5, torch.ones(1, len(mel), 1), table
        )[0].numpy()
        if np.sum(q[:, 1] > 0.52) < 7:
            continue
        phase = progress(t.replace("+", ""), d, len(q))
        dist = nearest(h, d, len(q))
        voiced = q[:, 1] > 0.54
        if voiced.any():
            a = np.column_stack((phase, dist, q[:, :3]))[voiced].astype("f")
            rows[group].append((part, a))
    return rows


def fit(root):
    rows = extract(root)
    models = []
    report = {}
    for label, utterances in rows.items():
        train = [a for part, a in utterances if part == "train"]
        valid = [a for part, a in utterances if part == "valid"]
        tr = np.concatenate(train).astype("d")
        va = np.concatenate(valid).astype("d")
        beta = solve(basis(*tr[:, :2].T), tr[:, [2, 4]], tr[:, 3])
        models.append(beta)
        pred = basis(*va[:, :2].T) @ beta
        targets = va[:, [2, 4]]
        base = np.median(tr[:, [2, 4]], axis=0)
        report[label] = {
            "train": len(train),
            "valid": len(valid),
            "train_pairs": len(tr),
            "valid_pairs": len(va),
            "constant_mae": np.abs(targets - base).mean(0).round(5).tolist(),
            "predicted_mae": np.abs(targets - pred).mean(0).round(5).tolist(),
        }
    W = np.array(models).round(5)
    return {
        "parameters": W.size,
        "groups": report,
        "weights": W.tolist(),
        "max_weight_error": round(float(np.max(abs(W - WEIGHTS))), 7),
    }


def active(base, folder):
    v = load_voice(base, folder)
    if v.identity != SOURCE:
        raise ValueError("requires cl15")
    v.front.readings = lookup(folder / "voice_stress.bin")
    v.diction = Diction.load(folder / "voice_diction.npz", v.identity)
    v.word_release = Release.load(folder / "voice_release.npz", v.identity)
    if v.diction is None or v.word_release is None:
        raise ValueError("requires current diction and release profiles")
    # Match actual desktop CPU block selection; exclude a one-off warmup.
    synthesize(v, "Всё готово.")
    return v


def evaluate(root, base, folder, out):
    import soundfile as sf

    checked = verified_count(PROMPTS, root, root / "cl15/report.json")
    voice = active(base, folder)
    judge = Judge()
    modes = ("joy", "elated", "annoyed", "angry")
    results = {m: [] for m in modes}
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for i, (case, phrase) in enumerate(PROMPTS):
        # Rotate presentation order across phrases.
        for m in np.roll(modes, i % 4):
            m = str(m)
            x, t = synthesize(voice, phrase, m)
            r = score(judge, phrase, x)
            results[m].append(dict(case=case, phrase=phrase, **t, **r))
            if out:
                sf.write(out / f"{case}-{m}.wav", np.pad(x, (0, 6240)), 24000)
        print(i + 1, case, flush=True)
    return {
        "checked": checked,
        "profiles": {p.name: digest(p) for p in sorted(folder.glob("voice_*.npz"))},
        "modes": {m: summarize(rows) for m, rows in results.items()},
        "changes": {
            b: paired(results[a], results[b])
            for a, b in (("joy", "elated"), ("annoyed", "angry"))
        },
        "results": results,
    }


def run():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, default=ROOT)
    a.add_argument("--base", type=Path, default=BASE)
    a.add_argument("--models", type=Path, default=Path("models"))
    a.add_argument("--report", type=Path, default=Path("reports/voice-emphasis.json"))
    a.add_argument("--listen", type=Path)
    a.add_argument("--fit-only", action="store_true")
    args = a.parse_args()
    start = time.monotonic()
    result = {"source": SOURCE, "fit": fit(args.root)}
    print(
        result["fit"]["groups"],
        "fit error",
        result["fit"]["max_weight_error"],
        flush=True,
    )
    if not args.fit_only:
        if result["fit"]["max_weight_error"] > 0.0001:
            raise ValueError("shipped coefficients differ from fit")
        result["synthesis"] = evaluate(args.root, args.base, args.models, args.listen)
    result["elapsed_s"] = round(time.monotonic() - start, 2)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    run()
