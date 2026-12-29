"""Teach a small diacritic head with independent fonts and lexical sets."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from bench.train_read import serialize
from shira.dots import letters, tile
from shira.ocr import session
from shira.optim import optimizer
from shira.printnet import crop

WORDS = [
    "лёд клён берёза ёлка отчёт счёт платёж ёмкость партнёр учёный свёртка самолёт полёт съёмка приём арендатор зелёный темнее жест сердечный клетка шёлк Стёпа Пётр полоса Звёздный ёжик лёгкий берёт рёв гнёзда всё четвёртый точёный трёх норм ещё чёрный наём большой съезд мерный опёка обозреватель диспетчер район инженер встретились весна зелень выбор единица размер клей дерево дождей житель южнее репетиция стоимость ведомый крем первый смена редактор мастер. электричество".replace(
        ".", ""
    ).split(),
    [
        "Орёл",
        "налёт",
        "ружьё",
        "мёд",
        "слёзы",
        "восемь",
        "время",
        "высокий",
        "есть",
        "печать",
        "номер",
        "жильё",
        "посёлок",
        "устремление",
        "дёрнуть",
        "черта",
        "бельё",
        "хребет",
        "приёмная",
        "секретарь",
        "зрение",
        "вечер",
        "Фёдор",
        "майор",
        "смерть",
        "герой",
        "соперник",
        "едкий",
        "пчёлы",
    ],
    [
        "Алёна",
        "Евгений",
        "расчёт",
        "паспорт",
        "семена",
        "бухгалтерия",
        "забытьё",
        "лёгкость",
        "мелкий",
        "трёхдневный",
        "вычет",
        "отдел",
        "настроение",
        "бревно",
        "перелёт",
        "маркер",
        "менеджер",
        "деревня",
        "небо",
        "вёсла",
        "ёрш",
        "причёска",
        "Тёма",
        "акварель",
        "гранёный",
        "береговой",
        "черёмуха",
    ],
]


def word_sets():
    """Audit lexical separation even after the base OCR folds ё to е."""
    groups = [{word.casefold().replace("ё", "е") for word in group} for group in WORDS]
    if any(
        len(groups[i]) != len(WORDS[i])
        or any(groups[i] & other for other in groups[:i])
        for i in range(len(groups))
    ):
        raise ValueError("Overlapping synthetic word sets")
    return groups


def split_info():
    groups = word_sets()
    seen = set()
    audit = []
    for i, words in enumerate(groups):
        paths = fonts(i)
        if not paths:
            raise ValueError(f"No typefaces found for split {i}")
        digests = {hashlib.sha256(p.read_bytes()).digest() for p in paths}
        if digests & seen:
            raise ValueError("Overlapping font files")
        seen.update(digests)
        audit.append(
            {
                "normalized_words": len(words),
                "eligible_words": sum("е" in w for w in words),
                "fonts": len(paths),
                "unique_font_files": len(digests),
                "fonts_sha256": hashlib.sha256(b"".join(sorted(digests))).hexdigest(),
            }
        )
    return audit


def fonts(part):
    if part == 2:
        return sorted(Path("assets/fonts").glob("NotoSans*.ttf"))
    root = Path("/usr/share/fonts/truetype")
    patterns = (
        (
            "dejavu/DejaVuSans*.ttf",
            "liberation/LiberationSans*.ttf",
            "liberation/LiberationSerif*.ttf",
        )
        if not part
        else ("open-sans/OpenSans*.ttf",)
    )
    return sorted(
        p for pattern in patterns for p in root.glob(pattern) if "Oblique" not in p.name
    )


@lru_cache(maxsize=1200)
def get_font(path, size):
    return ImageFont.truetype(str(path), size)


def sample(rng, names, words):
    typ = names[int(rng.integers(len(names)))]
    point = int(rng.integers(11, 24))
    font = get_font(typ, point)
    word = str(rng.choice(words)).casefold().replace("ё", "е")
    word = "".join("ё" if ch == "е" and rng.random() < 0.43 else ch for ch in word)
    mode = rng.random()
    word = word.capitalize() if mode < 0.57 else word.upper() if mode < 0.69 else word
    bounds = font.getbbox(word)
    w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
    pad = 5
    paper = int(rng.integers(0, 65))
    ink = int(rng.integers(146, 256))
    if rng.random() < 0.75:
        ink, paper = paper, ink
    image = Image.new("L", (w + pad * 2, h + pad * 2), paper)
    ImageDraw.Draw(image).text(
        (pad - bounds[0], pad - bounds[1]), word, font=font, fill=ink
    )
    a = np.array(image)
    if rng.random() < 0.4:
        a = cv2.GaussianBlur(a, (3, 3), rng.uniform(0.25, 0.65))
    noise = rng.normal(0.0, rng.uniform(0.0, 6.0), a.shape)
    a = np.uint8(np.clip(a + noise, 0, 255))
    return crop(a, (0, 0, a.shape[1], a.shape[0])), word.casefold()


def examples(net, part, count):
    names = fonts(part)
    words = [s for s in WORDS[part] if any(c in s.casefold() for c in "её")]
    rng = np.random.default_rng(7412 + part)
    examples = []
    truth = []
    kept = 0
    for start in range(0, count, 48):
        pack = [sample(rng, names, words) for _ in range(min(count - start, 48))]
        images = np.stack([p[0] for p in pack])[:, None].astype("f") / 255
        pred = net.run(None, {"ink": images})[0]
        for scores, (canvas, text) in zip(pred, pack, strict=True):
            word, at = letters(scores)
            if word != text.replace("ё", "е"):
                continue
            kept += 1
            for i, ch in enumerate(text):
                if ch in "её":
                    examples.append(tile(canvas, at[i]))
                    truth.append(int(ch == "ё"))
    print(part, count, kept, len(truth), sum(truth), flush=True)
    return (
        torch.tensor(np.stack(examples), dtype=torch.float32).reshape(-1, 528) / 255,
        torch.tensor(truth, dtype=torch.float32),
        kept,
    )


def metrics(data, net):
    x, y, kept = data
    with torch.inference_mode():
        yes = torch.sigmoid(net(x)[:, 0]) >= 0.85
    need = y > 0.5
    return {
        "aligned_names": kept,
        "letters": len(y),
        "contains_dots": int(need.sum()),
        "missed": int((need & ~yes).sum()),
        "extra": int((yes & ~need).sum()),
    }


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(530)
    splits = split_info()
    cv2.setNumThreads(1)
    reader = session(Path("models/glyph_check.onnx"), 1)
    train = examples(reader, 0, a.n)
    dev = examples(reader, 1, a.n // 5)
    model = nn.Sequential(
        nn.Linear(528, 48), nn.ReLU(), nn.Linear(48, 16), nn.ReLU(), nn.Linear(16, 1)
    )
    opt = optimizer("shira", model.parameters(), 0.003)
    top = 10**9
    hist = []
    for step in range(26):
        if step:
            for idx in torch.randperm(len(train[0])).split(128):
                logit = model(train[0][idx])[:, 0]
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logit, train[1][idx]
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        s = metrics(dev, model)
        error = s["missed"] + 3 * s["extra"]
        hist.append([step, s["missed"], s["extra"]])
        if error < top:
            selected = serialize(model)
            state = {k: w.clone() for k, w in model.state_dict().items()}
            epoch = step
            top = error
    model.load_state_dict(state)
    test = examples(reader, 2, a.n // 5)
    report = {
        "n_attempted": [a.n, a.n // 5, a.n // 5],
        "seed": 530,
        "split_seeds": [7412, 7413, 7414],
        "split_order": ["train", "dev", "test"],
        "splits": splits,
        "parameters": sum(v.numel() for v in model.parameters()),
        "reader_sha256": hashlib.sha256(
            Path("models/glyph_check.onnx").read_bytes()
        ).hexdigest(),
        "scope": "Synthetic letter classification only on examples where base CTC alignment matches. Dev selection minimizes missed dots plus three times extra dots.",
        "threshold": 0.85,
        "best": epoch,
        "scores": hist,
        "train": metrics(train, model),
        "dev": metrics(dev, model),
        "test": metrics(test, model),
    }
    a.out.mkdir(exist_ok=True, parents=True)
    np.savez(a.out / "dots.npz", **selected)
    report["sha256"] = hashlib.sha256((a.out / "dots.npz").read_bytes()).hexdigest()
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["test"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/dots"))
    p.add_argument("--n", type=int, default=16000)
    run(p.parse_args())
