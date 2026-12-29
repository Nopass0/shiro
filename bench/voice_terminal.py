"""Compare the initial and boundary-aware readings of «я открыла»."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.voice_challenge import canonical, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_clusters import CHECK, InitialClusters
from bench.voice_clusters_data import DATA
from bench.voice_diction import evaluate
from bench.voice_emphasis import active
from shira.mel_clusters import Clusters

SENTENCES = [
    ("neutral", "Посмотри на документ, который я открыла."),
    ("curious", "А ты знаешь, сколько вкладок я открыла?"),
    ("joy", "Ура, вот какую дверь я открыла!"),
    ("playful", "Ну и что же я открыла?"),
    ("focused", "На экране осталась таблица, которую я открыла."),
    ("serious", "Ты понимаешь, что я открыла?"),
    ("neutral", "А это окно я открыла."),
    ("calm", "Вот письмо, которое я открыла."),
    ("serious", "Пока я помню, какой файл я открыла."),
    ("neutral", "Мне нужно уточнить, что я открыла."),
    ("focused", "А вот и первая ссылка, которую я открыла."),
    ("curious", "Помнишь, какую папку я открыла?"),
    ("calm", "Я покажу тебе фотографию, которую я открыла."),
    ("playful", "Угадай, какое приложение я открыла!"),
    ("joy", "Смотри, какой необычный рисунок я открыла!"),
    ("neutral", "Наконец я нашла карту, которую я открыла."),
    ("calm", "Можно проверить, сколько окон я открыла."),
    ("curious", "Как думаешь, что я открыла?"),
    ("serious", "Покажи, какой раздел я открыла."),
    ("focused", "Здесь лежит список, который я открыла."),
    ("neutral", "Это не тот отчёт, который я открыла."),
    ("joy", "Этот новый уровень я открыла!"),
    ("playful", "Так вот какую страницу я открыла!"),
    ("calm", "Теперь я понимаю, что именно я открыла."),
]


def run(args):
    checked = verified_count(
        [(str(i), t) for i, (_, t) in enumerate(SENTENCES)],
        args.source,
        args.source / "cl15/report.json",
    )
    known = {canonical(t) for lines in DATA.values() for t in lines} | {
        canonical(t) for lines in CHECK.values() for _, t in lines
    }
    if {canonical(t) for _, t in SENTENCES} & known:
        raise ValueError("repeated test prompt")
    v = active(args.base, args.models)
    path = args.models / "voice_clusters.npz"
    original = InitialClusters.load(path, v.identity)
    final = Clusters.load(path, v.identity)
    if original is None or final is None:
        raise ValueError("matched cluster profiles required")
    prompts = [
        ("check", f"q{i}", "открыла", t, {"style": s, "rate": 1.0, "expression": None})
        for i, (s, t) in enumerate(SENTENCES)
    ]

    def toggle(enabled):
        v.clusters = final if enabled else original

    result = evaluate(v, prompts, None, "terminal", toggle)
    meta = {
        "source": v.identity,
        "profile": digest(path),
        "training_rows_checked": checked,
        "notes": "One known phrase ending in 24 previously unseen contexts. Same trained checkpoint, different placement of the learned residual. ASR onset padding is for diagnosis only.",
        **result,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(json.dumps(result["check"]["summary"], indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--report", type=Path, default=Path("reports/voice_terminal.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
