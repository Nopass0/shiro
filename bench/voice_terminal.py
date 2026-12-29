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


INTERNAL = [
    ("neutral", "Вот какую страницу я открыла. Посмотри на вторую строчку."),
    ("curious", "Ты помнишь, какой документ я открыла? Я забыла."),
    ("serious", "Вот файл, который я открыла. Он пустой."),
    ("playful", "А угадай, что я открыла? Подскажу, это игра."),
    ("focused", "Посмотри на карту, которую я открыла. Видишь мост?"),
    ("neutral", "Ты видишь, что я открыла? Внизу список."),
    ("calm", "Именно это окно я открыла. Давай посмотрим ещё раз."),
    ("joy", "Наконец я открыла! Полчаса уже пытаюсь."),
    ("serious", "Смотри, какую папку я открыла. Она чужая."),
    ("curious", "А ты видел, какую карту я открыла? Как её зовут?"),
    ("neutral", "Вот две таблицы, которые я открыла. У них разные даты."),
    ("focused", "Сколько окон я открыла? У меня получилось пять."),
    ("playful", "Интересно, что же я открыла? Это сюрприз."),
    ("neutral", "Проверь адрес, который я открыла. Тут пропущена буква."),
    ("calm", "Это не то письмо, которое я открыла. Нужное ниже."),
    ("curious", "Видишь, сколько ссылок я открыла? Их уже десять."),
    ("neutral", "Я выбрала ролик, который я открыла. Он короткий."),
    ("serious", "Ты уверен, что это я открыла? Я не помню."),
    ("focused", "Проверь, какую версию я открыла. Вверху номер."),
    ("neutral", "Уже не помню, сколько их я открыла. Надо посчитать."),
]


class SegmentOnly(Clusters):
    """The version that protected the last sentence of a segment only."""

    protect_internal = False


def run(args):
    examples = INTERNAL if args.internal else SENTENCES
    checked = verified_count(
        [(str(i), t) for i, (_, t) in enumerate(examples)],
        args.source,
        args.source / "cl15/report.json",
    )
    known = {canonical(t) for lines in DATA.values() for t in lines} | {
        canonical(t) for lines in CHECK.values() for _, t in lines
    }
    if {canonical(t) for _, t in examples} & known:
        raise ValueError("repeated test prompt")
    v = active(args.base, args.models)
    v.questions = False
    path = args.models / "voice_clusters.npz"
    before = SegmentOnly if args.internal else InitialClusters
    original = before.load(path, v.identity)
    final = Clusters.load(path, v.identity)
    if original is None or final is None:
        raise ValueError("matched cluster profiles required")
    prompts = [
        ("check", f"q{i}", "открыла", t, {"style": s, "rate": 1.0, "expression": None})
        for i, (s, t) in enumerate(examples)
    ]

    def toggle(enabled):
        v.clusters = final if enabled else original

    result = evaluate(v, prompts, None, "terminal", toggle)
    meta = {
        "source": v.identity,
        "profile": digest(path),
        "training_rows_checked": checked,
        "notes": "One known verb in new contexts. Same trained checkpoint, different placement of the learned residual. ASR onset padding is for diagnosis only.",
        "position": "within segment" if args.internal else "end of segment",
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
    p.add_argument("--internal", action="store_true")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if not args.report:
        name = "voice_internal" if args.internal else "voice_terminal"
        args.report = Path("reports") / (name + ".json")
    run(args)


if __name__ == "__main__":
    main()
