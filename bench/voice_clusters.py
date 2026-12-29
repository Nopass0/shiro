"""Evaluate the cl15 cluster adapter in fresh full sentences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.voice_challenge import canonical, verified_count
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_clusters_data import DATA
from bench.voice_diction import evaluate
from bench.voice_diction_data import PROMPTS
from bench.voice_emphasis import active
from bench.voice_release_data import CUES
from shira.language import clean
from shira.mel_clusters import WORDS, Clusters, locate
from shira.mel_diction import spelling

CHECK = {
    "анна": [
        ("neutral", "Анна предложила встретиться у входа."),
        ("focused", "Анна отправила мне вторую версию документа."),
        ("curious", "Анна уже передала тебе ключи от машины?"),
        ("calm", "Анна вернётся после обеда."),
        ("playful", "Анна, а ты умеешь играть в шахматы?"),
        ("calm", "Анна попросила оставить записку."),
        ("neutral", "Анна видела первую фотографию."),
        ("joy", "Анна нашла решение нашей задачи!"),
        ("serious", "Анна не получила последнее сообщение."),
        ("neutral", "Анна сегодня работает дома."),
        ("curious", "Анна сказала, где лежит зелёная папка?"),
        ("focused", "Анна закончила проверку и вышла."),
    ],
    "открыла": [
        ("focused", "Я открыла страницу с итогами за неделю."),
        ("neutral", "Похоже, я открыла прошлую версию."),
        ("calm", "Я открыла нужный список и вижу твоё имя."),
        ("serious", "Я открыла только сам документ."),
        ("curious", "А ты видел, какое письмо я открыла?"),
        ("playful", "Смотри, что я открыла в этот раз!"),
        ("neutral", "Я открыла окно в конце коридора."),
        ("joy", "Я открыла тайную комнату!"),
        ("calm", "Я открыла почту и проверила новые сообщения."),
        ("focused", "Теперь я открыла папку с фотографиями."),
        ("neutral", "Я открыла сразу два снимка."),
        ("curious", "Как думаешь, я открыла правильный раздел?"),
    ],
    "исправлю": [
        ("focused", "Заметила лишний пробел. Сейчас исправлю."),
        ("calm", "Не переживай, я сама всё исправлю."),
        ("serious", "Там есть ещё одна ошибка, я её исправлю."),
        ("playful", "Ну хорошо, уговорил, исправлю."),
        ("neutral", "Сначала я посмотрю, потом исправлю."),
        ("calm", "Спасибо за подсказку, обязательно исправлю."),
        ("joy", "Ура, я поняла, как это сделать! Сейчас исправлю."),
        ("neutral", "Эту строчку я исправлю."),
        ("focused", "Если формула неверная, я её сразу исправлю."),
        ("neutral", "Такую мелочь я за минуту исправлю."),
        ("curious", "Хочешь, я это исправлю?"),
        ("serious", "Проверю и при необходимости исправлю."),
    ],
    "уголок": [
        ("calm", "У окна есть уютный уголок."),
        ("neutral", "Поверни фотографию за нижний уголок."),
        ("focused", "Осталось приклеить последний уголок."),
        ("playful", "Нашла ещё один смешной уголок!"),
        ("neutral", "На обложке немного загнулся уголок."),
        ("serious", "Кажется, здесь повреждён уголок."),
        ("curious", "Может быть, взять другой уголок?"),
        ("joy", "Смотри, мы собрали целый уголок!"),
        ("focused", "Перетащи маленький красный уголок."),
        ("calm", "Давай аккуратно загнём верхний уголок."),
        ("curious", "Почему здесь остался белый уголок?"),
        ("neutral", "У этой детали ровно один острый уголок."),
    ],
}


def cases():
    for term, items in CHECK.items():
        for j, (style, text) in enumerate(items):
            yield (
                "check",
                f"w{WORDS.index(term)}-{j}",
                clean(term),
                text,
                {"style": style, "rate": 1.0, "expression": None},
            )


class InitialClusters(Clusters):
    """Keep the original full-word experiment reproducible."""

    protect_end = False


def run(args):
    prompts = list(cases())
    checked = verified_count(
        [(name, text) for _, name, _, text, _ in prompts], args.source, args.reference
    )
    supplements = [
        *PROMPTS,
        *(t for _, lines in CUES for t in lines),
        *(t for lines in DATA.values() for t in lines),
    ]
    if {canonical(t) for t in supplements} & {canonical(p[3]) for p in prompts}:
        raise ValueError("supplement overlaps evaluation")
    v = active(args.base, args.models)
    v.questions = False
    profile = InitialClusters.load(args.models / "voice_clusters.npz", v.identity)
    if profile is None:
        raise ValueError("missing cluster profile")
    for _, label, key, t, _ in prompts:
        stress = spelling(v.front.stress(t))
        if [clean(k) for k, _, _ in locate(stress)] != [key]:
            raise ValueError(f"{label}: {stress}")

    def set_profile(enabled):
        v.clusters = profile if enabled else None

    summary = evaluate(v, prompts, None, "clusters", set_profile)
    report = {
        "source": v.identity,
        "profiles": {
            k: digest(args.models / f"voice_{k}.npz")
            for k in (
                "profile",
                "dialogue",
                "reactions",
                "expression",
                "diction",
                "release",
                "clusters",
            )
        },
        "training_rows_checked": checked,
        "supplement_checked": len(supplements),
        "notes": "Twelve previously unseen phrases for each known word. ASR scores on whole waveforms, with no onset pad and with 220 ms of initial silence. Profile was frozen before synthesis. No online ASR feedback during playback.",
        **summary,
    }
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )
    print(json.dumps(summary["check"]["summary"], indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--report", type=Path, default=Path("reports/voice_clusters.json"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
