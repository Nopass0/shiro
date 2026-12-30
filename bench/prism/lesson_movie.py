"""Show a complete application-only F5 lesson, including the failed correction.

The separately packaged binary replays the identical commands using --lesson-test.
Compare all five marked frames before allowing the resulting video to be used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from bench.prism.coast_movie import BAND, W, render_canvas
from bench.prism.movie import AMBER, MUTED, PANEL, TEAL, TEXT, rr, txt

LABELS = {(stage, 160): f"lesson{stage}" for stage in range(4)}
LABELS[2, 13] = "delay"
PAUSES = {
    (0, 160): 33,
    (1, 160): 37,
    (2, 13): 28,
    (2, 53): 44,
    (2, 160): 24,
    (3, 160): 47,
}
TITLES = ("Исходный заезд", "Первая поправка", "Вторая поправка", "Проверка с нуля")
CAPTIONS = (
    {
        1: "Слева и справа Ши́ро проходит одну трассу без поправок.",
        43: "Камера даёт пять кадров в секунду. В промежутках действует инерция.",
        103: "Чтобы успеть, нужно пройти трое ворот за восемь секунд.",
        160: "Время вышло у обеих. Запускаем первый вариант Ши́ро.",
    },
    {
        1: "Справа Ши́ро отменяет больше шагов вбок. Слева всё как прежде.",
        69: "Счётчик «Снято A/D» показывает, сколько шагов отменено.",
        125: "До финиша остаётся меньше двух секунд.",
        160: "Первая поправка не помогла. Ши́ро пересчитала оценки восьми вариантов.",
    },
    {
        1: "Ши́ро выбрала иной момент первого прыжка.",
        13: "Слева Ши́ро уже в воздухе. Справа она ещё на земле.",
        17: "Первый прыжок справа на восемь шагов позже. Это 0,4 секунды.",
        53: "Шаг 53. Справа одновременно W, D, бег, прыжок и поворот на 10,5°.",
        54: "После разных действий каждая версия видит свою картинку.",
        107: "Ши́ро уже миновала вторые ворота без касаний.",
        148: "Справа финиш за 7,40 с. Теперь нужно проверить результат.",
    },
    {
        1: "Тот же старт, тот же ритм кадров. Заезд полностью начат заново.",
        54: "Ши́ро применяет выбранную поправку без нового обучения.",
        115: "На другой карте урок автоматически сбрасывается.",
        148: "Финиш подтверждён. Все трое ворот за 7,40 с, ни одного касания.",
        160: "Урок исправил 55 из 74 промахов. Фиксированный порядок исправил 57.",
    },
)


def timeline():
    for stage in range(4):
        for tick in range(1, 161):
            yield stage, tick, 1, 1 + PAUSES.get((stage, tick), 0)


def band(stage, tick, count):
    strip = Image.new("RGB", (W, BAND), PANEL)
    d = ImageDraw.Draw(strip)
    color = ("#99CDFF", AMBER, TEAL, TEAL)[stage]
    rr(d, 22, 11, 6, 66, color, 3)
    txt(
        d, 47, 24, f"{stage + 1} / 4     {TITLES[stage]}", 19, color, "heavy", limit=460
    )
    txt(
        d,
        W - 24,
        24,
        "Призма 1.2    /    Урок на учебной трассе    /    "
        + ("Стоп-кадр" if count > 1 else "20 шагов в секунду"),
        17,
        MUTED,
        "normal",
        "rm",
        730,
    )
    labels = CAPTIONS[stage]
    note = labels[max(t for t in labels if t <= tick)]
    txt(d, 47, 59, note, 24, TEXT, "heavy", limit=W - 75)
    return strip.tobytes()


def render(binary, proofs, output):
    return render_canvas(
        binary, proofs, output, timeline(), LABELS, band, "--lesson-movie"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("proofs", type=Path)
    parser.add_argument("output", type=Path)
    print(json.dumps(render(**vars(parser.parse_args())), indent=2))
