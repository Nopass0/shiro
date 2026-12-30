"""Known-absent and deliberate duplicate icons on held-out panel designs.

The source SVGs, thumbnails and rendered frames are outside the release.
Each row is a concept, a Russian request fragment, and the Bootstrap and
Tabler outline filenames. Correspondence is fixed before the second library.
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
from hashlib import sha256

import cv2
import numpy as np

from bench.glyph_scenes import PALETTES, draw
from scripts.get_vision import RAW, download
from shira.glyphs import ink
from shira.symbol import requested

SOURCES = {
    "bootstrap": (
        "bootstrap-icons-1.11.3.tgz",
        "bootstrap-icons",
        "package/icons/",
        "c68c68dc483cc06c897873d2452e23d33f21865d205edc51349332313bdfdae5",
        78126,
    ),
    "tabler": (
        "icons-3.31.0.tgz",
        "@tabler/icons",
        "package/icons/outline/",
        "ff1057024d11d9eb36e2292433aa4c1488a7c29f2378dd42d8a0be2623cc3819",
        935921,
    ),
}
CATALOG = """close|крестик|x|x
settings|настроек|gear|settings
home|домик|house|home
save|сохранения|floppy|device-floppy
camera|камеры|camera|camera
folder|папки|folder|folder
more|три точки|three-dots|dots
menu|три полоски|list|menu-2
notification|уведомлений|bell|bell
search|лупы|search|search
new|плюс|plus|plus
minimize|минус|dash|minus
back|назад|arrow-left|arrow-left
forward|вперед|arrow-right|arrow-right
up|вверх|arrow-up|arrow-up
down|вниз|arrow-down|arrow-down
zoom in|увеличить|zoom-in|zoom-in
zoom out|уменьшить|zoom-out|zoom-out
print|печати|printer|printer
copy|копирования|copy|copy
paste|вставки|clipboard|clipboard
cut|ножницы|scissors|scissors
delete|корзина|trash|trash
edit|карандаш|pencil|pencil
send|отправить|send|send
share|общий доступ|share|share
link|ссылка|link-45deg|link
attach|скрепки|paperclip|paperclip
calendar|календарь|calendar|calendar
mail|почта|envelope|mail
profile|пользователь|person|user
people|люди|people|users
microphone|микрофона|mic|microphone
history|истории|clock-history|history
image|изображение|image|photo
play|воспроизведение|play|player-play
pause|пауза|pause|player-pause
stop|стоп|stop|player-stop
record|запись|record-circle|circle-dot
bold|полужирный|type-bold|bold
italic|курсив|type-italic|italic
underline|подчеркивание|type-underline|underline
strikethrough|зачеркивание|type-strikethrough|strikethrough
align left|по левому краю|text-left|align-left
align right|по правому краю|text-right|align-right
align center|по центру|text-center|align-center
justify|по ширине|justify|align-justified
bullets|маркированный список|list-ul|list
numbering|нумерация|list-ol|list-numbers
undo|отмены|arrow-counterclockwise|arrow-back-up
redo|повтора|arrow-clockwise|arrow-forward-up
cloud|облако|cloud|cloud
headphones|наушники|headphones|headphones
chat|чат|chat|message
alarm|будильник|alarm|alarm
filter|фильтра|funnel|filter
table|таблица|table|table
crop|обрезать|crop|crop
eye|глаз|eye|eye
heart|сердце|heart|heart
favorites|звезда|star|star
help|справки|question-circle|help
info|информация|info-circle|info-circle
lock|замок|lock|lock
shield|щит|shield|shield
pin|закрепить|pin-angle|pin
download|скачать|download|download
upload|загрузить|upload|upload
archive|архив|archive|archive
power|питание|power|power
chart|диаграмма|bar-chart|chart-bar
calculator|калькулятор|calculator|calculator
bluetooth|блютуз|bluetooth|bluetooth
keyboard|клавиатура|keyboard|keyboard
globe|глобус|globe|world
battery|батарея|battery|battery
tag|метка|tag|tag
code|код|code|code
book|книга|book|book
map|карта|map|map
"""
COUNT = 36


def catalog():
    rows = [line.split("|") for line in CATALOG.splitlines()]
    for a in zip(*rows, strict=True):
        if len(set(a)) != len(rows):
            raise ValueError("Ambiguous catalog")
    return {k: (f"Покажи значок {q}", b, t) for k, q, b, t in rows}


def art(source, online=False):
    import cairosvg

    name, package, folder, pin, _ = SOURCES[source]
    path = RAW / (("tabler-" if source == "tabler" else "") + name)
    if online:
        download(f"https://registry.npmjs.org/{package}/-/{name}", path, pin)
    if sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("wrong icon archive")
    tiles = {}
    with tarfile.open(path, "r:gz") as tar:
        for label, (_, b, t) in catalog().items():
            path = folder + (b if source == "bootstrap" else t) + ".svg"
            member = tar.getmember(path)
            if not member.isfile() or member.size > 64000:
                raise ValueError("Unexpected icon")
            raw = tar.extractfile(member).read()
            if re.search(
                rb"<(?:script|image|use|foreignobject)|\bhref\s*=|url\s*\(|<!",
                raw,
                re.IGNORECASE,
            ):
                raise ValueError("External reference")
            data = cairosvg.svg2png(bytestring=raw, output_width=96, output_height=96)
            alpha = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)[
                :, :, 3
            ]
            tile = ink(alpha)
            if tile.max() < 100:
                raise ValueError(label)
            tiles[label] = tile
    return tiles


def panel(tiles, source, n):
    seed = SOURCES[source][-1]
    rng = np.random.default_rng(seed + n)
    palette = tuple(PALETTES)[n % len(PALETTES)]
    size = (16, 21, 27)[n // len(PALETTES) % 3]
    seq = list(map(str, rng.permutation(list(tiles))))
    # 40 unique labels, four duplicate pairs, and a rotated sample
    # of 20 absent labels. Every query has a unique lexical key.
    shown = seq[:44] + seq[40:44]
    rng.shuffle(shown)
    pos = {}
    canvas = np.full((384, 768, 3), PALETTES[palette][0], np.uint8)
    for i, label in enumerate(shown):
        side = (i // 12) % 2
        center = (
            54 + 60 * (i % 12) + int(rng.integers(-4, 5)),
            44 + 92 * (i // 12) + int(rng.integers(-3, 4)),
        )
        scale = size + 2 * side
        box = draw(canvas, center, tiles[label], scale, palette)
        pos.setdefault(label, []).append(box)
    for k in seq[44:64]:
        pos[k] = []
    return canvas, pos


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("source", choices=SOURCES)
    arg.add_argument("--online", action="store_true")
    args = arg.parse_args()
    source = art(args.source, args.online)
    wrong = [
        (k, v[0], requested(v[0])) for k, v in catalog().items() if requested(v[0]) != k
    ]
    print(json.dumps({"size": len(source), "mismatch": wrong}, ensure_ascii=False))
