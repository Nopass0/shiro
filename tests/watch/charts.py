"""Synthetic RGB24 stream for watch_live_ipc, no capture, clicks, or disk writes."""

import sys

from PIL import Image, ImageDraw, ImageFont


def chart(n):
    dark = 8 <= n < 16 or n >= 20
    case = n % 8
    words = ["Каталог", "Каталог 171", "Список", "Каталог 117"]
    bg, card, ink = (
        ("#181e2a", "#293544", "white") if dark else ("#edf1f5", "white", "#193040")
    )
    if n >= 16:
        words = ["Каталог", "Обзор", "Заявки", "Контакты"]
    elif case == 4:
        words[0] = "Архив"
    elif case == 5:
        words[2] = "Каталог"
    elif case == 6:
        words = ["Архив", "Каталоги", "Каталог 171", "Сведения"]
    elif case == 7:
        words[0] = "Удалить"
    font = ImageFont.truetype("assets/fonts/NotoSans-Regular.ttf", 27)
    image = Image.new("RGB", (560, 368), bg)
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), "Разделы", font=font, fill=ink)
    for index, title in enumerate(words):
        slot = (index + n) % 4
        x, y = (slot % 2) * 268 + 146, (slot // 2) * 132 + 134
        draw.rounded_rectangle((x - 120, y - 55, x + 120, y + 55), 12, fill=card)
        draw.text((x, y), title, font=font, fill=ink, anchor="mm")
    return image.tobytes()


if __name__ == "__main__":
    for case in range(24):
        sys.stdout.buffer.write(chart(case))
