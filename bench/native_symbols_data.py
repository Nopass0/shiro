"""Identities for the Win32 toolbar test. Windows renders the system font itself.

See https://learn.microsoft.com/windows/apps/design/style/segoe-ui-symbol-font
No font files, coordinates, image hashes or target indices go into inference.
"""

from __future__ import annotations

import random

# Key, native Segoe MDL2 Assets code point, request in Russian.
KEYS = """close|e8bb|крестик
settings|e713|настроек
home|e80f|домик
save|e74e|сохранения
camera|e722|камеры
folder|e8b7|папки
more|e712|три точки
menu|e700|три полоски
search|e721|лупы
new|e710|плюс
minimize|e738|минус
back|e72b|назад
forward|e72a|вперед
up|e74a|вверх
down|e74b|вниз
zoom in|e8a3|увеличить
zoom out|e71f|уменьшить
print|e749|печати
copy|e8c8|копирования
paste|e77f|вставки
cut|e8c6|ножницы
delete|e74d|корзина
edit|e70f|карандаш
send|e724|отправить
share|e72d|общий доступ
link|e71b|ссылка
attach|e723|скрепки
calendar|e787|календарь
mail|e715|почта
people|e716|люди
microphone|e720|микрофона
history|e81c|истории
image|e8b9|изображение
play|e768|воспроизведение
pause|e769|пауза
stop|e71a|стоп
bold|e8dd|полужирный
italic|e8db|курсив
underline|e8dc|подчеркивание
undo|e7a7|отмены
redo|e7a6|повтора
cloud|e753|облако
filter|e71c|фильтра
crop|e7a8|обрезать
eye|e890|глаз
heart|eb51|сердце
help|e897|справки
lock|e72e|замок
pin|e718|закрепить
download|e896|скачать
upload|e898|загрузить
power|e7e8|питание
calculator|e8ef|калькулятор
bluetooth|e702|блютуз
globe|e774|глобус
tag|e8ec|метка"""
ROWS = [line.split("|") for line in KEYS.splitlines()]
APPLICATION = {name: chr(int(code, 16)) for name, code, _ in ROWS}
QUESTIONS = {name: f"Покажи значок {q}" for name, _, q in ROWS}
SIZES = (16, 23, 30)
SEED = 401782


def items(page):
    if type(page) is not int or not 0 <= page < 10000:
        raise ValueError("Unexpected page")
    rng = random.Random(SEED + (page // 3) * 617)
    labels = list(APPLICATION)
    rng.shuffle(labels)
    # Six singletons, two absent and one twin. Visit all 56 concepts
    # in the single-target role before repeating. No selection on predictions.
    order = list(APPLICATION)
    random.Random(SEED).shuffle(order)
    want = [order[(page // 3 * 6 + i) % len(order)] for i in range(6)]
    rest = [s for s in labels if s not in want]
    cells = want + rest[:22] + [rest[22]] * 2
    queries = want + rest[22:25]
    rng.shuffle(queries)
    rng.shuffle(cells)
    return cells, queries, SIZES[page % 3]
