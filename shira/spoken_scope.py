"""Small context-sensitive features for Russian utterance classification only."""

from __future__ import annotations

import re
import zlib

import numpy as np

from .affect import BINS, lexical

# Adjacent 'не' can reverse a state. 'Не могу начать' and 'не спится'
# express a difficulty directly. Never flip the polarity of a whole sentence.
TURN = re.compile(
    r"\b(?:нисколько |совсем |уже |вовсе )?не (?:очень |так |слишком )?"
    r"(?:боюсь|страшно|опасаюсь|тревож\w*|тревога|волную\w*|волнуется|нервнич\w*|"
    r"пережива\w*|беспокоюсь|беспокоит|груст\w*|расстро\w*|уста\w*|тоску\w*|"
    r"скуч\w*|переживал\w*|печал\w*|прокрастиниру\w*|злюсь|злит\w*|"
    r"одинок\w*|вымотал\w*|радуюсь|рад[аы]?|хочу спать|откладыва\w*|"
    r"отвлека\w*|обиж\w*|поссорил\w*|ссорил\w*|проиграл\w*|ошибал\w*|ошибл\w*|"
    r"готовлюсь к экзамену|усталость|испытываю (?:тревогу|усталость|страх))\b"
)


def scoped(text):
    if TURN.search(text):
        # Multiple independent positive senses can still coexist. Do not
        # turn the entire statement into a blacklisted word.
        text = TURN.sub("снятоесостояние", text)
    ids = set(lexical(text).tolist())
    words = text.split()
    for i, w in enumerate(words[:-1]):
        if w in {
            "не",
            "без",
            "ты",
            "она",
            "он",
            "когда",
            "кому",
            "какой",
            "если",
            "почему",
            "как",
            "ведь",
            "можно",
        }:
            pair = (w + ":" + words[i + 1][:4]).encode()
            ids.add(zlib.crc32(pair) % BINS)
    return np.asarray(sorted(ids), dtype=np.intp)
