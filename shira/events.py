"""Low-latency sound labels and one-shot, non-executing observations."""

from __future__ import annotations

import csv
from collections import deque

import numpy as np

from .language import clean
from .ocr import session
from .policy import softmax

# AudioSet identifiers in the pinned YAMNet vocabulary.
NAMES = {
    0: "речь",
    1: "детская речь",
    2: "разговор",
    3: "монолог",
    4: "лепет",
    5: "синтез речи",
    6: "крик",
    9: "возглас",
    11: "крик",
    12: "шёпот",
    13: "смех",
    14: "детский смех",
    19: "плач",
    20: "плач ребёнка",
    23: "вздох",
    24: "пение",
    38: "храп",
    42: "кашель",
    43: "покашливание",
    44: "чихание",
    45: "шмыганье носом",
    46: "бег",
    48: "шаги",
    57: "щелчок пальцами",
    58: "хлопки",
    62: "аплодисменты",
    63: "разговоры",
    64: "толпа",
    67: "животное",
    68: "домашнее животное",
    69: "лай собаки",
    70: "лай собаки",
    71: "скуление",
    72: "вой",
    73: "лай собаки",
    75: "скуление собаки",
    76: "кошка",
    77: "мурлыканье",
    78: "мяуканье",
    79: "шипение",
    94: "петух",
    96: "петух",
    106: "птицы",
    107: "пение птиц",
    108: "щебет",
    112: "ворона",
    121: "насекомые",
    132: "музыка",
    133: "музыкальный инструмент",
    134: "струнный инструмент",
    135: "гитара",
    195: "колокольчик",
    196: "колокольный звон",
    277: "ветер",
    279: "шум ветра",
    280: "гроза",
    281: "гром",
    282: "вода",
    283: "дождь",
    284: "капли дождя",
    285: "дождь",
    286: "ручей",
    287: "водопад",
    288: "морские волны",
    289: "морские волны",
    292: "треск огня",
    293: "потрескивание",
    294: "транспорт",
    300: "машина",
    301: "машина",
    302: "автомобильный гудок",
    304: "автосигнализация",
    308: "проезжающая машина",
    316: "спецтранспорт",
    317: "сирена",
    318: "сирена",
    319: "сирена",
    321: "уличный шум",
    323: "поезд",
    329: "летательный аппарат",
    333: "вертолёт",
    337: "двигатель",
    341: "бензопила",
    348: "дверь",
    349: "дверной звонок",
    350: "дверной звонок",
    352: "хлопок двери",
    353: "стук",
    354: "постукивание",
    355: "скрип",
    358: "посуда",
    364: "вода из крана",
    367: "фен",
    371: "пылесос",
    373: "звяканье ключей",
    378: "печать на клавиатуре",
    380: "клавиатура",
    381: "письмо",
    382: "сигнал тревоги",
    383: "телефон",
    384: "телефонный звонок",
    385: "телефонный звонок",
    386: "набор номера",
    389: "будильник",
    390: "сирена",
    391: "сирена",
    392: "зуммер",
    393: "сигнал датчика дыма",
    394: "пожарная сигнализация",
    396: "свист",
    398: "механизм",
    400: "тиканье часов",
    401: "тиканье часов",
    402: "тиканье часов",
    413: "молоток",
    420: "громкий хлопок",
    435: "стекло",
    464: "звук разбития",
    475: "звуковой сигнал",
    476: "сигнал уведомления",
    477: "звон",
    478: "лязг",
    480: "скрип",
    485: "щелчок",
    494: "тишина",
    498: "звуковой эффект",
    507: "шум",
    508: "фоновый шум",
    518: "телевизор",
    519: "радио",
}
CUSTOM = (69, 283, 20, 400, 94, 44, 341, 333, 292, 288)
GROUPS = (
    (69, 70, 71, 72, 73, 75),
    (283, 284, 285),
    (19, 20),
    (400, 401, 402),
    (94, 96),
    (44,),
    (341,),
    (333,),
    (292, 293),
    (288, 289),
)
WARN = {304, 317, 318, 319, 382, 390, 391, 393, 394}
SPEECH = {0, 1, 2, 3, 4, 5, 12, 63, 65}
AMBIENT = {494, 500, 501, 502, 503, 504, 505, 506, 507, 508, 520}
ALIASES = [
    (("плач", "ребен"), {19, 20}),
    (("телефон", "звонят", "рингтон"), {383, 384, 385}),
    (("двер", "домофон"), {349, 350, 353, 352, 348}),
    (("звон", "колокол"), {195, 196, 349, 350, 384, 385, 477}),
    (("лая", "лай", "собак", "зала"), {69, 70, 71, 73}),
    (("кашл",), {42, 43}),
    (("чих",), {44}),
    (("кот", "кошк", "мяу"), {76, 77, 78}),
    (("дожд",), {283, 284, 285}),
    (("час", "тикан"), {400, 401, 402}),
    (("шаг",), {48}),
    (("сирен", "сигнализац", "тревог"), WARN),
    (("сигнал", "пик", "уведомлен"), {475, 476, 477, 382, 392}),
    (("стук", "постуч", "стучат"), {353, 354}),
    (("музык",), {132, 133}),
    (("голос", "разговор", "речь"), SPEECH),
    (("клавиат", "набор текста"), {378, 380}),
    (("будильник",), {389}),
    (("хлоп",), {58, 62}),
    (("гром", "гроза"), {280, 281}),
    (("вертолет",), {333}),
    (("петух",), {94, 96}),
    (("огня", "огонь", "костер"), {292, 293}),
    (("волн", "прибой"), {288, 289}),
    (("бензопил",), {341}),
]


def listen_for(query):
    s = clean(query)
    for keys, ids in ALIASES:
        if any(k in s for k in keys):
            return sorted(ids)
    return []


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-6)


def features(y, h):
    # Use frozen general-purpose features. Open labels remain accessible.
    return np.concatenate(
        [unit(h) * 2.0, unit(np.sqrt(np.maximum(y, 0.0)))], -1
    ).astype(np.float32)


def specialized(w, x):
    return softmax(x @ w["matrix"].T + w["offset"])


def choose(y, h, w):
    probability = specialized(w, features(y, h))
    c = int(probability.argmax())
    evidence = (
        max((float(y[i]) for i in GROUPS[c]), default=0.0) if c < len(CUSTOM) else 0.0
    )
    if (
        c < len(CUSTOM)
        and probability[c] >= 0.77
        and evidence >= 0.034
        and evidence >= 0.20 * float(y.max())
    ):
        return CUSTOM[c], float(probability[c]), "custom"
    # Disfavor room acoustics and parent labels with a stronger known child.
    rank = y.copy()
    rank[list(AMBIENT)] *= 0.12
    rank[[67, 68, 81, 93, 117, 282, 294, 298, 300, 329, 337, 338, 398]] *= 0.37
    k = int(rank.argmax())
    if rank[k] < 0.055:
        return 494, float(y[494]), "ambient"
    return k, float(y[k]), "general"


class SoundScene:
    def __init__(self, base, models):
        self.session = session(base / "yamnet.onnx", 1)
        with (base / "events.csv").open(encoding="utf8") as f:
            self.names = [r["display_name"] for r in csv.DictReader(f)]
        with np.load(models / "events.npz", allow_pickle=False) as z:
            self.w = dict(z)
        self.history = {"mic": deque(maxlen=4), "desktop": deque(maxlen=4)}

    def reset(self):
        for values in self.history.values():
            values.clear()

    def analyze(self, pcm, source):
        x = np.asarray(pcm, np.float32) / 32768.0
        if not 1 <= len(x) <= 16000 * 6:
            raise ValueError("event duration")
        y, h = self.session.run(
            ["output_0", "output_1"],
            {"waveform": np.pad(x, (0, max(0, 15600 - len(x))))},
        )
        y = y.mean(0)
        h = h.mean(0)
        recent = self.history[source]
        recent.append((y, h))
        k, p, origin = choose(y, h, self.w)
        if k not in SPEECH and p < 0.35 and len(recent) >= 2:
            ym, hm = [np.mean(a, 0) for a in zip(*recent)]
            k2, p2, o2 = choose(ym, hm, self.w)
            if p2 > p and k2 not in SPEECH:
                k, p, origin = k2, p2, o2
        return dict(
            code=k,
            label=NAMES.get(k, self.names[k]),
            confidence=round(p, 4),
            speech=round(float(y[:4].max()), 4),
            source=source,
            basis=origin,
            alarm=k in WARN,
            silent=k in AMBIENT,
        )
