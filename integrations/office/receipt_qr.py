"""Чтение локального снимка кассового чека. Ссылки не поддерживаются.

В памяти остаётся только число в копейках. Строка кода и идентификаторы
никогда не включаются в ответ, диагностическое сообщение или вырезку.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .proof import cents
from .receipt_paper import (
    NORMAL,
    SIZES,
    TOTAL,
    fields,
    money,
    nearby,
    single_field,
    variants,
)
from .receipt_payment import Payment
from .receipt_scan import Reading, lexical, within
from .thermal import Thermal


@dataclass(frozen=True)
class Check:
    status: str
    amount: int | None = None
    turn: int = 0
    slope: float = 0.0
    bounds: tuple[float, float, float, float] | None = None


def payload(value):
    """Российская кассовая операция «приход». Удалённой проверки нет."""
    if not isinstance(value, bytes) or not 52 <= len(value) <= 112:
        return None
    if not re.fullmatch(rb"[a-z0-9T.=&]+", value):
        return None
    pairs = value.decode("ascii").split("&")
    if len(pairs) != 6 or any(v.count("=") != 1 for v in pairs):
        return None
    data = dict(v.split("=") for v in pairs)
    if data.keys() != {"t", "s", "fn", "i", "fp", "n"}:
        return None
    if data["n"] != "1":
        return None
    if not re.fullmatch(r"20[0-9]{6}T[0-9]{4}(?:[0-9]{2})?", data["t"]):
        return None
    try:
        datetime.strptime(
            data["t"], "%Y%m%dT%H%M" + ("%S" if len(data["t"]) == 15 else "")
        )
    except ValueError:
        return None
    if not re.fullmatch(r"[0-9]{16}", data["fn"]):
        return None
    if not all(re.fullmatch(r"[0-9]{1,10}", data[name]) for name in ("i", "fp")):
        return None
    if not re.fullmatch(r"[0-9]{1,9}\.[0-9]{2}", data["s"]):
        return None
    return cents(data["s"])


def extract(frame):
    try:
        import zxingcpp
    except ImportError:
        return Check("code_unavailable")
    base = cv2.cvtColor(within(frame), cv2.COLOR_BGR2GRAY)
    previous = 0.0
    for side in (1920, 2560):
        scale = min(side / max(base.shape), 2.5, math.sqrt(5_000_000 / base.size))
        if abs(scale - previous) < 0.05:
            continue
        previous = scale
        source = (
            base
            if abs(scale - 1) < 0.01
            else cv2.resize(
                base, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        )
        try:
            codes = zxingcpp.read_barcodes(
                source, formats=zxingcpp.BarcodeFormat.QRCode, try_denoise=True
            )
        except (ValueError, RuntimeError, OverflowError):
            return Check("code_invalid")
        if not codes:
            continue
        if len(codes) != 1:
            return Check("code_many")
        code = codes[0]
        if not code.valid or code.format != zxingcpp.BarcodeFormat.QRCode:
            return Check("code_invalid")
        amount = payload(code.bytes)
        if amount is None:
            return Check("code_invalid")
        turn = round(code.rotation / 90)
        corners = code.position
        a, b, c, d = (
            corners.top_left,
            corners.top_right,
            corners.bottom_right,
            corners.bottom_left,
        )
        dx = (b.x - a.x) + (c.x - d.x) + (d.y - a.y) + (c.y - b.y)
        dy = (b.y - a.y) + (c.y - d.y) - (d.x - a.x) - (c.x - b.x)
        slope = (math.degrees(math.atan2(dy, dx)) + 45) % 90 - 45
        h, w = source.shape
        xs = [point.x / w for point in (a, b, c, d)]
        ys = [point.y / h for point in (a, b, c, d)]
        return Check("code", amount, turn, slope, (min(xs), min(ys), max(xs), max(ys)))
    return Check("code_missing")


def leveled(frame, check):
    """Поворот по углу штрихов кода. Размер рабочей рамки ограничен."""
    page = within(frame).copy()
    if check.bounds is not None:
        # Спрятать машинный код до поиска букв и вырезки. Обработчик
        # печати получает только видимый текст и пустое поле вместо QR.
        h, w = page.shape[:2]
        l, t, r, b = check.bounds
        page[
            max(0, int(t * h) - 2) : min(h, math.ceil(b * h) + 2),
            max(0, int(l * w) - 2) : min(w, math.ceil(r * w) + 2),
        ] = 248
    view = np.ascontiguousarray(np.rot90(page, check.turn))
    if not 0.4 < abs(check.slope) < 26:
        return view
    h, w = view.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), check.slope, 1.0)
    return cv2.warpAffine(
        view,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(250, 250, 250),
    )


def heading(reader, screen, gray, boxes, scores):
    """Искомая подпись выделяется без знания суммы из QR."""
    if not boxes:
        return None, "absent"
    fast = reader.thermal.read(gray, boxes)
    keep = [
        k
        for k, group in enumerate(fast)
        if max(scores[k, 1:3]) >= 0.15
        or any(text in TOTAL and confidence >= 0.23 for text, confidence in group)
    ]
    if not keep:
        return None, "absent"
    if len(keep) > 12:
        return None, "duplicate"
    candidates = [boxes[k] for k in keep]
    repeated = reader.thermal.read(gray, candidates, sizes=SIZES)
    text = reader.paddle().read(screen, candidates)
    hits = []
    for k, (word, confidence), group in zip(keep, text, repeated, strict=True):
        exact = lexical(word) in NORMAL and confidence >= 0.48
        named = float(max(scores[k, 1:3]))
        strong = max(
            sum(s == target and z >= 0.72 for s, z in group) for target in TOTAL
        )
        near = len(lexical(word)) <= 5 and not any(ch.isdigit() for ch in word)
        if not exact and not (strong >= 3 and near):
            continue
        sure = (exact and (named >= 0.52 or strong >= 2)) or (
            near and strong >= 4 and named >= 0.50
        )
        hits.append((boxes[k], sure))
    if len(hits) != 1:
        return None, "duplicate" if hits else "label"
    box, sure = hits[0]
    return (box, "read") if sure else (None, "label")


def doubtful_sign_or_decimal(reads):
    return any(
        score >= 0.58
        and (
            text.startswith(("-", "+", "−", "—"))
            or re.search(r"[0-9][.,]\s*[.,][0-9]", text)
        )
        for text, score in reads
    )


def one_amount(printed, thermal):
    """Сначала распознаём единственный вариант. QR в это решение не входит."""
    if doubtful_sign_or_decimal([*printed, *thermal]):
        return None
    plausible = {
        money(t) for t, p in [*printed, *thermal] if p >= 0.67 and money(t) is not None
    }
    if len(plausible) != 1:
        return None
    amt = plausible.pop()
    pp = [z for s, z in printed if money(s) == amt]
    ctc = [z for s, z in thermal if money(s) == amt]
    pp_strong = sum(z >= 0.87 for z in pp) >= 2 and max(pp) >= 0.92
    sustained = sum(z >= 0.78 for z in ctc) >= 3 and max(ctc) >= 0.91
    independent = max([0.0, *pp]) >= 0.73 and max([0.0, *ctc]) >= 0.70
    if independent or sustained or pp_strong:
        return amt
    return None


def printed_total(reader, screen, gray, boxes, label, status):
    if label is None:
        return Reading(status)
    area = nearby(label, boxes)
    box = single_field(area)
    if box is None:
        return Reading("several_numbers")
    if len(area) == 2:
        first = reader.paddle().read(screen, area)
        parts = reader.thermal.read(gray, area, sizes=SIZES)
        for read, group in zip(first, parts, strict=True):
            if any(
                z >= 0.55
                and (money(s) is not None or s.startswith(("-", "+", "−", "—")))
                for s, z in [read, *group]
            ):
                return Reading("several_numbers")
    regions = variants(gray, box)
    printed = reader.paddle().read(screen, regions)
    groups = reader.thermal.read(gray, regions, sizes=SIZES)
    if doubtful_sign_or_decimal(printed):
        # Если на месте итога явно две точки или знак минуса, не разрешать
        # второй попытке заменить эту строку соседней суммой оплаты.
        return Reading("number_format")
    answer = one_amount(printed, [pair for group in groups for pair in group])
    if answer is None:
        return Reading("number")
    return Reading("read", answer, "", label, box)


def candidates(gray, boxes):
    """Числа справа, от самых крупных к мелким. Без суммы из кода."""
    h, w = gray.shape
    areas = [
        box
        for box in boxes
        if box[0] >= 0.31 * w
        and box[2] > 0.50 * w
        and box[1] >= 0.10 * h
        and box[3] - box[1] >= 11
        and 1.26 <= (box[2] - box[0]) / (box[3] - box[1]) <= 9.5
    ]
    return sorted(areas, key=lambda b: b[1] - b[3])[:35]


PAYMENT = {
    lexical(t)
    for t in (
        "наличные",
        "безналичные",
        "безналичная",
        "наличными",
        "безналичными",
        "электронными",
        "электронно",
        "картой",
        "оплата картой",
        "банковской картой",
        "к оплате",
        "оплата",
        "всего к оплате",
    )
}
AVOID = {
    lexical(t)
    for t in (
        "получено",
        "подытог",
        "цена",
        "НДС",
        "сдача",
        "скидка",
        "предоплата",
        "итог НДС",
        "внесено",
        "аванс",
        "залог",
        "итоги",
        "итог до скидки",
        "купон",
        "долг по карте",
        "бонусными",
        "сумма скидки",
        "остаток",
        "итого без НДС",
        "возврат",
    )
}

LONG_PAYMENT = tuple(map(lexical, ("безналичными", "наличными", "электронными")))


def edits(s, target):
    """Редактирование короткого слова без матрицы расстояний в памяти."""
    if abs(len(s) - len(target)) > 2:
        return 3
    old = list(range(len(target) + 1))
    for i, char in enumerate(s, 1):
        row = [i]
        for j, t in enumerate(target):
            row.append(min(old[j] + (char != t), row[-1] + 1, old[j + 1] + 1))
        old = row
    return old[-1]


def payment_label(text, score):
    token = lexical(text)
    if token in AVOID | PAYMENT or token in NORMAL:
        return token
    # После приведения похожих начертаний «З» превращается в «3».
    # Проверяем числа на исходном тексте, до свёртки начертаний.
    if score < 0.52 or not 8 <= len(token) <= 14 or any(c.isdigit() for c in text):
        return token
    for key in LONG_PAYMENT:
        if edits(token, key) <= (2 if len(key) >= 11 else 1):
            return key
    return token


def best_number(reader, screen, gray, regions):
    """Сбор чисел до сверки с машинным кодом. Ни кода, ни эталона нет."""
    thermal = reader.thermal.read(gray, regions)
    accepted = [
        box
        for box, group in zip(regions, thermal, strict=True)
        if any(money(s) is not None and z >= 0.48 for s, z in group)
    ]
    if not accepted:
        return []
    pp = reader.paddle().read(screen, accepted)
    groups = reader.thermal.read(gray, accepted, sizes=SIZES)
    found = []
    for box, first, group in zip(accepted, pp, groups, strict=True):
        amt = one_amount([first], group)
        if amt is None or not amt:
            continue
        agree = money(first[0]) == amt and first[1] >= 0.84
        stable = sum(money(s) == amt and z >= 0.79 for s, z in group) >= 2
        found.append((box, amt, agree, stable))
    return found


def recognized_role(text, score, probabilities):
    token = payment_label(text, score)
    if token in AVOID | PAYMENT or token in NORMAL:
        return token if score >= 0.46 else None
    if any(c.isdigit() for c in text):
        return None
    # Модель видит лишь левую вырезку. Для положительного ответа нужны
    # голоса как минимум двух масштабов без цифр или явной другой подписи.
    _, total, payment = probabilities
    if total >= 0.94 and 3 <= len(token) <= 6 and score < 0.93:
        return NORMAL[0]
    if payment >= 0.88 and 5 <= len(token) <= 15 and score < 0.93:
        return LONG_PAYMENT[0]
    return None


def hints(reader, screen, gray, boxes, fields):
    """Какая подпись стоит слева, если она читается."""
    lefts = []
    for area, *_ in fields:
        x, t, _, b = area
        neighbors = sorted(
            (
                a
                for a in boxes
                if a[2] < x
                and a[2] - a[0] >= 1.25 * (a[3] - a[1])
                and abs(a[1] + a[3] - t - b) < 1.15 * (b - t)
                and 0.5 * (b - t) <= a[3] - a[1] <= 2.1 * (b - t)
            ),
            key=lambda a: (abs(a[1] + a[3] - t - b), a[0]),
        )
        lefts.append(neighbors[:2])
    candidates = list(dict.fromkeys(a for group in lefts for a in group))[:24]
    if not candidates:
        return [set() for _ in lefts]
    tags = reader.paddle().read(screen, candidates)
    if not hasattr(reader, "payment"):
        reader.payment = Payment(reader.root / "receipt_payment.onnx")
    predictions = reader.payment.read(gray, candidates)
    labels = {}
    for box, (t, z), probabilities in zip(candidates, tags, predictions, strict=True):
        label = recognized_role(t, z, probabilities)
        if label:
            labels[box] = label
    return [{labels[a] for a in group if a in labels} for group in lefts]


def proposed(reader, screen, gray, boxes, label, proof):
    """Независимый список подтверждаемых сумм с признаками помех."""
    if proof.amount is not None or proof.reason in ("duplicate", "number_format"):
        return [], False
    records = best_number(reader, screen, gray, candidates(gray, boxes))
    if not records:
        return [], False
    labels = hints(reader, screen, gray, boxes, records)
    named = []
    accepted = []
    for i, ((rect, amt, agree, stable), tags) in enumerate(
        zip(records, labels, strict=True)
    ):
        if tags & AVOID:
            continue
        x, t, r, b = rect
        height = b - t
        if label is not None and label[2] < x:
            same_line = abs(label[1] + label[3] - t - b) < 0.96 * min(
                height, label[3] - label[1]
            )
            if same_line:
                named.append(amt)
                if agree and stable:
                    accepted.append((amt, rect, "near"))
                continue
        if tags.intersection(NORMAL):
            named.append(amt)
            if agree and stable:
                accepted.append((amt, rect, "total"))
            continue
        # Подпись способа оплаты обозначает другую строку, не сам итог.
        # Для одиночной подсказки требуем оба чтения и устойчивость CTC.
        if tags & PAYMENT and agree and stable:
            accepted.append((amt, rect, "paid"))
        if not (agree and stable):
            continue
        for j, ((other, second, other_agrees, other_stable), second_tags) in enumerate(
            zip(records, labels, strict=True)
        ):
            if (
                i == j
                or second != amt
                or not (other_agrees or other_stable)
                or second_tags & AVOID
            ):
                continue
            h = max(height, other[3] - other[1])
            if abs(r - other[2]) > 2.9 * h:
                continue
            center = abs(t + b - other[1] - other[3]) / 2
            if not 0.87 * h <= center <= 8 * h:
                continue
            if min(b, other[3]) - max(t, other[1]) > 0.14 * h:
                continue
            # Одинаковая цена двух товаров сама по себе не доказывает итог.
            # Нужна привязка хотя бы одной вырезки к полю платежа или итога.
            if not ((tags | second_tags) & (PAYMENT | set(NORMAL))):
                continue
            accepted.append((amt, rect, "pair"))
    if len(set(named)) > 1:
        return [], True
    if named:
        accepted = [v for v in accepted if v[0] == named[0]]
    return accepted, False


def corroborate(reader, screen, gray, boxes, label, proof):
    offers, bad = proposed(reader, screen, gray, boxes, label, proof)
    if bad:
        return Reading("several_numbers")
    if len({r[0] for r in offers}) != 1:
        return proof
    amt, number, _ = offers[0]
    return Reading("found", amt, "", None, number)


def match(reader, frame, code, *, details=None):
    if code.amount is None:
        return Reading(code.status), frame
    before = time.perf_counter_ns()
    view = leveled(frame, code)
    if not hasattr(reader, "thermal"):
        reader.thermal = Thermal(Path("models/receipt_thermal.onnx"))
    prepared = fields(reader, view)
    detection = time.perf_counter_ns()
    screen, gray, boxes, props, scores = prepared
    label, status = heading(reader, screen, gray, props, scores)
    proof = printed_total(reader, screen, gray, boxes, label, status)
    primary = proof.reason
    print_time = time.perf_counter_ns()
    proof = corroborate(reader, screen, gray, boxes, label, proof)
    if proof.reason == "number_format":
        proof = Reading("number")
    if details is not None:
        details.update(
            primary=primary,
            source=proof.reason,
            detect_ms=(detection - before) / 1e6,
            total_ms=(print_time - detection) / 1e6,
            extra_ms=(time.perf_counter_ns() - print_time) / 1e6,
        )
    if proof.amount is not None and proof.amount != code.amount:
        return Reading("code_conflict"), prepared[0]
    return proof, prepared[0]


def inspect(reader, frame):
    return match(reader, frame, extract(frame))
