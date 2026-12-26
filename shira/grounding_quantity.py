"""Small exact equal-share arithmetic over one explicitly supplied ruble total.

No transaction state, financial account, external tool or language-model output
is used. Reject ambiguous charges and fractional kopecks instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .grounding_time import normalize

MONEY = re.compile(r"(?<![\w.,])(\d{1,7})\s*(?:руб(?:ль|ля|лей)?\b|₽)")
AMOUNT = re.compile(r"(?<!\w)(\d{1,4})(?!\w)")
FEE = re.compile(
    r"[%«»\"<>]|\d[.,:–—/-]\d|\d\s+\d|\b(?:не|разн\w*|скид\w*|акци\w*|"
    r"комисс\w*|налог\w*|сбор\w*|чаев\w*|нацен\w*|дорож\w*|дешев\w*|"
    r"бесплатн\w*|процент\w*|бонус\w*|доставк\w*|переплат\w*|кешб\w*|"
    r"примерно|около|евро|доллар\w*|переведи|почему|вопрос\w* текста)\b"
)
EQUAL = re.compile(
    r"\b(?:по (?:1|одинаковой|равной) цене|(?:стоил\w*|стоят|стоит) (?:все )?одинаково|"
    r"одинаково сто\w*|(?:одинаков\w*|равн\w*) (?:цен\w*|стоимост\w*)|"
    r"(?:цен\w*|стоимост\w*) (?:был\w* )?(?:одинаков\w*|равн\w*)|равноценн\w*)\b"
)
SPLIT = re.compile(r"\b(?:поровну|на равные (?:части|доли)|в равных долях)\b")
RETURN = re.compile(
    r"\b(?:вернул[аи]?|возвратил[аи]?|сдал[аи]? обратно|отнес(?:ла|ли)? обратно)\b"
)
REFUND = re.compile(r"\b(?:вернут\w*|возврат\w*|возмест\w*|получ\w* обратно|вернуть)\b")
ASK = re.compile(
    r"\b(?:сколько|какую сумму|какая сумма|какова|как\w* цен\w*|посчитай|рассчитай|раздели\w*)\b"
)
REMAIN = re.compile(
    r"\b(?:останется|осталось|останутся|остались|остал[ао]сь|остал[ио]сь)\b"
)
LABEL = re.compile(r"[а-я]{3,}")
FILLER = re.compile(
    r"\b(?:сколько|еще|остал\w*|остан\w*|меня|нас|мне|теперь|штук\w*|после|возврата|"
    r"количество|всего|итоге|тогда|остается|есть|штуч\w*|какое|число)\b"
)
PEOPLE = {
    word: i
    for i, forms in enumerate(
        [
            ("двое", "двоих", "двоим"),
            ("трое", "троих", "троим"),
            ("четверо", "четверых", "четверым"),
            ("пятеро", "пятерых", "пятерым"),
            ("шестеро", "шестерых", "шестерым"),
            ("семеро", "семерых", "семерым"),
            ("восьмеро", "восьмерых", "восьмерым"),
            ("девятеро", "девятерых", "девятерым"),
            ("десятеро", "десятерых", "десятерым"),
        ],
        2,
    )
    for word in forms
}


def rubles(kopecks):
    whole, part = divmod(kopecks, 100)
    if part:
        return f"{whole},{part:02d} руб."
    ending = "рублей"
    if whole % 100 not in (11, 12, 13, 14):
        if whole % 10 == 1:
            ending = "рубль"
        elif whole % 10 in (2, 3, 4):
            ending = "рубля"
    return f"{whole} {ending}"


@dataclass(frozen=True)
class Shares:
    count: int
    unit: int
    returned: int
    labels: tuple[str, ...]
    split: bool

    def reply(self, text):
        if not ASK.search(text):
            return None
        if self.split:
            return f"При равном делении по {rubles(self.unit)} на каждого."
        if self.returned and REFUND.search(text):
            return (
                f"При полном возврате сумма составит {rubles(self.unit * self.returned)}. "
                f"За штуку выходит {rubles(self.unit)}."
            )
        if self.returned and REMAIN.search(text):
            return self.left()
        if re.search(r"\b(?:за штуку|за единицу|кажд\w*|цена (?:1|за 1))\b", text):
            return f"За штуку получается {rubles(self.unit)}."
        return None

    def left(self):
        return f"Останется {self.count - self.returned} из {self.count}."


def parse(text):
    if len(text) > 480 or FEE.search(text):
        return None
    money = list(MONEY.finditer(text))
    if len(money) != 1:
        return None
    value = int(money[0][1]) * 100
    if value <= 0:
        return None
    body = MONEY.sub(" сумма ", text)
    split = bool(SPLIT.search(body))
    if not split and not EQUAL.search(body):
        return None
    if split:
        body = LABEL.sub(lambda m: str(PEOPLE.get(m[0], m[0])), body)
    body = EQUAL.sub(" равно ", body)
    body = re.sub(r"\b(?:за|цена) 1\b", "за штуку", body)
    amounts = list(AMOUNT.finditer(body))
    if not amounts or len(amounts) > 2 or re.search(r"\d", AMOUNT.sub(" ", body)):
        return None
    n = int(amounts[0][1])
    if n < 2 or value % n:
        return None
    # Require the bundle first, followed by an explicitly stated return.
    # Never read a remaining amount, item name or a new price as a return.
    returns = list(RETURN.finditer(body))
    if split and (returns or len(amounts) != 1):
        return None
    labels = ()
    k = 0
    if len(amounts) == 2:
        if len(returns) != 1 or returns[0].start() < amounts[0].end():
            return None
        second = amounts[1]
        link = body[
            min(returns[0].end(), second.end()) : max(
                returns[0].start(), second.start()
            )
        ]
        if len(link) > 45 or re.search(r"[.!?;]", link):
            return None
        k = int(second[1])
        if not 1 <= k <= n:
            return None
        fragment = body[amounts[0].end() : min(second.start(), returns[0].start())]
        fragment = re.split(
            r"\b(?:сумма|за|равно|по|из|и|стои\w*|купил\w*|заплатил\w*)\b|[.,!?;]",
            fragment,
            1,
        )[0]
        labels = tuple(LABEL.findall(fragment)[:3])
    elif returns:
        return None
    return Shares(n, value // n, k, labels, split)


def answer(request, history=()):
    if not 1 <= len(request) <= 480:
        return None
    if not re.search(r"руб|₽|оста", request, re.IGNORECASE):
        return None
    text = normalize(request)
    if not ASK.search(text) or FEE.search(text):
        return None
    if MONEY.search(text):
        plan = parse(text)
        return plan.reply(text) if plan else None
    if not REMAIN.search(text) or len(text) > 100 or re.search(r"\d", text):
        return None
    previous = next((q for role, q in reversed(history) if role == "user"), "")
    if not previous or len(previous) > 480:
        return None
    plan = parse(normalize(previous))
    if not plan or not plan.returned:
        return None
    # Scope a follow-up to the same kind of units or a bare question.
    nouns = LABEL.findall(FILLER.sub(" ", text))
    if any(not any(w[:3] == k[:3] for k in plan.labels) for w in nouns):
        return None
    return plan.left()
