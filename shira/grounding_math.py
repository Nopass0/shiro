"""Finite, read-only arithmetic for typed and ASR text. No evaluation of code."""

from __future__ import annotations

import re
from fractions import Fraction

from .grounding_time import NUMBERS

VALUES = {
    **NUMBERS,
    "ноль": 0,
    "нуль": 0,
    **{
        w: i * 100
        for i, w in enumerate(
            [
                "двести",
                "триста",
                "четыреста",
                "пятьсот",
                "шестьсот",
                "семьсот",
                "восемьсот",
                "девятьсот",
            ],
            2,
        )
    },
}
PREFIX = re.compile(
    r"^(?:(?:широ|скажи|пожалуйста|можешь)[, ]+)*"
    r"(?:(?:сколько (?:будет|получится|выйдет)|чему равн[оа]|сколько|"
    r"посчитай|сосчитай|вычисли|реши пример|сколько это)(?:[,: ]+|$))?"
)
LEXEME = re.compile(r"[0-9]+(?:[,.][0-9]+)?|[а-я]+|[()+*/-]")
OPS = {"плюс": "+", "минус": "-", "умножить": "*", "разделить": "/", "поделить": "/"}
SYMBOLS = str.maketrans("×·÷−", "**/-")
LIMIT = 999_999


def numeral(words):
    """Parse one spoken group, rejecting repeated or reordered digits."""
    if not 1 <= len(words) <= 3:
        raise ValueError
    v = [VALUES[token] for token in words]
    if len(v) == 1:
        return v[0]
    if v[0] >= 100:
        v = v[1:]
        if not 0 < v[0] < 100:
            raise ValueError
    if len(v) > 1 and not (len(v) == 2 and 20 <= v[0] < 100 and 0 < v[1] < 10):
        raise ValueError
    return sum(VALUES[token] for token in words)


def tokens(s):
    s = s.lower().replace("ё", "е").replace("\u0301", "").translate(SYMBOLS).strip()
    s = re.sub(r"(?:,? пожалуйста)?[.?! ]*$", "", s)
    explicit = s.endswith("=")
    if explicit:
        s = s[:-1].rstrip()
    prefix = PREFIX.match(s)
    body = s[prefix.end() :]
    if not body:
        raise ValueError
    # Do not capture an unqualified date, telephone number or ratio.
    if (
        not explicit
        and not prefix.end()
        and not re.search(r"[+*()]|[а-я]| [/-] ", body)
        and not re.fullmatch(r"[0-9]{1,3}[/-][0-9]{1,3}", body)
    ):
        raise ValueError
    matched = LEXEME.findall(body)
    if "".join(matched) != "".join(body.split()) or len(matched) > 70:
        raise ValueError
    out, i = [], 0
    while i < len(matched):
        name = matched[i]
        i += 1
        if name in VALUES:
            start = i - 1
            while i < len(matched) and matched[i] in VALUES:
                i += 1
            out.append(Fraction(numeral(matched[start:i])))
        elif name[0].isdecimal():
            digits, _, frac = name.replace(",", ".").partition(".")
            if (
                len(digits) > 6
                or len(frac) > 4
                or (len(digits) > 1 and digits[0] == "0")
            ):
                raise ValueError
            out.append(Fraction(name.replace(",", ".")))
        elif name in OPS:
            op = OPS[name]
            if op in "*/" and i < len(matched) and matched[i] == "на":
                i += 1
            out.append(op)
        elif name in ("открыть", "закрыть", "открывается", "закрывается"):
            if i >= len(matched) or matched[i] not in ("скобка", "скобку"):
                raise ValueError
            i += 1
            out.append("(" if name.startswith("от") else ")")
        elif name in ("+", "-", "*", "/", "(", ")"):
            out.append(name)
        else:
            raise ValueError
    if len(out) > 48:
        raise ValueError
    return out


def calculate(s):
    """Bounded recursive descent. Validate the full expression before division."""
    if not isinstance(s, str) or not 3 <= len(s) <= 320:
        raise ValueError
    data = tokens(s) + [None]
    pos = count = 0
    zero = False

    def parse(depth, precedence=0):
        nonlocal pos, count, zero
        if depth > 9:
            raise ValueError
        sign = 1
        if data[pos] in ("+", "-"):
            sign = 1 if data[pos] == "+" else -1
            pos += 1
        if data[pos] == "(":
            pos += 1
            a = parse(depth + 1)
            if data[pos] != ")":
                raise ValueError
        elif isinstance(data[pos], Fraction):
            a = data[pos]
        else:
            raise ValueError
        pos += 1
        a = sign * a
        while (op := data[pos]) in ("+", "-", "*", "/"):
            p = 1 if op in ("+", "-") else 2
            if p <= precedence:
                break
            count += 1
            if count > 16:
                raise ValueError
            pos += 1
            b = parse(depth + 1, p)
            if op == "+":
                a += b
            elif op == "-":
                a -= b
            elif op == "*":
                a *= b
            elif b:
                a /= b
            else:
                zero = True
                a = Fraction()
            if max(abs(a.numerator), a.denominator) > 10**14:
                raise ValueError
        return a

    result = parse(0)
    if data[pos] is not None or not count:
        raise ValueError
    if zero:
        raise ZeroDivisionError
    return result


def answer(request):
    try:
        result = calculate(request)
    except ZeroDivisionError:
        return "На ноль делить нельзя."
    except ValueError:
        return None
    n, d = abs(result.numerator), result.denominator
    sign = "минус " if result < 0 else ""
    if n > LIMIT or d > LIMIT:
        return "Результат выходит за пределы голосового калькулятора."
    if d == 1:
        return f"Получается {sign}{n}."
    if n == 1 and d in (2, 3, 4):
        part = {2: "половина", 3: "одна треть", 4: "одна четверть"}[d]
        return f"Получается {sign}{part}."
    return f"Получается дробь. Числитель {sign}{n}, знаменатель {d}."
