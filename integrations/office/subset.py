"""Условная проверка двух выгрузок без передачи запроса и названий в письмо.

Разницы пересчитываются по двум числам, а не по сгенерированному столбцу.
Ключи и номера строк допускаются только в локальной книге. Для вложения
передаётся одна системная подпись с количеством строк.
"""

from __future__ import annotations

from dataclasses import dataclass

from .totals import MAX_CENTS, Invalid, cents, money

# Нумерация классов та же, что в reconcile.STATES. Только расхождения,
# сумма которых определена, участвуют в проверке числового порога.
CATEGORIES = {"left": 2, "right": 3, "duplicates": 4, "unkeyed": 5, "missing": 6}
OPS = {
    "abs_gt": "Модуль разницы больше",
    "abs_ge": "Модуль разницы не меньше",
    "rise_gt": "Рост больше",
    "drop_gt": "Снижение больше",
}
UNITS = {"₽", "$", "€", "шт", "л", "ч", "кг", "м", "см", "км", "мин", "дн"}
BAD = "Проверь условие отбора и единицы измерения."


@dataclass(frozen=True)
class Query:
    test: str
    draft: bool
    cutoff: int | None
    unit: str

    @classmethod
    def parse(cls, obj, unit, known):
        if (
            not isinstance(obj, dict)
            or set(obj) != {"test", "draft", "cutoff", "unit"}
            or type(obj["draft"]) is not bool
            or type(obj["test"]) is not str
            or type(obj["unit"]) is not str
        ):
            raise Invalid(BAD)
        query = cls(**obj)
        n = query.cutoff
        if query.test in CATEGORIES:
            if n is not None or query.unit != "":
                raise Invalid(BAD)
            return query
        if (
            query.test not in OPS
            or type(n) is not int
            or not 0 <= n <= MAX_CENTS
            or n == 0
            and query.test == "abs_ge"
            or query.unit not in UNITS
            or query.unit == "шт"
            and n % 100
        ):
            raise Invalid(BAD)
        if not known or query.unit != unit:
            raise Invalid(
                "Для порога нужна та же явная единица в запросе и в обоих заголовках."
            )
        return query

    def check(self, delta):
        if self.test == "abs_gt":
            return abs(delta) > self.cutoff
        if self.test == "abs_ge":
            return abs(delta) >= self.cutoff
        if self.test == "rise_gt":
            return delta > self.cutoff
        if self.test == "drop_gt":
            return delta < -self.cutoff
        raise Invalid(BAD)

    def select(self, rows, states):
        category = CATEGORIES.get(self.test, 1)
        selected, differences = [], []
        for row in rows:
            if row[1] != states[category]:
                continue
            if category == 1:
                a, b, delta = map(cents, row[4:7])
                if a is None or b is None or b - a != delta or not delta:
                    raise Invalid("Не сошлась разница при отборе.")
                differences.append(delta)
                if not self.check(delta):
                    continue
            selected.append(row)
        description = (
            states[category]
            if category != 1
            else f"{OPS[self.test]} {money(self.cutoff)} {self.unit}"
        )
        # Суммы, комментарии, названия и идентификаторы во вложение не идут.
        reason = states[category] if category != 1 else "Разницы по условию"
        page = (
            [["Что проверить", "Число записей"], [reason, len(selected)]]
            if self.draft and selected
            else None
        )
        proof = {
            "query": vars(self),
            "count": len(selected),
            "differences": differences,
        }
        return selected, description, proof, page
