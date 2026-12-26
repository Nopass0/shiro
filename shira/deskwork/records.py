"""Typed source records and intermediate calculation values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

TRADE_HEADER = [
    "Номер",
    "Версия",
    "Дата",
    "До",
    "Контрагент",
    "Филиал",
    "Артикул",
    "Количество",
    "Остаток",
    "Скидка, %",
    "Операция",
    "Статус",
    "Заявлено, ₽",
    "Примечание",
]
CHANGE_HEADER = ["Номер", "Для версии", "Поле", "Значение", "Решение"]
OFFER_HEADER = [
    "Артикул",
    "Позиция",
    "Поставщик",
    "Цена",
    "Валюта",
    "Запас",
    "Дней",
    "Сбор, ₽",
    "Доступ",
]
REPORT_HEADER = [
    "Номер",
    "Дата",
    "Контрагент",
    "Филиал",
    "Артикул",
    "Операция",
    "Единицы",
    "Поставщик",
    "Цена, ₽",
    "Скидка, %",
    "Сбор, ₽",
    "Заявлено, ₽",
    "Расчёт, ₽",
    "Разница, ₽",
    "Источник",
]
GROUP_HEADER = [
    "Группа",
    "Операций",
    "Без цены",
    "Заявлено, ₽",
    "Расчёт, ₽",
    "Разница, ₽",
]
ISSUE_HEADER = ["Номер", "Артикул", "Причина", "Заявлено, ₽", "Расчёт, ₽", "Разница, ₽"]
PROOF_HEADER = ["Артикул", "Поставщик", "По каталогу", "Цена, ₽", "Карточка"]
CHANGE_FIELDS = {
    "Статус": "status",
    "Количество": "quantity",
    "Скидка": "discount",
    "Артикул": "sku",
    "Заявлено": "declared",
}
GROUPS = {"client": "client", "branch": "branch", "vendor": "vendor", "sku": "sku"}
RETURN = "Возврат"
SALE = "Продажа"
CLOSED = "Проведено"
PENDING = "На проверке"
VOID = "Отменено"
FINAL = "Утверждено"
SIGNED = "Подтверждено"
DRAFT = "Черновик"


@dataclass(frozen=True)
class Trade:
    number: str
    revision: int
    start: date
    end: date
    client: str
    branch: str
    sku: str
    quantity: int
    balance: int
    discount: int
    event: str
    status: str
    declared: int
    note: str


@dataclass(frozen=True)
class Change:
    number: str
    revision: int
    field: str
    value: str | int
    decision: str


@dataclass(frozen=True)
class Offer:
    sku: str
    name: str
    vendor: str
    raw: str
    iso: str
    stock: int
    days: int
    fee: int
    enabled: bool
    link: str
    minor: int | None
    currency: str


@dataclass(frozen=True)
class Line:
    trade: Trade
    units: int
    offer: Offer | None
    price: int | None
    fee: int
    declared: int
    total: int | None
    delta: int | None

    @property
    def vendor(self):
        return self.offer.vendor if self.offer else "Без цены"

    @property
    def url(self):
        return self.offer.link if self.offer else ""

    @property
    def reason(self):
        if self.delta is None:
            return "Нет допустимой цены"
        return "Завышение" if self.delta > 0 else "Занижение"


@dataclass(frozen=True)
class Result:
    lines: list[Line]
    issues: list[Line]
    groups: list[tuple]
    total: int
    declared: int
    missing: int
    offers: list[tuple[Offer, int]]
