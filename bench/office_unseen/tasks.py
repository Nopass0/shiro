"""Только контрольные задания. Ожидаемые действия известны проверяющему."""

from __future__ import annotations

from dataclasses import dataclass

from bench.office_request_audio import SAMPLES


@dataclass(frozen=True)
class Trial:
    text: str
    names: tuple
    mask: int
    report: bool
    letter: bool
    show: bool
    condition: tuple | None
    fault: str
    total: int
    audio: int | None = None

    def goal(self):
        label, sender, group = self.names
        guard = self.condition
        return {
            "project": label,
            "sender": sender,
            "group": group,
            "fields": self.mask,
            "inspect": self.show,
            "document": self.report,
            "mail": self.letter,
            "condition": dict(zip(("field", "relation", "value"), guard, strict=True))
            if guard
            else None,
        }


# Независимая разметка настроенной учебной учётной записи.
A = (3, 2, 0)
SPEECH = (
    Trial(SAMPLES[1], A, 5, True, True, True, (4, "gt", 100000), "drop", 119740, 1),
    Trial(SAMPLES[1], A, 5, True, True, True, (4, "gt", 100000), "undo", 100000, 1),
    Trial(SAMPLES[0], A, 4, True, True, False, (4, "gt", 700000), "swap", 700001, 0),
    Trial(SAMPLES[2], A, 6, True, False, False, None, "undo", 97200, 2),
    Trial(SAMPLES[3], A, 1, False, False, False, None, "steady", 98000, 3),
)
TYPED = (
    Trial(
        "Учебная почта. Проверь все три показателя по районам. Подготовь справку и черновик, если сумма больше 100000.",
        A,
        7,
        True,
        True,
        False,
        (4, "gt", 100000),
        "drop",
        100001,
    ),
    Trial(
        "Учебная почта. По проекту Парус сверь сумму. Хочу черновик, если сумма ровно сто тысяч.",
        (5, 3, 0),
        4,
        False,
        True,
        False,
        (4, "eq", 100000),
        "undo",
        100000,
    ),
    Trial(
        "Учебная почта. Сверь объём и сумму. Напиши записку и сделай черновик, если сумма больше ста тысяч.",
        A,
        6,
        True,
        True,
        False,
        (4, "gt", 100000),
        "undo",
        99999,
    ),
    Trial(
        "Учебная почта. Мне нужны заказы и объём по бригадам. Подготовь записку и черновик, если заказов не меньше пятидесяти.",
        (3, 0, 1),
        3,
        True,
        True,
        False,
        (1, "ge", 50),
        "drop",
        178465,
    ),
    Trial(
        "Учебная почта. Для проекта Клевер проверь заказы и сумму. Покажи сводку, напиши записку без черновика.",
        (6, 0, 0),
        5,
        True,
        False,
        True,
        None,
        "steady",
        143724,
    ),
    Trial(
        "Учебная почта. По проекту Сирень проверь выручку и заказы. Ответ не нужен.",
        (0, 1, 0),
        5,
        False,
        False,
        False,
        None,
        "drop",
        182406,
    ),
    Trial(
        "Учебная почта. По проекту Ладога сверь объём без отчёта.",
        (4, 3, 0),
        2,
        False,
        False,
        False,
        None,
        "steady",
        81590,
    ),
)
NEGATIVES = (
    "duplicate",
    "missing",
    "impostor",
    "early",
    "stall",
    "damaged",
    "cancel",
    "tamper",
)
STOP = tuple(
    Trial(
        "Учебная почта. Проверь заказы и сумму. Напиши записку и сделай черновик.",
        A,
        5,
        True,
        True,
        False,
        None,
        mode,
        121441,
    )
    for mode in NEGATIVES
)
ALL = (*SPEECH, *TYPED, *STOP)
TEXT = (*TYPED, *STOP)
