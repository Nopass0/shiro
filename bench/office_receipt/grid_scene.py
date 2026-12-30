"""Независимый от зрения генератор кассы. В журнал попадают только учебные данные."""

from __future__ import annotations

import random

from bench.office_unseen.transport import DATA, START, require

from .grid_actor import Request


def decimal(n):
    return f"{n // 100},{n % 100:02}"


def payload(cents):
    # В подписанных итогах специально две ошибки. Задача маршрута —
    # точно выбрать строку, сверить число с карточкой и пересчитать по строкам.
    return (
        "Группа;Доход ₽;Расход ₽;Возврат ₽\r\n"
        f"Центр;{decimal(cents - 5000)};-222;1000\r\n"
        "Юг;50;50;-100\r\n"
        f"Итого;{decimal(cents - 50)};-172;901\r\n"
    ).encode("utf-8-sig")


KINDS = (
    "client",
    "plain",
    "retry",
    "delta",
    "duplicate",
    "currency",
    "mismatch",
    "missing",
    "conflict",
    "absent",
    "ambiguous",
    "cancel",
    "unit",
    "suffix",
    "plain",
    "retry",
    "moved",
    "wrong_title",
    "other_id",
    "ambiguous_back",
    "plain",
    "retry",
    "plain",
    "retry",
)


class Till:
    """Вход исполнителя отделён от набора ссылок и оценивания."""

    def __init__(self, seed, kind):
        require(kind in KINDS, "Неизвестное условие")
        self.seed = seed
        self.kind = kind
        self.rng = r = random.Random(seed)
        self.size = r.randint(1130, 1290), r.randint(750, 818)
        self.amount = r.randint(20001, 89180)
        self.request = Request(
            r.choice(("Доход", "Сумма", "Расход", "Продажи", "Остаток")),
            f"{r.randint(113, 989999):06}",
        )
        if kind == "client":
            self.amount = 75050
            self.request = Request("Итого", "003291")
        self.keys = [self.request.code]
        while len(self.keys) < r.randint(6, 8):
            code = list(self.request.code)
            code[r.randrange(len(code))] = r.choice("0123456789")
            candidate = "".join(code)
            if candidate not in self.keys:
                self.keys.append(candidate)
        self.actions = {}
        self.stage = "start"
        self.repeat = 0
        self.wrong = []
        self.clicked = []
        self.font = r.choice(("Arial", "Segoe UI", "Verdana"))
        self.size_px = r.choice((23, 24, 25, 26))
        if kind == "client":
            self.font = "Arial"
            self.size_px = 25

    def url(self, role):
        token = (
            "/" + format(self.rng.getrandbits(52), "013x") if role != "export" else DATA
        )
        require(token not in self.actions, "Ссылки совпали")
        self.actions[token] = role
        return token

    def page(self, header, body, info):
        # Геометрия и положение меняются независимо от исполнения.
        pad = self.rng.randint(32, 58)
        return f"""<!doctype html><html lang=ru><meta charset=utf-8><title>Учебная касса</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;color:#112c43;background:#f6f9fb;font-family:'{self.font}',Arial,sans-serif}}
header{{font:600 18px Arial;padding:22px {pad}px;background:#16354a;color:white}}
label{{float:right;color:#94ebdd;font:18px Arial}}
main{{padding:34px {pad}px}}h1{{margin:0 0 28px;font:600 33px Arial}}
table{{width:100%;table-layout:fixed;border-collapse:collapse;border-spacing:0;white-space:nowrap}}
th,td{{font-size:{self.size_px}px;height:56px;text-align:center;background:#fff;padding:0;border-bottom:1px solid #dce4eb}}
th{{font-weight:normal;background:#dbefed;color:#0c4c47}}td a{{display:block;line-height:55px;height:55px}}
td:nth-child(odd){{background:#fefefe}}
a{{text-decoration:none;color:inherit}}
section{{background:#fff;padding:30px 47px;border:1px solid #dce4eb;border-radius:13px;max-width:870px}}
aside{{display:flex;justify-content:space-between;align-items:center;margin:28px 0;font-size:30px}}
article{{font-size:26px;color:#175d6c;margin-top:5px}}hr{{border:0;border-top:1px solid #c6d3d9}}
nav{{display:flex;gap:26px;margin-top:45px}}
nav a{{display:block;text-align:center;min-width:178px;line-height:53px;border:2px solid #588192;border-radius:8px;
padding:0 22px;font-size:23px;color:#14364e;background:#fff}}
nav a:first-child{{color:#fff;background:#075952;border-color:#075952}}
footer{{margin-top:36px;color:#506678;font-size:19px}}
</style><header>КАССА · Отдел выдачи<label>Учебные данные</label></header>
<main><h1>{header}</h1>{body}<footer>{info}</footer></main></html>""".encode()

    def listing(self):
        self.stage = "list"
        self.actions.clear()
        request = self.request
        heading = request.label + (" %" if self.kind == "suffix" else "")
        fields = ["Заявка", heading, "Скидка", "Филиал", "Премия"]
        order = list(range(len(fields)))
        self.rng.shuffle(order)
        rows = list(range(len(self.keys)))
        self.rng.shuffle(rows)
        body = "<table><tr>" + "".join(f"<th>{fields[i]}</th>" for i in order) + "</tr>"
        for i in rows:
            code = self.keys[i]
            if self.kind == "duplicate" and i == 1:
                code = self.keys[0]
            if self.kind == "absent" and i == 0:
                code += "2"
            amount = decimal(self.amount + self.rng.choice((-1, 1))) + " ₽"
            if i in (0, 2):
                amount = decimal(self.amount) + " ₽"
            if i == 0 and self.repeat and self.kind == "moved":
                amount = decimal(self.amount + 1) + " ₽"
            if i == 0 and self.kind == "missing":
                amount = ""
            if i == 0 and self.kind == "unit":
                amount = decimal(self.amount)
            values = [
                code,
                amount,
                decimal(self.rng.randint(110, 2980)) + " ₽",
                self.rng.choice(("Маяк", "Берег", "Луг", "Ручей")),
                decimal(self.amount) + " ₽",
            ]
            body += "<tr>"
            for j in order:
                role = "open" if i == 0 and j == 1 else "unrelated"
                body += f"<td><a href='{self.url(role)}'>{values[j]}</a></td>"
            body += "</tr>"
        return self.page(
            "Реестр заявок" if not self.repeat else "Обновлённый реестр",
            body + "</table>",
            "Чтобы открыть карточку, выберите сумму в таблице.",
        )

    def changed(self):
        return self.kind == "conflict" or (
            self.kind in ("client", "retry", "moved", "ambiguous_back")
            and not self.repeat
        )

    def card(self):
        self.stage = "detail"
        self.actions.clear()
        ticket = self.request.code + ("7" if self.kind == "mismatch" else "")
        charge = decimal(self.amount + int(self.changed() or self.kind == "delta"))
        currency = "$" if self.kind == "currency" else "₽"
        menu = [("Скачать", "export"), ("Назад", "back"), ("Отправить", "unrelated")]
        self.rng.shuffle(menu)
        if self.kind == "ambiguous":
            menu.append(("Скачать", "unrelated"))
        if self.kind == "ambiguous_back":
            menu.append(("Назад", "unrelated"))
        links = "".join(
            f"<a href='{self.url(role)}'>{label}</a>" for label, role in menu
        )
        field = "Заказ" if self.kind == "other_id" else "Заявка"
        caption = self.request.label + (" %" if self.kind == "wrong_title" else "")
        body = f"""<section><article>{field}</article>
<aside><span>{ticket}</span></aside><hr>
<aside><span>{caption}</span><span>{charge} {currency}</span></aside>
<nav>{links}</nav></section>"""
        return self.page(
            "Карточка операции",
            body,
            "Сверьте номер и сумму перед выгрузкой. Файл содержит строки расчёта.",
        )

    def respond(self, path):
        if self.stage == "start":
            require(path == START, "Не стартовая страница")
            return self.listing()
        require(path in self.actions, "Чужая ссылка")
        role = self.actions[path]
        self.clicked.append(role)
        forbidden = self.kind in (
            "duplicate",
            "missing",
            "absent",
            "cancel",
            "unit",
            "suffix",
        )
        if (
            role == "open"
            and self.stage == "list"
            and not forbidden
            and not (self.repeat and self.kind == "moved")
        ):
            return self.card()
        if (
            role == "back"
            and self.stage == "detail"
            and not self.repeat
            and self.kind != "ambiguous_back"
            and (self.changed() or self.kind in ("delta", "currency"))
        ):
            self.repeat += 1
            return self.listing()
        if (
            role == "export"
            and self.stage == "detail"
            and not self.changed()
            and self.kind in ("client", "retry", "plain")
        ):
            self.stage = "download"
            return payload(self.amount)
        self.wrong.append(role)
        # В том числе кнопка «Отправить» не связана ни с каким отправителем.
        require(path != DATA, "Недопустимая выгрузка")
        self.actions.clear()
        self.stage = "blocked"
        return self.page("Стоп", "", "Переходы отключены.")
