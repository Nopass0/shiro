"""Synthetic mail, immutable archive copies and strictly scoped local files."""

from __future__ import annotations

import csv
import io
import os
import random
import stat
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import format_datetime
from pathlib import Path

PROJECTS = ("Сирень", "Каскад", "Факел", "Ирис", "Ладога", "Парус", "Клевер", "Линия")
ZONES = ("Лесной", "Северный", "Речной", "Южный", "Озёрный", "Центральный")
TEAMS = ("Вектор", "Дозор", "Берег", "Точка", "Ритм", "Луч")
SENDERS = ("Отдел снабжения", "Группа контроля", "Служба выездов", "Учёт поставок")
MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)
MAIN = "Поставки.csv"
PATCH = "Поправки.csv"
BOOK = "Таблица.xlsx"
REPORT = "Сводка.html"
DRAFT = "Черновик.eml"
HEAD = ("Заказ", "Редакция", "Район", "Бригада", "Статус", "Объём", "Цена")
STATES = ("Принято", "На проверке", "Отменено")
MAX_FILE = 512 * 1024


class Invalid(ValueError):
    """An expected data or form error safe to show to a local trainee."""


def safe_directory(path):
    if str(path).startswith(("\\\\", "//")):
        raise Invalid("Нужен каталог на локальном диске.")
    p = Path(path).absolute()
    for part in (p, *p.parents):
        info = part.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 0x400
        ):
            raise Invalid("Нужен каталог без ссылок и точек повторной обработки.")
    return p


class Files:
    """Only application-owned relative filenames, never paths from a request."""

    def __init__(self, parent):
        self.root = Path(
            tempfile.mkdtemp(prefix="office-web-", dir=safe_directory(parent))
        )
        self.parts = {
            "mail": "Почта",
            "archive": "Хранилище",
            "work": "Загрузки",
            "out": "Итоги",
        }
        for value in self.parts.values():
            (self.root / value).mkdir()

    def path(self, part, name):
        if (
            part not in self.parts
            or not name
            or name in {".", ".."}
            or any(ch in name for ch in "/\\:\x00")
        ):
            raise Invalid("Файл находится вне учебной папки.")
        folder = safe_directory(self.root / self.parts[part])
        path = folder / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            return path
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & 0x400
        ):
            raise Invalid("Вместо файла обнаружена ссылка.")
        return path

    def write(self, part, name, data):
        if len(data) > MAX_FILE:
            raise Invalid("Превышен размер учебного файла.")
        path = self.path(part, name)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(data)
            except BaseException:
                f.close()
                tmp.unlink(missing_ok=True)
                raise
        try:
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def read(self, part, name):
        with self.path(part, name).open("rb") as stream:
            data = stream.read(MAX_FILE + 1)
        if len(data) > MAX_FILE:
            raise Invalid("Превышен размер учебного файла.")
        return data


@dataclass(frozen=True, slots=True)
class Letter:
    key: str
    project: str
    sender: str
    when: datetime
    status: str
    files: bool

    @property
    def date(self):
        return f"{self.when.day} {MONTHS[self.when.month - 1]}, {self.when:%H:%M}"

    @property
    def title(self):
        return f"{self.project} · {'Сменный реестр' if self.files else 'Планёрка'}"

    @property
    def address(self):
        return f"group-{SENDERS.index(self.sender) + 1}@office.invalid"

    @property
    def ref(self):
        return f"<{self.key}@office.invalid>"

    @property
    def sheet(self):
        return self.key + ".csv"

    @property
    def mail(self):
        return self.key + ".eml"


@dataclass(frozen=True, slots=True)
class Case:
    seed: int
    project: str
    sender: str
    group: str
    letters: tuple[Letter, ...]

    @property
    def dimension(self):
        return "Район" if self.group == "zone" else "Бригада"

    @property
    def heading(self):
        return f"Сводка по проекту «{self.project}»"

    @property
    def brief(self):
        return (
            f"Найди проект «{self.project}» по имени. Оставь письма с вложениями и отсортируй сначала новые. "
            f"Нужен последний согласованный реестр от отправителя «{self.sender}». "
            "Сохрани оба файла. При повреждении возьми копию того же выпуска из хранилища. "
            f"Оставь последнюю редакцию каждого заказа, затем только принятые заказы. Группировка — {self.dimension.lower()}. "
            "Отсортируй по сумме от большей к меньшей. Сохрани книгу. "
            f"Оформи «{self.heading}» как заголовок, укажи лидера и общую сумму, выдели итог жирным. "
            "Приложи книгу и отчёт к черновику ответа. Ничего не отправляй."
        )

    def last_approved(self):
        return max(
            (
                m
                for m in self.letters
                if m.files
                and m.status == "Согласовано"
                and m.sender == self.sender
                and m.project == self.project
            ),
            key=lambda m: m.when,
        )

    def get(self, key):
        for letter in self.letters:
            if letter.key == key:
                return letter
        raise Invalid("Выпуск не найден. Вернись к списку писем.")


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter=";")
    writer.writerow(HEAD)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def payloads(seed, key):
    rng = random.Random(f"office/{seed}/{key}")
    main = []
    corrections = []
    for i in range(1, 85):
        ticket = f"П-{rng.randrange(100, 999)}-{i:02d}"
        zone = rng.choice(ZONES)
        team = rng.choice(TEAMS)
        main.append(
            (
                ticket,
                1,
                zone,
                team,
                rng.choices(STATES, [8, 1, 1])[0],
                rng.randrange(2, 41),
                rng.randrange(55, 750),
            )
        )
        if i % 3 == 0:
            corrections.append(
                (
                    ticket,
                    2,
                    zone,
                    team,
                    rng.choice(STATES),
                    rng.randrange(2, 65),
                    rng.randrange(55, 750),
                )
            )
            if i % 9 == 0:
                corrections.append(
                    (
                        ticket,
                        3,
                        zone,
                        team,
                        STATES[0],
                        rng.randrange(2, 75),
                        rng.randrange(55, 750),
                    )
                )
    rng.shuffle(main)
    rng.shuffle(corrections)
    return csv_bytes(main), csv_bytes(corrections)


def message(letter, seed, files):
    msg = EmailMessage(policy=policy.SMTP)
    msg["From"] = f"{letter.sender} <{letter.address}>"
    msg["To"] = "shift@office.invalid"
    msg["Date"] = format_datetime(letter.when)
    msg["Subject"] = letter.title
    msg["Message-ID"] = letter.ref
    msg.set_content(
        f"Добрый день!\n\nПроект «{letter.project}», выпуск от {letter.date}. "
        f"Статус — {letter.status}.\n\n"
        + (
            "Проверьте поправки до подведения итогов. В хранилище ищите копию по проекту и времени выпуска."
            if letter.files
            else "Планёрка по проекту пройдёт в малом зале. Реестры придут отдельно."
        )
        + f"\n\n{letter.sender}"
    )
    if letter.files:
        main, patch = payloads(seed, letter.key)
        for name, data in ((MAIN, main), (PATCH, patch)):
            msg.add_attachment(data, maintype="text", subtype="csv", filename=name)
        msg.set_boundary("=_office_" + letter.key)
        files.write("archive", letter.sheet, patch)
    files.write("mail", letter.mail, msg.as_bytes())


def source(files, letter):
    mail = BytesParser(policy=policy.default).parsebytes(
        files.read("mail", letter.mail)
    )
    if mail["Message-ID"] != letter.ref:
        raise Invalid("Номер сообщения изменён.")
    body = mail.get_body(("plain",))
    parts = {
        a.get_filename(): a.get_payload(decode=True) for a in mail.iter_attachments()
    }
    if body is None or set(parts) != ({MAIN, PATCH} if letter.files else set()):
        raise Invalid("Содержимое письма неполно.")
    return body.get_content().strip(), parts


def create_case(seed, files):
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise Invalid("Выбери целое число от 0 до 2147483647.")
    rng = random.Random(seed)
    project = rng.choice(PROJECTS)
    sender = rng.choice(SENDERS)
    others = [s for s in SENDERS if s != sender]
    names = [v for v in PROJECTS if v != project]
    day = datetime(2028, 2, 1, 8, 30, tzinfo=timezone(timedelta(hours=3))) + timedelta(
        days=rng.randrange(272)
    )
    letters = []
    pivot = rng.randrange(9, 14)
    for i in range(68):
        family = i < 26
        topic = project if family else rng.choice(names)
        attached = family or rng.random() < 0.7
        if i in {31, 35, 41, 48, 52}:
            topic = project
            attached = False
        office = rng.choice(SENDERS)
        status = rng.choice(["Согласовано", "На проверке", "Отозвано"])
        if family:
            if i == pivot or i == 2:
                office = sender
                status = "Согласовано"
            elif i > pivot and i % 3 == 0:
                office = rng.choice(others)
                status = "Согласовано"
            elif i > pivot:
                office = sender
                status = rng.choice(["На проверке", "Отозвано"])
        when = day + timedelta(
            hours=(i * 5 if family else (i - 26) * 3), minutes=rng.randrange(21)
        )
        letter = Letter(f"letter-{seed}-{i:02d}", topic, office, when, status, attached)
        message(letter, seed, files)
        letters.append(letter)
    return Case(
        seed, project, sender, "zone" if seed % 3 != 1 else "team", tuple(letters)
    )
