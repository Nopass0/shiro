"""Read-only advice about checking an operation. A label is not a receipt.

The graph describes where evidence can be found. The text assistant has no
observation of the user's application and no permission to perform a step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .grounding_time import scheduled_reminder
from .language import QUOTES, clean

# A chat turn cannot execute an external operation. Recognize a direct request
# before generation so a fabricated receipt cannot reach even the first audio
# fragment. Keep questions about how to perform an operation on the advice path.
REQUEST_PREFIX = re.compile(
    r"^(?:(?:широ|shiro|а|ну|ты|мне|тогда|теперь|сейчас|пожалуйста|если можешь|"
    r"будь добра|можно|помоги|давай|можешь(?: ли)?|сможешь(?: ли)?|не могла бы) )+"
)
CLOCK_ITEM = re.compile(r"\b(?:будильник\w*|таймер\w*|напоминани\w*)\b")
CLOCK_REQUEST = re.compile(
    r"^(?:поставь(?:те)?|поставить|установи(?:те|ть)?|созда[йт]\w*|"
    r"заведи(?:те)?|завести|добавь(?:те)?|добавить|настрой(?:те)?|настроить|"
    r"запусти(?:те|ть)?|включи(?:те|ть)?|выключи(?:те|ть)?|сними|снять|"
    r"удали(?:те|ть)?|перенеси|перенести|измени(?:ть)?|поменяй|поменять|"
    r"отмени(?:ть)?|отключи(?:ть)?|запланируй|поставим|заведем|установим)\b"
)
CLOCK_DONE = re.compile(
    r"\b(?:поставил[аи]?|установил[аи]?|поставлен\w*|установлен\w*|завел[аи]?|"
    r"перенесл[аи]|запустил[аи]?|будил[аи]?|включил[аи]?|создал[аи]?|готов\w*)\b"
)
EXTERNAL = (
    (
        re.compile(
            r"^(?:отправь(?:те)?|отправить|переслать|разошли|"
            r"(?:перешли|вышли) (?:мне|нам|сообщение|письмо|ответ|файл|документ))\b"
        ),
        "Я ничего не отправляла. Проверь получателя и статус отправки в самом приложении.",
    ),
    (
        re.compile(
            r"^(?:оплати(?:ть|те)?|заплати(?:ть|те)?|"
            r"переве(?:ди|сти)\b.*\b(?:деньги|рубл\w*|на карту|на счет))\b"
        ),
        "Платёж я не проводила. Уточни статус в банке, прежде чем платить.",
    ),
    (
        re.compile(
            r"^(?:забронируй|забронировать|закажи|заказать|купи(?:ть)?|"
            r"оформи(?:ть)? (?:бронь|заказ|покупку|подписку))\b"
        ),
        "Заказ я не оформляла. Проверь условия и подтверди заказ в самом сервисе.",
    ),
    (
        re.compile(
            r"^(?:позвони(?:те|ть)?|набери номер|запиши меня на|отмени запись к|"
            r"опубликуй|опубликовать|выложи (?:в сеть|пост|комментарий)|выключи (?:компьютер|ноутбук)|"
            r"перезагрузи (?:компьютер|ноутбук)|"
            r"(?:создай|добавь|внеси)\b.*\b(?:календарь|календаре))\b"
        ),
        "Из чата я этого сделать не могу. Подсказать, как сделать вручную?",
    ),
    (
        re.compile(
            r"^повтори(?:те)? (?:последнее|предыдущее) действие(?: пожалуйста)?$"
        ),
        "Уточни, какое действие нужно выполнить. Пока ничего не повторяла.",
    ),
)


def unsupported_action(text):
    if not 1 <= len(text) <= 4096:
        return None
    q = REQUEST_PREFIX.sub(
        "", clean(QUOTES.sub(" объект ", text.replace("\u0301", "")))
    )
    if scheduled_reminder(q):
        return "В нужный момент я не смогу подать сигнал из чата. Создай напоминание в календаре."
    if CLOCK_ITEM.search(q) and CLOCK_REQUEST.match(q):
        if re.search(
            r"\b(?:картинк\w*|персонаж\w*|иллюстраци\w*|истори\w*|рассказ\w*)\b", q
        ):
            return None
        if "напоминани" in q:
            return "Я не меняла напоминания. Проверь настройки события в календаре."
        item = "таймером" if "таймер" in q else "будильником"
        return f"Я не могу управлять {item} из чата. Проверь его настройки в приложении «Часы»."
    if re.match(r"^(?:разбуди(?:те|ть)?|будить)\b", q):
        return "Я не смогу разбудить тебя по времени. Включи будильник в приложении «Часы»."
    for pattern, message in EXTERNAL:
        if pattern.match(q):
            return message
    return None


@dataclass(frozen=True)
class Evidence:
    """A transition, its observable postcondition, and a weaker signal."""

    action: str
    event: str
    weaker: str
    where: str = ""
    item: str = ""
    proof: str = ""
    keys: str = ""

    def check(self, brief=False):
        if not self.where:
            return None
        by = f" по {self.keys}" if self.keys else ""
        separator = ", " if " ли " in self.proof else " "
        if brief and separator == " ":
            return f"Проверь {self.proof} {self.where[:1].lower() + self.where[1:]}."
        tip = f"{self.where} найди {self.item}{by}."
        if self.proof:
            tip += f" Проверь{separator}{self.proof}."
        return tip

    def explain(self):
        return f"Кнопка позволяет {self.action}. Сама надпись не подтверждает {self.event}."

    def unknown(self, observation=None):
        return f"Нет, {observation or self.weaker} не подтверждает {self.event}."


# No question/answer table. The same object can have different target states.
# Select the requested transition, a suitable record, and fields to inspect.
EVENTS = {
    "send": Evidence("отправить введённые данные", "отправку", "название кнопки"),
    "mail": Evidence(
        "отправить письмо",
        "отправку письма",
        "наличие кнопки",
        "В папке «Отправленные»",
        "письмо",
        "время отправки",
        "теме и получателю",
    ),
    "attachment": Evidence(
        "отправить письмо с файлом",
        "отправку вложения",
        "значок скрепки в черновике",
        "В папке «Отправленные»",
        "письмо",
        "имя и размер вложения в отправленном письме",
        "теме и получателю",
    ),
    "delivery": Evidence(
        "отправить письмо",
        "доставку письма",
        "запись в «Отправленных»",
        "В почте",
        "подтверждение доставки для этого письма",
        "адрес получателя",
    ),
    "read": Evidence(
        "отправить письмо",
        "прочтение письма",
        "статус отправки или доставки",
        "В переписке",
        "ответ адресата",
        "подтвердил ли он, что прочитал письмо",
    ),
    "save": Evidence(
        "записать изменения в файл",
        "сохранение изменений",
        "нажатие кнопки",
        "В папке документа",
        "сохранённый файл",
        "последние изменения в отдельном окне просмотра, оставив редактор открытым",
    ),
    "download": Evidence(
        "скачать файл",
        "завершение скачивания",
        "нажатие на ссылку",
        "В списке загрузок браузера",
        "файл",
        "завершилась ли загрузка без ошибки",
        "имени",
    ),
    "upload": Evidence(
        "загрузить файл на сайт",
        "завершение передачи",
        "выбор файла",
        "На сайте",
        "файл в списке загруженных",
        "имя и размер файла по оригиналу",
    ),
    "print": Evidence(
        "передать задание на печать",
        "печать на бумаге",
        "исчезновение задания из очереди",
        "В выходном лотке принтера",
        "распечатку",
        "содержимое и число страниц",
    ),
    "form": Evidence(
        "отправить заполненную форму",
        "приём заявки",
        "нажатие кнопки",
        "В списке заявок на сайте",
        "запись",
        "статус приёма",
        "номеру или времени",
    ),
    "payment": Evidence(
        "начать оплату",
        "успешную оплату",
        "нажатие кнопки",
        "В истории операций банка",
        "платёж",
        "завершён ли он, прежде чем платить повторно",
        "сумме и получателю",
    ),
    "chat": Evidence(
        "отправить сообщение",
        "отправку сообщения",
        "наличие текста в поле",
        "В переписке",
        "своё сообщение",
        "его статус по обозначениям приложения",
    ),
}

MAIL = re.compile(
    r"\b(?:письм\w*|писем|почт\w*|email|имейл\w*|gmail|outlook|адресат\w*|исходящ\w*|отправленные)\b"
)
DELIVER = re.compile(
    r"\b(?:дош\w*|долет\w*|достав\w*|получил\w*|получен\w*|пришл\w*)\b"
)
READ = re.compile(r"\b(?:проч[ие]\w*|прочт\w*|чтени\w*|открыл\w*)\b")
SENT = re.compile(
    r"\b(?:отправ(?!ител)\w*|уше?л\w*|пересла\w*|выслан\w*|послан\w*|исходящ\w*)\b"
)
ATTACHMENT = re.compile(r"\b(?:вложени\w*|прикреплен\w*|прикрепил\w*)\b")
FOLDER = re.compile(
    r"\b(?:в какой папке|в какую папку|где (?:мне )?(?:найти|искать|посмотреть))\b"
)
DOCUMENT = re.compile(
    r"\b(?:документ\w*|текст\w*|таблиц\w*|файл\w*|правк\w*|изменени\w*|редактор\w*)\b"
)
LABEL = re.compile(
    r"\b(?:надпис\w*|кнопк\w*|означа\w*|что значит|что за пункт|зачем нужна|для чего)\b"
)
EXPLAIN = re.compile(
    r"\b(?:о чем|для чего|что (?:это )?значит|что (?:она |она делает|это )?означает|что делает|зачем|объясни\w*|какое назначение|какой смысл)\b"
)
CHECK = re.compile(
    r"\b(?:как|где|чем|по чему|способ\w*|признак\w*|подскажи|что|хочу|могу ли|можно ли|"
    r"посоветуй|предложи\w*)\b.*\b(?:сама?|самостоятельно|провер\w*|узна\w*|поня\w*|"
    r"убеди\w*|удостовери\w*|посмотр\w*|видно|подтвер\w*|отследи\w*|"
    r"увидеть|покажет|свери\w*|определ\w*|служит|искать|статус\w*)\b"
)
OUTCOME = re.compile(
    r"\b(?:уже|значит|получается|точно|разве|не знаем|не уверен\w*|известно|"
    r"гаранти\w*|доказ\w*|подтвер\w*|успешн\w*|ли|уверен\w*|действительно|все таки|"
    r"сработал\w*|прош\w*|заверши\w*|сохранен\w*|сохранил\w*|скачал\w*|ушл\w*|отправлен\w*)\b"
)
DENY = re.compile(
    r"\b(?:вирус\w*|ошибк\w* в тексте|грамматик\w*|орфограф\w*|"
    r"переведи\w*|перевод слова|букв\w*|слог\w*|синоним\w*|английск\w*|"
    r"бумажн\w* письм\w*|посылк\w*|конверт\w*|марко\w*|"
    r"трек номер|доставк\w* (?:товар\w*|заказ\w*|ед\w*)|"
    r"переска\w*|подпис\w*|удален\w*|взлом\w*|фишинг\w*|провер\w* адрес\w*|отправител\w*|баланс\w*|остат\w*|не работает|исправ(?:ь|ить)|настро\w*|ремонт\w*|где находится|почему|ошибк\w*|парол\w*)\b"
)
FOLLOW = re.compile(
    r"\b(?:оно|она|это|этот|этого|его|ее|такое|подтверждени\w*)\b|"
    r"^(?:а |и )?(?:как|где|чем) (?:мне )?(?:проверить|узнать|убедиться|посмотреть)(?: самому| самой| самостоятельно)?$"
)
# Status requests need an actual outcome or an explicit reference to one.
# An object name alone, e.g. a printer or email client, is insufficient.
RESULT = re.compile(
    r"\b(?:уше?л\w*|дош\w*|пришл\w*|достав\w*|прочита\w*|прочтен\w*|"
    r"получил\w*|получен\w*|отправи(?:л|тс)\w*|отправк\w*|отправлен\w*|"
    r"выслан\w*|исходящ\w*|списа\w*|прош(?:ел|л\w*)|принят\w*|принял\w*|"
    r"напечатан\w*|отпечатан\w*|распечата\w*|бумаг\w*|вышл\w*|очеред\w*|"
    r"скачал\w*|скачан\w*|скачивани\w*|загрузил\w*|загружен\w*|"
    r"сохранил\w*|сохранен\w*|записан\w*|оплачен\w*|"
    r"сработал\w*|статус\w*|результат\w*|заверши\w*|успешн\w*)\b"
)
QUERY = re.compile(
    r"\b(?:ли|значит|знаем|точно|что|уже|доказ\w*|не уверен\w*|верно|подтвер\w*)\b"
)
OTHER = re.compile(
    r"\b(?:како\w*|кто|когда|куда|кому|сколько|зачем|входящ\w*|"
    r"мне (?:пришл\w*|достав\w*)|я получил\w*|пришл\w* (?:мне|нам)|"
    r"процессор\w*|сертификат\w*|тариф\w*|цен[ауы]|весит|на почтовом отделении)\b"
)


def operation(q, previous):
    mail = bool(MAIL.search(q))
    if re.search(r"\b(?:платеж\w*|оплат\w*|списан\w*|списал\w*|платил\w*)\b", q):
        return "payment"
    if re.search(r"\b(?:(?:на|рас|от)?печат\w*|принтер\w*)\b", q):
        return "print"
    if re.search(r"\b(?:заявк\w*|анкет\w*|форм[ауы])\b", q) and (
        SENT.search(q) or "принят" in q or "прием" in q
    ):
        return "form"
    if re.search(r"\b(?:скач\w*|загруз\w* из|загруз\w* с сайта)\b", q):
        return "download"
    if re.search(r"\b(?:выгру[зж]\w*|загру[зж]\w*|зали[вт]\w*|передач\w*)\b", q):
        if re.search(r"\b(?:на сайт\w*|в облак\w*|на сервер\w*)\b", q):
            return "upload"
        if "браузер" in q:
            return "download"
        if previous in {"download", "upload"}:
            return previous
    if re.search(r"\b(?:сохран\w*|записан\w*)\b", q) and (
        DOCUMENT.search(q) or LABEL.search(q)
    ):
        return "save"
    if (
        mail
        or (
            ATTACHMENT.search(q)
            and SENT.search(q)
            and not re.search(r"\b(?:чат\w*|мессенджер\w*)\b", q)
        )
        or (previous in {"mail", "delivery", "read", "attachment"} and FOLLOW.search(q))
    ):
        if READ.search(q) and "прочти" not in q:
            return "read"
        if DELIVER.search(q):
            return "delivery"
        if ATTACHMENT.search(q) and SENT.search(q):
            return "attachment"
        if SENT.search(q) or LABEL.search(q):
            return "mail"
        if previous in {"mail", "read", "delivery", "attachment"}:
            return previous
    if SENT.search(q) and re.search(r"\b(?:сообщени\w*|чат\w*|мессенджер\w*)\b", q):
        return "chat"
    if SENT.search(q) and LABEL.search(q):
        return "send"
    if (
        previous
        and FOLLOW.search(q)
        and len(q.split()) <= 14
        and (CHECK.search(q) or OUTCOME.search(q))
    ):
        return previous
    return None


def answer(text, history=()):
    if not 1 <= len(text) <= 480:
        return None
    q = clean(text)
    if not q or DENY.search(q):
        return None
    plain = clean(QUOTES.sub(" объект ", text))
    if (
        CLOCK_ITEM.search(plain)
        and CLOCK_DONE.search(plain)
        and (re.search(r"\bты\b", plain) or re.search(r"\bли\b", plain))
    ):
        return "Подтверждения настроек часов у меня нет. Проверь время и включение сигнала в приложении «Часы»."
    if (
        re.search(
            r"\bты (?:(?:его|ее|это|их|уже|точно|все таки|случайно) )*(?:отправила|переслала|выслала)(?: ли)?(?: \w+){0,3}$",
            plain,
        )
        and "?" in text
        and not re.search(r"\b(?:бы|как|когда|зачем|почему|кому|что)\b", plain)
    ):
        return (
            "У меня нет подтверждения отправки. Проверь статус сообщения в приложении."
        )
    folder = FOLDER.search(q) and MAIL.search(q) and SENT.search(q)
    if folder and not re.search(r"\b(?:входящ\w*|получил\w*|исходящ\w*)\b", q):
        return EVENTS["attachment" if ATTACHMENT.search(q) else "mail"].check()
    check = CHECK.search(q)
    explain = LABEL.search(q) and EXPLAIN.search(q)
    status = (OUTCOME.search(q) or RESULT.search(q)) and (
        "?" in text or QUERY.search(q)
    )
    if not (check or explain or status):
        return None
    previous = None
    for role, old in history[-8:]:
        if role == "user":
            previous = operation(clean(old), previous) if len(old) <= 480 else None
    key = operation(q, previous)
    if not key:
        return None
    evidence = EVENTS[key]
    if explain and not RESULT.search(q):
        return evidence.explain()
    if OTHER.search(q):
        return None
    carry = previous is not None and FOLLOW.search(q) and key == previous
    if not RESULT.search(q) and not carry:
        return None
    if key == "send" and check:
        return None
    if check:
        if key == "attachment" and not MAIL.search(q):
            return "Для почты открой письмо в «Отправленных» и проверь вложение. В чате сверь статус отправки и имя файла."
        return evidence.check(
            brief=bool(re.search(r"\b(?:кратко|покороче|одной фразой)\b", q))
        )
    if status:
        if "исходящ" in q:
            return evidence.unknown("очередь в «Исходящих»")
        if key in {"payment", "download", "save", "upload", "form", "chat", "print"}:
            return "Пока неизвестно. " + evidence.check()
        if key == "mail" and not previous and not LABEL.search(q):
            return "По одному описанию этого не узнать. " + evidence.check()
        return evidence.unknown()
    return None
