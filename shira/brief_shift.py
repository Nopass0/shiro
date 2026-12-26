"""Interpret supported clauses of the offline office shift.

The application defines a single dependency chain. A request may stop at an
earlier milestone but cannot jump over required input checks. A detector
suggests relevant clauses. Values, scope and denial take precedence over a score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .brief_slots import clean

MILESTONES = (
    (1, "brief"),
    (8, "letter"),
    (9, "attachments"),
    (10, "verify"),
    (20, "recovery"),
    (27, "summary"),
    (28, "book"),
    (37, "report"),
    (44, "draft"),
    (45, "export"),
    (46, "review"),
)
SHIFT_ENDS = frozenset(k for k, _ in MILESTONES)
ASK = {
    "project": "Как точно называется проект?",
    "sender": "Кто указан в поле отправителя?",
    "newest": "Нужен самый новый выпуск?",
    "approved": "Брать только согласованный выпуск?",
    "attachments": "Нужно скачать оба вложения?",
    "recovery": "Если вложение повреждено, можно восстановить копию того же выпуска?",
    "revision": "Брать последнюю редакцию каждого заказа?",
    "status": "Учитывать только принятые заказы?",
    "group": "По чему группировать заказы, по районам или по бригадам?",
    "order": "Поставить большие суммы в начале?",
    "book": "Можно сохранить книгу, чтобы получить итоговые числа?",
    "report": "Оформлять отчёт по образцу смены?",
    "draft": "Нужен именно локальный черновик без отправки?",
    "attach": "Вложить в черновик книгу и отчёт?",
    "scope": "Уточни, на каком действии остановиться.",
    "unknown": "Какое действие нужно выполнить в выбранном окне?",
}
# Sentence breaks, with separate scope for negative instructions. Extensions
# like «.xlsx» are part of a noun and not treated as a new instruction.
SPLIT = re.compile(
    r"(?:\.(?=\s|$)|[;!?\n…])+|"
    r"(?:,|\sи)\s*(?=(?:(?:а|но|и)\s+)?(?:не\s|без\s|ни\s|ничего\b|никак\w*|"
    r"останов\w*|законч\w*|затем\b|после этого\b|дальше\b|на этом\b|потом\b|в конце\b))",
    re.IGNORECASE,
)
SHIFT = re.compile(
    r"\b(?:поручени|смен[уаые]|задани\w* на смен|реестр|проект|ведомост|"
    r"сводк|сводн|вложен|заказ\w* в (?:послед|финал)|группиров|редакци\w* заказ|"
    r"(?:собер|сдела|запиш|сохран|нужн|подготов)\w* (?:табличн\w* )?книг|чернови|бригад|район|восстанов\w* копи|поврежден)"
)
UNSUPPORTED = re.compile(
    r"\b(?:презентац\w*|видеозвон\w*|позвони\w*|напомни\w*|открой браузер|"
    r"друго\w* окн\w*|друго\w* приложени\w*|встав\w*|запомни\w*|играй\w*|"
    r"создай папк\w*|сделай скрин\w*|напечата\w*|pdf|docx|комментар\w*|"
    r"переимену\w*|копируй в буфер|подпиш\w*|в буфер|в чат\w*|придумай|"
    r"отредактиру\w*|адресат\w* (?:вместо|измени|замени)|веб-сайт\w*|"
    r"установи таймер|нажм\w*|кликн\w*|перейди по ссылке|картинк\w*|календар\w*|"
    r"получател\w*|в копию|на адрес|черновик\w* для (?!(?:ручн\w* )?(?:сверк|проверк|меня))\w+|"
    r"измен\w* тем\w*|добавь в архив|сожми|тему письма|протокол\w*|"
    r"за (?:вчера|сегодня|позавчера)|за \d+ (?:мая|[а-я]+[ая])|отмененны\w*|"
    r"не трогай (?:почту|письмо|реестр)|нов\w* столб\w*)\b"
)
MAIL = r"реестр|письм|выпуск|ведомост|сообщени|рассылк|входящ|почт"
LATEST = r"последн|наиболее (?:позд|свеж|нов)|сам\w* (?:нов|позд|свеж)|крайн|новейш|свежайш|позднейш|актуальн"
APPROVED = (
    r"согласован(?:[аоы]|н[а-я]+)?\b|одобрен|утвержден|прош\w* согласова|согласовали"
)
FILES = (
    r"файл|приложен|прикреплен|вложен|таблиц|документ|исходник|поправк|поставк|загрузк"
)
PAIR = r"об[ае]\b|обоих|обеих|обоими|обеими|дв[ае]\b|двух|двумя|пару|пара|2\b|все влож|поставк\w* и поправк"
SAVE = r"сохран|скача|получи|выгруз|перенес|забер|загру|загруз|в загрузк|полож|снима|достань|возьми|на диск|запиш"
CHECK = r"провер|проверь|проверя|целостн|свер|убедись|выяв|исправн|ошибк|читают"
BACKUP = r"восстан|восста|резерв|хранилищ|архив|копи|запасн"
FIX = r"восстан|замен|меняй|верн|возьм|бери|найд|подним|использу|достан|воспольз|подтян|забер|понадоб|пригод|нужн"
REVS = r"редакци|верси|дублик|дубл|повтор|вариант|обновл|правк"
RECENT = LATEST + r"|обновлен|финальн|итогов|максимальн|высш|поздн|свеж\w*"
SUM = r"сумм|итог|стоимост|рубл"
DESC = (
    r"убыв|нисход|(?:больш|максим)\w* (?:сумм\w* )?(?:к|до) (?:меньш|миним|мал)|высок\w* к низк|крупн\w* к мелк|"
    r"максим\w* к миним|больш\w* к мал|больш\w* сумм\w* (?:сверху|вперед|выше)|"
    r"сумм\w* вниз|↓"
)
ORDER_CONTEXT = r"вначале|сначала|наверх|сверху|верхн|вперед|выше|перв|начал|начни|начин|сперва|прежде"
MAXIMUM = r"больш|крупн|максимальн|наибольш|высок"
BOOK = r"книг|xlsx|эксель|excel"
REPORT = r"отчет|html|оформ\w* документ"
DRAFT = r"черновик|чернов\w* ответ|чернов\w* письм"
ATTACH = r"прикрепи|приложи|вложи|добав\w* (?:к|в) (?:черновик|ответ|письм)|прицепи|присоедини"
EXPORT = r"выгру|скача|экспорт|копи\w* черновик|eml"
REVIEW = r"прове\w*|свер\w*|заверш\w*|законч\w*|до конца|полностью|целиком"
END = r"останов|стоп|на этом|без продолж|дальше не|дальше нич|больше нич|больше не|закончи на|хватит|только до|лишь до"


def has(s, pattern):
    return re.search(r"\b(?:" + pattern + ")", s) is not None


def denied(s, pattern):
    """Look at the nearest modifier and avoid negating a neighbouring clause."""
    for m in re.finditer(r"\b(?:" + pattern + r")\w*", s):
        lead = s[max(0, m.start() - 50) : m.start()]
        tail = s[m.end() : m.end() + 32]
        if re.search(r"\bне \w+ ли\s*$", lead):
            continue
        if re.search(
            r"\b(?:без|ни|нет|никак\w*|исключ(?:и|ите|ить|ив|аем|ать)|запрещ\w*|не(?! только))"
            r"(?:\s+\w+){0,3}\s*$",
            lead,
        ) or re.match(
            r"\s+(?:(?:пока|его|ее|их|больше|уже) )?(?:не (?:надо|нуж|бери|использу|сохраня|проверя|восстанавл|открыва|дела|созда|готов|скачив|записыв|выгружа|переход|оформля)|исключи)",
            tail,
        ):
            return True
    return False


def unsupported(s):
    if UNSUPPORTED.search(s):
        return True
    alternatives = (
        (
            r"по возрастанию|по алфавиту|от меньш\w* к больш|минимальн\w* сумм\w* (?:в начале|сначала|сверху)|"
            r"сначала (?:мал|дешев)|мал\w* сумм\w* (?:вперед|сверху)|алфавитн\w* поряд"
        ),
        (
            r"(?:сам\w* )?(?:стар\w*|ранн\w*|перв\w*) (?:согласован\w* )?(?:реестр|письм|выпуск|верси|редакци)|"
            r"(?:реестр|выпуск)\w* (?:сам\w* )?(?:стар|ранн)|"
            r"все (?:редакци|версии|заказы|статус)|всех статус|исходн\w* (?:редакци|версии)|"
            r"без учет\w* статус|на проверке|отозванн|отмененн\w* заказ|непринят|несогласован"
        ),
        (
            r"(?:только |лишь )?(?:один|первый|одн[оу]|единственн\w*|второ\w*|три) (?:из |прикрепленн\w* )?(?:файл|вложен|приложен|двух|таблиц)|"
            r"(?:только|лишь|исключительно) (?:поправк|поставк|исходник|перв\w* из двух|второ\w* из двух|второе\b|первое\b)|друг\w* (?:дат|выпуск|реестр)|"
            r"произвольн\w* копи|копи\w* другого выпуск|только что угодно"
        ),
        (
            r"(?:выпуск|реестр|копи|письмо)\w* (?:от |за )?(?:вчера|сегодня|позавчера|\d+\b)|"
            r"вчерашн\w* (?:реестр|выпуск)|втор\w* реестр"
        ),
    )
    av = re.sub(
        r"\b(?:убер\w*|отсей|исключи|отброс\w*) (?:все )?(?:стар\w* (?:версии|редакции)|непринят\w*)",
        " ",
        s,
    )
    return any(has(av, p) and not denied(av, p) for p in alternatives)


@dataclass
class Scope:
    ends: set = field(default_factory=set)
    forbidden: set = field(default_factory=set)
    found: dict = field(default_factory=dict)
    conflicts: set = field(default_factory=set)
    requested_numbers: bool = False
    attachment_only: bool = False
    stop: bool = False
    unsupported: bool = False

    def mark(self, tag, score, end=0):
        self.found[tag] = max(score, self.found.get(tag, 0.0))
        if end:
            self.ends.add(end)

    def read(self, reader, scrubbed):
        parts = [clean(x) for x in SPLIT.split(scrubbed) if clean(x)]
        if len(parts) > 72:
            self.unsupported = True
            return
        for line in parts:
            self.clause(reader, line)

    def clause(self, reader, s):
        if unsupported(s):
            self.unsupported = True
            return
        # A first-person undertaking names work reserved for the user.
        if has(s, r"займусь|сделаю|восстановлю|скачаю|сохраню|оформлю|буду сам"):
            for level, pattern in (
                (9, r"скача|загруз|вложен"),
                (10, r"провер|свер"),
                (20, BACKUP),
                (28, BOOK),
                (37, REPORT),
                (44, DRAFT + r"|ответ"),
            ):
                if has(s, pattern):
                    self.forbidden.add(level)
            return
        scores = reader.scores(s)
        windows = None

        def tagged(tag, cue, end=0, *, floor=0.09):
            nonlocal windows
            if not cue:
                return False
            # An object at the end of a subordinate clause can overwhelm an
            # earlier verb. Rescore short spans only when full-clause support
            # is weak and a literal anchor for this choice is already present.
            score = scores[tag]
            if score < floor and len(s.split()) > 5:
                if windows is None:
                    tokens = s.split()
                    windows = [
                        reader.scores(" ".join(tokens[i : i + 5]))
                        for i in range(0, len(tokens) - 2, 3)
                    ]
                score = max([score] + [w[tag] for w in windows])
            if score >= floor:
                self.mark(tag, score, end)
                return True
            return False

        # Identify the letter and its issue independently of the order versions.
        if has(s, r"поручени|задани|карточк") and not denied(s, r"поручени|задани"):
            tagged(
                "brief",
                has(
                    s,
                    r"откро|раскро|прочит|прочт|покаж|хочу|да[йт]|вывед|посмотр|услови|смен",
                ),
                1,
            )
        mail = has(s, MAIL)
        register = has(s, r"реестр|ведомост|выпуск")
        if denied(s, r"реестр|открыва\w* письм|откро\w* письм|открыва\w* реестр"):
            self.forbidden.add(8)
        if (
            mail
            and (register or has(s, APPROVED) or has(s, LATEST))
            and tagged("mail", True, 8)
        ):
            if has(s, LATEST) and (not has(s, REVS) or register):
                self.mark("newest", scores["newest"])
            if has(s, APPROVED):
                self.mark("approved", scores["approved"])
        if has(s, APPROVED) and not has(s, r"заказ|редакци|правк"):
            tagged("approved", True, 8)
        if has(s, LATEST) and not has(s, r"заказ|" + REVS):
            tagged("newest", mail or has(s, APPROVED) or self.ends == {8}, 8)
        if denied(s, APPROVED) or has(
            s, r"согласован\w* (?:\w+ ){0,2}(?:исключи|пропусти|не бери)"
        ):
            self.conflicts.add("approved")
        if denied(
            s, r"новейш\w* реестр|последн\w* (?:согласован\w* )?(?:реестр|письм|выпуск)"
        ):
            self.conflicts.add("newest")

        # The inbound pair and the two outgoing attachments have different sources.
        attach = has(s, ATTACH) or (
            has(s, DRAFT) and has(s, r"оба|обе|двум|два|результат|книг|файл|вложен")
        )
        outbound = attach or has(s, DRAFT + r"|ответ|результат|итогов\w* файл")
        if denied(s, r"проверя\w*|проверк\w*|сверя\w*|сверк\w*|сверь"):
            self.forbidden.add(
                46 if outbound or has(s, r"итог|конеч|финал|смен") else 10
            )
        if denied(s, BACKUP) and not has(s, DRAFT):
            self.forbidden.add(20)
        if denied(s, r"скачив\w*|скача\w*|выгру\w*|загру\w*|вложен|получа\w* файл"):
            self.forbidden.add(45 if has(s, DRAFT + "|eml") or 44 in self.ends else 9)
        if denied(s, r"сохраня\w*|записыв\w*|сохрани\w*") and not has(
            s, BOOK + "|" + DRAFT + "|" + REPORT
        ):
            self.forbidden.add(28 if has(s, r"дальше|итог|свод") else 9)
        if not outbound:
            files = has(s, FILES)
            pair = has(s, PAIR) and not denied(s, PAIR)
            if pair and (files or has(s, SAVE) or has(s, CHECK)):
                self.mark("pair", scores["pair"])
            material = files or pair or "pair" in self.found
            backup_only = has(s, r"резерв|копи") and not has(
                s, r"вложен|скача|забер|выгруз|сохран"
            )
            if material and not backup_only and not has(s, BOOK + "|" + REPORT):
                tagged("download", has(s, SAVE) and not denied(s, SAVE), 9)
            if (files or pair or 9 in self.ends) and not has(
                s, r"сам[аи]? провер|проверю|проверим сами|итог смен|итогов\w* провер"
            ):
                tagged("verify", has(s, CHECK) and not denied(s, CHECK), 10)
            if has(s, BACKUP) and has(s, FIX) and not denied(s, BACKUP):
                tagged("recover", True, 20)
        if has(
            s,
            r"не (?:восстанавл|восстан|заменя)|без (?:хранилищ|копи|резерв)|не трогай (?:резерв|копи|хранилищ)",
        ):
            self.forbidden.add(20)

        # Numeric criteria must be present in the request. No defaults are inferred
        # from the requested output file, order of the controls, or a known roster.
        removed_old = has(s, r"убер|отсей|отброс|исключ|пропуст") and has(
            s, r"устарев|неактуальн|стар\w* (?:верс|редакц)"
        )
        if has(s, REVS) and ((has(s, RECENT) and not denied(s, RECENT)) or removed_old):
            tagged("revision", True, floor=0.035)
        if has(s, r"принят") and not denied(s, r"принят"):
            tagged("accepted", True, floor=0.025)
        if denied(s, r"принят|последн\w* (?:редакци|верси)") and not has(
            s, r"кроме принят"
        ):
            self.conflicts.add("status" if has(s, r"принят") else "revision")
        if has(
            s, r"кроме принят|(?:убер\w*|отсей|отброс\w*|исключи) (?:все )?непринят"
        ):
            tagged("accepted", True)
        if has(s, SUM) and (has(s, DESC) or has(s, ORDER_CONTEXT) and has(s, MAXIMUM)):
            tagged("descending", not denied(s, DESC), floor=0.035)
        if denied(s, r"расчет|таблиц|сводк|счита\w*|рассчитыва\w*"):
            self.forbidden.add(27)
        if not outbound and not has(s, r"заголов|названи|оформ"):
            tagged(
                "summary",
                has(s, r"свод|агрегиро|подсч|итог|рассчит|посчита|расчет|сведи|подбей")
                and not denied(s, r"сводк|расчет|счита"),
                27,
                floor=0.20,
            )
        if has(s, r"назови|скажи|озвучь|сообщи|покажи") and has(
            s, r"цифр|лидер|общ\w* сумм|сумм\w* в рубл"
        ):
            self.requested_numbers = True

        if denied(s, BOOK):
            self.forbidden.add(28)
        if denied(s, REPORT + "|оформля"):
            self.forbidden.add(37)
        if denied(s, DRAFT + "|ответ|отвеча|готовь ответ") and not has(
            s, r"не отправ|не пересыл|не посыл|не отсыл|без отправк"
        ):
            self.forbidden.add(44)
        if not attach:
            tagged("book", has(s, BOOK) and not denied(s, BOOK), 28)
            tagged(
                "report",
                has(s, REPORT + r"|заголов|жирн|полужирн|лидер")
                and not denied(s, REPORT),
                37,
            )
        if not denied(s, DRAFT + "|ответ"):
            tagged("draft", has(s, DRAFT), 44)
        if attach:
            both = (
                has(s, BOOK + "|таблиц")
                and has(s, REPORT)
                or has(s, r"об[ае]|дв[аеу]|пару")
                and (
                    has(s, r"результат|готов|итогов|вложен|файл|документ")
                    or {"book", "report"} <= self.found.keys()
                )
            )
            if both and not denied(s, ATTACH):
                self.mark("attach", max(scores["attach"], scores["draft"]))
                self.ends.add(44)
            elif has(s, r"только|всего|исключитель|одн|один"):
                self.attachment_only = True
        if has(s, EXPORT) and has(s, DRAFT + r"|eml") and not denied(s, EXPORT):
            tagged("export", True, 45)
        if has(
            s,
            r"ничего не отправ|без отправ|не отправ|не пересыл|не посыл|не отсыл|не высыла|не надо отправ|отправк\w* не|не отправл",
        ):
            self.mark("local", scores["local"])
        if has(s, REVIEW) and has(
            s,
            r"итог\w* (?:смен|работ|задани|всей)|всю смен|всей смен|смен\w* целик|результат|полностью|финальн\w* провер|готов\w* материал|в конце",
        ):
            tagged("review", not denied(s, REVIEW), 46)
        if has(s, END):
            self.stop = True

    def resolve(self, fields):
        """Return tentative cut, missing requirements, conflicts and typed values."""
        have = self.found
        ends = self.ends
        values = fields.reliable()
        missing = []
        conflicts = self.conflicts | fields.conflicts
        params = {"send": False}
        end = max(ends, default=0)
        if not end and ("project" in values or "sender" in values):
            missing.append("scope")
        # An unqualified request for the complete local package includes the
        # sandbox's artifact check. An express stop or ban takes priority.
        if (
            end == 44
            and not self.stop
            and "local" in have
            and "report" in have
            and "book" in have
            and "attach" in have
            and not self.forbidden.intersection({45, 46})
        ):
            end = 46
        if end >= 8:
            for k in ("project", "sender"):
                if k not in values:
                    missing.append(k)
            for k in ("newest", "approved"):
                if k not in have:
                    missing.append(k)
            if "approved" in have:
                params["mail_status"] = "Согласовано"
            if "newest" in have:
                params["newest"] = True
            if "mail" not in have and have.get("approved", 0) < 0.25:
                missing.append("scope")
        if end >= 9:
            if "pair" not in have or "download" not in have and "verify" not in have:
                missing.append("attachments")
            else:
                params["attachments"] = "both"
        if end >= 20:
            if "recover" in have:
                params["recovery"] = "same_issue_if_damaged"
            else:
                missing.append("recovery")
        if end >= 27:
            for k, tag, value in (
                ("revision", "revision", "latest"),
                ("status", "accepted", "Принято"),
                ("order", "descending", "sum_desc"),
            ):
                if tag in have:
                    params[k] = value
                else:
                    missing.append(k)
            if "group" not in values:
                missing.append("group")
            else:
                params["group"] = values["group"]
        if (end >= 37 or self.requested_numbers) and "book" not in have:
            missing.append("book")
        if end >= 37:
            if "report" not in have:
                missing.append("report")
            if "project" in values:
                values["heading"] = f"Сводка по проекту «{values['project']}»"
        if end >= 44:
            if "draft" not in have:
                missing.append("draft")
            if "attach" not in have:
                missing.append("attach")
            if self.attachment_only:
                conflicts.add("attach")
            if "draft" in have:
                params["delivery"] = "local_draft"
        if any(level <= end for level in self.forbidden):
            conflicts.add("scope")
        missing = [k for k in dict.fromkeys(missing) if k not in conflicts]
        return end, values, params, missing, sorted(conflicts)
