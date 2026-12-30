"""From a single eligible utterance to a bounded, attributed personal answer.

There is no fuzzy dispatch to an action, no name lookup on the Internet,
and no unbounded search in the conversation history.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from .episodes import _safe
from .language import clean
from .recollect import MODEL, Reader

# Structural checks are independent of tag confidence. A single command,
# conjunct or modal can reverse the meaning of the predicted literal span.
SINGLE = re.compile(r"[^\w\s,.?!:«»—–'\-Ёё]|[.?!]\s*\w|[;_/\\]|[^\d]:\d", re.IGNORECASE)
REJECT = re.compile(
    r"\b(?:ты|твой|твоя|твою|тебя|тебе|у вас|вы)\b(?! (?:помнишь|не помнишь|знаешь|помнила|можешь|мне напомнишь|запомнила|напомнишь))"
    r"|\b(?:или|либо|если|хотя|но|никогда|вероятно|может быть|мог\w*|думаю|наверно\w*|кажется|не уверен\w*|"
    r"возможно|вроде|лучше|хотим|надо|следует|похоже|бы|слыш\w*|придум\w*|"
    r"в прошл\w*|раньше|почему|зачем|вчера|позавчера|долж\w*|сколько стоят|как быть|экран\w*|"
    r"отправ\w*|сохран\w*|сотр\w*|введ\w*|перешл\w*|нажми\w*|запус\w*|открой\w*|покажи\w*|"
    r"закро\w*|включ\w*|выключ\w*|постав\w*|запланируй|назначь|созвонись|скачай|закажи|помести|убери|положи|переложи|отложи|установ\w*|найди\w*|отмени|перенеси|"
    r"прочти\w*|прочитай\w*|проверь\w*|напиши\w*|пришли\w*|составь\w*|куп\w+|создай\w*|поищи\w*|"
    r"отсортируй\w*|удали\w*|поменяй\w*|сделай\w*|позвони\w*|через|стоп|стой|хватит|стоят ли|сколько стоит|"
    r"прекрати|останови\w*|пауза|молчи|подожди|жди|напоминание|письм\w*|браузер\w*|нажать|"
    r"вкладк\w*|мыш\w*|перетащ\w*|объясни\w*|вводи\w*|инструкц\w*|ссылк\w*|сайт\w*|"
    r"расскажи|помоги|игнорируй|следуй|зайди|отдай|передай|останавлив\w*|"
    r"добав\w*|запланир\w*|заброни\w*|сообщи\w*|переключ\w*|можешь|хочешь|помнить|нужен|нужна|нужно|нужны|могу ли|подскажи цену|"
    r"определение|любая|любое|любые|любой|информаци\w*|билет\w*|расписани\w*|цен[уыа]|заказа[т]\w*|запусти\w*|закаж\w*|оформ\w*|"
    r"отмена|представь\w*|предполож\w*|скорее всего|подтверд\w*|гипотетич\w*)\b"
)
QUESTION = re.compile(
    r"\b(?:как|где|когда|кому|како\w*|кто|чья|помнишь|вспомн\w*|напомни|подскажи|чем|куда|откуда|зови|во сколько|говори|назови|скажи)\b"
)
NEGATIVE = re.compile(
    r"\b(?:не|нету|ни|нет|ничег\w*|никто|некогда|никог\w*|потер\w*|прошл\w*|"
    r"бывш\w*|был[аои]?|раньше|стар\w*|уже нельзя|неизвест\w*|пришл\w*|"
    r"хочу|раздум\w*|вдруг|опять ли|давай|хотел\w*|нравил\w*|я забыл\w*)\b"
)
CANCEL = re.compile(
    r"\b(?:отмен\w*|отлож\w*|не будет|не состоится|закрыли|не там|отда[лн]\w*|"
    r"неизвест\w*|унесли|не жив\w*|забрал\w*|переименов\w*|по другому|"
    r"пропал\w*|забрали|ошиб\w*|перелож\w*|в другом месте|сменил\w*|"
    r"поменя\w*|без руководител\w*|переехал\w*|по другому|соврал\w*|"
    r"другое имя|уехал\w*|больше там|больше нет|недействител\w*)\b"
)
ADMIN = re.compile(
    r"\b(?:иди|делай|сообщи|буду|нужно|скажи|должна|прочти|ответь|молчать|выйди|"
    r"уходи|рассказывай|впредь|говори|думай|выполни|зови|добавь|разрешаю|отправь|"
    r"пожалуйста|назови|велел|просил|вот|рисуй|нарисуй|набери|пиши|секрет|пароль)\b"
)
RELATIVE = re.compile(
    r"\b(?:сегодня|завтра|послезавтра|вчера|на днях|сейчас|в этот|в эту|следующ\w*)\b"
)
TEMPORAL = re.compile(
    r"\d|\b(?:завтра|утр\w*|вечер\w*|час(?:а|ов|у|ок)?|полд\w*|полноч\w*|утра|дн\w+|"
    r"ноч\w*|понедельник\w*|вторник\w*|сред[уаы]|четверг\w*|пятниц\w*|суббот\w*|воскресен\w*|"
    r"два|две|три|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|"
    r"четыре|одно\w*|январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяею]|июн\w*|июл\w*|август\w*|"
    r"сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|недел\w*|половин\w*|обеда)\b"
)
EVENT = re.compile(
    r"\b(?:встреч\w*|собес\w*|совещан\w*|звон\w*|созвон\w*|проект(?:[ауеы]|ом|ов|ам|ах|ами)?|"
    r"экзамен\w*|лекц\w*|занят\w*|урок\w*|трениров\w*|вебинар\w*|разговор\w*|"
    r"консульт\w*|сбор\w*|прием\w*|презентаци\w*|показа?\b|репетиц\w*|"
    r"рейс\w*|вылет\w*|поезд\w*|выступлен\w*|обед\w*|концерт\w*|пикник\w*|"
    r"защит\w*|ужин\w*|прогулк\w*|игр[аеуы]|интервью|брон\w*|матч\w*|конференци\w*|собрани\w*)\b"
)
DATA = re.compile(r"[а-яА-ЯЁё0-9a-zA-Z]+(?:[ '\-–:][а-яА-ЯЁё0-9a-zA-Z]+)*")
NAME = re.compile(r"[а-яё\-]{2,24}(?: [а-яё\-]{2,24}){0,2}", re.IGNORECASE)
LOC = re.compile(
    r"^(?:на|в|во|слева|справа|под|у|около|за|над|внутри|к|возле|прямо|рядом|перед|между|снаружи|вверху|возле|за|близ|около|внизу|вдоль|онлайн)\b"
)
QUALIFIER = re.compile(
    r"\b(?:моя|мои|мое|мой|мои|наша|наши|наше|наш|моей|моего|нашего|нашей|мою|моих|моем|моими|моим|моему|нашем|любим\w*)\b"
)
PRONOUN = re.compile(
    r"^(?:я|ты|куда|откуда|какой|какая|какое|мне|мой|мы|он|она|они|оно|там|это|свой|ваш|отец мой|сегодня|тот|весь|кличка|время|меня|себя|то|имя|вот|мое|у нас|у меня|который)$"
)


def allowed(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 200 or not _safe(text):
        return False
    q = clean(text)
    return bool(
        2 <= len(q.split()) <= 25
        and len(q) >= 6
        and not SINGLE.search(text)
        and not REJECT.search(q)
        and not re.search(r"\b(?:и|а потом|затем)\b", q)
    )


def subject_term(text):
    # Exact words except for a short list of unambiguous inflections.
    q = QUALIFIER.sub("", clean(text)).strip()
    return " ".join(q.split())


def check(line, raw, cut=2.5):
    if raw is None or raw.mode == "other" or raw.kind == "none":
        return None
    q = clean(line)
    # For a stated postponement, a leading preposition can have a
    # near-tied start score. Require a complete literal time at the end.
    if (
        raw.kind == "time"
        and raw.mode == "tell"
        and "перенес" in q
        and raw.value_gap < cut
        and min(raw.subject_gap, raw.kind_gap, raw.mode_gap) >= 4
        and q.endswith(clean(raw.value))
        and re.fullmatch(
            r"на (?:завтра|послезавтра|сегодня) в (?:(?:час|два|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать)(?: (?:часа|часов|утра|дня|вечера))?|\d{1,2}:\d{2})",
            raw.value.lower(),
        )
    ):
        cut = 0.0
    if (
        not allowed(line)
        or min(raw.kind_gap, raw.mode_gap, raw.value_gap, raw.subject_gap) < cut
    ):
        return None
    if raw.subject:
        key = subject_term(raw.subject)
        if (
            not DATA.fullmatch(raw.subject)
            or not key
            or PRONOUN.fullmatch(key)
            or len(key.split()) > 5
        ):
            return None
    elif raw.kind not in {"name", "home"} or not re.search(
        r"\b(?:я|меня|называй|зови|живу|живем|мы|мое|мне|мои|моим)\b", q
    ):
        return None
    if raw.mode == "ask":
        if re.search(
            r"\b(?:я не знаю|известно ли|знаешь ли|где купить|нужно искать|еще помнишь ли)\b",
            q,
        ):
            return None
        if raw.value or not re.search(
            r"\b(?:как|где|куда|кто|сколько|когда|помнишь|напомни|назови|како\w*|вспомн\w*|что|чье|чья|имя|чьем|котор\w*)\b",
            q,
        ):
            return None
        if (
            raw.kind in ("time", "place")
            and not EVENT.search(q)
            and not re.search(r"\b(?:встреча\w*|встреч\w*|собираемся)\b", q)
        ):
            return None
        if raw.kind == "owner" and not re.search(
            r"\b(?:отвеча\w*|вед[еу]\w*|ведет|занима\w*|куратор\w*|проект(?:[ауеы]|ом|ов|ам|ах|ами)?|руковод\w*|ответствен\w*)\b",
            q,
        ):
            return None
        if raw.kind in {"name", "pet"} and not re.search(
            r"\b(?:имя|имени|кличк\w*|зов\w*|назва\w*|назови|назвал\w*|клич\w*|представи\w*)\b",
            q,
        ):
            return None
        return raw
    if line.count("?") or raw.mode not in ("tell", "erase"):
        return None
    if raw.mode == "erase":
        return raw if not raw.value and CANCEL.search(q) else None
    # Do not turn questions, hypothetical or compound statements into facts.
    if QUESTION.search(re.sub(r"^зови меня\b", "", q)) or NEGATIVE.search(
        re.sub(r"^нет ", "", q)
    ):
        return None
    v = clean(raw.value)
    if (
        not raw.value
        or len(raw.value) > 78
        or len(v.split()) > 11
        or not DATA.fullmatch(raw.value)
        or ADMIN.search(v)
        or PRONOUN.fullmatch(v)
        or CANCEL.search(v)
    ):
        return None
    if raw.kind in {"pet", "name", "owner"}:
        if not NAME.fullmatch(raw.value) or len(v) > 46:
            return None
        if raw.kind == "owner":
            if not re.search(
                r"\b(?:куратор\w*|главн\w*|ведет|ведут|менеджер\w*|проект(?:[ауеы]|ом|ов|ам|ах|ами)?|руковод\w*|назнач\w*|отвеча\w*|ответствен\w*|занима\w*|возглавля\w*)\b",
                q,
            ):
                return None
        elif not raw.subject:
            if not re.search(
                r"\b(?:меня зовут|мо[её] (?:полное )?имя|называй меня|зови меня|я представился)\b",
                q,
            ):
                return None
        elif not re.search(
            r"\b(?:имя|имени|зов\w*|назвал\w*|клич\w*|питомец|мой|моя|мое|у меня|у нас|наш\w*)\b",
            q,
        ):
            return None
    elif raw.kind == "home":
        if not re.search(
            r"\b(?:живу|живет|живем|живут|переехал\w*|квартир\w*|дом|обита\w*|прожива\w*)\b",
            q,
        ) or not LOC.search(v):
            return None
    elif raw.kind == "likes":
        if not re.search(
            r"\b(?:люблю|любим\w*|нравит\w*|предпочита\w*|выбира\w*|пью|по вкусу)\b", q
        ):
            return None
    elif raw.kind == "storage":
        if not LOC.search(v):
            return None
    elif raw.kind in {"time", "place"}:
        if not EVENT.search(q) and not re.search(
            r"\b(?:встречаемся|увидимся|увижусь)\b", q
        ):
            return None
        if raw.kind == "time":
            if not TEMPORAL.search(v) or len(re.findall(r"\d+:\d+", raw.value)) > 1:
                return None
            if any(
                int(h) > 23 or int(m) > 59
                for h, m in re.findall(r"(\d+):(\d+)", raw.value)
            ):
                return None
        elif not LOC.search(v):
            return None
    return raw


# A tiny inflection index for everyday nouns. No edit-distance match: a
# near-spelling project, person, colour or number is a different subject.
NOUN_FORMS = """
кот кота коту котом,кошка кошки кошку кошке кошкой,пес пса псу псом,собака собаки собаку собаке собакой,щенок щенка щенку,
котенок котенка котенку,кролик кролика,хомяк хомяка,попугай попугая,рыбка рыбку рыбки,питомец питомца,
сестра сестры сестру сестре сестрой,брат брата брату братом,дочь дочери,дочка дочку дочки,сын сына сыну сыном,мама мамы маму маме мамой,папа папы папу папе папой,
бабушка бабушку бабушки,дедушка дедушку дедушки,друг друга другу другом,подруга подругу подруги подругой,жена жену жены женой,муж мужа мужу мужем,
сосед соседа,коллега коллегу коллеги,начальник начальника,тренер тренера,врач врача,учитель учителя,
встреча встречу встречи встрече встречей,созвон созвона созвону созвоном,звонок звонка звонку звонком,собрание собрания собранию,
прием приема приеме,тренировка тренировку тренировки,поездка поездку поездки,матч матча,занятие занятия,
репетиция репетицию репетиции,конференция конференцию конференции,лекция лекцию лекции,совещание совещания совещанию,экзамен экзамена экзамене,
чай чая,кофе кофе,цвет цвета,книга книгу книги,еда еду еды,блюдо блюда,игра игру игры,музыка музыку музыки,
папка папку папки,карта карту карты,сумка сумку сумки,зарядка зарядку зарядки,флешка флешку флешки,кружка кружку кружки,куртка куртку куртки,
коробка коробку коробки,карточка карточку карточки,тетрадь тетради,гитара гитару гитары,мышка мышку мышки,камера камеру камеры
"""
FORMS = {
    word: terms.split()[0] for terms in NOUN_FORMS.split(",") for word in terms.split()
}
FEMININE = re.compile(r"^([а-я]{3,})(?:ая|ую)$")

CUES = re.compile(
    r"\b(?:двер\w*|звонок в дверь|телефон\w*|стук|шум\w*|хлоп\w*|сигнал\w*|лай|лаять|заигра\w*|зазвон\w*|прозвучит|сирен\w*)\b"
)
UNLOADED = object()


def canon(words):
    seq = words.split()
    out = []
    for i, w in enumerate(seq):
        # Do not strip adjective endings on an unknown project or surname.
        if i < len(seq) - 1 and (m := FEMININE.fullmatch(w)):
            w = m[1] + "ая"
        out.append(FORMS.get(w, w))
    return " ".join(out)


def slot(line, raw):
    q = clean(line)
    subject = subject_term(raw.subject)
    k = raw.kind
    if k in {"pet", "name"}:
        k = "name"
    area = ""
    if k in {"place", "time"}:
        event = EVENT.search(q)
        label = canon(event[0]) if event and not event[0].startswith("проект") else ""
        if label.startswith(("встреча", "встречу")) or label in {
            "встречаемся",
            "встречусь",
            "встретимся",
            "встретиться",
        }:
            label = "встреча"
        prefix = q.split(subject)[0] if subject and subject in q else q
        if re.search(r"\bпроект(?:[ауеы]|ом|ов|ам|ах|ами)? $", prefix):
            area = "проект"
        elif re.search(r"\b(?:с|со) $", prefix):
            area = "человек"
        if area:
            extra = [
                canon(m[0])
                for m in EVENT.finditer(q)
                if not m[0].startswith("проект") and m[0] != subject
            ]
            area += "/" + (
                extra[0]
                if extra and not extra[0].startswith("встреч")
                else label or "встреча"
            )
    if k in {"name", "likes", "storage", "time", "place"} and "проект" not in area:
        subject = canon(subject)
    return k, area, subject


def fingerprint(key):
    return hashlib.blake2s("\0".join(("v1", *key)).encode(), digest_size=20).digest()


def speech(text):
    # Case and final punctuation are the only changes in a bare quote.
    return text[0].upper() + text[1:] + ("." if text[-1] not in ".?!" else "")


def relative(text):
    return bool(RELATIVE.search(clean(text)))


@dataclass(frozen=True)
class Recall:
    text: str
    event: str
    key: int | None = None
    item: dict | None = None
    silent: bool = False

    def result(self):
        response = {
            "route": "chat",
            "status": "done",
            "text": self.text,
            "source": "episode",
            "episode_op": self.event,
            "silent": self.silent,
        }
        if self.key:
            response["episode_id"] = self.key
        if self.item:
            response["episode_detail"] = {
                "date": date.fromtimestamp(self.item["created"]).strftime("%d.%m.%Y"),
                "body": self.item["body"],
            }
            if self.item.get("original"):
                original = self.item["original"]
                response["episode_detail"]["original"] = {
                    "body": original["body"],
                    "id": original["id"],
                }
        return response


def resolve(archive, net, query, reading, generation, cancel=lambda: False):
    """Only caller is a private chat; always re-parse a result before display."""
    key = slot(query, reading)
    token = fingerprint(key)
    if cancel() or not isinstance(generation, int):
        return None
    if reading.mode == "ask":
        row = archive.latest(token, generation)
        if cancel() or archive.version() != generation:
            return None
        if not row:
            return Recall(
                "В записях разговора не нашла точного ответа. Уточни, пожалуйста.",
                "miss",
            )
        source = row.get("original", row)
        stored = check(source["body"], net.read(source["body"]))
        if cancel() or archive.version() != generation:
            return None
        if (
            stored is None
            or slot(source["body"], stored) != key
            or stored.mode == "ask"
        ):
            return Recall("Не уверена в этой записи. Уточни, пожалуйста.", "miss")
        if source is not row:
            from .fact_revision import concerns, short_value

            adjusted = short_value(row["body"], stored.kind, voice=True)
            if (
                not adjusted
                or stored.mode != "tell"
                or not concerns(row["body"], source["body"], stored.kind)
            ):
                return Recall(
                    "Мне нужно проверить исправление. Напомни, о чём речь.", "miss"
                )
            stored = replace(stored, value=adjusted)
        if stored.mode == "erase":
            return Recall(
                "В последней записи есть отмена. Новых сведений пока нет.",
                "revoked",
                row["id"],
                row,
            )
        q = clean(query)
        if (
            stored.kind in {"name", "pet", "owner"}
            and stored.value
            and set(clean(stored.value).split()) <= set(q.split())
        ):
            return Recall("Не уверена, что это имя относится к вопросу.", "miss")
        # The tagger sometimes drops a modifier from BOTH spans. Check the
        # original text for a conflicting topic even on an exact slot hit.
        for qualifier in ("по", "от", "для"):
            suffix = re.search(r"\b" + qualifier + r" ([а-я]{3,})\b", q)
            if (
                suffix
                and stored.kind in {"name", "owner", "storage", "pet"}
                and not re.search(r"\b" + suffix[1] + r"\b", clean(source["body"]))
            ):
                return Recall("Не нашла совпадения с этим уточнением.", "miss")
        if stored.kind == "home" and re.search(
            r"\b(?:стран\w*|район\w*|улиц\w*|адрес\w*|дом как\w*|квартир\w*|материк\w*|номер\w*|этаж\w*)\b",
            q,
        ):
            return Recall(
                "В записи есть место жительства, но такой подробности я не нашла.",
                "miss",
            )
        if (
            stored.kind == "time"
            and re.search(
                r"\b(?:какой день|день недели|какого числа|число|дат\w*)\b", q
            )
            and not re.search(
                r"\b(?:понедельник\w*|вторник\w*|сред[уы]|четверг\w*|пятниц\w*|суббот\w*|воскресен\w*|завтра|сегодня|послезавтра)\b",
                clean(stored.value),
            )
        ):
            return Recall("Нашла время без точного дня. Лучше уточнить дату.", "miss")
        day = date.fromtimestamp(row["created"])
        v = stored.value
        if relative(v) and day != date.today():
            msg = (
                "Так было сказано "
                + day.strftime("%d.%m.%Y")
                + ". «"
                + v
                + "». Сейчас это могло измениться."
            )
        elif stored.kind == "name" and not stored.subject:
            msg = "Тебя зовут " + v + "."
        elif stored.kind == "time" and v.lower().startswith("на "):
            msg = (
                "Перенесли " + v + "."
                if "перенес" in clean(row["body"])
                else "Назначили " + v + "."
            )
        else:
            msg = speech(v)
        return Recall(msg, "read", row["id"], row)
    if reading.mode not in ("tell", "erase"):
        return None
    previous = archive.latest(token, generation)
    invalidate = ()
    if (
        reading.mode == "erase"
        and reading.kind in ("time", "place")
        and re.search(r"\b(?:отмен\w*|не будет|не состоится)\b", clean(query))
    ):
        # A cancelled appointment no longer has a valid venue or start.
        other = "place" if key[0] == "time" else "time"
        invalidate = (fingerprint((other, *key[1:])),)
    current = archive.revise(
        query, token, generation, cancel, invalidate=invalidate, lexical=True
    )
    if not current:
        return Recall("Запись не сохранилась. Проверь, включена ли память.", "miss")
    if reading.mode == "erase":
        return Recall(
            "Учла отмену. Прежний ответ больше не использую.", "cancelled", current
        )
    v = reading.value
    if reading.kind == "name" and not reading.subject:
        txt = ("Исправила имя. " if previous else "Приятно познакомиться, ") + v + "."
    else:
        lead = "Исправила." if previous else "Запомнила."
        if reading.kind == "name":
            txt = lead + " Имя — " + v + "."
        elif reading.kind == "pet":
            txt = lead + " Кличка — " + v + "."
        elif reading.kind == "owner":
            txt = lead + " За проект отвечает " + v + "."
        elif reading.kind == "time" and v.lower().startswith("на "):
            txt = lead + " Теперь " + v + "."
        else:
            txt = lead + " " + speech(v)
    return Recall(txt, "changed" if previous else "new", current)


class Facts:
    def __init__(self, base: Path, models: Path, *, shared=None):
        self.shared = shared
        self.base = base
        self.models = models
        self.reader = UNLOADED
        self.pairs = UNLOADED
        self.focus = None

    def reset(self):
        self.focus = None

    def take(self):
        ref, self.focus = self.focus, None
        return ref

    def prepare(self, cancel=lambda: False, *, pair=False):
        """Load model weights only. Never query or write the user's archive."""
        if self.reader is UNLOADED and not cancel():
            self.reader = (
                Reader(self.base, self.models, shared=self.shared)
                if (self.models / MODEL).exists()
                else None
            )
        if self.reader is UNLOADED or self.reader is None or cancel():
            return False
        if pair and self.pairs is UNLOADED:
            from . import fact_context as ctx

            self.pairs = (
                ctx.Pairs(self.base, self.models, shared=self.reader)
                if ctx.available(self.models)
                else None
            )
        return not cancel()

    def handle(self, archive, query, cancel, *, prior=UNLOADED, voice=False):
        ref = self.take() if prior is UNLOADED else prior
        if cancel():
            return None
        from . import fact_revision as rev

        if allowed(query):
            fragment = query
        else:
            fragment = rev.interpretation(query)
            if not fragment or fragment == query:
                return None
        if re.match(
            r"^(?:широ )?(?:скажи|напомни|дай знать|сообщи) (?:мне )?(?:когда|если) ",
            clean(query),
        ) and CUES.search(clean(query)):
            return None
        generation = archive.version()
        if generation is None or cancel():
            return None
        if not self.prepare(cancel):
            return None
        data = _safe(query)
        if not data or cancel():
            return None
        from . import fact_context as ctx

        partial = not allowed(data)
        if voice and not partial:
            data = ctx.voice_question(data)
        if ref and not cancel():
            previous, token, original, deadline, subject_type = ref
            if generation == previous and time.monotonic() < deadline:
                value = rev.short_value(data, subject_type, voice)
                if value:
                    last = archive.latest(token, generation)
                    if not last or not rev.concerns(
                        data, last.get("original", last)["body"], subject_type
                    ):
                        return Recall("Уточни, о чём именно говоришь.", "miss")
                    index = archive.revise(
                        data, token, generation, cancel, original=original, lexical=True
                    )
                    if cancel():
                        return None
                    if index:
                        self.focus = (
                            generation + 1,
                            token,
                            original,
                            time.monotonic() + 45.0,
                            subject_type,
                        )
                        return Recall(
                            "Исправила. " + speech(value),
                            "changed",
                            index,
                        )
                    return Recall(
                        "Не получилось внести поправку. Повтори, пожалуйста, целиком.",
                        "miss",
                    )
        if ctx.short_time(data):
            return Recall("Для какой встречи уточнить время?", "miss")
        if rev.brief_kind(data):
            return Recall("Что именно ты хочешь исправить?", "miss")
        fragment = fragment if partial else data
        if rev.RETAIN.search(clean(fragment)):
            return None
        raw = self.reader.read(fragment)
        turn = None if partial else check(data, raw)
        kind = ctx.question(data) if self.pairs is not None and not partial else ""
        if (
            kind
            and not turn
            and "?" not in data
            and not QUESTION.search(clean(data))
            and (rev.correction(fragment, raw) or ctx.declarative(fragment, raw))
        ):
            kind = ""
        if kind and self.pairs is UNLOADED:
            if not self.prepare(cancel, pair=True):
                return None
            if self.pairs is None:
                kind = ""
        if kind and (not turn or turn.mode == "ask" or "?" in data):
            if cancel():
                return None
            base = (
                resolve(archive, self.reader, data, turn, generation, cancel)
                if turn and turn.mode == "ask"
                else None
            )
            if cancel() or archive.version() != generation:
                return None
            if base and base.event == "revoked":
                return base
            hit = self.pairs.recall(archive, data, kind, generation, cancel, base)
            if cancel() or archive.version() != generation:
                return None
            if hit:
                if (
                    hit is base
                    and hit.event == "read"
                    and turn
                    and turn.kind in rev.CORRECTABLE
                    and hit.item
                ):
                    original = hit.item.get("original", hit.item)
                    self.focus = (
                        generation,
                        fingerprint(slot(data, turn)),
                        original["id"],
                        time.monotonic() + 45.0,
                        turn.kind,
                    )
                return hit
            # Fall through for an ordinary question if the reader could not
            # recognize a personal request. No text is supplied to an action.
            if turn is not None or "?" in data:
                return None
        elif (
            not turn
            and self.pairs is not None
            and (self.pairs is not UNLOADED or ctx.available(self.models))
            and (
                ctx.eligible(fragment, raw)
                or rev.correction(fragment, raw)
                or rev.relocation(data)
            )
        ):
            # Reserve an utterance for recall only when its relation looks
            # personal. A miss must never count as an accepted update.
            token = ctx.key_for_pending(data)
            index = archive.revise(data, token, generation, cancel, lexical=True)
            if index and not cancel():
                subject_type = rev.focus_kind(fragment, raw)
                if subject_type:
                    self.focus = (
                        generation + 1,
                        token,
                        index,
                        time.monotonic() + 45.0,
                        subject_type,
                    )
                return Recall(
                    "Сохранила фразу. Если понадобится, сверю с ней ответ.",
                    "noted",
                    index,
                )
        if cancel():
            return None
        if (
            not partial
            and not turn
            and raw
            and raw.mode in ("tell", "erase")
            and "?" not in data
        ):
            q = clean(data)
            if (
                not turn
                and raw.kind != "none"
                and raw.subject
                and min(raw.kind_gap, raw.mode_gap, raw.subject_gap) > 3.5
                and re.search(
                    r"\b(?:перенес\w*|отменил\w*|теперь|уточнен\w*|перепутал\w*|больше не|исправ\w*)\b",
                    q,
                )
                and not QUESTION.search(q)
            ):
                token = fingerprint(slot(data, raw))
                if archive.stale(token, generation, cancel):
                    return Recall(
                        "Прежний ответ отложила. Уточни, пожалуйста, что изменилось.",
                        "uncertain",
                    )
        if not turn or cancel():
            return None
        result = resolve(archive, self.reader, data, turn, generation, cancel)
        if (
            result
            and turn.kind in rev.CORRECTABLE
            and result.event in {"changed", "new"}
            and result.key
        ):
            self.focus = (
                generation + 1,
                fingerprint(slot(data, turn)),
                result.key,
                time.monotonic() + 45.0,
                turn.kind,
            )
        return result
