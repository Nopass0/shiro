"""Label, context and visual cues from a short instruction about a visible UI.

All parses are local, bounded and deliberately stateless. Russian and English
aliases describe common UI concepts, never commands for an input device.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .glyphs import _intent
from .language import ALIASES, clean
from .read_target import Word, bits, lcs

QUOTED = re.compile(
    r"""«([^»]+)»|“([^”]+)”|"([^"]+)"|(?<!\w)'([^']+)'(?!\w)|‘([^’]+)’"""
)
POLITE = re.compile(
    r"^(?:(?:shiro|широ|пожалуйста|скажи|подскажи|отметь|укажи|выдели|подсветить|наведи|курсор|где|здесь|мне|нужен|нужно|нужна|нужную|нужное|как|найти|найди|нажми|нажать|щелкни|щелкнуть|выбери|выбрать|подсвети|кликни|открой|перейди|покажи|сюда|на|по|тут|этой|этом|вот|look|for|locate|find|choose|please|click|on|press|select|this|the|tap|where|is)\s+)+"
)
RELATION = re.compile(
    r"\s+(?:next to|adjacent to|beside|to the (?:left|right) of|below|above|under|near|inside|in front of|within|слева от|справа от|около|рядом с|возле|у|напротив|под|над|сверху от|снизу от|на панели|в разделе|в области|справа у|на вкладке|on the|in the|at the|of the|located in|located at)\s+"
)


def _vocab(text):
    return frozenset(text.split())


HOLDER = _vocab(
    "button buttons icons icon glyph symbol text window toolbar panel menu option section page corner screen area box checkbox switch toggle tab field bar label entry dropdown check item link ribbon list control key navigation header app application browser interface sign plus minus"
)
HELPERS = _vocab(
    "the a an is its there your of in near to next above below by from with under that on out at located which this marked labeled labelled named symbol displayed shows featuring any contains showing or along side left right top upper lower bottom corner center"
)
RUSSIAN = _vocab(
    "в на во и из по к у с для под от между над справа слева верхнем верхней правой правом левом левой нижней нижнем углу угла верхний вверху снизу внизу сверху возле рядом область панели экрана месте стороны слева окно окне кнопки кнопку кнопка кнопке кнопочкой кнопочка значок иконку иконка поле строку вкладка вкладку текст заголовок столбца столбец строке пункт меню пункте строчку надпись надписью ярлык раздел элемент ссылку строка галочку флажок переключатель окна списка экране подписана названием пользовательскую"
)
NOISE = (
    _vocab(
        "button icon icons buttons window toolbar panel section page area checkbox switch toggle tab field label item ribbon control navigation header app application browser interface option symbol"
    )
    | HELPERS
    | RUSSIAN
)
ARROWS = _vocab("arrows arrow pointing стрелки стрелку стрелка")

DESCRIPTORS = _vocab(
    "file folder directory menu text item labeled label named файл файлом файла файле папку папка каталог папке элементом пункте слово текстом текст файла надпись надписью вариант надписью названием"
)
ART = {
    "thumbs up": "like",
    "thumb up": "like",
    "большой палец вверх": "like",
    "thumbs down": "dislike",
    "thumb down": "dislike",
    "палец вниз": "dislike",
    "shopping cart": "shop",
    "shopping bag": "shop",
    "shopping basket": "shop",
    "right arrow": "forward",
    "left arrow": "back",
    "up arrow": "up",
    "down arrow": "down",
    "стрелка налево": "back",
    "стрелка направо": "forward",
    "стрелку вправо": "forward",
    "стрелку влево": "back",
    "стрелку вверх": "up",
    "стрелку вниз": "down",
    "three horizontal bars": "menu",
    "three horizontal lines": "menu",
    "hamburger": "menu",
    "three vertical dots": "more",
    "three horizontal dots": "more",
    "ellipsis": "more",
}
CONCEPTS = """
close|закрытие|закрытия|крестик|крестика|x|dismiss
close tab|закрыть вкладку|закрой вкладку
minimize|свернуть|сворачивание|сворачивания|minimise
maximize|развернуть|разворачивания|maximise
refresh|обновить страницу|перезагрузка|обновления|перезагрузки
back|возврат|вернись|стрелку назад|назад
forward|стрелку вперед|вперед
save|сохрани|сохранить|сохранения
cancel|отказ|отмены
undo|отменить действие|отмени действие
redo|повтор|повтори
sign in|вход|войти|авторизация|входа|войди
sign out|выйти|выход
sign up|регистрация|зарегистрироваться
search|поисковую строку|строку поиска|поиска|поиск|лупу|лупа|найти|выполни поиск
settings|настройка|настройки|настроек|настройках|параметры|параметров|предпочтения|шестеренку|шестеренка|gear
options|параметр|параметры|варианты|вариант
share|поделиться|поделись|общий доступ
edit|редактировать|изменить|карандаш|правка
cut|вырезать
open|открыть|открытия|открытие
new|новый|новое|новая|добавления|создать|плюс|плюсик
new tab|создать вкладку|новой вкладки|новую вкладку|новая вкладка|добавить вкладку
new folder|новая папка|новую папку|создать папку
add|добавить|добавь
folder|папка|папку|каталог
files|файлы|файлов
file|файл|файла
favorite|избранное|звезда|звездочка|звездочку|закладка|закладку|закладки|избранных|bookmark|star
next|следующая|следующий|дальше|вперед|далее
previous|предыдущая|предыдущий|назад
help|помощи|справки|справка|помощь|знак вопроса
profile|профиля|профиль|учетная запись|аккаунта|аватар|аватарка
bell|уведомления|колокольчик|уведомлений|оповещения
home|главная|домой|главную|домик
tools|инструменты|инструментов
history|история|историю
print|печати|принтер|печать|распечатать
images|изображения|рисунки|картинки|фотографии
view|вид|отображение
insert|вставка
review|рецензирование
help|поддержка
design|дизайн
menu|меню|три полоски|бургер
more|три точки|дополнительно|другие действия|еще|многоточие|три точечки
sort|сортировка|сортировки|сортировать|упорядочить
archive|архив|архивировать|в архив
reply|ответить|ответа
send|отправь|отправить|отправка|отправки
drafts|черновики|черновиков
inbox|входящие|входящих
copy|скопировать|копия|копировать
paste|вставить
delete|удалить|корзина|корзину|удаление|удаления
date|дата|дату|дате
name|имя|название|названию|имени
select all|выбрать все|выделить все
downloads|загрузки|загрузок
download|загрузить|скачать
attach|скрепка|скрепку|прикрепить|приложить
details|подробности|сведения
rename|переименовать
ok|ок|подтвердить
yes|да
no|нет
apply|применить|примени
reset|сброс|сбросить
export|экспорт|экспортировать
import|импорт|импортировать
properties|свойства|свойств
update|обновить|обновление
network|сеть|интернет
mute|выключить звук
play|воспроизвести|воспроизведение
pause|пауза|на паузу
stop|остановить|стоп
zoom in|приблизить|увеличить
zoom out|отдалить|уменьшить
up|вверх|наверх
down|вниз
like|лайк|мне нравится|одобряю
dislike|дизлайк|не нравится
share|поделиться|поделиться ссылкой
shop|тележка|тележку
find|найти
replace|замена|заменить
format|формат|форматирование
file name|имя файла|имени файла
file type|тип файла|типы файлов
computer|компьютер|компьютера
desktop|рабочего стола|рабочем столе
search|искать|найди|поисковая строка
password|пароля|пароль
login|для входа
select|выбор
type|тип
size|размер|размеру
time|время|времени
language|язык|языка
check|проверить
window|окно
table|таблицу|таблица|таблицы
notes|блокнота|заметку
all|все
clear|очистить|очистка
recent|недавние|последние
page|страница|страницу
preview|предварительный просмотр
connect|подключиться|подключить
install|установка|установить
volume|громкости
backup|резервная копия
account|учетная запись|учетной записи
exit|выход|выйти
back|вернуться назад
support|поддержка
""".strip()
LEXICON = dict(ALIASES)
for line in CONCEPTS.splitlines():
    name, *aliases = line.split("|")
    for alias in aliases:
        LEXICON.setdefault(alias, name)
    LEXICON.setdefault(name, name)
# A command may translate to the written caption while its drawing may be
# described with a different word. Only translate known Russian UI terms.
RUSSIAN_ALIAS = {
    alias: word for alias, word in LEXICON.items() if re.search("[а-я]", alias)
}


RUSSIAN_ALIAS.update({"далее": "next", "подтвердить": "confirm"})


def translate(text, aliases=RUSSIAN_ALIAS):
    tokens = text.split()
    out = []
    j = 0
    while j < len(tokens):
        for n in range(min(4, len(tokens) - j), 0, -1):
            label = aliases.get(" ".join(tokens[j : j + n]))
            if label:
                out.append(label)
                j += n
                break
        else:
            out.append(tokens[j])
            j += 1
    return " ".join(out)


def short(text):
    tokens = text.split()
    important = [w for w in tokens if w not in NOISE]
    if len(important) > 1 and important[0] in {
        "the",
        "click",
        "find",
        "choose",
        "press",
        "select",
        "locate",
        "show",
    }:
        important = important[1:]
    if "next" in tokens and len(tokens) < 5 and not (set(tokens) & {"to", "adjacent"}):
        important = ["next"]
    if not important:
        important = [w for w in tokens if w not in HELPERS]
    return " ".join(important[:12])


def named(text):
    """Permit a filename or folder to follow a generic kind without quotes."""
    words = text.split()
    if len(words) > 1 and words[0] in DESCRIPTORS and not words[1].isdigit():
        words.pop(0)
    return " ".join(words)


def _art(phrase):
    spaced = " " + phrase + " "
    for alias, label in ART.items():
        if " " + alias + " " in spaced:
            return {label: 1.0}
    return {}


def shapes(phrase):
    return _art(phrase) or _intent(phrase)[0]


def marks(label):
    return frozenset(translate(label, LEXICON).split())


def _has(pool, forms):
    return bool(pool.intersection(forms.split()))


def roles(instruction):
    words = set(instruction.split())
    arrow = bool(words & ARROWS)
    return (
        _has(words, "checkbox check флажок галочка галочку"),
        _has(words, "switch toggle переключатель"),
        _has(words, "dropdown down drop раскрывающийся выпадающий список"),
        _has(words, "bar field address textbox input entry строка строку поле"),
        _has(words, "icon symbol glyph значок иконка иконку символ") or arrow,
        _has(words, "tab tabs вкладка вкладку вкладки"),
        _has(words, "menu list option пункт список меню"),
        _has(words, "button кнопка кнопку кнопки"),
        _has(words, "link ссылка ссылку"),
        _has(words, "toolbar ribbon navigation панели панель ленте"),
        _has(words, "corner угол углу"),
        _has(words, "next рядом возле напротив beside adjacent near между near")
        and len(words) > 2,
    )


def sides(instruction):
    tokens = set(instruction.split())
    if tokens & ARROWS and not _has(
        tokens, "side corner top bottom near window part углу панели"
    ):
        return False, False, False, False
    return tuple(
        _has(tokens, group)
        for group in (
            "left leftmost слева левой левый левом левую левое",
            "right rightmost справа правой правый правом правую правое",
            "top upper topmost верхний верхняя верхнем вверху сверху верхнюю верхней верхнего",
            "bottom lower bottommost нижний нижняя нижнем внизу снизу нижнюю нижней нижнего",
        )
    )


@dataclass(frozen=True, slots=True)
class Cue:
    raw: str
    phrase: str
    anchor: str
    translated: str
    roles: tuple
    sides: tuple
    quoted: bool
    icons: dict
    weak_icons: dict
    tokens: frozenset
    variants: tuple
    primary: str

    @classmethod
    def parse(cls, text):
        if not isinstance(text, str) or len(text) > 1024 or "\x00" in text:
            raise ValueError("expected one instruction of up to 1024 characters")
        original = clean(text)
        core = POLITE.sub("", original)
        target, *tail = RELATION.split(core, maxsplit=1)
        before, sep, after = target.partition(" for ")
        quotes = [
            clean(next(x for x in item.groups() if x is not None))
            for item in QUOTED.finditer(text)
        ]
        quotes = [q for q in quotes if q]
        main = short(before)
        anchor = tail[0] if tail else ""
        group = roles(original)
        if sep:
            if not main or main in HOLDER or group[0] or group[1] or group[2]:
                main = short(after)
            elif not anchor:
                anchor = after
        literal = bool(quotes)
        if literal:
            if not (anchor and quotes[0] in anchor and main and main not in HOLDER):
                main = quotes[0]
            if len(quotes) > 1 and not anchor:
                anchor = quotes[1]
        # A field or checkbox can be described solely by an adjacent label.
        # Preserve the unmodified caption as well as its translated reading.
        if (
            anchor
            and any(group[:4])
            and (
                not main
                or all(
                    w in RUSSIAN
                    or w
                    in {
                        "field",
                        "text",
                        "entry",
                        "switch",
                        "toggle",
                        "checkbox",
                        "input",
                        "control",
                        "button",
                        "dropdown",
                    }
                    for w in main.split()
                )
            )
        ):
            main = quotes[0] if quotes else short(anchor)
        untranslated = main or short(target) or short(core) or core
        exact_target = short(target)
        phrase = translate(untranslated)
        anchor = translate(short(anchor))
        if not phrase:
            phrase = untranslated
        icons = _art(translate(target)) or shapes(phrase)
        weak = shapes(translate(core))
        if phrase in {"close", "minimize", "maximize", "restore"}:
            icons[phrase] = 1.0
        sides_info = sides(original)
        specific = untranslated if literal else named(untranslated)
        choices = tuple(
            dict.fromkeys(
                v
                for v in (
                    untranslated,
                    phrase,
                    exact_target,
                    specific,
                    translate(specific),
                )
                if v
            )
        )
        variants = tuple(_unit(v) for v in choices)
        return cls(
            original,
            phrase,
            anchor,
            translate(core),
            group,
            sides_info,
            literal,
            icons,
            weak,
            frozenset(core.split()),
            variants,
            untranslated,
        )


def _unit(label):
    q = Word.parse(label)
    return q, bits(q.look), bits(q.alt), marks(q.raw)


def ocr_match(unit, word, concepts):
    q, plain_bits, alt_bits, expected = unit
    m, n = len(word.look), len(q.look)
    longest = max(m, n, 1)
    common = lcs(plain_bits, word.look)
    visual = lcs(alt_bits, word.alt)
    c = len(word.tokens & q.tokens)
    d = len(expected & concepts)
    gram = len(word.pairs & q.pairs)
    p = word.look
    if not m or not n:
        return (0.0,) * 31
    return (
        float(word.raw == q.raw),
        float(word.plain == q.plain),
        float(word.look == q.look),
        float(word.alt == q.alt),
        float(p in q.look),
        float(q.look in p),
        m / longest,
        n / longest,
        min(m, n) / longest,
        2 * common / (m + n),
        2 * visual / (m + n),
        common / m,
        common / n,
        c / max(1, len(q.tokens)),
        c / max(1, len(word.tokens)),
        d / max(1, len(expected)),
        d / max(1, len(concepts)),
        gram / max(1, len(word.pairs)),
        gram / max(1, len(q.pairs)),
        float(word.digit == q.digit),
        float(bool(q.digit)),
        float(q.digit and q.digit in word.digit or False),
        float(p[0] == q.look[0]),
        float(p[-1] == q.look[-1]),
        float(p.startswith(q.look)),
        float(q.look.startswith(p)),
        float(p.endswith(q.look)),
        min(1.0, m / 10.0),
        min(1.0, n / 10.0),
        float(m < 3),
        float(n < 3),
    )
