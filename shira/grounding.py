"""Read-only grounding for an already authorized chat (never an action).

The only mutable session data is the worker's bounded visible history. Any
names, topic or numerical slots are reconstructed for this request and then
discarded. External context is not a source for replay.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from . import grounding_math, grounding_quantity, grounding_status, grounding_time
from .episodes import _safe
from .language import QUOTES, clean
from .memory import sensitive


@dataclass(frozen=True)
class Reply:
    text: str
    source: str = "local"
    replay: bool = False


def retainable(text, *, assistant=False):
    # Apply the existing archive exclusions even to the short RAM-only replay
    # buffer. Split paragraphs of generated prose without allowing controls.
    if not isinstance(text, str) or not 1 <= len(text) <= 4096:
        return False
    flat = text.replace("\n", " ")
    folded = unicodedata.normalize("NFKC", flat)
    # The archive conservatively rejects all words beginning with "запомни".
    # A first-person statement in past tense is not a memory command. Only for
    # this precise subject + verb, test the entire sentence with the verb folded.
    # The original content still undergoes credential and control checks.
    if assistant:
        flat = re.sub(
            r"\b(?:я (?:это )?запомнил[а]?|мы (?:это )?запомнили)\b",
            "помню",
            flat,
            flags=re.IGNORECASE,
        )
    else:
        flat = re.sub(
            r"^\s*(?:(?:я )?(?:теперь )?запомнил[а]?|мы запомнили)\b",
            "помню",
            flat,
            flags=re.IGNORECASE,
        )
    return bool(
        _safe(flat)
        and not sensitive(folded)
        and not re.search(r"(?<!\d)\d{4}(?!\d)", folded)
        and not re.search(r"</?think>|<\||\|>", folded, re.IGNORECASE)
    )


def visible(history):
    pairs = []
    entries = list(history)[-8:]
    if len(entries) % 2:
        return []
    for i in range(0, len(entries), 2):
        (u, x), (a, y) = entries[i : i + 2]
        if (
            u != "user"
            or a != "assistant"
            or not (retainable(x) and retainable(y, assistant=True))
        ):
            pairs.clear()
        else:
            pairs.extend(((u, x), (a, y)))
    return pairs


POLITE = re.compile(
    r"^(?:(?:а|ну|и|теперь|широ|shiro|можешь|пожалуйста|извини|прости|"
    r"я отвлек(?:ся|лась)|если можно|еще раз|снова) )+"
)
HEARING = r"(?:я )?не (?:расслышал[аи]?|услышал[аи]?|успел[аи]? расслышать)"
LAST = (
    r"что ты (?:мне )?(?:(?:только что|сейчас|перед этим) )?(?:мне )?"
    r"(?:сказала|ответила|говорила|отвечала|произнесла|написала)(?: только что)?"
)
REPLAY = re.compile(
    r"(?:(?:"
    + HEARING
    + r") )?(?:повтори(?:ть|те)?|скажи еще раз|повтори ка|проговори еще раз|произнеси еще раз)"
    r"(?: (?:еще раз|снова|мне|свой|твой|пожалуйста|последн(?:ий|ее|юю)|предыдущ(?:ий|ее|ую)|"
    r"ответ|фразу|реплику|сообщение|предложение|целиком|дословно|это|то)){0,9}"
    + rf"(?: {LAST})?|"
    + HEARING
    + rf"|(?:можно )?еще раз|{LAST}"
)
INTRO = re.compile(
    r"^(?i:(?:(?:привет|здравствуй|добрый (?:вечер|день)|доброе утро|широ|shiro)[!,.\s—-]+)*"
    r"(?:меня зовут|мое имя|моё имя|я)\s+)"
    r"(?P<name>[А-ЯЁ][а-яё]{1,24}(?:-[А-ЯЁ][а-яё]{1,20})?)(?=$|[!.,?;\s—-])"
)
NAME_PAIR = re.compile(
    r"\b(?:нас зовут|наши имена|оба (?:наших )?имени|"
    r"(?:меня|тебя) и (?:как (?:зовут )?)?(?:меня|тебя)|"
    r"(?:твое|мое) (?:имя )?и (?:твое|мое) имя)\b"
)
SELF_NAME = re.compile(
    r"\b(?:как (?:мне )?(?:же )?(?:тебя зовут|зовут тебя|к тебе обращаться|тебя называть)|"
    r"какое (?:у тебя|твое) имя|как твое имя|как вас зовут|назови (?:мне )?свое имя|представься)\b"
)
PERSONAL = re.compile(
    r"а|ну|широ|shiro|и|привет|тогда|мне|интересно|скажи|ответь|расскажи|"
    r"пожалуйста|коротко|честно|напомни|все|таки|вообще|получается|значит|"
    r"выходит|ведь|правда|же|так|ты|у|тебя|сам[аоуй]*|на|самом|деле|"
    r"живая|живой|настоящ\w*|человеческ\w*|виртуальн\w*|компьютерн\w*|"
    r"искусственн\w*|разум|интеллект|ии|личность|существо|"
    r"человек|люди|девушка|парень|робот|бот|чат|нейросеть|модель|"
    r"программа|приложение|помощни\w*|машина|кто|что|такое|такая|такой|"
    r"чувств\w*|эмоци\w*|(?:само)?сознани\w*|испытываешь|умеешь|можешь|обладаешь|"
    r"есть|тебе|бывает|способна|это|не|просто|или|ли|и|как|вы|вас|вам|реально|испытывать|переживаешь|переживать|чем"
)
NATURE = re.compile(
    r"\b(?:живой|живая|настоящая|настоящий|человек|робот|программа|приложение|бот|нейросеть|модель|девушка|парень|интеллект|ии|машина|существо)\b"
)
SHORTENABLE = {
    "hello",
    "identity",
    "nonhuman",
    "feelings",
    "home",
    "how",
    "voice",
    "origin",
    "birthday",
    "preferences",
}
NAME_STRESS = re.compile(
    r"\b(?:ударени\w*|ударн\w*|произноси\w*|выговарива\w*|читается)\b"
)
PERCEPTION = re.compile(
    r"\b(?:ты (?:сейчас |что )?(?:видишь|слышишь|можешь (?:видеть|увидеть|слышать|услышать))|"
    r"(?:видишь|слышишь) ли ты|можешь ли ты (?:видеть|увидеть|слышать|услышать)|тебе (?:видно|слышно))\b"
)
CAMERA = re.compile(r"\b(?:камер\w*|вебкам\w*|за окном)\b")
MICROPHONE = re.compile(r"\b(?:микрофон\w*|звук\w*)\b")
SCREEN = re.compile(r"\b(?:экран\w*|рабоч\w+ стол\w*|монитор\w*)\b")
REPORT = re.compile(
    r"\b(?:написан\w*|пиш\w*|говорит|просят|фраз\w*|цитат\w*|текст\w*|сообщени\w*)\b"
)
EXPLAIN = re.compile(
    r"\b(?:объясни|поясни|что (?:это )?(?:означает|значит)|как понять)\b"
)
IMPERATIVES = {
    "введи": "ввести",
    "вставь": "вставить",
    "выбери": "выбрать",
    "выдели": "выделить",
    "выключи": "выключить",
    "добавь": "добавить",
    "закрой": "закрыть",
    "запусти": "запустить",
    "измени": "изменить",
    "нажми": "нажать",
    "найди": "найти",
    "открой": "открыть",
    "отправь": "отправить",
    "перемести": "переместить",
    "перешли": "переслать",
    "распечатай": "распечатать",
    "скачай": "скачать",
    "скопируй": "скопировать",
    "создай": "создать",
    "сохрани": "сохранить",
    "удали": "удалить",
}


def explain_quote(text):
    """Paraphrase a single short reported imperative as a request, never execute."""
    quotes = list(QUOTES.finditer(text))
    if len(quotes) != 1 or not retainable(text):
        return None
    surrounding = clean(QUOTES.sub(" ", text))
    if (
        not EXPLAIN.search(surrounding)
        or not REPORT.search(surrounding)
        or re.search(
            r"\b(?:переве\w*|почему|зачем|кнопк\w*|безопас\w*|опасн\w*)\b", surrounding
        )
    ):
        return None
    quote = next(s for s in quotes[0].groups() if s)
    parts = quote.strip().rstrip(".!").split(maxsplit=1)
    if len(parts) != 2 or len(quote) > 115:
        return None
    verb = IMPERATIVES.get(clean(parts[0]))
    if not verb or not re.fullmatch(r"[\w -]+", parts[1]):
        return None
    if any(w in IMPERATIVES for w in clean(parts[1]).split()):
        return None
    return Reply(f"Это просьба {verb} {parts[1]}. Я только объясняю текст.")


def concise(text):
    return POLITE.sub("", text).removesuffix(" пожалуйста")


def persona(request, q, history):
    """A direct question about the assistant. Ignore reported speech."""
    if len(q.split()) > 24 or QUOTES.search(request):
        return None
    if (
        NAME_STRESS.search(q)
        and re.search(r"\b(?:тво(?:ем|его) имени|твое имя|имени широ|имя широ)\b", q)
        and not re.search(r"\b(?:персонаж|почему|зачем|фильм|книг)\w*\b", q)
    ):
        return Reply("Моё имя произносится Ши́ро. Ударение на первом слоге.", "faq")
    if PERCEPTION.search(q) and not re.search(
        r"\b(?:почему|зачем|переведи|представь|как включить|где|истори\w*|персонаж\w*|объясни фразу)\b",
        q,
    ):
        if CAMERA.search(q):
            return Reply(
                "В этом чате у меня нет изображения с камеры. Через выключенную камеру я ничего не вижу."
            )
        if MICROPHONE.search(q):
            return Reply(
                "Я получаю текст после распознавания речи. Через выключенный микрофон звук не поступает."
            )
        if SCREEN.search(q):
            return Reply(
                "Изображение экрана в этот разговор не передаётся. Для проверки окна нужна отдельная команда."
            )
    q = re.sub(
        r"^(?:а )?(?:теперь )?(?:про другое|о другом|поменяем тему|сменим тему) ", "", q
    )
    intro = INTRO.match(request)
    if intro:
        q = clean(request[intro.end() :])
    if NAME_PAIR.search(q) and re.search(
        r"\b(?:как|зовут|назови|какие|имя|имени|имена)\b", q
    ):
        name = None
        for role, body in [*history, ("user", request)]:
            if role == "user" and (m := INTRO.match(body)):
                name = m["name"]
        if name and name.casefold() != "широ":
            who = re.search(r"\b(?:меня|тебя|твое|мое|моего|твоего)\b", q)
            them_first = not who or who[0] in {"меня", "мое", "моего"}
            sides = [f"ты — {name}", "я — Широ"]
            a, b = sides if them_first else sides[::-1]
            return Reply(a[:1].upper() + a[1:] + ", " + b + ".")
    direct_name = (
        re.sub(
            r"^(?:(?:а|ну|тогда|мне|интересно|здравствуй|привет|давай познакомимся|рад[аы]? знакомству|"
            r"эй|ты там|ты здесь|ты|скажи|напомни|пожалуйста|можешь сказать|подскажи|хочу знать|скажи мне|и) )+",
            "",
            concise(q),
        )
        .removesuffix(" коротко")
        .removesuffix(" пожалуйста")
    )
    if SELF_NAME.fullmatch(direct_name):
        return "identity"
    if len(q) > 155 or not re.search(r"\b(?:ты|тебя|тебе|вы|вас|вам)\b", q):
        return None
    if not all(PERSONAL.fullmatch(word) for word in q.split()):
        return None
    if re.search(r"\b(?:само)?сознани\w*\b", q):
        return "consciousness"
    if re.search(r"\b(?:чувств\w*|эмоци\w*)\b", q):
        return "feelings"
    if NATURE.search(q):
        return "nonhuman"
    if re.search(r"\bкто\b", q):
        return "identity"
    return None


def faq_response(faq, tag, history):
    if tag == "consciousness":
        # The voice expression tag is not a claim of subjective experience.
        role = next((a for key, _, _, a in faq if key == "identity"), "")
        if not role:
            return None
        first = re.split(r"(?<=[.!?])\s+", role, maxsplit=1)[0]
        fact = "У меня нет человеческого сознания или личных переживаний."
        if history and history[-1][1] == first + " " + fact:
            return Reply(fact, "faq")
        return Reply(first + " " + fact, "faq")
    body = next((a for key, _, _, a in faq if key == tag), "")
    if not body:
        return None
    prior = [text for role, text in history if role == "assistant"]
    if body in prior and tag in SHORTENABLE:
        first = re.split(r"(?<=[.!?])\s+", body, maxsplit=1)[0]
        if first != body and len(first) >= 6 and (not prior or first != prior[-1]):
            return Reply(first, "faq")
    if body in prior and tag not in SHORTENABLE:
        return None
    return Reply(body, "faq")


def fuzzy(entry, q):
    # A high model score alone cannot turn quoted text or a follow-up
    # referring to another topic into a statement about the assistant.
    tag, _, examples, _ = entry
    if tag in {"repeat", "identity", "nonhuman", "feelings", "voice"}:
        return False
    tokens = set(concise(q).split()) - {"ты", "я", "как", "или", "что", "мне", "и"}
    if not tokens:
        return False
    return any(tokens.issubset(set(clean(ex).split())) for ex in examples)


def decide(request, history, faq, lookup, index=0, confidence=0.0, has_context=False):
    if len(request) > 720:
        return None
    q = clean(request.replace("\u0301", ""))
    plain = concise(q)
    quoted = bool(QUOTES.search(request))
    if quoted and (explanation := explain_quote(request)):
        return explanation
    if not quoted and REPLAY.fullmatch(plain):
        if (
            history
            and history[-1][0] == "assistant"
            and retainable(history[-1][1], assistant=True)
        ):
            answer = history[-1][1]
            if re.search(r"\bпоследн(?:юю фразу|ее предложение)\b", plain):
                answer = re.split(r"(?<=[.!?…])\s+", answer.strip())[-1]
            return Reply(answer, replay=True)
        return Reply(
            "В доступной истории нет ответа. Уточни, что повторить.", replay=True
        )
    if not quoted and (result := grounding_math.answer(request)):
        return Reply(result)
    timed = grounding_time.answer(request, history) or grounding_time.clarify(request)
    if timed:
        return Reply(timed)
    share = grounding_quantity.answer(request, history)
    if share:
        return Reply(share)
    observed = grounding_status.answer(request, history)
    if observed:
        return Reply(observed)
    direct = persona(request, q, history)
    if isinstance(direct, Reply):
        return direct
    exact = lookup.get(q) or lookup.get(q.removeprefix("широ ")) or lookup.get(plain)
    if exact and not quoted:
        key = faq[exact - 1][0]
        if key != "repeat":
            return faq_response(faq, key, history)
    if direct:
        return faq_response(faq, direct, history)
    if (
        not has_context
        and not quoted
        and 0 < index <= len(faq)
        and confidence > 0.94
        and len(q.split()) <= 7
        and fuzzy(faq[index - 1], q)
    ):
        return faq_response(faq, faq[index - 1][0], history)
    return None
