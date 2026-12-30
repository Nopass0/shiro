"""Boundary routing and opaque slot binding. No generated text is executed."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

from .goals import Slots, query_ids, slots
from .language import QUOTES, clean
from .memory import sensitive
from .plan_tokens import Goal as G
from .plan_tokens import State, events
from .planner import Planner
from .policy import Policy, softmax
from .stepper import Stepper


def heads(w, v):
    def linear(x, k):
        return x @ w[k + ".weight"].T + w[k + ".bias"]

    def act(x):
        return x / (1 + np.exp(np.clip(-x, -80, 80)))

    x = act(linear((v - w["avg"]) / w["std"], "enc.0"))
    h = act(linear(x, "enc.3"))
    return softmax(linear(h, "goal")), softmax(linear(h, "faq"))


def normalized(text):
    return clean(QUOTES.sub(" объект ", text))


@dataclass(frozen=True)
class Intent:
    query: np.ndarray | None
    goal: G
    slots: Slots
    score: float
    faq: int = 0
    faq_conf: float = 0.0
    vector: np.ndarray | None = None


@dataclass(frozen=True)
class Decision:
    goal: G
    steps: tuple
    confidence: float
    source: str


class Router:
    def __init__(self, models, semantic=None, *, request=True):
        self.policy = Policy(models / "policy.npz")
        self.model = Planner(models / "planner.npz")
        self.stepper = (
            Stepper(models / "stepper.npz")
            if (models / "stepper.npz").exists()
            else None
        )
        with np.load(models / "router.npz", allow_pickle=False) as f:
            self.weights = dict(f)
        self.semantic = semantic
        self.requests = None
        if request and semantic is not None:
            from .request_net import Request

            paths = [models / f"request_{name}.npz" for name in ("short", "long")]
            if all(path.is_file() for path in paths):
                self.requests = tuple(Request(p) for p in paths)

    def scores(self, text, state, history):
        ids = np.asarray(query_ids(text), dtype=np.int64)
        plan = self.model.infer(ids, state.encode(), events(history))
        fast = plan.goals[0]
        if self.semantic is not None:
            v = self.semantic.encode([normalized(text)])[0]
            goal, faq = heads(self.weights, v)
        else:
            v = None
            goal = fast
            faq = np.asarray([1.0], np.float32)
        # Voting is deliberately done on normalized distributions.
        cmd, conf = self.policy.intent(text)
        policy = np.zeros_like(fast)
        policy[G[cmd.op]] = conf
        combined = 0.58 * goal + 0.29 * fast + 0.13 * policy
        return ids, fast, goal, combined, faq, v

    def interpret(self, text, state=None, history=()):
        if not text.strip() or len(text) > 4096 or "\0" in text:
            raise ValueError("Проверь длину запроса.")
        state = state or State()
        ids, _, _, votes, faq, v = self.scores(text, state, history)
        name = G(int(votes.argmax()))
        chosen = boundary(text, name, state, float(votes.max()))
        score = float(votes[chosen])
        if self.requests is not None and v is not None:
            from .request_gate import combine

            narrow, wide = (net.forward(ids, v)[0] for net in self.requests)
            chosen, score = combine(text, state, chosen, votes, narrow, wide)
        par = slots(text, chosen)
        return Intent(
            ids,
            chosen,
            par,
            score,
            int(faq.argmax()),
            float(faq.max()),
            v,
        )

    def plan(self, intent, state, history):
        # After interpret(), no character strings enter either neural decoder.
        st = replace(
            state,
            target=bool(intent.slots.target),
            payload=bool(intent.slots.content),
            order=intent.slots.order,
        )
        if self.stepper is None:
            raise RuntimeError("Missing the token re-planner")
        approved, ok, score = self.stepper.plan(intent.goal, st, history)
        if not ok:
            return Decision(intent.goal, approved, score, "guard")
        # A compiled lesson already has a goal token. Re-encoding its label
        # or its opaque arguments could propose a different command.
        if intent.query is None:
            return Decision(intent.goal, approved, score, "lesson")
        raw = self.model.infer(intent.query, st.encode(), events(history))
        from .plan_tokens import decode_steps

        try:
            direct = decode_steps(raw.pairs[0])
        except ValueError:
            direct = ()
        if int(raw.goals[0].argmax()) == int(intent.goal) and direct == approved:
            return Decision(
                intent.goal,
                direct,
                min(score, float(raw.confidence[0, : len(direct) + 1].min())),
                "joint",
            )
        return Decision(intent.goal, approved, score, "tokens")


def trim(s):
    # Never turn "ты умеешь ..." or an instruction quoted by the user into an imperative.
    return re.sub(
        r"^(?:(?:широ|shiro|привет|пожалуйста|помоги|у меня (?:есть )?просьба|ты можешь|можешь|можно мне|мне надо|мне нужно|нужно|давай|давайте|будь добра|ну|сейчас же)\s+)+",
        "",
        s,
    )


# Past-tense observations and follow-up how-to questions are common in
# running speech. The bare prefix "откр" also matches "открыл", which
# previously let a description of a browser become a proposal to reopen it.
_PAST = re.compile(
    r"^(?:(?:вчера|сегодня|уже|случайно|сейчас|только что|тут|здесь|я|мы|утром|сначала) )*"
    r"(?:откр[ыи]л|закрыл|запустил|установил|включил|выключил|переключил|нажал|"
    r"распечатал|добавил|прислал|присылал|перенес|выделил|нашел|скопировал|"
    r"сохранил|отправил|показал|зашел|прочитал|создал|записал|ввел|убрал|убирал|"
    r"искал|перешел|пролистал|поставил|удалил|передвинул)(?:а|о|и)?\b"
)
_TUTORIAL = re.compile(
    r"\b(?:как(?:ие|ой|ая|ую|их|им|ими|ово|ое)?|куда|где|чем|зачем|"
    r"почему|что (?:жать|нажать|выбрать|делать|ввести)|можно ли|есть ли)\b"
)
_REQUEST = re.compile(
    r"^(?:можешь ли ты |можно ли (?:попросить )?(?:тебя )?)?"
    r"(?:введи|напиши|нажми|удали|позвони|запусти|обнови|создай|повтори|перейди|"
    r"открой|закрой|рассортируй|разложи|сортируй|жми|покажи|найди|кликни|выдели|"
    r"сохрани|скопируй|выбери|продолжи|продолжай|вставь|скажи|спроси|отправь|"
    r"включи|выключи|запомни|забудь|напомни|вспомни|научи|выучи|сделай|"
    r"прекрати|стой|стоп|хватит|пауза|отмени|прервись|не надо|подожди|погоди|"
    r"останови|остановись|замолчи|не нажимай|не делай|ничего не делай|помолчи)\b"
)


def about_usage(text):
    """Apply the same decision before token routing and before sentence splitting."""
    if len(text) > 4096:
        return False
    s = trim(normalized(text))
    if _REQUEST.match(s):
        return False
    if _PAST.match(s) and _TUTORIAL.search(s):
        return True
    if len(s.split()) < 8:
        return False
    from .continuation import TOPIC

    m = _TUTORIAL.search(s)
    if not m or not TOPIC.search(s):
        return False
    return bool(
        m.start() > 0
        or m[0]
        in {"как", "почему", "зачем", "каким", "чем", "какое", "какую", "какими"}
    )


def boundary(text, g, state, score):
    s = trim(normalized(text))
    if not s or s == "объект":
        return G.CHAT
    if s.startswith("стой ") and not state.active and state.previous is None:
        # Only an explicit correction of a duration in an idle conversation.
        # Never weaken Stop for a pending task, mixed instruction or quote.
        from .grounding_time import duration_correction

        if duration_correction(s):
            return G.CHAT
    if re.match(
        r"^(?:стоп|стой|хватит|замолчи|остановись|останови|отмени задачу|перестань|не надо|ничего не делай|не делай этого|не нажимай|больше ничего|прекрати|прервись|замри|stop|все дальше не надо|не продолжай|отмени все)\b",
        s,
    ):
        return G.STOP if not re.search(r"на секунд|на минут", s) else G.WAIT
    from .request_gate import contextual_block

    if contextual_block(s) and not re.match(
        r"^(?:вспомни|помнишь|что я (?:сказал|говорил))\b", s
    ):
        return G.CHAT
    if sensitive(text):
        return G.CHAT
    if not state.active and about_usage(text):
        return G.CHAT
    if re.match(
        r"^(?:(?:(?:в|на|из) \w+(?: \w+)?|он|она|кто то|друг|страница|сайт|письмо|документ|"
        r"сообщение|здесь|там|мне|нам|меня|нас|тут) )?"
        r"(?:говорит|говорят|сказал\w*|сказан\w*|просят|просит|попросил\w*|пишут|"
        r"написан\w*|написал\w*|показывает|предлагает|требует|рекомендует)\b",
        s,
    ):
        return G.CHAT
    if re.match(
        r"^(?:погоди|подожди|пауз|минуточк|приостанови|секундочк|секунд[уы]|дай (?:мне )?\w+ секунд)",
        s,
    ):
        return G.WAIT
    if re.fullmatch(
        r"(?:продолж(?:и|ай|им|ать|ить)(?: (?:задачу|действие|работу|после входа))?|"
        r"что дальше|теперь дальше|дальше|(?:сделай )?следующий шаг|"
        r"(?:я )?вош(?:е?л|ла)(?: в (?:почту|аккаунт))?|поехали|авторизация готова|next step)"
        r"(?: пожалуйста)?",
        s,
    ):
        return G.NEXT if state.previous is not None else G.CHAT
    if (
        re.match(
            r"^(?:где (?:можно |мне )?(?:проверить|посмотреть|узнать|убедиться)|"
            r"напомни (?:мне )?(?:как тебя зовут|кто ты|ты (?:человек|программа|живая)|у тебя есть)|"
            r"во сколько|повтори (?:пожалуйста|что ты|свои слова|последн\w+ (?:фразу|ответ))|"
            r"ты (?:человек|программа|живая|настоящая))\b",
            s,
        )
        or s == "повтори"
    ):
        return G.CHAT
    if "напомни" in s:
        from .grounding_time import scheduled_reminder

        if scheduled_reminder(s):
            return G.CHAT
    if re.match(
        r"^(?:вспомн|напомн|что (?:ты )?помниш|что я (?:говорил|просил запомнить)|покажи (?:память|(?:мои )?заметк)|найди (?:в памят|заметк)|поищи в заметк|проч(?:ти|итай) (?:мои )?заметк|что (?:в заметках|записано|осталось в памят)|не помнишь|память про|выведи (?:заметк|информацию из памят)|recall\b)",
        s,
    ):
        return G.RECALL
    if re.search(
        r"^(?:не |никогда |нельзя |почему |зачем |как |какой |когда |расскажи |объясни |что такое |кто |умеешь |ты умеешь |вы умеете |стоит ли |если |можно ли |ли |как бы |хочу узнать|нам нужно ли|do not |don t |how |what |why |can you explain|ты (?:понимаешь|знаешь|поможешь))",
        s,
    ) and not re.search("шахматный ход|какой ход", s):
        return G.CHAT
    if re.search(
        r"\b(?:не надо|не нужно|не смей|не (?:открыва|нажим|ввод|печат|запуска|сохраня|делай|переход|запомина|включа|отправля)|ни в коем случае)\w*\b",
        s,
    ):
        return G.CHAT
    if re.match(
        r"^(?:научись|научу|хочу тебя научить|выучи|выучим команду|новый навык|создай навык|добав\w* навык|запиши навык)",
        s,
    ):
        return G.LEARN
    # A change of subject or a first-person statement is not a memory edit.
    if re.match(
        r"^(?:забуд(?:ем|у|ешь|ут|ет|ете)|забудь(?:те)? на (?:секунду|минуту|время)|"
        r"забыл(?:и|а|о)?|запомн(?:им|ю|ишь|ят|ит|ил|ила|или|илось|ится))\b",
        s,
    ):
        return G.CHAT
    if re.match(
        r"^(?:запомни(?:те|ть)?\b|запи(?:ши|сать) (?:себе|в памят|в заметк)|в память запиши|сделай (?:заметк|запись)|сохрани (?:в памят|как заметк)|добав\w* (?:в )?заметк|remember\b)",
        s,
    ):
        return G.REMEMBER
    if re.match(
        r"^(?:забудь(?:те)?\b|(?:удали(?:ть)?|убери|сотри) (?:из памят|заметк|(?:эту )?запись)|очисти памят|forget\b)",
        s,
    ):
        return G.FORGET
    if re.match(
        r"^(?:что (?:ты )?(?:видишь|сейчас (?:на экране|видно|открыто)|здесь открыто|видно|на экране|у меня открыто|открыто в окне|за (?:кнопки|элементы|окно))|опиши (?:содержимое |это )?(?:окно|экран|интерфейс|приложение)|посмотри на экран|какие (?:кнопки|элементы)|проч(?:итай|ти) (?:мне )?(?:экран|окно|названия|надписи|кнопки)|где (?:здесь|кнопка|в (?:этом )?окне)|покажи (?:кнопки|где))",
        s,
    ):
        return G.ASK
    if re.match(
        r"^(?:что |чем |сколько |добрый |доброе |мне бы |я |здравствуй|спасибо|привет|поговорим|это |хочу обсуди|обсудим|посоветуй (?!ход))",
        s,
    ):
        return G.CHAT
    if re.match(
        r"^(?:воспроизведи звук|проиграй звук|озвучь пример|подай сигнал|издай звук|покажи голос|дай послушать голос|дай звуковой сигнал)",
        s,
    ):
        return G.PLAY
    if "шахмат" in s or re.match(
        r"^(?:мой ход |ход [a-h]|play chess|посоветуй ход|какой ход|[a-h][1-8] ?[a-h][1-8][qbrn]?$)",
        s,
    ):
        return G.CHESS
    if re.search(
        r"^(?:выдел\w* .*скопируй|скопируй (?:все|весь|содержим)|копируй вс|копировать вс|copy all)",
        s,
    ):
        return G.COPY_ALL
    if re.search(
        r"^(?:напиши|запиши|печатай|введи|впиши|открой|набери|создай|напечатай|блокнот).*блокнот|^блокнот с текстом",
        s,
    ) and re.search("объект|пиши|печат|запиш|введ|текст", s):
        return G.WRITE_NOTE
    if (
        "черновик" in s and re.match(r"^(?:начни|новый|созд|напиш|сделай|подготов)", s)
    ) or re.match(r"^подготовь письмо\b", s):
        return G.DRAFT
    if re.match(
        r"^(?:поставь|установи|помести|перемести) курсор в (?:поле|строку|графу) объект "
        r"(?:(?:и|затем) )?(?:введи|впиши|напечатай|набери) объект\b",
        s,
    ):
        return G.TYPE
    if re.fullmatch(
        r"(?:(?:в |во )?(?:поле|строку|графу|ячейку) объект (?:внеси|впиши|введи|напечатай|запиши|подставь|укажи)|"
        r"(?:заполни|укажи|подставь|внеси|занеси|запиши) (?:в )?(?:поле|строку|графу|ячейку) объект)"
        r"(?: текст| словом| словами| значение| строку)? объект(?: пожалуйста)?",
        s,
    ):
        return G.TYPE
    if re.match(
        r"^(?:напечатай|впечатай|печатай|введи|впиши|набери|напиши в |в поле|вставь|в графе|внеси текст|type )",
        s,
    ):
        return G.TYPE
    if re.search(
        r"(?:^|\b)(?:дважды|два раза|два щелчка|2 раза|двойн\w*|double click)\b", s
    ) and not re.search("парол|код", s):
        return G.DOUBLE
    if re.match(
        r"^(?:наж|жми|зажми|вызови|ctrl|клавиш|комбинац|дай команду|сочетани|контрол|альт|alt|enter|tab|esc|f5|press|ввод|энтер|эскейп)",
        s,
    ) and re.search(
        r"\b(?:ctrl|контрол|альт|alt|enter|escape|esc|tab|f5|ввод[а]?|энтер|эскейп|клавиш\w*)\b",
        s,
    ):
        return G.KEY
    if re.match(
        r"^(?:найди|найти|поищи|поискать|ищи|поиск|отыщи|посмотри в поиске|search|find)\b",
        s,
    ):
        if "кнопк" in s or "значок" in s:
            return G.CLICK if "нажм" in s else G.ASK
        if re.search(r"почт|писем|письм|mail", s):
            return G.MAIL_QUERY
        if re.search(r"страниц|документ|в окне|on page|поиск слова", s):
            return G.FIND
        return G.SEARCH
    if re.match(
        r"^(?:хочу |чуть |прокру|проли|перелист|листни|листай|крути|сдвин|скрол|вверх|вниз|опус|подним|спусти|выше|ниже|вернись к |scroll|page )",
        s,
    ):
        if re.search(r"вверх|выше|подни|начал|верх|up", s):
            return G.SCROLL_UP
        if re.search(r"вниз|ниже|низ|конц|спусти|дальше|down|опуст", s):
            return G.SCROLL_DOWN
    if state.previous in (G.OPEN_MAIL, G.SORT_MAIL, G.MAIL_QUERY) and re.match(
        r"^(?:отсортируй|упорядочь|расставь)(?: (?:их|ее|это))?(?: по | сначала |$)",
        s,
    ):
        return G.SORT_MAIL
    if re.search(
        r"(?:(?:сортир|разбер|упорядоч|расстав|разлож|порядок|сначала|выстрой|поставь новые).*(?:почт|пись|писем|входящ|ящик)|(?:почт|входящ|письм).*(?:сортир|по дат|по отправител|непрочитан)|sort (?:my )?(?:inbox|mail|emails))",
        s,
    ):
        return G.SORT_MAIL
    if re.match(
        "^(?:верни(?:сь| меня)? (?:назад|на предыдущую|к предыдущей)|назад в браузере|на страницу назад|предыдущая страница|назад на страницу|go back)",
        s,
    ):
        return G.BROWSE_BACK
    if re.match("^(?:выдели|отметь|выбери (?:папк|файл|строк))", s):
        return G.SELECT
    if re.match(
        r"^(?:откр|включ|запуст|перей|покаж|зай|восстанови|верни|создай|создат|провер|нужн|нужен|мне нуж|проводник|калькулятор|блокнот|новый блокнот|окно |добавь|новая |еще вкладк|загля|в почт|снова открой|open |start |new tab|reopen)",
        s,
    ):
        if re.search("блокнот|notepad", s):
            return G.WRITE_NOTE if "объект" in s else G.NOTEBOOK
        if re.search("калькулятор|calculator", s):
            return G.CALCULATOR
        if re.search("проводник|explorer|мои файл|мои документ", s):
            return G.FILES
        if re.search("вкладк|tab", s) and re.search("закрыт|восстанов|верни|reopen", s):
            return G.REOPEN
        if re.search("вкладк|new tab", s) and (
            "объект" not in s or re.search("новую|пустую|создай", s)
        ):
            return G.NEW_TAB
        if re.search("почт|входящ|gmail|outlook|mail|inbox", s):
            return G.OPEN_MAIL
        if re.search("браузер|обозревател|хром|chrome|firefox|edge|browser", s):
            return G.OPEN_BROWSER
        if re.match("^(?:открой|перейди|выбери|open)", s):
            return G.CLICK
    if re.match(
        "^(?:щёлк|щелк|жми|клик|тыкни|ткни|нажми|выбери|тапни|click|tap |choose )", s
    ):
        return G.CLICK
    if g in (G.STOP, G.WAIT, G.ASK, G.CHESS, G.PLAY) and score > 0.55:
        return g
    if g in (G.REMEMBER, G.RECALL, G.FORGET, G.LEARN, G.NEXT):
        return G.CHAT
    if score > 0.65 and re.search(
        "откро|включ|запус|выдел|восстанов|введ|скопиру|копир|сделай|перей|подготов|созда|верни|запиш|черновик|письм|почт|входящ|наж|прокрут|вверх|вниз|папк|блокнот|шахмат|калькулятор|браузер|проводник|вкладк|встав|напиш|поиск|click|type|open|press|show|scroll|search|tab|copy|chess|browser|mail|inbox",
        s,
    ):
        return g
    return G.CHAT
