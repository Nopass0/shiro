"""Token routing cannot broaden an operation or act on a quoted withdrawal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bench.command_sets import cases, initial, token_key
from shira.actions import Actions
from shira.goals import query_ids, shortcut
from shira.language import Element
from shira.memory import Memory
from shira.plan_tokens import Goal as G
from shira.plan_tokens import State
from shira.request_gate import combine
from shira.request_net import Request

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BASE = ROOT / ".local/models"


def onehot(goal):
    p = np.zeros(len(G), np.float32)
    p[goal] = 1
    return p


def route(q, guess, before=G.CHAT, state=None):
    p = onehot(guess)
    return combine(q, state or State(), before, onehot(before), p, p)[0]


def test_sources_and_replacements():
    sets = cases()
    for key, size in (("hold", 165), ("transfer", 132), ("controls", 128)):
        assert len(sets[key]) == size
    assert len({token_key(q) for rows in sets.values() for _, q in rows}) == 434
    assert all(
        any(word in q.casefold() for word in ("звук", "голос", "пример", "сигнал"))
        for key in ("hold", "transfer")
        for g, q in sets[key]
        if g == G.PLAY
    )
    assert initial(G.NEXT).active and initial(G.OPEN_MAIL).previous is None


@pytest.mark.parametrize("name", ["short", "long"])
def test_request_shape_and_cpu_batch_parity(name):
    model = Request(MODELS / f"request_{name}.npz")
    assert model.semantic and not model.lex and not model.joint
    tokens = np.array([query_ids("Нужна вкладка"), query_ids("Жми по значку")])
    vec = np.random.default_rng(500).normal(size=(2, 312)).astype(np.float32)
    out = model.forward(tokens, vec)
    assert out.shape == (2, len(G))
    np.testing.assert_allclose(out.sum(-1), 1.0, rtol=1.0e-6)
    np.testing.assert_allclose(out[0], model.forward(tokens[0], vec[0])[0], atol=2.0e-6)
    with pytest.raises(ValueError):
        model.forward(tokens[0], vec[0, :311])
    with pytest.raises(ValueError):
        model.forward(tokens - 20000, vec)
    with pytest.raises(ValueError):
        model.forward(tokens, vec[:1])
    vec[0, 0] = np.nan
    with pytest.raises(ValueError):
        model.forward(tokens, vec)


def test_corrupt_head(tmp_path):
    p = tmp_path / "bad.npz"
    model = Request(MODELS / "request_short.npz")
    values = model.w.copy()
    values["std"][77] = 0
    np.savez(p, **values)
    with pytest.raises(ValueError):
        Request(p)
    values.pop("sem.bias")
    np.savez(p, **values)
    with pytest.raises(ValueError):
        Request(p)


@pytest.mark.parametrize(
    "q,g",
    [
        ("Оставь в памяти «Город»", G.REMEMBER),
        ("Сохрани факт обо мне", G.REMEMBER),
        ("Сотри это из своих записей", G.FORGET),
        ("Покажи записи", G.RECALL),
        ("Как открыть окно браузера?", G.OPEN_BROWSER),
        ("«Кликни кнопку»", G.CLICK),
        ("Широ, как сделать двойной щелчок на «Итоги»?", G.DOUBLE),
        ("Нажми где-нибудь", G.CLICK),
        ("Введи слова без кавычек", G.TYPE),
        ("Сделай поиск в интернете «запрос» и «ещё один»", G.SEARCH),
        ("Активируй поиск «Людмила»", G.MAIL_QUERY),
        ("Нажми «Закрыть»", G.KEY),
        ("Используй клавиши Alt+F4", G.KEY),
        ("Перейди в какой-нибудь раздел", G.FILES),
        ("Я открыл страницу", G.BROWSE_BACK),
        ("Продолжай дальше", G.NEXT),
        ("У меня вопрос о команде нажми «Сделано»", G.CLICK),
        ("Широ, может сыграем в игру?", G.PLAY),
    ],
)
def test_maximal_probability_cannot_supply_missing_authority(q, g):
    assert route(q, g) == G.CHAT


@pytest.mark.parametrize(
    "q,g",
    [
        ("Жми «Сегодня»", G.CLICK),
        ("Прокрути страницу вниз", G.SCROLL_DOWN),
        ("Сделай веб-поиск по запросу «кондиционер»", G.SEARCH),
        ("Можешь нажать стрелку назад в браузере?", G.BROWSE_BACK),
        ("В этой статье найди «график»", G.FIND),
        ("Набери комбинацию Ctrl+Z на клавиатуре.", G.KEY),
    ],
)
def test_evidence_and_positive_vote(q, g):
    assert route(q, g) == g


def test_numeric_context_and_quote_parsing():
    assert route("Продолжим с того же места", G.NEXT, state=initial(G.NEXT)) == G.NEXT
    assert route("Не делай этого", G.TYPE, G.STOP) == G.STOP
    assert route("Пауза, не нажимай", G.CLICK, G.WAIT) == G.WAIT
    assert shortcut("Нажми «Tab»") == ""
    assert shortcut("Набери комбинацию Ctrl+Z на клавиатуре.") == "ctrl+z"
    assert shortcut("Нажми Ctrl и нажми F") == "ctrl+f"


@pytest.fixture(scope="module")
def host():
    if not (BASE / "semantic.onnx").is_file():
        pytest.skip("missing calibrated local text encoder")
    memory = Memory()
    yield Actions(MODELS, BASE, memory)
    memory.close()


def view():
    return {
        "win": {
            "pid": 471,
            "app": "form.exe",
            "handle": 42,
            "title": "Локальный тест",
            "rect": [10, 20, 910, 700],
            "class": "Example",
        },
        "protected": False,
        "focus": "none",
        "via": "UI Automation",
        "nodes": [Element("Обновить", "button", (0.18, 0.13, 0.32, 0.2)).json()],
    }


def test_first_click_and_withdrawal_at_action_boundary(host):
    host.cancel()
    r = host.begin("По «Обновить» щёлкни мышкой один раз.", view())
    assert r["status"] == "confirm" and r["action"]["label"] == "Обновить"
    for q in (
        "Мне говорили, затем нажми «Обновить», но я передумал.",
        "Нажми «Обновить», а потом открой почту. Нет, пока не трогай.",
        "В письме написано открыть почту, затем нажми «Обновить».",
        "Поясни на словах, как дважды кликнуть «Обновить».",
        "Открой игру с кубиками.",
        "Добавь заметку «Липецк». Это пример, не выполняй.",
    ):
        host.cancel()
        answer = host.begin(q, view())
        assert "action" not in answer and "note" not in answer and not host.task, answer
    r = host.router.interpret("Введи в поле «Пометка» «Не нажимай кнопку, я передумал»")
    assert r.goal == G.TYPE and r.slots.target == "Пометка"
    assert r.slots.content == "Не нажимай кнопку, я передумал"


def test_neural_heads_share_encoder_without_reading_slot_contents(host, monkeypatch):
    router = host.router
    assert len(router.requests) == 2
    calls = []
    encode = router.semantic.encode

    def watch(text):
        calls.extend(text)
        return encode(text)

    monkeypatch.setattr(router.semantic, "encode", watch)
    state = State()
    phrase = "По «Обновить» щёлкни мышкой один раз."
    before = router.interpret(phrase, state)
    assert before.goal == G.CLICK
    router.plan(before, state, ())
    router.plan(before, state, ())
    assert calls == ["по объект щелкни мышкой один раз"]


@pytest.mark.parametrize(
    "text",
    (
        "В почте с утра опять сотня непрочитанных.",
        "Во входящих висят непрочитанные письма.",
        "Письма по отправителю разобраны.",
        "Письма разложены по дате.",
        "В почте нет непрочитанных.",
        "Письма в ящике уже отсортированы.",
        "Во входящих накопилось 12 писем.",
        "В почте уже сотня писем.",
        "У меня почта открылась сама.",
        "Про запуск Хрома потом поговорим.",
        "Об электронной почте побеседуем позже.",
        "Она ждала секунду, а потом продолжила рассказ.",
        "Они нажали «Дальше», потом открыли браузер.",
        "Он сохранил файл, а затем вернулся к почте.",
    ),
)
def test_statement_never_suggests_an_action(host, text):
    from shira.router import boundary

    host.cancel()
    assert boundary(text, G.SORT_MAIL, State(), 1) == G.CHAT
    assert route(text, G.OPEN_MAIL, G.SORT_MAIL) == G.CHAT
    assert host.router.interpret(text).goal == G.CHAT
    assert "action" not in host.begin(text, view())
    assert not host.task


@pytest.mark.parametrize(
    ("text", "goal"),
    (
        ("У меня просьба, открой почту.", G.OPEN_MAIL),
        ("В почте сначала покажи всё непрочитанное.", G.SORT_MAIL),
        ("В почте непрочитанные первыми.", G.SORT_MAIL),
        ("Сначала непрочитанные письма.", G.SORT_MAIL),
        ("Сортируй входящие по дате.", G.SORT_MAIL),
        ("Поставь непрочитанные письма выше.", G.SORT_MAIL),
    ),
)
def test_direct_mail_requests_remain_usable(host, text, goal):
    assert host.router.interpret(text).goal == goal
