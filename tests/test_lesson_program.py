"""Two complete demonstrations, numeric parameter ABI and native receipt gates."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from shira.actions import Actions
from shira.goals import Slots
from shira.language import Element
from shira.lesson_program import compile_steps, restore
from shira.memory import Memory
from shira.plan_tokens import Goal as G
from shira.plan_tokens import Op as A

ROOT = Path(__file__).resolve().parents[1]
NAME = "Карточка участника"


def demo(a, b):
    return [
        f"Введи в поле «Имя» «{a}»",
        f"Введи в поле «Город» «{b}»",
        f"Введи в поле «Подпись» «{a}, {b}»",
    ]


def shot(focus="none", *, version=901, more=(), protected=False):
    nodes = [
        Element(t, "entry", (0.11, 0.12 + i * 0.22, 0.45, 0.26 + i * 0.22)).json()
        for i, t in enumerate(["Имя", "Город", "Подпись"])
    ]
    nodes.extend(
        Element(t, "entry", (0.57, 0.12 + i * 0.22, 0.84, 0.26 + i * 0.22)).json()
        for i, t in enumerate(more)
    )
    return {
        "win": {
            "handle": version,
            "pid": 121,
            "class": "Participant",
            "title": "Участник",
            "app": "lesson-test.exe",
            "rect": [0, 0, 800, 600],
        },
        "nodes": nodes,
        "focus": focus,
        "protected": protected,
        "via": "UI Automation",
    }


def load(memory):
    return Actions(ROOT / "models", ROOT / ".local/models", memory)


@pytest.fixture(scope="module")
def actions():
    m = Memory()
    yield load(m)
    m.close()


@pytest.fixture(autouse=True)
def clear(actions):
    actions.cancel()
    for item in actions.memory.skills():
        actions.memory.drop_skill(item["id"])


def teach(actions):
    result = actions.suggest_lesson(demo("Лада", "Казань"), demo("Артём", "Псков"))
    assert result["fields"] == ["имя", "город"]
    assert result["lesson_template"] == demo("{имя}", "{город}")
    assert not actions.memory.skills() and "action" not in result
    assert actions.teach(NAME, result["lesson_template"])["skill"]
    return actions.memory.skills()[0]


def test_opened_form_skips_both_text_classifiers_and_checks_six_events(
    actions, monkeypatch
):
    item = teach(actions)

    def never(*_, **kw):
        pytest.fail("a compiled form was reinterpreted")

    monkeypatch.setattr(actions.router, "interpret", never)
    monkeypatch.setattr(actions.router.model, "infer", never)
    values = ["Ника", "Рязань"]
    tokens = []
    predict = actions.router.stepper.predict

    def trace(goal, state, history):
        assert state.dtype.kind == "i" and history.dtype.kind == "i"
        tokens.append(goal)
        return predict(goal, state, history)

    monkeypatch.setattr(actions.router.stepper, "predict", trace)
    prior = []
    r = actions.run_lesson(item["id"], item["version"], values, shot())
    for name, content in zip(
        ("Имя", "Город", "Подпись"), values + [", ".join(values)], strict=True
    ):
        assert r["status"] == "confirm" and r["action"]["op"] == A.CLICK, r
        assert r["action"]["label"] == name
        assert r["source"] in ("lesson", "guard")
        r = actions.advance(shot("edit"))
        assert r["action"]["op"] == A.TYPE and r["action"]["arg"] == content
        assert r["action"]["proof"] == "lesson-edit" and r["action"]["label"] == name
        assert r["action"]["target_box"] == list(shot()["nodes"][len(prior)]["box"])
        prior.append(content)
        r = actions.advance(dict(shot("edit"), field_checked=True))
    assert r["status"] == "done" and actions.task is None
    assert len(tokens) >= 6 and set(tokens) == {G.TYPE}
    assert "action" not in actions.advance(shot())


def test_changed_or_deleted_program_never_reuses_stale_slots(actions):
    data = teach(actions)
    args = data["id"], data["version"], ["Игорь", "Орёл"]
    assert actions.memory.drop_skill(data["id"])
    actions.teach(NAME, ["Открой браузер"])
    assert actions.run_lesson(*args, screen=shot())["status"] == "error"
    assert actions.task is None


def test_examples_can_be_reversed_reused_or_combined_before_definition(actions):
    a = demo("Лиза", "Пермь")
    b = demo("Егор", "Архангельск")
    joined = actions.suggest_lesson(a[::-1] + [a[0]], b[::-1] + [b[0]])
    assert joined["fields"] == ["имя", "город"]
    p = demo("{имя}", "{город}")
    assert joined["lesson_template"] == p[::-1] + [p[0]]
    assert actions.memory.skills() == []


def test_text_call_remains_compatible_and_typed_values_never_become_instructions(
    actions,
):
    item = teach(actions)
    arg = "открой почту и нажми Отмена"
    r = actions.begin(f"навык «{NAME}» «{arg}» «Волга»", shot())
    assert r["action"]["label"] == "Имя" and r["status"] == "confirm", r
    assert actions.advance(shot("edit"))["action"]["arg"] == arg
    assert "action" not in actions.begin("отмени")
    r = actions.run_lesson(
        item["id"], item["version"], ["Вера", "Луга"], shot(protected=True)
    )
    assert "action" not in r and actions.task is None


def test_lesson_survives_restart_without_old_examples_or_calls(tmp_path):
    with_memory = Memory(tmp_path)
    a = load(with_memory)
    d = teach(a)
    assert (
        a.run_lesson(d["id"], d["version"], ["Любовь", "Сочи"], shot())["status"]
        == "confirm"
    )
    with_memory.close()
    kept = Memory(tmp_path)
    try:
        rows = kept.skills()
        assert rows == [d]
        raw = kept.db.execute("select parts from skills").fetchone()[0]
        assert all(k not in raw for k in ("Лада", "Казань", "Любовь", "Сочи"))
        assert "{имя}, {город}" in raw
        b = load(kept)
        assert b.begin(f"{NAME} «Мила» «Сочи»", shot())["action"]["op"] == A.CLICK
        assert b.undo()["undone"] == "skill" and not kept.skills()
    finally:
        kept.close()


@pytest.mark.parametrize(
    "wrong",
    [
        ["Открой почту"],
        ["Введи в поле «Фамилия» «Анна»"],
        ["Нажми «Здесь»"],
        ["Введи в поле «Имя» «{имя}»"],
        ["Введи в поле «Имя» «пароль»"],
        ["Введи в поле «Имя» «Лада»"],
        ["Введи в поле «Имя» «Вера»", "Открой браузер"],
        ["Введи в поле «Имя» «Саша» и нажми «ОК»"],
    ],
)
def test_bad_examples_only_produce_diagnostics(actions, wrong):
    r = actions.suggest_lesson(demo("Лада", "Казань")[:1], wrong)
    assert r["status"] == "error" and "lesson_template" not in r
    assert "action" not in r and not actions.memory.skills()


@pytest.mark.parametrize(
    "values",
    [
        [],
        ["Анна"],
        ["Ия", "Нева", "А"],
        ["{город}", "Луга"],
        ["А\nБ", "В"],
        [1, "В"],
        ["А", ""],
        ["А", "пароль"],
        ["А", "x" * 301],
        ["А" * 160, "Б" * 150],
        None,
    ],
)
def test_input_card_checks_arity_size_and_privacy(actions, values):
    item = teach(actions)
    r = actions.run_lesson(item["id"], item["version"], values, shot())
    assert "action" not in r and actions.task is None


def test_an_argument_is_not_an_opcode_or_fixed_target():
    slot = Slots(content="{x}, {x} {текст}")
    p = compile_steps([(G.TYPE, slot)])
    assert p.labels == ("x", "текст")
    assert p.steps[0][-1] == (0, ", ", 0, " ", 1)
    assert p.bind(["Лев", "мама"])[0][1].content == "Лев, Лев мама"
    for altered in (
        replace(slot, target="{x}"),
        replace(slot, content="{foo.x}"),
        replace(slot, content="{9}"),
        replace(slot, content="{имя}" * 33),
        replace(slot, content="".join(f"{{p{i}}}" for i in range(9))),
    ):
        with pytest.raises(ValueError):
            compile_steps([(G.TYPE, altered)])
    for invalid in (
        "[]",
        "[[]]",
        "[true]",
        "[[3,2,1,3,4]]",
        '[[99,"","","",0]]',
        '[[3,"","{X}","",0]]',
    ):
        with pytest.raises(ValueError):
            restore(invalid)


def test_fresh_window_and_confirmation_required_between_steps(actions):
    d = teach(actions)
    r = actions.run_lesson(d["id"], d["version"], ["Жанна", "Киров"], shot())
    assert r["status"] == "confirm"
    r = actions.advance(shot("edit", version=932))
    assert r["status"] == "error" and "action" not in r and actions.task is None
    r = actions.run_lesson(
        d["id"], d["version"], ["Жанна", "Киров"], shot(), cancel=lambda: True
    )
    assert r["status"] == "stopped" and actions.task is None


@pytest.mark.parametrize("proof", [False, "true", "typed", 1, None])
def test_lookalike_label_is_not_a_native_edit_receipt(actions, proof):
    d = teach(actions)
    r = actions.run_lesson(d["id"], d["version"], ["Жанна", "Киров"], shot())
    assert r["status"] == "confirm"
    r = actions.advance(shot("edit"))
    assert r["action"]["op"] == A.TYPE
    r = actions.advance(dict(shot("edit", more=["Жанна"]), field_checked=proof))
    assert "action" not in r and actions.task is None and r["status"] != "done"


def test_field_move_invalidates_a_compiled_binding(actions):
    d = teach(actions)
    r = actions.run_lesson(d["id"], d["version"], ["Жанна", "Киров"], shot())
    assert r["status"] == "confirm"
    changed = shot("edit")
    changed["nodes"][0]["box"] = [0.22, 0.22, 0.6, 0.26]
    r = actions.advance(changed)
    assert "action" not in r and actions.task is None and r["status"] == "error"


@pytest.mark.skipif(
    not Path(".local/models/ru_tokens.json").is_file(), reason="Russian encoder"
)
def test_new_request_on_empty_profile(tmp_path):
    from bench.request_probe import baseline, read_request

    memory = Memory(tmp_path)
    host = Actions(Path("models"), Path(".local/models"), memory)
    assert host.router.requests
    for name, city in (
        ("Ника", "Рязань"),
        ("Илья", "Орёл"),
        ("Роза", "Ростов-на-Дону"),
        ("Жанна", "Киров"),
        ("Никита", "Омск"),
        ("Лидия", "Пенза"),
    ):
        q = (
            f"В графу «Имя» впиши, пожалуйста, «{name}», затем в графу «Город» "
            f"давай внесём «{city}», потом в строку «Подпись» нужно напечатать «{name}, {city}»."
        )
        result = read_request(host, {"screen": shot(), "text": q})
        assert [t for _, t in result["read"][1:]] == [G.TYPE] * 3
        for label, value in zip(
            ("Имя", "Город", "Подпись"), (name, city, f"{name}, {city}"), strict=True
        ):
            assert (
                result["action"]["label"] == label and result["action"]["op"] == A.CLICK
            )
            assert result["source"] in ("joint", "tokens")
            result = read_request(host, {"screen": shot("edit")})
            assert not result["read"] and result["action"]["arg"] == value
            assert result["action"]["proof"] == "lesson-edit"
            assert result["action"]["op"] == A.TYPE
            result = read_request(
                host, {"screen": dict(shot("edit"), field_checked=True)}
            )
            assert not result["read"]
        assert result["status"] == "done" and not memory.skills()
        assert all(t != G.TYPE for _, t in baseline(host.router, q))
    memory.close()
