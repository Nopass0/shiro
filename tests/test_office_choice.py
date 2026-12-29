"""Модель получает только картинку формы и короткую фразу."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from integrations.office.choices import Caption, Choice, Policy

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    return Choice(ROOT / "models")


def box(name, y):
    return Caption(42, y, name, 0.99)


def targets(result):
    return {(h["x"], h["y"]) for h in result["hits"]}


def test_terms_exclusions_and_duplicate_requests(model):
    rows = [
        box("Сумма, ₽", 28),
        box("Заказов", 62),
        box("Объём", 82),
        box("Номер", 114),
    ]
    assert targets(
        model.policy.choose(rows, "Сверь заказы и сумму, но пропусти объём")
    ) == {(42, 28), (42, 62)}
    assert targets(model.policy.choose(rows, "Без заказов посчитай сумму")) == {
        (42, 28)
    }
    assert targets(
        model.policy.choose(rows, "Не трогай объём, посчитай сумму и сумму")
    ) == {(42, 28)}
    assert targets(model.policy.choose(rows, "Только номер")) == {(42, 114)}


def test_no_partial_or_conflicting_work(model):
    rows = [box("Доход", 13), box("Взносы", 22), box("Расход", 34)]
    for phrase in (
        "доход или расход",
        "все кроме дохода",
        "не выбирай доход",
        "без дохода",
        "сверь доход, но пропусти доход",
        "возьми доход и зарплату",
        "сверь полный отчёт",
        "и " * 65 + "доход",
    ):
        assert not targets(model.policy.choose(rows, phrase)), phrase
    assert not targets(model.policy.choose(rows + [box("Дохoд", 87)], "Посчитай доход"))
    assert not targets(model.policy.choose([Caption(12, 6, "Доход", 0.51)], "Доход"))
    assert not targets(model.policy.choose([box("План 9", 33)], "План 8"))
    assert not targets(model.policy.choose([], "Доход"))


def painted(rows):
    # Windows и Linux используют один и тот же шрифт приложения.
    image = Image.new("RGB", (320, 182), "#ffffff")
    draw = ImageDraw.Draw(image)
    face = ImageFont.truetype(str(ROOT / "assets/fonts/NotoSans-Regular.ttf"), 20)
    for label, x, y in rows:
        draw.rectangle((x - 10, y - 10, x + 10, y + 10), outline="#60626a", width=2)
        draw.text((x + 23, y), label, fill="#121320", anchor="lm", font=face)
    ok, png = cv2.imencode(".png", np.asarray(image)[:, :, ::-1])
    assert ok
    return png.tobytes()


def test_both_readers_follow_text(model):
    for i in range(3):
        coords = [(98, 39), (20, 83), (72, 132)]
        rows = [
            ("Заказов" if j == i else ("Объём" if j == (i + 1) % 3 else "Сумма"), *xy)
            for j, xy in enumerate(coords)
        ]
        png = painted(rows)
        reply = model(png, "Только заказы")
        assert reply["reason"] == "ok"
        (hit,) = reply["hits"]
        assert abs(hit["x"] - coords[i][0]) <= 2 and abs(hit["y"] - coords[i][1]) <= 2


def test_rejects_extra_channels_and_invalid_png(model):
    for data in (b"", b"fake" * 100, painted([])[:16] + b"\xff" * 8):
        with pytest.raises(ValueError):
            model(data, "Сумма")
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys, runpy; sys.path.insert(0, '.'); runpy.run_module('integrations.office.choices',run_name='__main__')",
        ],
        input=b'{"png":"abc","query":"abc","coords":[9,18]}\n',
        cwd=ROOT,
        capture_output=True,
        timeout=20,
        check=True,
    )
    assert json.loads(run.stdout) == {"reason": "invalid", "hits": []}


def test_weights_not_an_empty_placeholder():
    policy = Policy(ROOT / "models/office_choice.npz")
    assert len(policy.weights) == 8
    for array in policy.weights.values():
        assert array.shape and np.isfinite(array).all() and np.any(array)


def test_accept_new_inflections_and_distinct_suffix_numbers(model):
    rows = [
        box("Фаза 1", 100),
        box("Фаза 2", 140),
        box("Фаза 3", 180),
        box("Сумма", 220),
    ]
    assert targets(model.policy.choose(rows, "Нужна фаза 2, не фаза 3")) == {(42, 140)}
    assert targets(model.policy.choose(rows, "Сумма не нужна, фаза 1 нужна")) == {
        (42, 100)
    }
    assert targets(model.policy.choose(rows, "Хочу сумму, не фаза 1")) == {(42, 220)}
    assert not targets(model.policy.choose(rows, "Мне нужна фаза 4"))


def test_review_follows_reordering_retries_reset_and_does_not_undo_marks(model):
    from types import SimpleNamespace

    from integrations.office.review import Review

    first = Caption(36, 40, "Ремонт", 0.98)
    second = Caption(34, 60, "Касса", 0.98)
    moved = Caption(18, 89, "Ремонт", 0.98)
    checked = Caption(18, 89, "Ремонт", 0.98, checked=True)
    complete = Caption(34, 60, "Касса", 0.98, checked=True)
    view = [first, second]
    vision = SimpleNamespace(scan=lambda _image: view, policy=model.policy)
    frame = np.full((144, 240, 3), 228, np.uint8)
    task = Review(vision, "Сверь ремонт и кассу")
    assert task.next(frame).x == 36
    view[:] = [second, moved]
    assert task.next(frame).x == 18
    view[:] = [second, checked]
    assert task.next(frame).y == 60
    view[:] = [complete, checked]
    assert task.next(frame).state == "done"
    assert Review(vision, "Сверь ремонт и кассу").next(frame).state == "already_set"
    view[:] = [first, second]
    repeated = Review(vision, "Сверь ремонт и кассу")
    assert [repeated.next(frame).state for _ in range(3)] == [
        "click",
        "click",
        "stalled",
    ]
    changed = Review(vision, "Сверь ремонт и кассу")
    assert changed.next(frame).state == "click"
    view.append(Caption(11, 71, "Премия", 0.99, checked=True))
    assert changed.next(frame).state == "unexpected"


@pytest.mark.parametrize("offset", [0, 1])
def test_focus_xor_removes_only_alternating_pixels_and_preserves_ink(offset):
    from integrations.office.review import without_focus

    original = np.full((63, 132, 3), 243, np.uint8)
    original[17:31, 44:47] = 22
    image = original.copy()
    yy, xx = np.indices(image.shape[:2])
    border = (((xx == 20) | (xx == 96)) & (yy >= 8) & (yy <= 29)) | (
        ((yy == 8) | (yy == 29)) & (xx >= 20) & (xx <= 96)
    )
    image[border & ((xx + yy) % 2 == offset)] ^= 255
    assert np.array_equal(without_focus(image), original)
    assert np.array_equal(without_focus(original), original)
    assert not np.array_equal(original, image)


def test_reread_needs_two_readings_and_keeps_the_state_and_number(model, monkeypatch):
    from dataclasses import replace

    image = painted([("План 5", 44, 42)])
    frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    observed = Caption(44, 42, "Ппан 5", 0.88, checked=True, bounds=(34, 32, 55, 53))
    answers = iter(["План 6"] * 3 + ["Плин 5"] + ["План 5"] * 2 + ["План 5 ₽"] * 4)

    def projected(_gray, boxes, _cancel, *, height):
        assert len(boxes) == 1
        return [(next(answers), 0.95)]

    monkeypatch.setattr(model.address.ocr, "_read", projected)
    cache = {}
    (enriched,) = model.reread(frame, [observed], cache)
    assert enriched == replace(observed, variants=(("План 5", 0.95),))
    assert len(cache) == 1
    # Новый центр и состояние при тех же самых пикселях текста.
    moved = replace(observed, x=61, y=62, bounds=(51, 52, 72, 73), checked=False)
    shifted = np.roll(frame, (20, 17), axis=(0, 1))
    (continued,) = model.reread(shifted, [moved], cache)
    assert continued == replace(moved, variants=enriched.variants)
    assert len(cache) == 1
    changed = shifted.copy()
    changed[62:65, 98:101] = 120
    monkeypatch.setattr(
        model.address.ocr,
        "_read",
        lambda gray, boxes, cancel, *, height: [("План 5", 0.65)],
    )
    (updated,) = model.reread(changed, [moved], cache)
    assert not updated.variants
    assert len(cache) == 2


def test_repeated_press_is_a_failure_even_when_every_target_is_allowed(tmp_path):
    from bench.office_choices_native import summary
    from bench.office_choices_summary import inspect

    names = ["0.png", "1.png", "2.png"]
    for name in names:
        (tmp_path / name).write_bytes(painted([]))
    row = {
        "wanted": ["Правка", "Отчёт"],
        "actual": [],
        "mode": "steady",
        "style": ["Test"],
        "pressed": ["Правка", "Правка"],
        "steps": [
            {"frame": name, "state": "click" if j < 2 else "stalled", "ms": 5}
            for j, name in enumerate(names)
        ],
        "ok": False,
        "wrong": 0,
    }
    report = {
        "scenarios": [row],
        "summary": summary([row]),
        "renderer": "trial",
        "build": "",
        "seed": 1,
        "weights": {},
    }
    (tmp_path / "result.json").write_text(json.dumps(report))
    stats = inspect(tmp_path)
    assert stats["duplicate_target_presses"] == 1
    assert stats["beyond_budget"] == 0
    assert stats["summary"]["exact"] == 0
    assert stats["failure_reasons"] == {"stalled": 1}
    row["ok"] = True
    report["summary"] = summary([row])
    (tmp_path / "result.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="расходится"):
        inspect(tmp_path)


def test_local_letter_and_unit_reader_needs_both_networks(model, monkeypatch):
    reader = model.initial
    assert reader is not None
    patch = np.full((16, 60), 239, np.uint8)
    assert reader.classify(patch) == ("", 0.0)
    words = (("ложки", 0.96), ("ложки", 0.95))
    monkeypatch.setattr(reader, "classify", lambda *_a, **_kw: ("к", 0.996))
    assert reader.variants(patch, "ложки", words) == (("кожки", 0.996),)
    assert not reader.variants(patch, "ложки", words[:1])
    assert not reader.variants(patch, "ложки 4", words)
    monkeypatch.setattr(reader, "classify", lambda *_a, **_kw: ("5", 0.999))
    index = (("ряд 5", 0.95), ("ряд 5", 0.96))
    assert reader.variants(patch, "ряд $", index) == (("ряд 5", 0.999),)
    assert not reader.variants(patch, "ряд $", index[:1])
    assert not reader.variants(patch, "ряд 6", index)
    assert not reader.variants(patch, "ряд 15", index)
    assert not reader.variants(patch, "ряд $", (("ряд 6", 0.99),) * 2)
    assert not reader.variants(patch, "ряд$ ", index)
    monkeypatch.setattr(reader, "classify", lambda *_a, **_kw: ("5", 0.994))
    assert not reader.variants(patch, "ряд $", index)


def test_shortlist_only_limits_extra_readings_not_the_candidates(model):
    from integrations.office.choices import shortlist

    rows = [
        box(label, 20 * j)
        for j, label in enumerate(
            ("Лежурства", "Склад", "Налог", "Участок", "Кредит", "Обеды")
        )
    ]
    assert shortlist("Дежурства и налог", rows) == {0}
    assert not shortlist("Налог", rows)
    assert set(range(len(rows))) == shortlist(None, rows)
    assert not model.policy.choose(rows + [box("Налог", 155)], "Налог")["hits"]


def test_separate_character_recognition_uses_pixels_and_is_invertible(model):
    face = ImageFont.truetype(str(ROOT / "assets/fonts/NotoSans-Regular.ttf"), 24)
    for glyph in ("Б", "В", "К", "М", "Р", "С", "Т", "Ф"):
        patch = Image.new("L", (90, 35), 255)
        draw = ImageDraw.Draw(patch)
        draw.text((4, 1), glyph, fill=0, font=face)
        draw.text((45, 1), "8", fill=0, font=face)
        image = np.array(patch)
        for data in (image, 255 - image):
            assert model.initial.classify(data)[0] == glyph.lower()
            assert model.initial.classify(data, last=True)[0] == "8"


def test_role_window_is_invariant_to_caption_length(model):
    from integrations.office.choices import clauses, context

    for form in (
        "{a} и {b} нужны",
        "{a} и {b} не нужны",
        "Выбери {a}, но не {b}",
        "Пропусти {b}, учти {a}",
        "Мне нужны {b}, {a} и фон, а заказы не бери",
        "Только {b} и {a}. Пропусти заказ",
        "Не бери {a} и {b}, выбери заявки",
    ):
        contexts = []
        for a in ("версия", "номер версии", "номер версии 7"):
            for b in ("код", "код 01", "товарный код 01", "код товара группы 12"):
                _, codes, groups = clauses(form.format(a=a, b=b))
                contexts.append(np.stack([context(codes, group) for group in groups]))
        assert all(np.array_equal(before, contexts[0]) for before in contexts), form

    rows = [box("Код 10", 45), box("Код 01", 82), box("Версия", 123)]
    assert targets(model.policy.choose(rows, "Версия и код 01 нужны")) == {
        (42, 82),
        (42, 123),
    }
    assert not targets(model.policy.choose(rows, "Версия и код 01 не нужны"))
    assert targets(
        model.policy.choose(rows, "Версия и код 01 не нужны. Нужен код 10")
    ) == {(42, 45)}


def test_explicit_money_unit_and_number_parts_are_never_discarded(model):
    rows = [
        box(label, 10 * (i + 1))
        for i, label in enumerate(
            (
                "Цена, ₽",
                "Цена €",
                "Цена $",
                "Налог %",
                "Акт 1.2",
                "Акт 1,2",
                "Акт 12",
                "Акт 1 2",
                "Код 01",
                "Код 1",
                "Код -1",
                "Бонусы",
                "Акт 1/2",
                "Акт 1-2",
            )
        )
    ]

    def check(q, ids):
        out = model.policy.choose(rows, q)
        assert targets(out) == {(42, y) for y in ids}, (q, out)
        return out

    check("Сверь цену, ₽ и бонусы", [10, 120])
    check("Покажи цену в рублях", [10])
    check("Цена RUB", [10])
    check("Цена в евро и цена $", [20, 30])
    check("Пропусти цену ₽, выбери цену $", [30])
    check("Налог в процентах", [40])
    check("Акт 1.2 и акт 1,2", [50, 60])
    check("Акт 12 и акт 1 2", [70, 80])
    check("Код 01, код 1 и код −1", [90, 100, 110])
    check("Акт 1/2 и акт 1-2", [130, 140])
    hit = check("Цена €", [20])["hits"][0]
    assert hit["unit"] == "€"
    for q in (
        "цена",
        "Цена %",
        "Цена £",
        "Цена ₽ $",
        "$ цена",
        "Цена ₸",
        "Акт 1:2",
        "Цена € и налог ₽",
        "Выбери налог в рублях",
        "Проверь бонусы в долларах",
    ):
        check(q, [])
    for q in ("Цена в долларах", "Цена €", "Цена %", "Цена ¥"):
        assert not targets(model.policy.choose(rows[:1], q)), q
    assert targets(model.policy.choose(rows[:1], "цена")) == {(42, 10)}


def test_unchanged_label_does_not_allow_switching_the_currency_in_flight(model):
    from types import SimpleNamespace

    from integrations.office.review import Review

    view = [box("Премия €", 20)]
    fake = SimpleNamespace(scan=lambda _image: view, policy=model.policy)
    task = Review(fake, "Премия")
    frame = np.full((98, 160, 3), 218, np.uint8)
    assert task.next(frame).state == "click"
    view[0] = box("Премия ₽", 20)
    assert task.next(frame).state == "changed"
    assert not targets(model.policy.choose(view, "Премия в евро"))


def test_scope_orders_and_missing_cells_do_not_allow_partial_commands(model):
    from itertools import permutations

    labels = (
        "Бюджет",
        "Аванс",
        "План 09",
        "Код",
        "Маршрут",
        "Курс",
        "Налог",
        "Счёт ₽",
        "Счёт €",
    )
    rows = [box(name, i + 1) for i, name in enumerate(labels)]
    for a, b, c in permutations(labels[:3]):
        for template in (
            "{a}, {b} и {c} нужны, код, маршрут и курс не нужны",
            "Код, маршрут и курс не нужны, {a}, {b} и {c} нужны",
            "Отметь {a}, {b} и {c}, код, маршрут и курс исключи",
            "Пожалуйста, добавь {a}, {b} и {c}, но код, маршрут и курс не включай",
        ):
            cmd = template.format(a=a, b=b, c=c)
            response = model.policy.choose(rows[::-1], cmd)
            assert targets(response) == {(42, 1), (42, 2), (42, 3)}, cmd
            assert not targets(model.policy.choose(rows[1:], cmd)), cmd
            assert not targets(model.policy.choose([*rows, box(a, 459)], cmd)), cmd

    query = "Выбери счёт в рублях. Код и аванс не трогай. Добавь курс"
    assert targets(model.policy.choose(rows, query)) == {(42, 8), (42, 6)}
    assert not targets(model.policy.choose(rows, query + ". Пропусти курс"))
    assert not targets(model.policy.choose(rows, "Бюджет, налог, код и курс не нужны"))
    assert not targets(model.policy.choose(rows, "Нужны код или бюджет, курс и налог"))


def test_scope_depends_on_grammar_only_and_respects_boundaries():
    from integrations.office.choices import clauses
    from integrations.office.scope import syntax_groups

    q = "Сверь поле 09, сектор и номер. Убери тип работ и дату"
    p = "Покажи баланс, объём продаж и акт 05. Исключи номер и имя"
    left, right = (np.stack(syntax_groups(*clauses(s))) for s in [q, p])
    assert left.shape == right.shape == (5, 308)
    assert np.array_equal(left, right)
    assert np.array_equal(left[0], left[2])
    assert not np.array_equal(left[2], left[4])
    assert np.array_equal(left[3], left[4])


def test_batched_secondary_reading_preserves_candidates(model):
    rows = [
        Caption(10, 31, "Баюанс", 0.69, (("Баланс", 0.99), ("Валанс", 0.97))),
        Caption(10, 62, "Отдел", 0.99),
        Caption(10, 93, "Бпок", 0.75, (("Блок", 0.95),)),
    ]
    assert targets(model.policy.choose(rows, "Сверь блок и баланс")) == {
        (10, 31),
        (10, 93),
    }
    assert not targets(
        model.policy.choose(rows + [box("Баланс", 133)], "Блок и баланс")
    )
    assert not targets(model.policy.choose(rows, "Сверь баланс и отмечай неизвестное"))


def test_bounded_session_reads_fresh_pixels_and_joins_replies_to_requests():
    import base64
    import hashlib
    import io

    from integrations.office.choices import session

    a = painted([("Сумма", 34, 35), ("Возвраты", 71, 103)])
    b = painted([("Возвраты", 34, 35), ("Сумма", 71, 103)])

    def packet(image, query="Сверь сумму"):
        return json.dumps(
            {"png": base64.b64encode(image).decode(), "query": query}
        ).encode("ascii")

    sent = [
        packet(a),
        packet(b),
        packet(a, "Сверь возвраты"),
        packet(a),
        b'{"extra":true}',
    ]
    dest = io.BytesIO()
    session(io.BytesIO(b"\n".join([*sent, packet(b), b""])), dest)
    answers = dest.getvalue().splitlines()
    assert len(answers) == len(sent)
    result = []
    for data, line in zip(sent, answers, strict=True):
        key, _, reply = line.partition(b" ")
        assert key.decode("ascii") == hashlib.sha256(data).hexdigest()
        result.append(json.loads(reply))
    assert result[-1] == {"hits": [], "reason": "invalid"}
    assert all(x["reason"] == "ok" for x in result[:-1])
    assert result[0] == result[3]
    assert targets(result[0]) != targets(result[1])
    assert targets(result[1]) == targets(result[2])
    dest = io.BytesIO()
    session(io.BytesIO(packet(a)), dest)
    assert dest.getvalue() == b""


def test_session_releases_weights_at_message_cap(monkeypatch):
    import io

    import integrations.office.choices as module

    class Stub:
        address = None

        def __call__(self, payload, query):
            return {"reason": "missing", "hits": []}

    monkeypatch.setattr(module, "Choice", Stub)
    dest = io.BytesIO()
    packet = b'{"png":"YQ==","query":"test"}\n'
    module.session(io.BytesIO(packet * 34), dest)
    assert len(dest.getvalue().splitlines()) == 32
