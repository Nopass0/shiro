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
