"""Pixel-only fallback with real local OCR, role, icon and detector weights."""

import base64
import io
from pathlib import Path

import pytest

from shira.actions import Actions
from shira.language import Element
from shira.memory import Memory

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".local/models"


def frame():
    pil = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    font = pytest.importorskip("PIL.ImageFont")
    for path in ("DejaVuSans.ttf", "segoeui.ttf", "arial.ttf"):
        try:
            typeface = font.truetype(path, 27)
            break
        except OSError:
            continue
    else:
        pytest.skip("A Cyrillic font is needed to render the test window")
    image = pil.new("RGB", (720, 360), "white")
    canvas = draw.Draw(image)
    for (x, y), label in [
        ((45, 55), "Сохранить"),
        ((380, 55), "Отмена"),
        ((45, 160), "Входящие"),
        ((400, 160), "Почта"),
    ]:
        canvas.rounded_rectangle(
            (x - 14, y - 8, x + 220, y + 45),
            radius=5,
            fill="#e4eef7",
            outline="#71859a",
        )
        canvas.text((x, y), label, font=typeface, fill="black")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return {
        "win": {
            "app": "example.exe",
            "title": "Документ",
            "class": "Main",
            "pid": 10,
            "handle": 20,
            "rect": [0, 0, 720, 360],
        },
        "focus": "none",
        "protected": False,
        "nodes": [],
        "via": "Окно",
        "pixels": base64.b64encode(output.getvalue()).decode("ascii"),
    }


@pytest.mark.skipif(
    not (BASE / "rec.onnx").is_file(), reason="Local OCR bundle required"
)
def test_real_pixel_grounding_and_protection():
    screen = frame()
    memory = Memory()
    try:
        actions = Actions(ROOT / "models", BASE, memory)
        locked = actions.begin("что на экране", {**screen, "protected": True})
        assert locked["status"] == "login" and actions.ground.vision is None
        # UIA may expose a single anonymous document over the full viewport.
        screen["nodes"] = [Element("", "entry").json()]
        result = actions.begin("Нажми «Сохранить»", screen)
        assert result["status"] == "confirm"
        action = result["action"]
        assert action["proof"] == "ocr" and action["op"] == 2
        assert action["label"] == "Сохранить"
        x, y = action["point"]
        assert 31 < x * 720 < 265 and 47 < y * 360 < 100
        assert len(actions.ground.vision) == 4
        assert memory.stats() == {"notes": 0, "skills": 0, "updates": 0}
        broken = {**screen, "pixels": "!!!"}
        assert actions.begin("Нажми «Сохранить»", broken)["status"] == "error"
    finally:
        memory.close()
