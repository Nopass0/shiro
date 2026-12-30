"""Differences between the general OCR pointer and the dedicated icon path."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shira import symbol
from shira.camera import Cancelled
from shira.glyphs import Glyphs

ROOT = Path(__file__).resolve().parents[1] / "models"


@pytest.mark.parametrize("soft", [True, False])
def test_excess_background_odds_gradient(soft):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from bench.stroke_fit import prevent_background_promotion

    teacher = torch.tensor(
        [[3.0, 0, -3], [5, 0, -2], [0, 1, -2], [4, 0, -2], [8, 0, -2]],
        requires_grad=True,
    )
    x = torch.tensor(
        [[0.1, 3, -2], [0, 1, -1], [0, 4, -2], [5, 0, -2], [5, 0, -2]],
        requires_grad=True,
    )
    y = torch.tensor([0, 1, 0, 0, 0])
    value = prevent_background_promotion(x, teacher, y, soft)
    value.backward()
    assert value.item() > 0 and teacher.grad is None
    assert x.grad[0, 0] < 0 < x.grad[0, 1]
    assert x.grad[1:].count_nonzero() == 0
    assert prevent_background_promotion(x, teacher, y + 1, soft).item() == 0


def test_encoder_loaded_once_and_independent():
    general = Glyphs(ROOT)
    old = general.net
    plain = symbol.SymbolPoint(ROOT / "window_symbol.npz", general)
    path = ROOT / "window_strokes.onnx"
    dedicated = symbol.SymbolPoint(ROOT / "window_symbol.npz", general, strokes=path)
    assert dedicated.limits == symbol.STROKES
    assert plain.limits == symbol.ORIGINAL
    frame = np.zeros((200, 400, 3), np.uint8)
    with pytest.raises(Cancelled):
        dedicated.suggest(frame, "search", lambda: True)
    assert dedicated.strokes == path and dedicated.cached is None
    assert dedicated.suggest(frame, "search") is None
    enc = dedicated.encoder
    assert isinstance(enc, symbol.StrokeEncoder) and enc.net is not old
    dedicated.clear()
    frame[:100] = 150
    dedicated.suggest(frame, "new")
    assert dedicated.encoder is enc and general.net is old and plain.encoder is general


def test_encoder_rejects_foreign_model(monkeypatch):
    from shira import ocr

    metadata = SimpleNamespace(custom_metadata_map={"labels": '["not-an-icon"]'})
    net = SimpleNamespace(get_modelmeta=lambda: metadata)
    monkeypatch.setattr(ocr, "session", lambda *a, **kw: net)
    with pytest.raises(ValueError, match="vocabulary"):
        symbol.StrokeEncoder(ROOT / "window_strokes.onnx")
