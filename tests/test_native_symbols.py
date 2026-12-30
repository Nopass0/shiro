from bench.native_symbols import ask, items, summary
from bench.native_symbols_data import APPLICATION, QUESTIONS
from shira.symbol import requested


def test_native_coverage():
    assert len(set(APPLICATION.values())) == len(QUESTIONS) == 56
    assert all(requested(q) == key for key, q in QUESTIONS.items())
    singles = set()
    for i in range(30):
        grid, qs, size = items(i)
        assert len(grid) == 30 and len(set(grid)) == 29
        assert len(set(qs)) == 9
        assert sorted(grid.count(k) for k in qs) == [0, 0, 1, 1, 1, 1, 1, 1, 2]
        assert (grid, qs) == items(i - i % 3)[:2] and size in (16, 23, 30)
        singles.update(k for k in qs if grid.count(k) == 1)
    assert singles == set(QUESTIONS)


def test_win32_test_driver_never_does_ocr_fallback():
    import numpy as np
    import pytest

    class Stub:
        def inspect(self, req):
            assert req["hint"] is True
            return {
                "found": True,
                "safe": False,
                "unique": False,
                "protected": False,
                "hint": True,
                "source": "ocr",
            }

    with pytest.raises(RuntimeError, match="Ineligible"):
        ask(Stub(), np.zeros((400, 600, 3), np.uint8), "Покажи значок почты", 33)
    row = {
        "status": "skip",
        "model_ms": 5,
        "point": None,
        "protected": False,
        "pixels_changed": 0,
    }
    assert summary([row])["ms_to_click_median_p95"] is None


def test_repeated_layout_and_heldout_comparison():
    from pathlib import Path

    import numpy as np

    from bench.native_symbols import engine
    from shira.symbol import ORIGINAL, STROKES

    prev = {tuple(items(i)[0]) for i in range(0, 30, 3)}
    layouts = {tuple(items(i)[0]) for i in range(96, 126, 3)}
    assert len(layouts) == 10 and not prev.intersection(layouts)
    for use in [False, True]:
        camera = engine(use)
        pointer = camera.watcher.pointer.symbols
        assert pointer.limits == (STROKES if use else ORIGINAL)
        if use:
            assert pointer.strokes == Path("models/window_strokes.onnx")
        bgr = np.zeros((440, 650, 3), np.uint8)
        pos, res, _ = ask(camera, bgr, QUESTIONS["save"], 1)
        assert not pos and not res["found"] and not res["safe"]
        assert pointer.strokes is None
