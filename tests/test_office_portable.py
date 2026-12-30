"""Изоляция учебной страницы, воспроизводимость, проверка результатов."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.office_portable import compare_outputs, read, run, verify_files, verify_pipe
from bench.office_web.artifacts import document, workbook
from bench.office_web.artifacts import draft as make_draft
from bench.office_web.records import BOOK, DRAFT, MAX_FILE, REPORT
from bench.office_web.session import Session
from bench.office_web.verify import truth
from integrations.office.__main__ import exercise, output_path, prepare
from integrations.office.browser import Screen
from integrations.office.package import REQUIRED, RUNTIME, pack
from integrations.office.pipe import Closed, installed
from integrations.office.pixels import calendar_pieces, captions, close_caption, dates
from scripts.package_windows import Package
from shira.sight import Mark

ROOT = "http://127.0.0.1:20265"
GUID = "c126391e-90b9-43ea-9eb4-50fd47dd1323"


class LocalChannel:
    """Фиктивный транспорт не запускает приложения и не открывает сокеты."""

    def __init__(self):
        self.target = {"targetId": "one", "type": "page", "url": "about:blank"}
        self.sent = []

    def call(self, method, params=None, **kwargs):
        self.sent.append((method, kwargs.get("session")))
        if method == "Browser.getVersion":
            return {"product": "test"}
        if method == "Target.getTargets":
            return {"targetInfos": [self.target]}
        if method == "Target.attachToTarget":
            return {"sessionId": "private"}
        if method == "Target.getTargetInfo":
            return {"targetInfo": self.target}
        if method == "Page.navigate":
            self.target["url"] = params["url"]
            return {"frameId": "main"}
        return {}

    def send(self, method, params, session):
        self.sent.append((method, session))


@pytest.fixture()
def screen(tmp_path):
    channel = LocalChannel()
    s = Screen(channel, ROOT, tmp_path, 1280, 800)
    s.event(
        {
            "method": "Page.frameNavigated",
            "params": {"frame": {"id": "main", "url": ROOT + "/mail"}},
        }
    )
    s.event({"method": "Page.frameStoppedLoading", "params": {"frameId": "main"}})
    s.observation = s.navigation
    return s


@pytest.mark.parametrize(
    "frame,late,expected",
    [("main", False, True), ("other", False, False), ("main", True, False)],
)
def test_cold_start_before_navigation_response(tmp_path, frame, late, expected):
    class Early(LocalChannel):
        def call(self, method, params=None, **kwargs):
            if method in ("Browser.getVersion", "Page.navigate"):
                assert kwargs["timeout"] == 30
            if method == "Page.navigate":
                emit = kwargs["on_event"]
                emit(
                    {
                        "method": "Page.frameStartedLoading",
                        "params": {"frameId": "main"},
                    }
                )
                emit(
                    {"method": "Page.frameStoppedLoading", "params": {"frameId": frame}}
                )
                if late:
                    emit(
                        {
                            "method": "Page.frameStartedLoading",
                            "params": {"frameId": "main"},
                        }
                    )
            return super().call(method, params, **kwargs)

    peer = Early()
    s = Screen(peer, ROOT, tmp_path, 1280, 800)
    assert s.check_target() is expected
    assert s.loads["Page.frameStartedLoading"] == 1 + int(late)
    assert s.loads["Page.frameStoppedLoading"] == 1
    assert s.observation is None
    with pytest.raises(Closed):
        s.dispatch({"action": "click", "x": 64, "y": 64})
    if expected:
        peer.target["url"] = "https://example.invalid"
        with pytest.raises(Closed):
            s.check_target()
    assert not any(name.startswith("Input.") for name, _ in peer.sent)


def test_model_pack_has_no_teacher_or_recordings(tmp_path):
    pkg = Package(tmp_path)
    with pytest.raises(ValueError):
        pack(pkg)
    for name in REQUIRED:
        pkg.copy(Path(name))
    pack(pkg)
    expected = {"bench/office_web/__init__.py", "runoffice.cmd", *RUNTIME, *REQUIRED}
    assert pkg.paths == {name.casefold() for name in expected}
    assert not (tmp_path / "bench/office_web/teacher.py").exists()
    assert not (tmp_path / "bench/train_office_decide.py").exists()
    assert (tmp_path / "integrations/office/decide.py").is_file()
    assert (tmp_path / "models/office_decide.npz").is_file()
    assert (tmp_path / "integrations/office/receipt_grid.py").is_file()
    assert (tmp_path / "models/receipt_grid.npz").is_file()
    assert (tmp_path / "integrations/office/receipt_invoice.py").is_file()
    assert (tmp_path / "models/receipt_invoice.onnx").stat().st_size < 820_000
    assert not (tmp_path / "bench/office_receipt/train_invoice.py").exists()
    assert not (tmp_path / "bench/office_receipt/grid_client.py").exists()
    assert not (tmp_path / "bench/office_web/__init__.py").read_bytes()
    command = (tmp_path / "RunOffice.cmd").read_bytes()
    assert b"\r\n" in command and b"\n" not in command.replace(b"\r\n", b"")
    assert b'"runtime\\python.exe" -X utf8 -B -u -m integrations.office' in command


def test_pipe_handles_support_cyrillic():
    assert verify_pipe()


def test_unknown_browser_cannot_inject_command():
    with pytest.raises(ValueError):
        installed("chrome --user-data-dir=anything")


@pytest.mark.parametrize(
    "origin",
    [
        "https://127.0.0.1:1",
        "http://localhost:125",
        ROOT + "/",
        ROOT + "@foo.invalid",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
    ],
)
def test_single_loopback_origin(tmp_path, origin):
    with pytest.raises(Closed):
        Screen(LocalChannel(), origin, tmp_path, 1280, 800)


def test_reject_nonempty_profile(tmp_path):
    channel = LocalChannel()
    channel.target["url"] = ROOT + "/mail"
    with pytest.raises(Closed):
        Screen(channel, ROOT, tmp_path, 1280, 800)


def test_allowed_paths_only(screen):
    assert screen.allowed(ROOT + "/apply", "POST")
    assert screen.allowed(ROOT + "/asset/draft", "GET")
    assert screen.allowed(ROOT + "/mail", "GET")
    assert not screen.allowed(ROOT + "/mail?", "GET")
    assert not screen.allowed(ROOT + "/asset/draft", "POST")
    assert not screen.allowed(ROOT + "/asset/book", "GET")
    assert not screen.allowed(ROOT + "/apply", "GET")
    assert not screen.allowed("http://127.0.0.1:20264/mail", "GET")
    event = {
        "method": "Fetch.requestPaused",
        "params": {
            "request": {"url": ROOT + "/ui.css", "method": "GET"},
            "requestId": "css",
        },
    }
    screen.event(event)
    assert screen.requests == 1
    assert screen.pipe.sent[-1] == ("Fetch.continueRequest", "private")
    event["params"]["request"]["url"] = "https://foo.invalid/"
    with pytest.raises(Closed):
        screen.event(event)
    assert screen.requests == 1


@pytest.mark.parametrize(
    "event",
    [
        "Page.frameAttached",
        "Page.windowOpen",
        "Page.javascriptDialogOpening",
        "Target.detachedFromTarget",
    ],
)
def test_cancel_on_change_of_context(screen, event):
    with pytest.raises(Closed):
        screen.event({"method": event})


def test_stale_frame_from_same_page_cannot_be_reused(screen):
    screen.event({"method": "Page.frameStartedLoading"})
    screen.event({"method": "Page.frameStoppedLoading", "params": {"frameId": "main"}})
    with pytest.raises(Closed):
        screen.dispatch({"action": "type", "text": "ложный ввод"})
    assert not any(name.startswith("Input.") for name, _ in screen.pipe.sent)


def test_one_action_per_observation_only_to_private_target(screen):
    action = {"action": "click", "x": 102, "y": 301}
    screen.dispatch(action)
    with pytest.raises(Closed):
        screen.dispatch(action)
    assert [v for k, v in screen.pipe.sent if k.startswith("Input.")] == ["private"] * 3


@pytest.mark.parametrize("change", [False, True])
def test_repeated_rapid_capture_always_rechecks_without_issuing_input(
    monkeypatch, screen, change
):
    import base64

    import cv2

    def png(value):
        image = np.full((800, 1280, 3), value, np.uint8)
        return cv2.imencode(".png", image)[1].tobytes()

    first, second = png(140), png(141)
    responses = iter([first, first, second])
    calls, delays = [], []

    def capture(method, params):
        assert method == "Page.captureScreenshot" and params["optimizeForSpeed"]
        calls.append(method)
        if change and len(calls) == 2:
            screen.pipe.target["url"] = "https://example.invalid/"
        return {"data": base64.b64encode(next(responses))}

    monkeypatch.setattr("integrations.office.browser.time.sleep", delays.append)
    monkeypatch.setattr(screen, "command", capture)
    assert screen.capture(0.05, rapid=True) == first
    if change:
        with pytest.raises(Closed):
            screen.capture(0.05, rapid=True)
        assert screen.observation is None and len(calls) == 2
    else:
        assert screen.capture(0.05, rapid=True) == second
        assert screen.observation is not None and len(calls) == 3
    assert delays == pytest.approx([0.05, 0.05, 0.27])
    assert screen.repeats == 1
    assert not any(name.startswith("Input.") for name, _ in screen.pipe.sent)


def test_refuse_invalid_commands_and_foreign_address(screen):
    with pytest.raises(ValueError):
        screen.dispatch({"action": "click", "x": 1280, "y": 700})
    with pytest.raises(Closed):
        screen.dispatch({"action": "key", "key": "Enter"})
    screen.pipe.target["url"] = "https://foo.invalid"
    with pytest.raises(Closed):
        screen.check_target()
    assert not any(name.startswith("Input.") for name, _ in screen.pipe.sent)


def test_exact_and_unique_draft_download(screen):
    params = {
        "url": ROOT + "/asset/draft",
        "suggestedFilename": DRAFT,
        "frameId": "main",
        "guid": GUID,
    }
    for key, value in [
        ("guid", "../escape"),
        ("frameId", "child"),
        ("suggestedFilename", BOOK),
        ("url", ROOT + "/asset/x"),
    ]:
        with pytest.raises(Closed):
            screen.event(
                {
                    "method": "Browser.downloadWillBegin",
                    "params": {**params, key: value},
                }
            )
    screen.event({"method": "Browser.downloadWillBegin", "params": params})
    with pytest.raises(Closed):
        screen.event({"method": "Browser.downloadWillBegin", "params": params})
    event = {
        "method": "Browser.downloadProgress",
        "params": {"guid": GUID, "receivedBytes": MAX_FILE + 1, "state": "completed"},
    }
    with pytest.raises(Closed):
        screen.event(event)
    event["params"]["receivedBytes"] = 2
    screen.event(event)
    (screen.download_dir / GUID).write_bytes(b"ok")
    assert screen.downloaded() == b"ok"


def test_output_path_must_be_local_without_links(tmp_path):
    assert output_path(tmp_path / "Учебная смена").is_dir()
    if os.name != "nt":
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(ValueError):
            output_path(tmp_path / "link" / "after")
        with pytest.raises(ValueError):
            read(tmp_path / "link")


def test_check_models_without_browser(tmp_path, monkeypatch):
    prepare()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Closed):
        prepare()


def test_compatibility_requires_exact_generated_inputs(tmp_path):
    s = Session(tmp_path, 576983278, defer_review=True)
    _, values = truth(s.case, s.files)
    folder = s.files.root
    fields = (s.case.heading, values[1][0], values[-1][-1], True, True)
    book = workbook(s.case.group, values[1:-1])
    report = document(s.case.group, values[1:-1], fields)
    draft = make_draft(
        s.case.last_approved(), "Это учебный ответ.", [(BOOK, book), (REPORT, report)]
    )
    s.files.write("out", BOOK, book)
    s.files.write("out", REPORT, report)
    s.files.write("out", DRAFT, draft)
    (folder / "Загруженный черновик.eml").write_bytes(draft)
    result = {"download_sha256": hashlib.sha256(draft).hexdigest()}
    files, rows, heading, artifacts = verify_files(folder, s, result)
    assert files == artifacts == {BOOK: book, REPORT: report}
    assert rows == values and heading == s.case.heading
    s.files.write("out", REPORT, report + b"\n")
    with pytest.raises(ValueError):
        verify_files(folder, s, result)


def test_check_all_cells_in_exported_text():
    grid = [("Группа", "Сумма, ₽"), ("Вектор", 91), ("Итого", 91)]
    output = io.StringIO()
    csv.writer(output).writerows(grid)
    csv_text = output.getvalue()
    report = "Тест\nЛидер по сумме — Вектор.\nВсего 91 ₽\nГруппа\tСумма, ₽\nВектор\t91\nИтого\t91\n"
    assert compare_outputs(csv_text, report, grid, "Тест")["writer_cells"] == 6
    with pytest.raises(ValueError):
        compare_outputs(
            csv_text, report.replace("Вектор\t91", "Вектор\t92"), grid, "Тест"
        )
    with pytest.raises(ValueError):
        compare_outputs(csv_text.replace("Итого,91", "Итого,9"), report, grid, "Тест")


@pytest.mark.skipif(
    os.getenv("OFFICE_WEB_BROWSER") != "1", reason="требуется локальный Chromium"
)
def test_local_browser_typo_and_saved_artifacts(tmp_path):
    args = SimpleNamespace(
        seed=576983278,
        width=1280,
        height=800,
        delay=180,
        theme="lagoon",
        layout="left",
        out=tmp_path,
        record=True,
        browser="auto",
        show=False,
        typo=True,
    )
    result = exercise(args)
    assert (
        result["ok"] and result["download_verified"] and all(result["checks"].values())
    )
    assert result["observed"]["correction"] == 1
    (folder,) = tmp_path.glob("office-web-*")
    assert json.loads((folder / "Проверка.json").read_text("utf8")) == result
    check = run(folder)
    assert check["ok"] and not check["different_steps"]
    assert check["same_actions"] == result["frames_saved"]


@pytest.mark.parametrize(
    "secondary,primary,accepted",
    [
        (("18 мая, 10:45", 0.98), ("18мая 1045", 0.97), True),
        (("18 мая, 10:45", 0.98), ("18маяч 1045", 0.97), True),
        (("18 мая, 10:45", 0.98), ("18мая 1046", 0.97), False),
        (("18 мая, 10:45", 0.98), ("18мая 1045", 0.80), False),
        (("18 мая, 10:45", 0.78), ("18мая 1045", 0.97), False),
        (("32 мая, 10:45", 0.98), ("32мая 1045", 0.97), False),
        (("18 мая, 10:45", 0.98), ("18мая 045", 0.97), False),
    ],
)
def test_thin_strokes_require_same_valid_date_from_both_networks(
    secondary, primary, accepted
):
    def check_scaled(gray, boxes):
        assert gray.shape == (18, 208)
        assert boxes == [(4, 0, 204, 18)]
        return [primary]

    node = Mark(15, 10, 115, 28, "78 мая 7045", 0.97, (65, 19), False, False, (), "")
    raw = np.zeros((72, 220), np.uint8)
    for stage in (6, 13):
        (result,) = dates(
            raw,
            [node],
            stage,
            SimpleNamespace(read=check_scaled),
            SimpleNamespace(read=lambda gray, boxes: [secondary]),
        )
        if accepted:
            assert result.text == secondary[0] and result.point == node.point
        else:
            assert result == node
    assert dates(raw, [node], 0, None, None) == [node]


@pytest.mark.parametrize(
    "old,new,accepted",
    [
        ("аекл", "аекл", False),
        ("аекл", "аек", False),
        ("счета", "счетаа", True),
        ("счета", "счтета", True),
        ("счета", "сечта", False),
        ("письма", "письмаа", True),
        ("заголовок", "загоповок", True),
        ("подпись", "подп", False),
    ],
)
def test_caption_distance(old, new, accepted):
    assert close_caption(old, new) == accepted
    assert close_caption(new, old) == accepted


@pytest.mark.parametrize(
    "old,new",
    [
        ("открыть та6лицы", "Открыть таблицы"),
        ("Факеп сменный реестр", "Факел Сменный реестр"),
        ("провереи", "проверен"),
    ],
)
def test_one_error_requires_exact_reading_in_alternate_network(old, new):
    raw = np.zeros((100, 240), np.uint8)
    node = Mark(10, 7, 105, 26, old, 0.98, (58, 16), False, False, (), "")
    for value, conf in [(new, 0.97), (new, 0.83), (old, 0.97), ("Другой текст", 0.99)]:
        reader = SimpleNamespace(read=lambda *_, pair=(value, conf): [pair])
        (out,) = captions(raw, [node], [new], reader)
        assert out.text == (new if value == new and conf >= 0.9 else old)
        assert out.point == node.point and out.x == node.x


@pytest.mark.parametrize(
    "clock,score,accepted",
    [
        ("1034", 0.97, True),
        ("1035", 0.97, False),
        ("1034", 0.87, False),
        ("103", 0.99, False),
    ],
)
def test_long_month_and_narrow_one_recheck(clock, score, accepted):
    # Один тонкий штрих дня, пробелы между полями и цифры времени.
    frame = np.full((44, 153), 255, np.uint8)
    ink = frame[10:27, 15:126]
    ink[2:14, 3:6] = 91
    ink[2:14, 13:70] = 91
    ink[2:14, 76:108] = 91
    ink[:, 80:83] = 255
    node = Mark(
        15, 10, 126, 27, "7 сентября 70034", 0.93, (70, 18), False, False, (), ""
    )

    def read(image, boxes):
        if len(boxes) == 1:
            return [("т сентября 1034", 0.94)]
        assert boxes == [(0, 0, 9, 17), (9, 0, 72, 17), (72, 0, 111, 17)]
        assert image[6, 6] == 91  # горизонтальное утолщение на один пиксель
        return [("1", 0.94), ("сентября", 0.98), (clock, score)]

    check = SimpleNamespace(read=lambda _gray, _boxes: [("1 сентября, 10:34", 0.97)])
    for stage in (6, 13):
        (item,) = dates(frame, [node], stage, SimpleNamespace(read=read), check)
        assert item.text == ("1 сентября, 10:34" if accepted else node.text)
    assert calendar_pieces(np.full_like(ink, 255), None) is None


@pytest.mark.skipif(
    os.getenv("OFFICE_WEB_BROWSER") != "1", reason="требуется локальный Chromium"
)
def test_narrow_inbox_complete_shift(tmp_path):
    result = exercise(
        SimpleNamespace(
            seed=16752611,
            width=1150,
            height=744,
            delay=220,
            theme="indigo",
            layout="right",
            out=tmp_path,
            record=False,
            browser="auto",
            show=False,
            typo=False,
        )
    )
    assert result["ok"] and result["reviewed"] and result["download_verified"]
    assert result["checks"]["edition"] and result["checks"]["repair"]


@pytest.mark.parametrize(
    "small, again, accepted",
    [
        (("2т мая 1842", 0.99), ("27 мая 1842", 0.96), True),
        (("27 мая 1842", 0.98), ("2т мая 1842", 0.96), True),
        (("27 мая 1842", 0.98), ("27 мая 1843", 0.97), False),
        (("2т мая 1842", 0.99), ("27 мая 1842", 0.81), False),
        (("2т мая 1842", 0.99), ("27 мая 7842", 0.98), False),
    ],
)
def test_ambiguous_thin_time_needs_two_complete_identical_readings(
    small, again, accepted
):
    frame = np.full((48, 162), 255, np.uint8)
    frame[13:23, 31:91] = 93
    node = Mark(15, 10, 115, 28, "27 мая 7842", 0.97, (65, 19), False, False, (), "")

    def read(image, boxes):
        width = image.shape[1]
        assert len(boxes) == 1
        if width == 208:
            return [("27 мая 7842", 0.95)]
        assert boxes == [(0, 0, width, 18)]
        return [{125: small, 150: ("27 мая 1842", 0.94), 175: again}[width]]

    check = SimpleNamespace(read=lambda _gray, _boxes: [("27 мая, 18:42", 0.99)])
    for stage in (6, 13):
        (item,) = dates(frame, [node], stage, SimpleNamespace(read=read), check)
        assert item.text == ("27 мая, 18:42" if accepted else node.text)


def test_unread_latest_release_cannot_be_replaced_by_older_mail():
    agent = prepare()
    agent.vars = {"sender": "Отдел закупок", "project": "Ирис"}
    agent.stage = 6
    agent.nodes = []

    def label(x, y, s):
        return Mark(
            x, y, x + 92, y + 16, s, 0.98, (x + 46, y + 8), False, False, (), ""
        )

    for y in [21, 58]:
        agent.nodes.extend(
            [
                label(11, y, "Отдел закупок"),
                label(122, y, "Ирис"),
                label(249, y, "Согласовано"),
            ]
        )
    agent.nodes.append(label(355, 58, "7 марта, 08:05"))
    assert agent.find_letter("Прокрути письма") == {"action": "stop"}
    assert "stamp" not in agent.vars and agent.reason == "uncertain latest release"


def test_first_frame_failure_diagnostic_without_actions(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from integrations.office import __main__ as runner

    class NeverPainted:
        version = "test"
        loads = (("Page.frameStartedLoading", 1),)
        requests = 2

        def capture(self, *_args, **_kwargs):
            raise Closed("Не удалось дождаться отрисовки страницы.")

    @contextmanager
    def browser(*_args, **_kwargs):
        yield NeverPainted()

    monkeypatch.setattr(runner, "window", browser)
    monkeypatch.setattr(
        runner, "prepare", lambda: SimpleNamespace(reason="", observed={})
    )
    result = exercise(
        SimpleNamespace(
            seed=1,
            width=1280,
            height=800,
            delay=50,
            theme="lagoon",
            layout="left",
            out=tmp_path,
            record=True,
            browser="auto",
            show=False,
            typo=True,
        )
    )
    assert not result["ok"] and not result["actions"]
    assert result["failure_stage"] == "first_paint"
    assert result["requests_before_stop"] == 2 and result["load_events"] == dict(
        NeverPainted.loads
    )
    assert result["capture_ms"] == [] and result["gate_ms"] == []
    assert "отрисовки" in result["failure"]
