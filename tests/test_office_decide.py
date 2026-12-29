"""Тесты экспериментального адаптера. Не открывают окна и документы."""

import hashlib
import io
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from integrations.office.decide import (
    MODEL,
    REFUSE,
    Controller,
    Observation,
    choose,
    load_model,
    parse_goal,
    pipe,
)


def test_saved_adapter():
    registry = json.loads(Path("reports/office-decide-train.json").read_bytes())
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == registry["sha256"]
    weights = load_model()
    assert sum(v.size for v in weights.values()) == registry["weights"]
    assert all(np.isfinite(v).all() for v in weights.values())


def test_closed_loop():
    weights = load_model()
    for start, goal, inspect, mail in itertools.product(
        range(1, 8), range(1, 8), (False, True), (False, True)
    ):
        page = "table"
        read = False
        selected = start
        route = []
        for _ in range(10):
            obs = Observation(page, selected if page == "table" else 0)
            move, p = choose(obs, (goal, inspect, mail), read, weights)
            assert move != REFUSE and p >= 0.95
            if move == 0:
                break
            route.append(move)
            if move == 1:
                assert page == "table" and not read and inspect
                page = "report"
                read = True
            elif move == 2:
                assert page == "report"
                page = "table"
            elif 3 <= move <= 5:
                assert page == "table"
                selected ^= 1 << (move - 3)
                assert selected
            elif move == 6:
                assert page == "table" and selected == goal and read == inspect
                page = "book"
            elif move == 7:
                assert page == "book" and mail
                page = "letter"
            elif move == 8:
                assert page == "letter" and mail
                page = "saved"
            else:
                pytest.fail("Недопустимое действие")
        else:
            pytest.fail("Цикл")
        assert page == ("saved" if mail else "book")
        assert len(route) == (start ^ goal).bit_count() + 2 * inspect + 1 + 2 * mail


@pytest.mark.parametrize(
    "raw",
    [
        [False, True, True],
        [0, False, False],
        [8, True, False],
        [1, 1, True],
        [1, True, True, False],
        {},
    ],
)
def test_bad_intent(raw):
    with pytest.raises(ValueError):
        parse_goal(raw)


def test_uncertainty_and_outside_frames():
    bad = {k: np.zeros_like(v) for k, v in load_model().items()}
    assert choose(Observation("table", 7), (5, True, True), False, bad)[0] == REFUSE
    ctrl = Controller()
    for image in (
        np.zeros((870, 1120, 3), np.uint8),
        np.full((15, 19, 3), 128, np.uint8),
    ):
        png = cv2.imencode(".png", image)[1].tobytes()
        with pytest.raises(ValueError):
            ctrl.decision(png, (5, False, True))


def test_unknown_keys_are_not_accepted():
    inp = io.BytesIO(b'{"goal":[2,true,true],"png":"","point":[5,9]}\n')
    out = io.StringIO()
    pipe(inp, out)
    assert json.loads(out.getvalue()) == {"error": "refused"}


def test_exact_revisit_after_inspecting_document(monkeypatch):
    from integrations.office import decide as office_decide
    from integrations.office.decide import ACTIONS

    def page(img, reader):
        points = tuple((456, 325) if i else None for i in range(len(ACTIONS)))
        return (
            Observation("table", 7, points)
            if img[0, 0, 0]
            else Observation("report", 0, points)
        )

    monkeypatch.setattr(office_decide, "see", page)
    ctrl = Controller()
    table = cv2.imencode(".png", np.full((870, 1120, 3), 127, np.uint8))[1].tobytes()
    doc = cv2.imencode(".png", np.zeros((870, 1120, 3), np.uint8))[1].tobytes()
    goal = (5, True, True)
    assert ctrl.decision(table, goal)["action"] == 1
    assert ctrl.decision(doc, goal)["action"] == 2
    assert ctrl.decision(table, goal)["action"] == 4
    with pytest.raises(ValueError, match="repeat"):
        ctrl.decision(table, goal)


def test_external_send_and_tampered_log_are_rejected():
    from collections import Counter

    from bench.office_decide_verify import local_requests
    from integrations.office.browser import Screen
    from integrations.office.pipe import Closed

    class Channel:
        def __init__(self):
            self.sent = []

        def send(self, event, fields, session):
            self.sent.append((event, session))

    # Имитируем приостановленные запросы. Ни одного сетевого обращения.
    client = Screen.__new__(Screen)
    client.origin = "http://127.0.0.1:15892"
    client.pipe = Channel()
    client.session = "synthetic"
    client.requests = 0
    client.local_requests = Counter()

    def attempt(method, url):
        client.event(
            {
                "method": "Fetch.requestPaused",
                "params": {
                    "requestId": "test",
                    "request": {"method": method, "url": url},
                },
            }
        )

    for method, url in [
        ("POST", "https://mail.example.invalid/apply"),
        ("GET", "http://127.0.0.1:15893/mail"),
        ("POST", client.origin + "/send"),
        ("POST", client.origin + "/apply?redirect=1"),
        ("GET", "mailto:person@example.invalid"),
        ("GET", "https://example.invalid/asset/draft"),
        ("PUT", client.origin + "/apply"),
    ]:
        with pytest.raises(Closed):
            attempt(method, url)
    assert client.requests == 0 and not client.pipe.sent
    attempt("POST", client.origin + "/apply")
    attempt("GET", client.origin + "/asset/draft")
    result = {
        "requests": client.requests,
        "local_requests": dict(client.local_requests),
    }
    assert local_requests(result) == {"POST /apply": 1, "GET /asset/draft": 1}
    assert client.pipe.sent == [("Fetch.continueRequest", "synthetic")] * 2
    with pytest.raises(ValueError):
        local_requests({**result, "requests": 3})
    with pytest.raises(ValueError):
        local_requests(
            {
                "requests": 3,
                "local_requests": {**client.local_requests, "POST /send": 1},
            }
        )


@pytest.mark.parametrize(
    "event",
    [
        "socket.connect",
        "socket.sendto",
        "socket.getaddrinfo",
        "smtplib.send",
        "subprocess.Popen",
        "os.startfile",
    ],
)
def test_adapter_process_does_not_invite_services(event):
    from integrations.office.decide import no_external_calls

    with pytest.raises(PermissionError):
        no_external_calls(event, ())


def test_process_guard_installed():
    import subprocess
    import sys

    # Создаём в отдельном интерпретаторе только неприсоединённый
    # сокет. Проверка должна прерваться ещё до его создания.
    command = "import sys,socket; from integrations.office.decide import no_external_calls; sys.addaudithook(no_external_calls); socket.socket()"
    result = subprocess.run(
        [sys.executable, "-B", "-c", command],
        check=False,
        capture_output=True,
        timeout=25,
    )
    assert result.returncode != 0 and b"PermissionError" in result.stderr


def test_goals_audit_limits_driver_and_attachments():
    from bench.office_goals_verify import ALLOW, FIELDS, SHOW, switches, valid_path

    def clicks(*names):
        return [{"kind": "driver", "detail": {"label": name}} for name in names]

    assert switches(clicks(ALLOW, FIELDS[1], SHOW)) == (7, False, True)
    for bad in [
        clicks(FIELDS[1]),
        clicks(ALLOW, SHOW, SHOW),
        clicks(ALLOW, FIELDS[0], FIELDS[2]),
        clicks(ALLOW, "Сохранить черновик EML"),
    ]:
        with pytest.raises(ValueError):
            switches(bad)
    valid_path([4, 3, 6, 0], (4, False, False))
    valid_path([1, 2, 3, 4, 6, 7, 8, 0], (4, True, True))
    for bad in [
        [0],
        [3, 4, 6, 0],
        [1, 2, 6, 7, 8, 0],
        [1, 2, 3, 4, 6, 0],
        [1, 2, 3, 4, 6, 7, 8, 8, 0],
        [1, 2, 3, 4, 6, 7, 8, 0, 0],
    ]:
        with pytest.raises(ValueError):
            valid_path(bad, (4, True, True))
    with pytest.raises(ValueError):
        valid_path([3, 4, 6, 7, 8, 0], (4, False, False))


def test_one_explicit_retry_only_for_same_unmoved_checkbox(monkeypatch):
    from integrations.office import decide as office_decide
    from integrations.office.decide import ACTIONS

    def page(img, _reader):
        points = tuple((456, 325) if i else None for i in range(len(ACTIONS)))
        return Observation("table", int(img[0, 0, 0]), points)

    monkeypatch.setattr(office_decide, "see", page)

    def frame(n):
        return cv2.imencode(".png", np.full((870, 1120, 3), n, np.uint8))[1].tobytes()

    goal = (5, False, False)
    ctrl = Controller()
    assert ctrl.decision(frame(7), goal)["action"] == 4
    assert ctrl.decision(frame(7), goal, retry_check=True)["action"] == 4
    with pytest.raises(ValueError, match="repeat"):
        ctrl.decision(frame(7), goal, retry_check=True)
    ctrl = Controller()
    ctrl.decision(frame(7), goal)
    with pytest.raises(ValueError, match="repeat"):
        ctrl.decision(frame(5), goal, retry_check=True)
    ctrl = Controller()
    assert ctrl.decision(frame(5), goal)["action"] == 6
    with pytest.raises(ValueError, match="repeat"):
        ctrl.decision(frame(5), goal, retry_check=True)
    ctrl = Controller()
    with pytest.raises(ValueError, match="repeat"):
        ctrl.decision(frame(7), goal, retry_check=True)
