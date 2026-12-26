"""Exercise the real search reader and worker over UTF-8 JSONL without native input."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from contextlib import contextmanager

import numpy as np
import pytest
from test_needle import MODELS, checked, scene, snapshot

from shira.needle_task import Search, request_for

ROOT = MODELS.parent
BASE = ROOT / ".local/models"


def screen(mode="word", page=1, total=1, hit=True, done=False, query=None):
    rgb, box = scene(mode, page, total, hit, shift=2, query=query)
    if done:
        rgb = checked(rgb, box)
    # Non-client border, window on a monitor to the left of the primary.
    padded = np.pad(rgb, ((30, 8), (9, 9), (0, 0)))
    return dict(snapshot(padded), via="RGB", nodes=[])


def not_cancelled():
    return False


@pytest.mark.parametrize(
    ("command", "kind", "query"),
    [
        ("Найди иголку в стоге сена", "auto", ""),
        ("Широ, найди по образцу!", "auto", ""),
        ("Найди слово", "word", ""),
        ("Найди фразу из верхней рамки", "phrase", ""),
        ("Найди выражение «Белая ёлка»", "phrase", "Белая ёлка"),
        ('Пожалуйста, найди мне "ПУТЬ"', "word", "ПУТЬ"),
        ("Найди слово е\u0308лка", "word", "ёлка"),
        ("Найди рисунок", "visual", ""),
        ("Отыщи такую же картинку", "visual", ""),
        ("Найди изображение по образцу", "visual", ""),
        ("Поищи фразу северный ветер", "phrase", "северный ветер"),
        ("Найди, пожалуйста, фразу „Северный ветер“", "phrase", "Северный ветер"),
        ("Найди „ясень“", "word", "ясень"),
    ],
)
def test_requests(command, kind, query):
    assert request_for(command, selected=True) == (kind, query)


@pytest.mark.parametrize(
    "phrase",
    [
        "стоп",
        "Нажми F10",
        "найди в почте «проект»",
        "найди фразу «один»",
        "найди слово два слова",
        "найди слово «весна",
        "найди выражение «ясный день» и нажми",
        "найди рисунок и введи текст",
        "не ищи образец",
        "Найди слово " + "а" * 55,
    ],
)
def test_no_ambiguous_requests(phrase):
    assert request_for(phrase, selected=True) is None


def test_routing_does_not_override_regular_search_or_mail():
    for text in ["Найди слово утро", "Найди фразу «проект в почте»", "Найди «проект»"]:
        assert request_for(text) is None
    assert request_for("Найди иголку в стоге") == ("auto", "")
    assert request_for("Найди рисунок по образцу") == ("visual", "")


@pytest.fixture
def search():
    return Search(MODELS, BASE)


def denied(r):
    assert r["status"] in {"ask", "blocked"} and "action" not in r, r


@pytest.mark.parametrize(
    "bad",
    [
        {"via": "PrintWindow"},
        {"focus": "password"},
        {"focus": "protected"},
        {"protected": True},
        {"nodes": [{"label": "Нажми кнопку", "role": "button"}]},
        {"pixels": None},
        {"win": {"app": "Other.exe", "class": "ShiroNeedleLab"}},
        {"win": {"app": "ShiroNeedle.exe", "class": "Other"}},
    ],
)
def test_attached_rgb_only(search, bad):
    denied(search.begin(dict(screen(), **bad), ("auto", ""), not_cancelled))
    assert search.before is None


@pytest.mark.parametrize(
    "fault", ["stale", "skip", "expire", "cancel", "identity", "other"]
)
def test_invalid_step_permanently_breaks_the_chain(search, fault):
    first = screen(page=1, total=3, hit=False)
    second = screen(page=2, total=3, hit=False)
    nxt = screen(page=2, total=3, hit=False)
    assert search.begin(first, ("auto", ""), not_cancelled)["action"]["op"] == 34
    if fault == "stale":
        second = first
    if fault == "skip":
        second = screen(page=3, total=3)
    if fault == "expire":
        search.expiry = 0
        search.expire()
    if fault == "identity":
        second["win"]["pid"] += 1
    if fault == "other":
        denied(search.begin(None, ("auto", ""), not_cancelled))
    denied(search.advance(second, lambda: fault == "cancel"))
    assert search.before is None and search.reader._pending is None
    denied(search.advance(nxt, not_cancelled))


def test_rejected_click_does_not_retry(search):
    assert search.begin(screen(), ("word", ""), not_cancelled)["action"]["op"] == 35
    denied(search.advance(screen(), not_cancelled))
    denied(search.advance(screen(done=True), not_cancelled))


def test_missing_target_and_bad_mode(search):
    assert "F8" in search.begin(None, ("auto", ""), not_cancelled)["text"]
    assert "Найди" in search.begin(screen(), None, not_cancelled)["text"]
    denied(search.begin(screen(), ("visual", ""), not_cancelled))
    denied(search.begin(screen("visual"), ("word", "текст"), not_cancelled))


def test_real_ocr_validates_user_target(search):
    if not (BASE / "rec.onnx").exists():
        pytest.skip("Optional OCR assets")
    frame = screen("phrase", query="тёплая осень")
    r = search.begin(frame, ("phrase", "тёплая осень"), not_cancelled)
    assert r["status"] == "confirm", r
    assert "тёплая осень" not in str(r)
    denied(search.begin(frame, ("phrase", "теплая осень"), not_cancelled))
    denied(search.begin(frame, ("phrase", "Тёплая осень"), not_cancelled))


def test_never_falls_back_from_explicit_target_to_auto(tmp_path):
    search = Search(MODELS, tmp_path)
    denied(search.begin(screen(), ("word", "ёлка"), not_cancelled))
    assert search.begin(screen(), ("word", ""), not_cancelled)["status"] == "confirm"


@contextmanager
def worker():
    """The packaging entry point, with no profile and no system input."""
    process = subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", "shira.worker", "--ephemeral"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=ROOT,
    )
    replies = queue.Queue()
    serial = 0

    def reader():
        try:
            for data in process.stdout:
                replies.put(json.loads(data))
        finally:
            replies.put({"event": "eof"})

    io = threading.Thread(target=reader, daemon=True)
    io.start()

    def request(cmd, **params):
        nonlocal serial
        serial += 1
        line = json.dumps(dict(id=serial, cmd=cmd, **params), ensure_ascii=False)
        process.stdin.write(line.encode("utf8") + b"\n")
        process.stdin.flush()
        if cmd in {"clear", "cancel"}:
            return
        while True:
            reply = replies.get(timeout=30)
            assert reply["event"] not in {"error", "eof"}, reply
            if reply["event"] == "answer":
                assert reply["id"] == serial
                return reply

    try:
        ready = replies.get(timeout=30)
        assert ready["event"] == "ready" and ready["persistent"] is False, ready
        yield request
    finally:
        if process.poll() is None:
            try:
                process.stdin.write(b'{"cmd":"quit"}\n')
                process.stdin.flush()
                process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)
        io.join(timeout=5)
        process.stdin.close()
        process.stdout.close()
        assert process.returncode == 0


def contract():
    """Emit receipts only, so the Rust verifier can consume real worker output."""
    with worker() as send:
        for mode, command, absent, pages in [
            ("word", "Найди слово", False, 1),
            ("phrase", "Найди по образцу", False, 4),
            ("visual", "Найди рисунок", False, 5),
            ("visual", "Найди по образцу", True, 1),
            ("phrase", "Найди фразу", True, 15),
        ]:
            for page in range(1, pages + 1):
                hit = page == pages and not absent
                shot = screen(mode, page, pages, hit)
                if page == 1:
                    r = send("ask", text=command, screen=shot)
                else:
                    r = send("needle_next", screen=shot)
                assert r["source"] == r["route"] == "needle"
                info = r["needle"]
                assert info["kind"] == mode and info["page"] == page
                assert info["move_match"] is (None if page == 1 else True)
                if absent and page == pages:
                    break
                assert r["status"] == "confirm" and r["silent"] is (page > 1)
                if page == 1:
                    assert "F10" in r["text"] and "F9" in r["text"]
                assert r["action"]["op"] == (35 if hit else 34)
                yield r
            if not absent:
                r = send("needle_next", screen=screen(mode, pages, pages, done=True))
            assert r["status"] == "done" and "action" not in r
            assert r["needle"]["found"] is (not absent)
            assert r["needle"]["reason"] == ("not_found" if absent else "found")
            yield r
            denied(send("needle_next", screen=shot))
        for op in ("cancel", "clear", "ask"):
            shot = screen(total=2, hit=False)
            proposal = send("ask", text="Найди по образцу", screen=shot)
            assert proposal["status"] == "confirm"
            if op == "ask":
                assert send("ask", text="Стоп", screen=shot)["route"] == "stop"
            else:
                send(op)
            denied(send("needle_next", screen=screen(page=2, total=2)))
        assert "F8" in send("ask", text="Найди иголку в стоге сена")["text"]
        denied(send("ask", text="Нажми «Да»", screen=shot))


def test_json_stream():
    replies = list(contract())
    assert len(replies) == 29
    assert sum(r["status"] == "done" for r in replies) == 5
    assert sum(r["needle"]["step"] == "click" for r in replies) == 3
    assert sum(r["needle"]["step"] == "scroll" for r in replies) == 21
    assert all("pixels" not in r and "screen" not in r for r in replies)


def long_absence():
    """Exercise the 1,000 page limit through the real process, one PNG at a time."""
    from statistics import median, quantiles
    from time import perf_counter

    pages = 1000
    start = perf_counter()
    times = []
    with worker() as send:
        for page in range(1, pages + 1):
            shot = screen("phrase", page, pages, hit=False)
            if page == 1:
                r = send("ask", text="Найди по образцу", screen=shot)
            else:
                r = send("needle_next", screen=shot)
            times.append(r["ms"])
            info = r["needle"]
            assert info["page"] == page and info["pages"] == pages
            if page < pages:
                assert r["status"] == "confirm" and r["action"]["op"] == 34
            else:
                assert r["status"] == "done" and "action" not in r
                assert info["reason"] == "not_found" and not info["found"]
        return {
            "pages": pages,
            "scrolls": pages - 1,
            "clicks": 0,
            "result": info["reason"],
            "worker_p50_ms": round(median(times), 2),
            "worker_p95_ms": round(quantiles(times, n=20)[-1], 2),
            "total_s": round(perf_counter() - start, 2),
        }


if __name__ == "__main__":
    if sys.argv[1:] == ["--long"]:
        print(json.dumps(long_absence()))
    else:
        # Output contains synthetic receipts only. No window PNGs are written.
        for reply in contract():
            print(json.dumps(reply, ensure_ascii=False))
