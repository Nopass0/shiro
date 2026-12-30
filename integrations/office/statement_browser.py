"""Один предпросмотр собственной сводки, перехваченный до обращения к сети.

Адрес постоянный, без токена, пути и содержимого документа. Локального
веб-сервера нет. Отдельный профиль и браузер живут до закрытия окна, канала
клиента или трёх минут. Не подключаемся к сеансу браузера пользователя.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import os
import socket
import sys
import tempfile
import threading
import time
import zlib
from contextlib import contextmanager
from pathlib import Path
from xml.etree.ElementTree import ParseError

from shira.deskwork.office import read_document

from .pipe import Closed, connection, installed
from .statement import CAPTIONS, FIELDS, MAX_COLS, MAX_DOC, TITLE, decoded, require

URL = "http://127.0.0.1/shiro/report"
LIMIT = 100_000
DIAGNOSTIC = os.getenv("SHIRO_REPORT_STAGES") == "1"
CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'; sandbox"
)
PAGE_STYLE = """
html{font:17px/1.5 "Segoe UI",sans-serif;color:#172f41;background:#edf4f8}
body{max-width:960px;margin:0 auto;padding:clamp(16px,4vw,55px)}
small{color:#176854;font-weight:600}h1{line-height:1.18;margin:10px 0 23px}
p{margin:8px 0}h2{font-size:21px;margin:28px 0 12px}
section{overflow:auto}table{border-collapse:collapse;width:100%;background:white}
th,td{border:1px solid #d1dce2;padding:11px 16px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
tr:nth-child(odd){background:#f6fbfe}th{background:#17485d;color:white}
:first-child:is(th,td){text-align:left;white-space:pre-wrap;overflow-wrap:anywhere;min-width:10em}
tr:first-child{position:sticky;top:0}td:last-child{font-weight:600}
footer{font-size:14px;margin-top:24px;color:#486579}
"""


def markup(docx):
    paragraphs, tables = read_document(docx)
    require(len(paragraphs) == 4 and len(tables) == 1)
    title, total, note, caption = paragraphs
    grid = tables[0]
    require(
        title == TITLE
        and caption in CAPTIONS
        and 2 <= len(grid) <= MAX_COLS + 1
        and grid[0] == FIELDS
        and all(len(row) == 4 for row in grid)
    )
    cells = []
    for i, row in enumerate(grid):
        tag = "th" if i == 0 else "td"
        # Только текстовые узлы, ни одного атрибута из книги.
        cells.append(
            "<tr>"
            + "".join(f"<{tag}>{html.escape(v, quote=False)}</{tag}>" for v in row)
            + "</tr>"
        )
    content = (
        '<!doctype html><html lang="ru"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{TITLE}</title><style>{PAGE_STYLE}</style>"
        "<body><small>Ши́ро　 /　 Локальный просмотр DOCX</small>"
        f"<h1>{TITLE}</h1><p>{html.escape(total)}<p>{html.escape(note)}"
        f"<h2>{caption}</h2><section><table>{''.join(cells)}</table></section>"
        "<footer>Окно закроется через три минуты. Сам документ останется в папке сверки.</footer>"
    ).encode()
    require(len(content) <= 23_500)
    return content


def stage(label):
    # Включается только тестовым клиентом. Не передавать сюда адрес,
    # текст документов, имя файла, параметры CDP или ошибки браузера.
    if DIAGNOSTIC:
        print("Preview", label, file=sys.stderr, flush=True)


class Preview:
    def __init__(self, channel, docx, capture):
        self.pipe = channel
        self.payload = base64.b64encode(markup(docx)).decode("ascii")
        self.delivered = False
        self.loaded = False
        stage("start")
        self.version = channel.call("Browser.getVersion", timeout=25)["product"]
        stage("version")
        target = self.page()
        require(target["url"] == "about:blank")
        self.id = target["targetId"]
        self.session = channel.call(
            "Target.attachToTarget", {"targetId": self.id, "flatten": True}
        )["sessionId"]
        channel.call("Browser.setDownloadBehavior", {"behavior": "deny"})
        self.call("Page.enable")
        self.call("Emulation.setScriptExecutionDisabled", {"value": True})
        self.call("Network.enable")
        self.call("Network.setCacheDisabled", {"cacheDisabled": True})
        self.call("Network.setBypassServiceWorker", {"bypass": True})
        self.call(
            "Network.emulateNetworkConditions",
            {
                "offline": True,
                "latency": 0,
                "downloadThroughput": 0,
                "uploadThroughput": 0,
            },
        )
        self.call(
            "Fetch.enable",
            {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]},
        )
        if capture:
            self.call(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1024, "height": 700, "deviceScaleFactor": 1, "mobile": False},
            )
        stage("isolated")
        result = self.call("Page.navigate", {"url": URL})
        require(not result.get("errorText"))
        deadline = time.monotonic() + 7
        while not self.loaded and time.monotonic() < deadline:
            self.call("Page.getLayoutMetrics")
            if not self.loaded:
                time.sleep(0.035)
        require(self.loaded and self.delivered)
        self.check()
        stage("loaded")

    def call(self, name, params=None):
        return self.pipe.call(
            name,
            params,
            session=self.session,
            on_event=self.event,
            timeout=22 if name == "Page.captureScreenshot" else 10,
        )

    def page(self):
        result = self.pipe.call(
            "Target.getTargets",
            on_event=self.event if hasattr(self, "session") else None,
        )
        pages = [t for t in result["targetInfos"] if t["type"] == "page"]
        require(len(pages) == 1)
        return pages[0]

    def check(self):
        page = self.page()
        require(page["targetId"] == self.id and page["url"] == URL)

    def check_window(self):
        """При проверке видимого режима спрашиваем о своём окне, без снимка рабочего стола."""
        result = self.pipe.call(
            "Browser.getWindowForTarget",
            {"targetId": self.id},
            on_event=self.event,
        )
        bounds = result["bounds"]
        require(type(result["windowId"]) is int)
        require(bounds["windowState"] in ("normal", "maximized", "fullscreen"))
        require(bounds["height"] >= 500 and bounds["width"] >= 700)

    def event(self, msg):
        if msg.get("sessionId") != self.session:
            return
        method, data = msg.get("method"), msg.get("params", {})
        if method == "Fetch.requestPaused":
            req, kind = data["request"], data["resourceType"]
            token = {"requestId": data["requestId"]}
            if not (
                not self.delivered
                and req.get("method") == "GET"
                and req.get("url") == URL
                and kind == "Document"
            ):
                # Даже запрос служебного значка не уходит в сеть.
                self.pipe.send(
                    "Fetch.failRequest",
                    {**token, "errorReason": "BlockedByClient"},
                    self.session,
                )
                if kind == "Document":
                    raise Closed("Переход закрыт.")
                return
            self.delivered = True
            flags = {
                "Content-Type": "text/html; charset=utf-8",
                "Content-Security-Policy": CSP,
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store, private, max-age=0",
                "X-Content-Type-Options": "nosniff",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            }
            self.pipe.send(
                "Fetch.fulfillRequest",
                {
                    **token,
                    "responseCode": 200,
                    "responseHeaders": [
                        {"name": k, "value": v} for k, v in flags.items()
                    ],
                    "body": self.payload,
                },
                self.session,
            )
            self.payload = ""
        elif method == "Page.loadEventFired" and self.delivered:
            self.loaded = True
        elif method == "Page.frameNavigated":
            frame = data["frame"]
            require("parentId" not in frame and frame.get("url") == URL)
        elif method in {
            "Page.windowOpen",
            "Page.downloadWillBegin",
            "Page.javascriptDialogOpening",
        }:
            raise Closed("Действие закрыто.")


@contextmanager
def private_profile():
    temporary = tempfile.TemporaryDirectory(prefix="shiro-report-")
    try:
        yield Path(temporary.name).absolute()
    finally:
        # Edge под Windows иногда отпускает файлы рабочего профиля чуть
        # позднее закрытия основного процесса. Повторяем только очистку.
        stage("cleanup")
        for attempt in range(6):
            try:
                temporary.cleanup()
                break
            except OSError as error:
                if attempt == 5 or getattr(error, "winerror", None) not in {5, 32, 145}:
                    raise
                time.sleep(0.08 * (attempt + 1))


@contextmanager
def view(docx, *, capture=False, visible=False):
    exe = installed("auto")
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as proxy,
        private_profile() as root,
    ):
        # Сокет только занимает адрес. Прокси намеренно не слушает.
        proxy.bind(("127.0.0.1", 0))
        profile = root / "profile"
        settings = profile / "Default"
        settings.mkdir(parents=True)
        (settings / "Preferences").write_text(
            json.dumps({"translate": {"enabled": False}}), encoding="utf8"
        )
        cmd = [
            str(exe),
            "--remote-debugging-pipe",
            "--user-data-dir=" + str(profile),
            "--incognito",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-gpu",
            "--no-first-run",
            "--disable-sync",
            "--disable-breakpad",
            "--disable-extensions",
            "--disable-default-apps",
            "--disable-domain-reliability",
            "--metrics-recording-only",
            "--dns-prefetch-disable",
            "--no-default-browser-check",
            "--disable-search-engine-choice-screen",
            "--disable-notifications",
            "--deny-permission-prompts",
            "--disable-features=Translate,TranslateUI,AutofillServerCommunication",
            f"--proxy-server=http://127.0.0.1:{proxy.getsockname()[1]}",
            "--proxy-bypass-list=<-loopback>",
            "--disable-quic",
            "--lang=ru-RU",
            "--window-size=1070,840",
        ]
        if capture and not visible:
            cmd.append("--headless=new")
        elif capture:
            # В тесте видимое окно может оказаться перекрыто окном стенда.
            # Сохраняем отрисовку его поверхности в собственном процессе.
            cmd.extend(
                (
                    "--disable-backgrounding-occluded-windows",
                    "--disable-renderer-backgrounding",
                    "--disable-background-timer-throttling",
                )
            )
        with connection([*cmd, "about:blank"]) as channel:
            yield Preview(channel, docx, capture)


def image_for_review(page, *, zoom=False):
    """Только пиксели собственной локальной страницы. DOM недоступен.

    Полный размер ограничиваем до формирования снимка. Ширина 1024 CSS
    задаётся при подготовке однократного режима просмотра. Высоту берём
    от поверхности страницы, чтобы проверить таблицу ниже видимой области.
    """
    page.check()
    size = page.call("Page.getLayoutMetrics")["cssContentSize"]
    if zoom:
        if size["height"] > 4100:
            return None
        page.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1024, "height": 700, "deviceScaleFactor": 1.5, "mobile": False},
        )
        size = page.call("Page.getLayoutMetrics")["cssContentSize"]
    w, h = size["width"], size["height"]
    require(
        type(w) in (int, float)
        and type(h) in (int, float)
        and 705 <= w <= 1150
        and 330 <= h <= 8000
    )
    raw = page.call(
        "Page.captureScreenshot",
        {
            "format": "png",
            "fromSurface": True,
            "captureBeyondViewport": True,
            "clip": {"x": 0, "y": 0, "width": w, "height": h, "scale": 1},
        },
    )["data"]
    page.check()
    return raw


def serve(request, close):
    require(
        type(request) is dict
        and set(request)
        in (
            {"body", "capture"},
            {"body", "capture", "visible"},
            {"body", "visible", "capture", "proof"},
        )
    )
    capture = request["capture"]
    visible = request.get("visible", False)
    proof = request.get("proof", False)
    require(
        type(capture) is bool
        and type(visible) is bool
        and type(proof) is bool
        and (not proof or visible and not capture)
    )
    docx = decoded(request["body"], MAX_DOC)
    require(not close.is_set())
    with view(docx, capture=capture or proof, visible=visible) as page:
        image = None
        if proof:
            stage("proof import")
            from .proof import inspect

            stage("proof foreground")
            page.call("Page.bringToFront")
            page.check_window()
            require(not close.is_set())
            stage("proof capture")
            pixels = image_for_review(page)
            stage("proof read")
            cells, attempts = inspect(
                pixels,
                close.is_set,
                retake=lambda: image_for_review(page, zoom=True),
            )
            stage("proof result")
            require(not close.is_set())
            page.check()
            page.check_window()
            return {
                "sha256": hashlib.sha256(docx).hexdigest(),
                "version": page.version,
                "visible": True,
                "cells": cells,
                "attempts": attempts,
            }
        if capture:
            if visible:
                page.call("Page.bringToFront")
                page.check_window()
            stage("capture")
            image = page.call(
                "Page.captureScreenshot", {"format": "png", "fromSurface": True}
            )["data"]
            page.check()
            stage("captured")
        else:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and not close.wait(0.25):
                if page.pipe.process.poll() is not None:
                    break
                try:
                    page.check()
                except Closed:
                    if page.pipe.process.poll() is None:
                        raise
                    break
        return {
            "sha256": hashlib.sha256(docx).hexdigest(),
            "version": page.version,
            "image": image,
            "visible": visible or not capture,
        }


def listen(stop, done):
    """Отмена только из частного канала родителя. Нет доступа к консоли.

    Блокирующее чтение stdin через Windows CRT удерживает блокировку
    файлового дескриптора и может мешать загрузке нативных модулей OCR.
    Проверяем состояние канала без удержания CRT и без чтения сообщений.
    """
    try:
        if os.name == "nt":
            import ctypes
            import msvcrt
            from ctypes import wintypes

            handle = wintypes.HANDLE(msvcrt.get_osfhandle(0))
            pending = wintypes.DWORD()
            peek = ctypes.windll.kernel32.PeekNamedPipe
            while not done.is_set():
                if (
                    not peek(handle, None, 0, None, ctypes.byref(pending), None)
                    or pending.value
                ):
                    stop.set()
                    return
                done.wait(0.025)
        else:
            import select

            while not done.is_set():
                if select.select([0], [], [], 0.025)[0]:
                    stop.set()
                    return
    except (OSError, ValueError, TypeError, ImportError):
        stop.set()


def main():
    try:
        raw = sys.stdin.buffer.readline(LIMIT + 1)
        require(0 < len(raw) <= LIMIT)
        stop = threading.Event()

        done = threading.Event()
        reader = threading.Thread(target=listen, args=(stop, done), daemon=True)
        reader.start()
        try:
            reply = serve(json.loads(raw), stop)
        finally:
            done.set()
            reader.join(timeout=0.3)
        stage("closed")
    except (
        TypeError,
        ImportError,
        ValueError,
        RuntimeError,
        LookupError,
        OSError,
        ParseError,
        EOFError,
        OverflowError,
        zlib.error,
    ) as e:
        stage(type(e).__name__)
        reply = {"ok": False}
    sys.stdout.buffer.write(json.dumps(reply).encode("utf8"))


if __name__ == "__main__":
    main()
