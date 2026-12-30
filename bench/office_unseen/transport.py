"""Изолированный транспорт. Тестовая страница без сценариев, DOM и сети.

Только клики по свежему снимку собственного окна. Для браузера запрос
похож на HTTP, но до открытия сетевого соединения перехватывается целиком.
Ни одно обращение не передаётся серверу, даже на localhost.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import socket
import struct
import time
from contextlib import contextmanager

from integrations.office.pipe import Closed, NoReply, connection, installed
from integrations.office.statement_browser import private_profile

ORIGIN = "http://127.0.0.1"
START = "/post"
DATA = "/table"
CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; object-src 'none'; "
    "form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
)
MAX = 18000


def require(ok, reason):
    if not ok:
        raise Closed(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class FrameChanged(Closed):
    """Видимые элементы изменились. Нажатия не было."""


class InitialTimeout(Closed):
    """Нет ответа на первую навигацию. Управление ещё не передавалось."""


class Desk:
    def __init__(self, pipe, outlet, respond, size, visible=False):
        self.pipe = pipe
        self.folder = outlet
        self.respond = respond
        self.version = pipe.call("Browser.getVersion", timeout=25)["product"]
        page = self.page()
        require(page["url"] == "about:blank", "В новом профиле посторонний адрес")
        self.id = page["targetId"]
        self.session = pipe.call(
            "Target.attachToTarget", {"targetId": self.id, "flatten": True}
        )["sessionId"]
        self.ready = False
        self.route = ""
        self.request = ""
        self.count = 0
        self.file_id = None
        self.received = False
        self.ticket = None
        self.epoch = 0
        self.size = size
        self.steps = 0
        self.sent = 0
        self.call("Page.enable")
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
        self.call("Emulation.setScriptExecutionDisabled", {"value": True})
        self.call(
            "Fetch.enable",
            {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]},
        )
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": size[0],
                "height": size[1],
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )
        self.pipe.call(
            "Browser.setDownloadBehavior",
            {
                "behavior": "allowAndName",
                "downloadPath": str(self.folder),
                "eventsEnabled": True,
            },
            on_event=self.event,
        )
        try:
            result = self.call("Page.navigate", {"url": ORIGIN + START})
        except NoReply as error:
            if (
                self.count <= 1
                and self.steps == self.sent == 0
                and self.file_id is None
            ):
                raise InitialTimeout(
                    "Нет ответа на открытие учебного реестра."
                ) from error
            raise
        require(not result.get("errorText"), "Стартовая страница недоступна")
        if visible:
            self.call("Page.bringToFront")
            bounds = self.pipe.call(
                "Browser.getWindowForTarget", {"targetId": self.id}, on_event=self.event
            )["bounds"]
            require(
                bounds["windowState"] in ("normal", "maximized", "fullscreen"),
                "Окно свёрнуто",
            )

    def page(self):
        boot = not hasattr(self, "session")
        data = self.pipe.call(
            "Target.getTargets", on_event=None if boot else self.event
        )
        page = [item for item in data["targetInfos"] if item["type"] == "page"]
        require(len(page) == 1, "Изменилось число вкладок")
        return page[0]

    def call(self, method, params=None):
        return self.pipe.call(
            method,
            params,
            session=self.session,
            on_event=self.event,
            timeout=20 if method in ("Page.captureScreenshot", "Page.navigate") else 10,
        )

    def serve(self, request):
        token = {"requestId": request["requestId"]}
        q = request["request"]
        url = q["url"]
        if (
            request["resourceType"] != "Document"
            or q["method"] != "GET"
            or not url.startswith(ORIGIN + "/")
        ):
            self.pipe.send(
                "Fetch.failRequest",
                {**token, "errorReason": "BlockedByClient"},
                self.session,
            )
            if url != ORIGIN + "/favicon.ico":
                raise Closed("Заблокирован запрос за пределами упражнения")
            return
        path = url[len(ORIGIN) :]
        require(
            self.count < 18 and re.fullmatch(r"/[a-z0-9]{1,18}", path),
            "Недопустимый адрес",
        )
        body = self.respond(path)
        require(type(body) is bytes and 0 < len(body) <= MAX, "Размер страницы")
        self.count += 1
        download = path == DATA
        headers = {
            "Content-Type": "text/csv; charset=utf-8"
            if download
            else "text/html; charset=utf-8",
            "Content-Security-Policy": CSP,
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store, private, max-age=0",
            "X-Content-Type-Options": "nosniff",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        }
        if download:
            require(not self.sent, "Повтор загрузки")
            headers["Content-Disposition"] = 'attachment; filename="table.csv"'
            self.sent = len(body)
        else:
            self.request = url
            self.ready = False
        self.pipe.send(
            "Fetch.fulfillRequest",
            {
                **token,
                "responseCode": 200,
                "responseHeaders": [
                    {"name": k, "value": v} for k, v in headers.items()
                ],
                "body": base64.b64encode(body).decode("ascii"),
            },
            self.session,
        )

    def event(self, message):
        method = message.get("method")
        data = message.get("params", {})
        if method == "Browser.downloadWillBegin":
            guid = data["guid"]
            require(
                self.sent
                and self.file_id is None
                and data["url"] == ORIGIN + DATA
                and data["suggestedFilename"] == "table.csv"
                and re.fullmatch("[0-9a-fA-F-]{32,40}", guid),
                "Посторонняя загрузка",
            )
            self.file_id = guid
            return
        if method == "Browser.downloadProgress":
            require(
                data["guid"] == self.file_id
                and data["receivedBytes"] <= MAX
                and data["state"] != "canceled",
                "Загрузка прервана",
            )
            self.received = data["state"] == "completed"
            return
        if message.get("sessionId") != self.session:
            return
        if method == "Fetch.requestPaused":
            self.serve(data)
        elif method == "Page.frameNavigated":
            frame = data["frame"]
            require(
                frame["url"] == self.request
                and "parentId" not in frame
                and self.request,
                "Подмена документа",
            )
            self.route = frame["url"]
            self.epoch += 1
            self.ready = False
        elif method == "Page.loadEventFired":
            self.ready = bool(self.route) and self.route == self.request
        elif method in {
            "Page.frameAttached",
            "Page.windowOpen",
            "Page.javascriptDialogOpening",
            "Page.navigatedWithinDocument",
            "Inspector.targetCrashed",
            "Target.detachedFromTarget",
        }:
            raise Closed("Новый контекст за пределами окна")

    def valid(self):
        page = self.page()
        require(page["targetId"] == self.id, "Сменилась цель")
        if self.ready:
            require(page["url"] == self.route == self.request, "Неожиданный адрес")
        return self.ready

    def screen(self):
        limit = time.monotonic() + 8
        while time.monotonic() < limit:
            if not self.valid():
                time.sleep(0.012)
                continue
            epoch = self.epoch
            raw = self.call(
                "Page.captureScreenshot",
                {"format": "png", "fromSurface": True, "optimizeForSpeed": True},
            )
            if not self.valid() or epoch != self.epoch:
                continue
            pixels = base64.b64decode(raw["data"], validate=True)
            require(
                24 <= len(pixels) <= 6 << 20
                and pixels[:8] == b"\x89PNG\r\n\x1a\n"
                and struct.unpack(">II", pixels[16:24]) == self.size,
                "Размер снимка",
            )
            return pixels
        raise Closed("Нет готового окна")

    def observe(self):
        raw = self.screen()
        self.ticket = (digest(raw), self.epoch)
        return raw

    def click(self, x, y):
        token, self.ticket = self.ticket, None
        require(
            token
            and type(x) is int
            and type(y) is int
            and 0 <= x < self.size[0]
            and 0 <= y < self.size[1]
            and self.steps < 14,
            "Нет свежего наблюдения",
        )
        # Ввод только по повторно подтверждённому снимку без изменений.
        if token != (digest(self.screen()), self.epoch):
            raise FrameChanged("Кадр сменился перед нажатием")
        before = self.epoch
        for action in ("mouseMoved", "mousePressed", "mouseReleased"):
            payload = {"type": action, "x": x, "y": y}
            if action != "mouseMoved":
                payload.update(button="left", clickCount=1)
            self.call("Input.dispatchMouseEvent", payload)
        self.steps += 1
        stop = time.monotonic() + 0.34
        while time.monotonic() < stop and self.epoch == before and not self.sent:
            self.valid()
            time.sleep(0.012)

    def downloaded(self):
        limit = time.monotonic() + 6
        while time.monotonic() < limit and not self.received:
            self.valid()
            time.sleep(0.018)
        self.valid()
        require(
            self.file_id and self.received and self.sent, "Выгрузка не подтверждена"
        )
        file = self.folder / self.file_id
        require(
            list(self.folder.iterdir()) == [file]
            and not file.is_symlink()
            and file.is_file()
            and file.stat().st_size == self.sent,
            "Непроверенная выгрузка",
        )
        return file.read_bytes()


@contextmanager
def window(respond, size, visible=False):
    require(
        len(size) == 2 and 960 <= size[0] <= 1550 and 680 <= size[1] <= 1000,
        "Пределы окна",
    )
    exe = installed("edge" if os.name == "nt" else "auto")
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as block,
        private_profile() as tmp,
    ):
        block.bind(("127.0.0.1", 0))
        profile = tmp / "profile"
        out = tmp / "downloads"
        prefs = profile / "Default"
        prefs.mkdir(parents=True)
        out.mkdir()
        (prefs / "Preferences").write_text(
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
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--disable-background-timer-throttling",
            "--disable-features=Translate,TranslateUI,AutofillServerCommunication",
            f"--proxy-server=http://127.0.0.1:{block.getsockname()[1]}",
            "--proxy-bypass-list=<-loopback>",
            "--disable-quic",
            "--lang=ru-RU",
            "--window-size=1010,740",
        ]
        if not visible:
            cmd.append("--headless=new")
        with connection([*cmd, "about:blank"]) as pipe:
            yield Desk(pipe, out, respond, size, visible)
