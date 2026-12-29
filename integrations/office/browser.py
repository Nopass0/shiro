"""Окно только для одной локальной учебной смены. Нет ввода в систему."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import socket
import struct
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from bench.office_web.isolated import BROWSER_ARGS, viewport
from bench.office_web.loop import parse_action
from bench.office_web.records import DRAFT, MAX_FILE
from bench.office_web.session import VIEWS

from .pipe import Closed, connection, installed


class Screen:
    def __init__(self, channel, url, folder, width, height):
        viewport(width, height)
        if (
            not re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}", url)
            or int(url.rsplit(":", 1)[1]) > 65535
        ):
            raise Closed("Разрешён только локальный учебный сервер.")
        self.origin = url
        self.pipe = channel
        self.width, self.height = width, height
        self.download_dir = folder
        self.ready = False
        self.navigation = 0
        self.last_stop = None
        self.first_ready = False
        self.loads = Counter()
        self.observation = None
        self.last_frame = None
        self.repeats = 0
        self.main_frame = None
        self.download = None
        self.completed = False
        self.requests = 0
        self.local_requests = Counter()
        # При первом старте на новом компьютере браузер создаёт профиль,
        # ещё не управляющий вкладкой или какими-либо действиями.
        self.version = channel.call("Browser.getVersion", timeout=30)["product"]
        pages = [
            t
            for t in channel.call("Target.getTargets")["targetInfos"]
            if t["type"] == "page"
        ]
        if len(pages) != 1 or pages[0]["url"] != "about:blank":
            raise Closed("В новом профиле ожидалась ровно одна пустая вкладка.")
        self.target = pages[0]["targetId"]
        self.session = channel.call(
            "Target.attachToTarget", {"targetId": self.target, "flatten": True}
        )["sessionId"]
        self.command("Page.enable")
        self.command(
            "Fetch.enable",
            {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]},
        )
        self.command(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )
        self.pipe.call(
            "Browser.setDownloadBehavior",
            {
                "behavior": "allowAndName",
                "downloadPath": str(self.download_dir),
                "eventsEnabled": True,
            },
            on_event=self.event,
        )
        navigation = self.command("Page.navigate", {"url": url + "/mail"})
        if navigation.get("errorText"):
            raise Closed("Учебная страница не открылась.")
        self.main_frame = navigation["frameId"]
        # На быстрой локальной странице событие полной загрузки иногда
        # приходит до ответа на Page.navigate. Принимаем его только для
        # того же кадра и неизменившейся навигации. Адрес проверим отдельно.
        if self.navigation and self.last_stop == (self.main_frame, self.navigation):
            self.ready = True

    def command(self, name, params=None):
        return self.pipe.call(
            name,
            params,
            session=self.session,
            on_event=self.event,
            timeout=30 if name == "Page.navigate" else 10,
        )

    def allowed(self, url, method):
        if method == "POST":
            return url == self.origin + "/apply"
        return method == "GET" and url in {
            self.origin + v for v in VIEWS | {"/ui.css", "/ui.js", "/asset/draft"}
        }

    def event(self, message):
        method = message.get("method")
        params = message.get("params", {})
        if method in {
            "Page.frameStartedLoading",
            "Page.frameNavigated",
            "Page.frameStoppedLoading",
        }:
            self.loads[method] += 1
        if method == "Fetch.requestPaused":
            req = params["request"]
            if not self.allowed(req["url"], req["method"]):
                raise Closed("Запрос за пределами учебной страницы заблокирован.")
            self.requests += 1
            self.local_requests[
                req["method"] + " " + req["url"][len(self.origin) :]
            ] += 1
            self.pipe.send(
                "Fetch.continueRequest",
                {"requestId": params["requestId"]},
                self.session,
            )
        elif method == "Page.frameNavigated":
            frame = params["frame"]
            if "parentId" in frame or frame["url"] not in {
                self.origin + v for v in VIEWS
            }:
                raise Closed("Окно покинуло учебную страницу.")
            self.main_frame = frame["id"]
            self.navigation += 1
            self.ready = False
        elif method == "Page.frameStartedLoading":
            self.navigation += 1
            self.ready = False
        elif method == "Page.frameStoppedLoading":
            frame_id = params.get("frameId")
            self.last_stop = (frame_id, self.navigation)
            if frame_id and frame_id == self.main_frame:
                self.ready = True
        elif method == "Browser.downloadWillBegin":
            if (
                self.download is not None
                or params.get("url") != self.origin + "/asset/draft"
                or params.get("suggestedFilename") != DRAFT
                or params.get("frameId") != self.main_frame
                or not re.fullmatch(r"[0-9a-fA-F-]{32,40}", params.get("guid", ""))
            ):
                raise Closed("Ожидалась одна загрузка учебного черновика.")
            self.download = params["guid"]
        elif method == "Browser.downloadProgress":
            if (
                params.get("guid") != self.download
                or params.get("receivedBytes", 0) > MAX_FILE
                or params.get("state") == "canceled"
            ):
                raise Closed("Непредвиденная загрузка.")
            self.completed = params.get("state") == "completed"
        elif method in {
            "Page.frameAttached",
            "Page.windowOpen",
            "Page.javascriptDialogOpening",
            "Page.navigatedWithinDocument",
            "Target.detachedFromTarget",
            "Inspector.targetCrashed",
        }:
            raise Closed("Изменился контекст учебной вкладки.")

    def check_target(self):
        # Проверяем принадлежность вкладки до выдачи кадра и перед вводом.
        info = self.pipe.call(
            "Target.getTargetInfo", {"targetId": self.target}, on_event=self.event
        )["targetInfo"]
        if info["targetId"] != self.target or info["type"] != "page":
            raise Closed("Учебная вкладка закрыта.")
        if self.ready and info["url"] not in {self.origin + v for v in VIEWS}:
            raise Closed("Открыт посторонний адрес.")
        return self.ready

    def capture(self, delay, *, rapid=False):
        self.observation = None
        deadline = time.monotonic() + (12 if self.first_ready else 30)
        retried = False
        params = {"format": "png", "fromSurface": True}
        if rapid:
            params["optimizeForSpeed"] = True
        time.sleep(delay)
        while time.monotonic() < deadline:
            if self.check_target():
                version = self.navigation
                data = self.command("Page.captureScreenshot", params)["data"]
                if not self.ready or version != self.navigation:
                    continue
                png = base64.b64decode(data, validate=True)
                if (
                    len(png) > 12 * 1024**2
                    or len(png) < 24
                    or png[:8] != b"\x89PNG\r\n\x1a\n"
                    or struct.unpack(">II", png[16:24]) != (self.width, self.height)
                ):
                    raise Closed("Неверный размер кадра.")
                if rapid:
                    key = hashlib.sha256(png).digest()
                    # Не повторяем ввод или действие по старому кадру.
                    # Если новый снимок совпал с предыдущим, даём странице
                    # обычные 320 мс и ещё раз проверяем адрес и навигацию.
                    if key == self.last_frame and not retried:
                        self.repeats += 1
                        retried = True
                        time.sleep(max(0.0, 0.320 - delay))
                        continue
                    self.last_frame = key
                else:
                    self.last_frame = None
                self.observation = version
                self.first_ready = True
                return png
            time.sleep(0.015)
        raise Closed("Не удалось дождаться отрисовки страницы.")

    def dispatch(self, action):
        action = parse_action(action, self.width, self.height)
        observed, self.observation = self.observation, None
        if not self.check_target() or observed != self.navigation:
            raise Closed("Во время решения произошёл переход.")
        kind = action["action"]
        if kind in ("click", "scroll"):
            xy = {"x": action["x"], "y": action["y"]}
            self.command("Input.dispatchMouseEvent", {"type": "mouseMoved", **xy})
            if kind == "scroll":
                self.command(
                    "Input.dispatchMouseEvent",
                    {"type": "mouseWheel", "deltaX": 0, "deltaY": action["dy"], **xy},
                )
            else:
                for direction in ("mousePressed", "mouseReleased"):
                    self.command(
                        "Input.dispatchMouseEvent",
                        {
                            "type": direction,
                            "button": "left",
                            "clickCount": 1,
                            **xy,
                        },
                    )
        elif kind == "type":
            self.command("Input.insertText", {"text": action["text"]})
        elif kind == "key" and action["key"] == "Control+a":
            for edge in ("rawKeyDown", "keyUp"):
                self.command(
                    "Input.dispatchKeyEvent",
                    {
                        "type": edge,
                        "modifiers": 2,
                        "key": "a",
                        "code": "KeyA",
                        "windowsVirtualKeyCode": 65,
                    },
                )
        else:
            raise Closed("Команда вне набора учебной смены.")

    def downloaded(self):
        limit = time.monotonic() + 2
        while not self.completed and time.monotonic() < limit:
            self.check_target()
            time.sleep(0.02)
        if not self.completed or not self.download:
            return None
        p = self.download_dir / self.download
        if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_FILE:
            raise Closed("Загрузка не совпала с ожидаемым файлом.")
        return p.read_bytes()


@contextmanager
def window(url, width, height, *, browser="auto", show=False):
    executable = installed(browser)
    # Порт только зарезервирован. Соединения на него никто не принимает.
    # Внешние HTTP(S) запросы браузера не пересылаются. Для учебного
    # localhost дополнительное разрешение проверяет каждый путь отдельно.
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as deny_proxy,
        tempfile.TemporaryDirectory(
            prefix="shiro-office-", ignore_cleanup_errors=True
        ) as tmp,
    ):
        deny_proxy.bind(("127.0.0.1", 0))
        proxy_port = deny_proxy.getsockname()[1]
        root = Path(tmp).absolute()
        profile = root / "profile"
        downloads = root / "downloads"
        downloads.mkdir()
        # Отдельный профиль. Не вызываем перевод страницы и не открываем
        # системную панель загрузок поверх учебного окна.
        settings = profile / "Default"
        settings.mkdir(parents=True)
        preferences = {
            "translate": {"enabled": False},
            "intl": {"accept_languages": "ru-RU,ru", "selected_languages": "ru-RU,ru"},
            "download": {
                "prompt_for_download": False,
                "default_directory": str(downloads),
            },
        }
        (settings / "Preferences").write_text(json.dumps(preferences), encoding="utf8")
        command = [
            str(executable),
            *(
                flag
                for flag in BROWSER_ARGS
                if not flag.startswith("--host-resolver-rules=")
            ),
            "--remote-debugging-pipe",
            "--user-data-dir=" + str(profile),
            "--no-default-browser-check",
            "--disable-search-engine-choice-screen",
            "--disable-notifications",
            "--deny-permission-prompts",
            "--force-device-scale-factor=1",
            "--disable-features=Translate,TranslateUI,AutofillServerCommunication",
            f"--proxy-server=http://127.0.0.1:{proxy_port}",
            "--proxy-bypass-list=127.0.0.1",
            "--disable-quic",
            "--lang=ru-RU",
            f"--window-size={width + 32},{height + 128}",
        ]
        if not show:
            command.append("--headless=new")
        with connection([*command, "about:blank"]) as transport:
            yield Screen(transport, url, downloads, width, height)
