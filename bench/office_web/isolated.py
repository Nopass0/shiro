"""Headless browser for one new exercise. No connection to an existing profile."""

from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .server import serving

BROWSER_ARGS = [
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
    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
]


def executable(override=None):
    if override:
        return str(Path(override).resolve(strict=True))
    for name in ("chromium", "chromium-browser", "google-chrome", "msedge"):
        if item := shutil.which(name):
            return item
    if os.name == "nt":
        for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            if not os.getenv(name):
                continue
            for rel in (
                "Microsoft/Edge/Application/msedge.exe",
                "Google/Chrome/Application/chrome.exe",
            ):
                p = Path(os.environ[name]) / rel
                if p.is_file():
                    return str(p)
    # Fall back to a local Playwright binary if already installed.
    return None


def viewport(width, height):
    if not (
        type(width) is int
        and type(height) is int
        and 960 <= width <= 2400
        and 700 <= height <= 1500
    ):
        raise ValueError("Для стенда выбери окно от 960×700 до 2400×1500.")


@dataclass
class Client:
    url: str
    version: str
    page: Any
    requests: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def intercept(self, route):
        if not route.request.url.startswith(self.url + "/"):
            self.issues.append("unexpected request")
            route.abort()
            return
        self.requests.append(route.request.method)
        route.continue_()

    def reject_popup(self, page):
        self.issues.append("popup")
        page.close()

    def local(self):
        return self.page.url.startswith(self.url + "/")


@contextmanager
def isolated(session, width, height, chromium):
    from playwright.sync_api import sync_playwright

    viewport(width, height)
    with serving(session) as url, sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, executable_path=executable(chromium), args=BROWSER_ARGS
        )
        try:
            ctx = browser.new_context(
                viewport={"width": width, "height": height},
                device_scale_factor=1,
                accept_downloads=True,
                service_workers="block",
                locale="ru-RU",
                permissions=[],
                reduced_motion="reduce",
            )
            page = ctx.new_page()
            client = Client(url, browser.version, page)
            ctx.route("**/*", client.intercept)
            page.set_default_timeout(3500)
            page.on("pageerror", lambda _: client.issues.append("page error"))
            ctx.on("page", client.reject_popup)
            try:
                yield client
            finally:
                ctx.close()
        finally:
            browser.close()
