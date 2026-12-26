"""Serve a single newly-created case on IPv4 loopback only."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from urllib.parse import parse_qs, quote

from .records import Invalid
from .session import VIEWS
from .views import page

RETRY_VIEW = {
    "open": "/mail",
    "save": "/letter",
    "inspect": "/files",
    "restore": "/files",
    "retry": "/files",
    "preview": "/table",
    "book": "/table",
    "report": "/report",
    "draft": "/draft",
    "review": "/draft",
}
ASSETS = {
    "/ui.js": "text/javascript; charset=utf-8",
    "/ui.css": "text/css; charset=utf-8",
}
CSP = "default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, session, port):
        self.session = session
        self.assets = {k: Path(__file__).with_name(k[1:]).read_bytes() for k in ASSETS}
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host

    def server_bind(self):
        # Avoid even a local reverse DNS lookup.
        TCPServer.server_bind(self)
        self.server_name = "127.0.0.1"
        self.server_port = self.socket.getsockname()[1]


class Handler(BaseHTTPRequestHandler):
    server_version = "OfficeWeb"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def log_message(self, *_):
        pass

    def reply(self, status, data=b"", mime="text/plain; charset=utf-8", extra=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def allowed(self):
        return (
            self.client_address[0] == "127.0.0.1"
            and self.headers.get_all("Host") == [self.server.host]
            and self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")
        )

    def do_GET(self):
        if not self.allowed():
            return self.reply(403)
        path = self.path
        if path == "/":
            return self.reply(303, extra={"Location": "/mail"})
        if path in ASSETS:
            return self.reply(200, self.server.assets[path], ASSETS[path])
        s = self.server.session
        try:
            with s.lock:
                if path in VIEWS:
                    return self.reply(200, page(s, path), "text/html; charset=utf-8")
                if path.startswith("/asset/"):
                    name, data = s.read_asset(path[7:])
                    header = "attachment; filename*=UTF-8''" + quote(name, safe="")
                    return self.reply(
                        200,
                        data,
                        "application/octet-stream",
                        {"Content-Disposition": header},
                    )
        except (ValueError, KeyError, OSError, UnicodeError):
            return self.reply(
                409, "Файл изменён или недоступен. Проверь учебную папку.".encode()
            )
        return self.reply(404)

    def do_POST(self):
        if not self.allowed() or self.headers.get_all("Origin") != [self.server.url]:
            return self.reply(403)
        if self.path != "/apply":
            return self.reply(404)
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            return self.reply(415)
        lengths = self.headers.get_all("Content-Length") or []
        if (
            len(lengths) != 1
            or not lengths[0].isdecimal()
            or len(lengths[0]) > 5
            or int(lengths[0]) > 16_384
            or "Transfer-Encoding" in self.headers
        ):
            return self.reply(413)
        size = int(lengths[0])
        s = self.server.session
        try:
            body = self.rfile.read(size)
            if len(body) != size:
                return self.reply(400)
            values = parse_qs(
                body.decode("ascii"),
                keep_blank_values=True,
                strict_parsing=True,
                errors="strict",
                max_num_fields=24,
            )
            if any(len(v) != 1 for v in values.values()):
                return self.reply(400)
            form = {k: v[0] for k, v in values.items()}
            new_path = s.apply(form)
        except Invalid as exc:
            with s.lock:
                error = page(s, RETRY_VIEW.get(form.get("action"), "/mail"), str(exc))
            return self.reply(409, error, "text/html; charset=utf-8")
        except (ValueError, OSError, KeyError, UnicodeError):
            return self.reply(400, "Данные формы или файла некорректны.".encode())
        return self.reply(303, extra={"Location": new_path})


@contextmanager
def serving(session, port=0):
    with LocalServer(session, port) as http:
        thread = threading.Thread(
            target=http.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            yield http.url
        finally:
            http.shutdown()
            thread.join(timeout=2)
