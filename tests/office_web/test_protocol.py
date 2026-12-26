"""Loopback-only integration checks for the exercise's public HTTP forms."""

from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from bench.office_web.server import serving
from bench.office_web.session import Session


class LocalForms(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = Session(Path(folder.name), 173)
        self.url = self.enterContext(serving(self.session))
        parts = urlsplit(self.url)
        self.host, self.port = parts.hostname, parts.port
        self.assertEqual(self.host, "127.0.0.1")

    def request(self, path="/mail", body=None, headers=None):
        connection = HTTPConnection(self.host, self.port, timeout=5)
        try:
            command = "GET" if body is None else "POST"
            connection.request(command, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def send(self, body, **headers):
        defaults = {
            "Origin": self.url,
            "Content-Type": "application/x-www-form-urlencoded",
        }
        return self.request("/apply", body, defaults | headers)

    def select(self):
        case = self.session.case
        return urlencode(
            {
                "action": "open",
                "version": "0",
                "query": case.project,
                "attached": "on",
                "order": "new",
                "letter": case.last_approved().key,
            }
        )

    def test_public_pages_and_browser_restrictions(self):
        status, headers, content = self.request()
        self.assertEqual(status, 200)
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.assertNotIn("Set-Cookie", headers)
        text = content.decode()
        self.assertEqual(text.count('class="mailrow"'), 68)
        self.assertNotIn("steps.jsonl", text)
        self.assertNotIn("data-goal", text)
        self.assertNotIn("data-target", text)
        self.assertNotIn("http:", text)
        self.assertNotIn("https:", text)
        self.assertEqual(self.request("/")[1]["Location"], "/mail")
        self.assertEqual(self.request("/ui.js")[0], 200)
        self.assertEqual(self.request("/asset/draft")[0], 409)
        self.assertEqual(self.request("/missing")[0], 404)

    def test_origin_and_form_validation(self):
        post = self.select()
        self.assertEqual(self.request(headers={"Host": "service.invalid"})[0], 403)
        self.assertEqual(self.request(headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.send(post, Origin="http://service.invalid")[0], 403)
        self.assertEqual(self.send(post, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.send(post + "&action=book")[0], 400)
        self.assertEqual(self.send(b"z" * 16_385)[0], 413)
        self.assertEqual(self.session.events, [])

    def test_versioned_submission_and_file_download(self):
        post = self.select()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(self.send, [post, post]))
        self.assertEqual(sorted(r[0] for r in results), [303, 409])
        self.assertEqual(self.session.events, ["open"])
        status, headers, _ = self.send("action=save&version=1")
        self.assertEqual(status, 303)
        self.assertEqual(headers["Location"], "/files")
        status, headers, data = self.request("/asset/input")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "application/octet-stream")
        self.assertIn("attachment; filename*", headers["Content-Disposition"])
        self.assertEqual(data, self.session.read_asset("input")[1])
        self.assertEqual(self.request("/asset/other")[0], 409)
        self.assertEqual(self.send("action=preview&version=2")[0], 409)
        self.assertEqual(self.session.version, 2)
