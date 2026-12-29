"""The visible practice browser requires a valid per-step desktop receipt."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from integrations.office.desktop import HEIGHT, WIDTH, Gate
from integrations.office.pipe import Closed


def test_packet_contains_shrunken_view_and_never_typed_text():
    pixels = np.full((HEIGHT, WIDTH, 3), 159, np.uint8)
    png = cv2.imencode(".png", pixels)[1].tobytes()
    pipe = io.BytesIO()
    gate = Gate(io.BytesIO(b"ok 0\nok 1\nok 2\n"), pipe)
    gate.begin(Path("office-web-abcdefgh"))
    gate.propose(1, {"action": "click", "x": 100, "y": 200}, png)
    gate.propose(2, {"action": "type", "text": "avoid echo"}, png)
    a, b, c = map(json.loads, pipe.getvalue().splitlines())
    assert a == {"event": "begin", "n": 0, "folder": "office-web-abcdefgh"}
    assert b["xy"] == [100, 200] and c["xy"] is None and c["kind"] == "type"
    assert "avoid echo" not in str(c) and len(pipe.getvalue()) < 100000
    with pytest.raises(Closed):
        gate.propose(2, {"action": "key"}, png)
    with pytest.raises(Closed):
        gate.propose(3, {"action": "exec"}, png)
    with pytest.raises(Closed):
        gate.propose(3, {"action": "click"}, b"invalid")


@pytest.mark.parametrize(
    "reply", [b"", b"ok 1\n", b"stop\n", b"ok 0 extra\n", b"ok 0", b"a" * 500]
)
def test_eof_or_incorrect_grant_terminates(reply):
    g = Gate(io.BytesIO(reply), io.BytesIO())
    with pytest.raises(Closed):
        g.begin(Path("office-web-12345678"))
    assert not g.next


def test_desktop_request_is_fixed_and_has_no_network_or_path_override(monkeypatch):
    import integrations.office.desktop as runner

    for bad in ("--url", "--out", "--command", "--browser", "--hidden", "--width"):
        monkeypatch.setattr(sys, "argv", ["shiro", "--seed", "123", bad, "invalid"])
        with pytest.raises(SystemExit) as e:
            runner.main()
        assert e.value.code == 2


@pytest.mark.parametrize("flag,delay", [(False, 320), (True, 50)])
def test_speed_only_changes_the_pacing_and_capture(monkeypatch, flag, delay):
    import integrations.office.desktop as runner

    seen = []

    def fake(args, *, gate):
        seen.append((args, gate))
        return {"ok": True}

    gate = type("Stub", (), {"finish": lambda self, result: None})()
    monkeypatch.setattr(runner, "exercise", fake)
    assert runner.run(gate, 432, rapid=flag) == 0
    [(args, active)] = seen
    assert active is gate and args.show and not args.record
    assert args.delay == delay and args.rapid == flag
    assert args.seed == 432 and args.width == 1280 and args.height == 800


@pytest.mark.skipif(
    os.getenv("OFFICE_WEB_BROWSER") != "1",
    reason="uses an isolated local teaching browser",
)
@pytest.mark.parametrize("interrupted", [False, True])
def test_real_desktop_replay_or_interruption(tmp_path, interrupted):
    # The child owns the generated folder. Cancel an action during a real
    # type proposal and verify that it never appears in the dispatch counts.
    program = (
        "import pathlib,sys; from integrations.office.desktop import run,Gate; "
        "raise SystemExit(run(Gate(sys.stdin.buffer,sys.stdout.buffer),576983278,"
        "show=False,typo=True,out=pathlib.Path(sys.argv[1])))"
    )
    proc = subprocess.Popen(
        [sys.executable, "-B", "-X", "utf8", "-u", "-c", program, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    packets = []
    try:
        for i in range(102):
            line = proc.stdout.readline(900002)
            assert line and line.endswith(b"\n")
            packet = json.loads(line)
            if packet["event"] == "finish":
                break
            assert packet["n"] == i
            if i and packet["kind"] == "type" and interrupted:
                proc.stdin.close()
                packet = json.loads(proc.stdout.readline())
                break
            packets.append(packet)
            proc.stdin.write(f"ok {i}\n".encode())
            proc.stdin.flush()
        assert packet["event"] == "finish"
        assert proc.wait(timeout=12) == int(interrupted)
        report = json.loads(
            (tmp_path / packets[0]["folder"] / "Проверка.json").read_text("utf8")
        )
        assert report["ok"] == packet["ok"] == (not interrupted)
        assert packet["download_sha256"] == report.get("download_sha256")
        assert sum(report["actions"].values()) == packet["steps"] == len(packets) - 1
        if interrupted:
            assert report["reason"] == "interrupted" and "type" not in report["actions"]
        else:
            assert packet["download"] and packet["checked"] == packet["total"] == 10
            assert (
                packet["reviewed"] and packet["corrected"] == 1 and packet["injected"]
            )
    finally:
        proc.stdin.close()
        if proc.poll() is None:
            proc.wait(timeout=20)
        proc.stdout.close()
