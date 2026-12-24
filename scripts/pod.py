"""Restricted, one-pod Runpod v2 client. No GitHub or Runpod keys on the GPU.

The API's stopAt guard is set on the create request, before startup, and
tightened against the reported compute rate. No persistent volume, no ports.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import time
import uuid
import zipfile
from pathlib import Path

import requests

API = "https://api.runpod.io/v2"
DISK = 20
STATE = Path(".local/pod.json")
GPU = {
    "4090": "NVIDIA GeForce RTX 4090",
    "A40": "NVIDIA A40",
    "A5000": "NVIDIA RTX A5000",
    "3090": "NVIDIA GeForce RTX 3090",
    "5090": "NVIDIA GeForce RTX 5090",
}
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
REPO = "Nopass0/shiro"


class APIError(RuntimeError):
    def __init__(self, status, detail):
        super().__init__(f"Runpod {status}: {detail}")
        self.status = status


def call(method, path, body=None, key=None):
    headers = {"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]}
    if key:
        headers["Idempotency-Key"] = key
    for attempt in range(5):
        try:
            r = requests.request(
                method,
                API + path,
                headers=headers,
                json=body,
                timeout=(12, 40),
                allow_redirects=False,
            )
        except requests.RequestException:
            if attempt == 4 or (method == "POST" and key is None):
                raise
            time.sleep(2**attempt)
            continue
        if r.status_code == 429 and attempt < 4:
            time.sleep(max(2, int(r.headers.get("Retry-After", 10))))
            continue
        if 500 <= r.status_code and attempt < 4 and method == "GET":
            time.sleep(2**attempt)
            continue
        if not 200 <= r.status_code < 300:
            try:
                detail = r.json().get("detail", "request failed")
            except ValueError:
                detail = "request failed"
            raise APIError(r.status_code, str(detail)[:380])
        return r.json() if r.content else {}
    raise RuntimeError("unavailable")


def balance():
    return float(call("GET", "/billing/balance")["balanceAmount"])


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def saved():
    if not STATE.exists():
        return {}
    return json.loads(STATE.read_text())


def record(s):
    STATE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=2) + "\n")
    os.replace(tmp, STATE)


def active():
    s = saved()
    if not s.get("id") or s.get("closed"):
        raise RuntimeError("No active Shira pod")
    return s


def route():
    return "/pods/" + active()["id"]


def remote(command, timeout=20):
    r = call("POST", route() + "/exec", {"command": command, "timeoutSeconds": timeout})
    if r.get("timedOut") or r.get("truncated") or r.get("exitCode") != 0:
        raise RuntimeError("pod command incomplete: " + str(r.get("stderr", ""))[-600:])
    return r.get("stdout", "")


def allowed_seconds(start, cap, spent, rate, minutes):
    if not (0 < rate < 10 and 0 < cap and 0 <= spent <= cap and 0 < minutes <= 720):
        raise ValueError("invalid budget")
    available = cap - spent - max(0.12, cap * 0.06)
    seconds = (
        min(
            math.floor(available * 3600 / (rate + DISK * 0.10 / (28 * 24))),
            int(60 * minutes),
        )
        - 40
    )
    if seconds < 180:
        raise ValueError("budget exhausted")
    return utc(start + seconds)


def deploy(gpu, cap, minutes, ceiling):
    if saved().get("id") and not saved().get("closed"):
        raise RuntimeError("existing pod in ledger")
    previous = saved().get("charged", 0.0)
    funds = balance()
    cap = min(cap, previous + funds)
    if cap - previous < 0.40:
        raise ValueError("Need at least $0.40 remaining")
    start = time.time()
    # Initial short guard. No storage billing after stop, even if this client disappears.
    deadline = allowed_seconds(start, cap, previous, ceiling, min(12, minutes))
    uid = uuid.uuid4().hex
    name = "shira-" + uid[:12]
    cfg = {
        "name": name,
        "gpu": {"id": GPU[gpu], "count": 1, "minCudaVersion": "12.8"},
        "image": IMAGE,
        "cloud": "SECURE",
        "disk": DISK,
        "ports": [],
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        "stopAt": deadline,
        "entrypoint": ["/bin/bash", "-lc"],
        "cmd": ["mkdir -p /workspace && exec tail -f /dev/null"],
    }
    s = {
        "cap": cap,
        "start": start,
        "initial": funds,
        "spent_before": previous,
        "name": name,
        "charged": previous,
        "gpu": gpu,
        "stop": deadline,
        "minutes": minutes,
        "max_rate": ceiling,
        "request": uid,
    }
    record(s)
    try:
        pod = call("POST", "/pods", cfg, key=uid)
    except Exception:
        # Reconcile a lost creation response. Never submit a second create.
        pods = [p for p in call("GET", "/pods")["pods"] if p["name"] == name]
        if len(pods) != 1:
            raise
        pod = pods[0]
    s["id"] = pod["id"]
    s["hourly"] = float(pod["cost"])
    record(s)
    if not 0 < s["hourly"] <= ceiling or not pod.get("stopAt"):
        close()
        raise RuntimeError("hourly price over limit or missing guard")
    print(
        "created",
        s["gpu"],
        "compute USD/h",
        s["hourly"],
        "initial stop",
        deadline,
        flush=True,
    )
    return s


def inspect():
    s = active()
    pod = call("GET", route())
    if pod["name"] != s["name"]:
        raise RuntimeError("wrong pod")
    spent = max(0, time.time() - s["start"]) * (s["hourly"] + DISK * 0.10 / 672) / 3600
    return dict(
        gpu=s["gpu"],
        status=pod["status"],
        hourly=pod["cost"],
        stop=pod.get("stopAt"),
        estimate=round(spent + s["spent_before"], 5),
    )


def extend():
    s = active()
    state = inspect()
    if not state["hourly"] <= s["max_rate"]:
        raise RuntimeError("rate changed")
    stop = allowed_seconds(
        s["start"], s["cap"], s["spent_before"], state["hourly"], s["minutes"]
    )
    r = call("PATCH", route(), {"stopAt": stop})
    if (
        not r.get("stopAt")
        or abs(
            dt.datetime.fromisoformat(r["stopAt"].replace("Z", "+00:00")).timestamp()
            - dt.datetime.fromisoformat(stop).timestamp()
        )
        > 1
    ):
        raise RuntimeError("unexpected provider deadline")
    s["stop"] = stop
    record(s)
    return stop


def close():
    s = active()
    try:
        if call("GET", route())["name"] != s["name"]:
            raise RuntimeError("wrong pod")
        call("DELETE", route())
    except APIError as e:
        if e.status != 404:
            raise
    for _ in range(20):
        try:
            if call("GET", route())["status"] == "TERMINATED":
                break
        except APIError as e:
            if e.status == 404:
                break
            raise
        time.sleep(3)
    else:
        raise RuntimeError("Termination unconfirmed")
    s["closed"] = time.time()
    s["final"] = balance()
    wall = (s["closed"] - s["start"]) * (s["hourly"] + DISK * 0.1 / 672) / 3600
    s["charged"] = s["spent_before"] + max(wall, s["initial"] - s["final"], 0.0)
    record(s)
    print(
        "terminated, account balance change",
        round(s["initial"] - s["final"], 6),
        "cumulative upper estimate",
        round(s["charged"], 6),
    )


def wait_ready():
    start = time.monotonic()
    while time.monotonic() - start < 480:
        status = inspect()
        if status["status"] in ("TERMINATED", "EXITED", "STOPPED", "FAILED"):
            raise RuntimeError(str(status))
        if status["status"] == "RUNNING":
            try:
                print(
                    remote(
                        [
                            "nvidia-smi",
                            "--query-gpu=name,memory.total,driver_version",
                            "--format=csv",
                        ]
                    ),
                    flush=True,
                )
                return
            except APIError as e:
                if e.status not in (409, 423, 503, 502):
                    raise
        print(status, flush=True)
        time.sleep(12)
    raise RuntimeError("startup timeout")


def git_revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def install(revision=None):
    rev = revision or git_revision()
    if not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("expected commit")
    # Send only committed code and authored data. No checkout secrets or weights.
    bundle = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=tar.gz",
            rev,
            "shira",
            "data",
            "scripts",
            "configs",
            "requirements-train.txt",
        ]
    )
    if len(bundle) > 700_000:
        raise ValueError("Training source bundle too large")
    txt = base64.b64encode(bundle).decode("ascii")
    prog = """import base64,hashlib,io,os,sys,tarfile,pathlib
buf=base64.b64decode(''.join(sys.argv[2:]),validate=True)
if hashlib.sha256(buf).hexdigest()!=sys.argv[1]:raise ValueError('source checksum')
root=pathlib.Path('/workspace/project')
with tarfile.open(fileobj=io.BytesIO(buf),mode='r:gz') as archive:
 for file in archive:
  if not file.isfile():continue
  name=pathlib.PurePosixPath(file.name)
  if '..' in name.parts or name.is_absolute():raise ValueError(name)
  if name.parts[0] not in ('shira','data','scripts','configs','requirements-train.txt'):raise ValueError(name)
  dest=root/name
  dest.parent.mkdir(parents=True,exist_ok=True)
  tmp=dest.with_suffix('.tmp')
  tmp.write_bytes(archive.extractfile(file).read())
  os.replace(tmp,dest)
print('verified')
"""
    if (
        remote(
            [
                "python",
                "-c",
                prog,
                hashlib.sha256(bundle).hexdigest(),
                *[txt[j : j + 4000] for j in range(0, len(txt), 4000)],
            ],
            25,
        ).strip()
        != "verified"
    ):
        raise IOError("incomplete source transfer")
    print("source", rev, flush=True)


def start(name, argv):
    if not re.fullmatch(r"[a-z0-9_-]+", name):
        raise ValueError("job name")
    return remote(
        [
            "python",
            "-c",
            """import os,sys,subprocess
from pathlib import Path
name=sys.argv[1]
os.chdir('/workspace/project');os.makedirs('runs',exist_ok=True)
log=open('runs/'+name+'.log','xb')
p=subprocess.Popen([sys.executable,'-u','-c','''import subprocess,sys,pathlib
code=subprocess.call(sys.argv[2:])
pathlib.Path('runs/'+sys.argv[1]+'.done').write_text(str(code))
''',*sys.argv[1:]],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
print(p.pid)
""",
            name,
            *argv,
        ]
    )


def job_status(name):
    return json.loads(
        remote(
            [
                "python",
                "-c",
                """from pathlib import Path
import json,sys
base=Path('/workspace/project/runs')/sys.argv[1]
p=base.with_suffix('.done')
print(json.dumps(dict(exit=int(p.read_text()) if p.exists() else None,tail=base.with_suffix('.log').read_text(errors='replace')[-1700:])))
""",
                name,
            ]
        )
    )


def retrieve(src, dst, expected=None):
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", src) or ".." in src or src.startswith("/"):
        raise ValueError(src)
    src = "/workspace/project/runs/" + src
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    size, sha = remote(
        [
            "python",
            "-c",
            """import sys,os,hashlib
with open(sys.argv[1],'rb') as f:print(os.fstat(f.fileno()).st_size,hashlib.file_digest(f,'sha256').hexdigest())
""",
            src,
        ]
    ).split()
    size = int(size)
    if size > 96_000_000 or (expected and expected != sha):
        raise ValueError("unexpected size or digest")
    part = dst.with_suffix(dst.suffix + ".part")
    chunk = 690000
    with part.open("wb") as f:
        for i in range(0, size, chunk):
            encoded = remote(
                [
                    "python",
                    "-c",
                    """import base64,sys
with open(sys.argv[1],'rb') as f:
 f.seek(int(sys.argv[2]));print(base64.b64encode(f.read(int(sys.argv[3]))).decode())
""",
                    src,
                    str(i),
                    str(chunk),
                ]
            )
            buf = base64.b64decode(encoded.strip(), validate=True)
            if len(buf) != min(size - i, chunk):
                raise IOError("short transfer")
            f.write(buf)
    if hashlib.sha256(part.read_bytes()).hexdigest() != sha:
        raise IOError("digest mismatch")
    os.replace(part, dst)
    return sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=[
            "status",
            "close",
            "launch",
            "balance",
            "setup",
            "logs",
            "fetch",
            "extend",
        ],
    )
    p.add_argument("--gpu", choices=GPU, default="4090")
    p.add_argument("--cap", type=float)
    p.add_argument("--max-hourly", type=float, default=1.05)
    p.add_argument("--minutes", type=int, default=240)
    p.add_argument("--job", default="dialogue")
    p.add_argument("--file")
    a = p.parse_args()
    if a.action == "launch":
        if not a.cap or a.cap <= 0:
            p.error("Pass an explicit total --cap in USD")
        deploy(a.gpu, a.cap, a.minutes, a.max_hourly)
        try:
            wait_ready()
            print("verified deadline", extend())
        except BaseException:
            close()
            raise
    elif a.action == "balance":
        print(balance())
    elif a.action == "status":
        print(inspect())
    elif a.action == "close":
        close()
    elif a.action == "setup":
        install()
    elif a.action == "extend":
        print(extend())
    elif a.action == "logs":
        print(job_status(a.job)["tail"])
    elif a.action == "fetch":
        print(retrieve(a.file, Path("runs/pod") / a.file))


if __name__ == "__main__":
    main()


def send_corpus(path):
    """Stream a private, reviewed training archive to the current ephemeral disk."""
    src = Path(path)
    data = src.read_bytes()
    if not zipfile.is_zipfile(src) or len(data) > 64_000_000:
        raise ValueError("expected a small voice archive")
    sha = hashlib.sha256(data).hexdigest()
    prog = """import sys,base64,hashlib,pathlib,os
out=pathlib.Path('/workspace/project/data/raw/voice')
out.mkdir(parents=True,exist_ok=True,mode=0o700)
part=out/'voice.zip.part'
i,total=int(sys.argv[1]),int(sys.argv[2])
b=base64.b64decode(''.join(sys.argv[4:]),validate=True)
with part.open('wb' if i==0 else 'r+b') as f:
 f.seek(i);f.write(b)
if i+len(b)==total:
 if hashlib.sha256(part.read_bytes()).hexdigest()!=sys.argv[3]:raise ValueError('bad checksum')
 os.replace(part,out/'voice.zip')
print(len(b))"""
    block = 304000
    for i in range(0, len(data), block):
        chunk = data[i : i + block]
        txt = base64.b64encode(chunk).decode("ascii")
        args = ["python", "-c", prog, str(i), str(len(data)), sha] + [
            txt[j : j + 4000] for j in range(0, len(txt), 4000)
        ]
        for attempt in range(3):
            try:
                written = remote(args)
                break
            except (APIError, requests.RequestException):
                if attempt == 2:
                    raise
        if int(written) != len(chunk):
            raise IOError("short write")
    return sha
