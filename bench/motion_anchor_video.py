"""One public recording at a time. Controlled warps and an independent real motion proxy."""

from __future__ import annotations

import struct
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from scripts import vpt_stream as vpt

# The tested runtime gets one 128 x 72 RGB pair. Its algorithm and weights are
# shared with the offline studio. Only evaluation uses the larger video.
W, H = 128, 72
RATIO = 5
CX, CY = W // 2, H // 2
CHANNELS = 32
SEED = 403688
INTERVALS = (1, 4, 8)
CONTROLLED = ("precision", "small", "sweep", "cover", "duplicate", "switch")
LIMIT = 94_000_000
cv2.setNumThreads(1)


def frames(row, path):
    voxel = RATIO * RATIO * W * H * 3
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        f"scale={W * RATIO}:{H * RATIO}:flags=area,format=rgb24",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(row["count"]),
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as video:
        try:
            for _ in range(row["count"]):
                raw = video.stdout.read(voxel)
                if len(raw) != voxel:
                    raise ValueError("Short recording")
                yield np.frombuffer(raw, "u1").reshape(H * RATIO, W * RATIO, 3)
            if video.stdout.read(1) or video.wait() != 0:
                raise ValueError("Invalid recording")
        finally:
            if video.poll() is None:
                video.kill()


def small(frame):
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)


def controlled(hi, ref, idx, rng):
    # These are exact labels for a known translation of the original source
    # image, separate from any attempt to infer actual game or mouse state.
    kind = CONTROLLED[idx % len(CONTROLLED)]
    angle = rng.uniform(-np.pi, np.pi)
    radius = {
        "precision": (0.12, 0.75),
        "small": (0.75, 3.0),
        "sweep": (3.0, 13.0),
    }.get(kind, (2.0, 10.0))
    dx, dy = rng.uniform(*radius) * np.array([np.cos(angle), np.sin(angle)])
    matrix = np.array([[1.0, 0.0, dx * RATIO], [0.0, 1.0, dy * RATIO]], "f")
    moved = cv2.warpAffine(
        hi,
        matrix,
        (W * RATIO, H * RATIO),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    guess = small(moved)
    if kind == "cover":
        a, b = round(CX + dx), round(CY + dy)
        guess[b - 10 : b + 11, a - 10 : a + 11] = rng.integers(
            20, 222, size=(1, 1, 3), dtype="u1"
        )
    elif kind == "duplicate":
        tile = ref[CY - 10 : CY + 11, CX - 10 : CX + 11]
        for i in (CX - 13, CX + 13):
            guess[CY - 10 : CY + 11, i - 10 : i + 11] = tile
    elif kind == "switch":
        guess = np.ascontiguousarray(guess[::-1, ::-1])
    return kind, guess, dx, dy


def track_reference(a, b):
    # Independent annotation proxy. Ring of sparse high-res corners, forward
    # and backward pyramidal flow, robust affine fit and held pixels. Neither
    # angles nor scene metadata enter the predictor. Discard weak fits.
    h, w = a.shape
    center = np.array([w / 2 - 0.5, h / 2 - 0.5], dtype="f")
    left = (w // 2 - 56, h // 2 - 56)
    patch = a[left[1] : left[1] + 112, left[0] : left[0] + 112]
    p = cv2.goodFeaturesToTrack(patch, 80, 0.015, 5, blockSize=5)
    if p is None or len(p) < 7:
        return None
    p = p.reshape(-1, 2) + np.array(left, "f")
    delta = p - center
    radius = np.linalg.norm(delta, axis=1)
    p = p[(radius >= 10) & (radius <= 56)]
    if len(p) < 7:
        return None
    opts = {
        "winSize": (19, 19),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
    }
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opts)
    p2, back, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opts)
    keep = (
        ok.ravel().astype(bool)
        & back.ravel().astype(bool)
        & (np.linalg.norm(p2 - p, axis=1) < 0.75)
    )
    if keep.sum() < max(6, len(p) * 0.6):
        return None
    p, q = p[keep], q[keep]
    m, inliers = cv2.estimateAffinePartial2D(
        p, q, ransacReprojThreshold=1.5, maxIters=256
    )
    if m is None or inliers.mean() < 0.75:
        return None
    inliers = inliers.ravel().astype(bool)
    hull = cv2.convexHull(p[inliers])
    if cv2.pointPolygonTest(hull, tuple(map(float, center)), True) < 6:
        return None
    pred = m[:, :2] @ center + m[:, 2]
    d = (pred - center) / RATIO
    if abs(d[0]) > 23 or abs(d[1]) > 14:
        return None
    # Compare held-out pixels in a central annulus (exclude the stationary HUD).
    y, x = np.mgrid[-28:29:2, -28:29:2]
    keep = (x * x + y * y >= 11 * 11) & (x * x + y * y <= 27 * 27)
    u, v = np.stack([x[keep], y[keep]]).astype("f") + center[:, None]
    uu, vv = (m[:, :2] @ np.stack([u, v]) + m[:, 2:]).astype("f")
    ref = cv2.remap(a, u, v, cv2.INTER_LINEAR).astype("f").ravel()
    dst = cv2.remap(b, uu, vv, cv2.INTER_LINEAR).astype("f").ravel()
    sd = ref.std() * dst.std()
    if sd < 36 or np.mean((ref - ref.mean()) * (dst - dst.mean())) < 0.84 * sd:
        return None
    return d.tolist()


def query(proc, a, b):
    proc.stdin.write(a.tobytes())
    proc.stdin.write(b.tobytes())
    proc.stdin.flush()
    raw = proc.stdout.read((7 + CHANNELS) * 4)
    if len(raw) != (7 + CHANNELS) * 4:
        raise RuntimeError("Short bookmark result")
    z = np.frombuffer(raw, dtype=">f4")
    if not np.isfinite(z).all():
        raise ValueError("Bad model output")
    return z.astype("f")


def samples(command, movie, row):
    rng = np.random.default_rng(SEED + row["shard"])
    events = []
    tape = []
    with (
        subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as instance,
        subprocess.Popen(
            [*command[:-1], "sequence"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as full,
    ):
        try:
            for idx, frame in enumerate(frames(row, movie)):
                full.stdin.write(small(frame).tobytes())
                full.stdin.flush()
                tape.append(struct.unpack(">iff", full.stdout.read(12)))
                step = idx % 10
                if step == 0:
                    reference = small(frame)
                    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                    kind, image, x, y = controlled(frame, reference, idx // 10, rng)
                    z = query(instance, reference, image)
                    events.append(("warp_" + kind, x, y, z))
                elif step in INTERVALS:
                    d = track_reference(gray, cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
                    z = query(instance, reference, small(frame))
                    events.append((f"live_{step}", *(d or [None, None]), z))
        finally:
            instance.stdin.close()
            full.stdin.close()
            if instance.wait() != 0 or full.wait() != 0:
                raise RuntimeError("Failed bookmark replay")
    return events, sequence(tape)


def sequence(rows):
    # Starts are fixed every 40 frames. Stop attempts that lost a reference.
    # Validity is a survival count, it does not imply that the match was right.
    z = np.array(rows, dtype=float)
    n = len(rows) // 40
    seq = z[: 40 * n].reshape(n, 40, 3)
    states = seq[:, :, 0]
    if not np.isin(states, [1, 2, 3, 4, 5]).all():
        raise ValueError("Unknown state")
    ok = states == 1
    if np.any(np.maximum.accumulate(states >= 3, axis=1) & ok):
        raise ValueError("Bookmark resumed after stop")
    if np.any(seq[~ok, 1:] != 0):
        raise ValueError("Hint on a stopped or repeated frame")
    norm = np.max(np.abs(seq[:, :, 1:]), axis=-1)
    return {
        "segments": int(n),
        "frames": int(n * 40),
        "fresh_output": int(ok.sum()),
        "arrows": int((norm >= 1.25).sum()),
        "wait": int((states == 2).sum()),
        "strict_alive": {str(j): int(ok[:, j].sum()) for j in (0, 1, 4, 8, 19, 39)},
        "retained_after_stop": 0,
    }


def counts(events, threshold=float(np.float32(0.94))):
    names = [e[0] for e in events]
    labels = np.array([e[1:3] for e in events], float)
    fields = np.array([e[3] for e in events], float)
    labelled = np.isfinite(labels[:, 0])
    disp = np.hypot(*labels.T)
    current = fields[:, 3:5]
    size = np.hypot(*current.T)
    correct = np.hypot(*(labels - current).T) <= 1.75
    negative = np.isin(names, ["warp_cover", "warp_switch", "warp_duplicate"])
    valid = labelled & ~negative
    dot = (labels * current).sum(1)
    applied = (fields[:, 5] > 0) & (fields[:, 2] == 0)
    groups = {name: np.array(names) == name for name in sorted(set(names))}
    live = np.char.startswith(np.array(names), "live_")
    groups.update(
        live=live,
        subpixel=live & (disp < 0.75) & (disp >= 0.12),
        modest=live & (disp >= 0.75) & (disp < 3),
        wide=live & (disp >= 3),
    )
    result = {}
    for kind, m in groups.items():
        group = {"total": int(m.sum()), "labelled": int((labelled & m).sum())}
        for name, gate in [
            ("distinctive", applied),
            ("learned", applied & (fields[:, 6] >= threshold)),
        ]:
            accepted = gate & m
            trust = accepted & valid
            shown = trust & (np.max(np.abs(current), axis=1) >= 1.25)
            group[name] = {
                "accepted": int(accepted.sum()),
                "scored": int(trust.sum()),
                "right": int((trust & correct).sum()),
                "false_alarm": int((accepted & negative).sum()),
                "opposite": int((shown & (dot < 0)).sum()),
                "shown": int(shown.sum()),
                "direction_eligible": int((trust & (disp >= 0.12)).sum()),
                "aligned": int((trust & (dot > 0) & (disp >= 0.12)).sum()),
                "distance": float(
                    np.linalg.norm((labels - current)[trust], axis=1).sum()
                ),
                "magnitude": float(disp[trust].sum()),
                "predicted": float(size[trust].sum()),
            }
        result[kind] = group
    return result


def ground(events, raw, count):
    # Annotated *human* turns in clips with no walk, attack, use or jumping.
    # The signs of the static image motion should oppose the camera angles.
    # Body inertia, animation, FOV changes and world updates still affect them.
    y, agreement = vpt.actions(raw)
    if len(y) != count:
        raise ValueError("Unexpected annotation count")
    rows = {}
    for interval in INTERVALS:
        subset = np.array([ev[3] for ev in events if ev[0] == f"live_{interval}"])
        times = np.arange(0, count - interval, 10)
        if len(times) != len(subset):
            raise ValueError("Label/sample alignment")
        slices = y[times[:, None] + np.arange(interval)]
        idle = ~slices[:, :, :9].astype(bool).any(axis=(1, 2))
        angle = -slices[:, :, -2:].sum(1)[:, ::-1]
        size = np.linalg.norm(angle, axis=1)
        est = subset[:, 3:5]
        norm = np.max(np.abs(est), axis=1)
        gate = (subset[:, 5] > 0) & (subset[:, 2] == 0) & (subset[:, 6] >= 0.94)
        projection = np.sum(angle * est, axis=1)
        results = {}
        for name, mask in (
            ("all", size >= 0.15),
            ("small", idle & (size >= 0.15) & (size < 2)),
            ("clear", idle & (size >= 2) & (size < 12)),
            ("static", idle & (size < 0.05)),
        ):
            take = gate & mask
            arrow = take & (norm >= 1.25)
            results[name] = {
                "count": int(mask.sum()),
                "accepted": int(take.sum()),
                "consistent": int((take & (projection > 0)).sum()),
                "arrows": int(arrow.sum()),
                "contrary_arrow": int((arrow & (projection < 0)).sum()),
            }
        rows[str(interval)] = results
    return {"pose_mouse_agreement": agreement, "groups": rows}


def one(row, folds, work, command, save=False):
    if row["bytes"] > LIMIT:
        raise ValueError("Large recording")
    # Download at most one small movie into an empty private staging directory.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        tmp = Path(tmp)
        path = tmp / "episode.mp4"
        meta, raw = vpt.scan(row["group"], row["shard"], folds, row["offset"])
        if any(meta.get(k) != row[k] for k in ("episode", "bytes", "start", "fold")):
            raise RuntimeError("Unexpected VPT archive member")
        meta["sha256"] = vpt.video(row, path)
        events, chain = samples(command, path, meta)
        path.unlink()
    if save:
        return events
    return {
        "recording": meta,
        "sequence": chain,
        "results": counts(events),
        "human": ground(events, raw, meta["count"]),
    }
