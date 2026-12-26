"""Collect text proposals on simulated views of the OS-Atlas training images.

No task labels are used in the renderer, cropper or OCR. The pinned PNG digest
is used to keep duplicate views in one split. Input names are never features.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import time
from pathlib import Path

import cv2
import numpy as np

from shira.ocr import OCR


def capture(bgr, seed, near=False):
    rng = np.random.default_rng(seed)
    h, w = bgr.shape[:2]
    W, H = (1920, 1080) if near or rng.random() < 0.58 else (1440, 900)
    x, y = (np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) - 0.5).T
    x *= np.clip(w / h, 1.33, 1.85)
    yaw, pitch, roll = rng.uniform([-0.91, -0.42, -0.19], [0.91, 0.42, 0.19])
    X = x * np.cos(yaw) + y * np.sin(pitch) * np.sin(yaw)
    Y = y * np.cos(pitch)
    Z = rng.uniform(2.25, 4.35) - x * np.sin(yaw) + y * np.sin(pitch) * np.cos(yaw)
    p = np.stack(
        [
            (X * np.cos(roll) - Y * np.sin(roll)) / Z,
            (X * np.sin(roll) + Y * np.cos(roll)) / Z,
        ],
        axis=1,
    )
    p -= p.min(axis=0)
    p *= min(np.float32([W, H]) / p.max(0)) * rng.uniform(0.82 if near else 0.70, 0.945)
    p += (np.float32([W, H]) - p.max(0)) * rng.uniform(0.08, 0.92, size=2)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, p.astype(np.float32))
    camera = cv2.warpPerspective(bgr, M, (W, H))
    room = cv2.resize(rng.integers(5, 205, (5, 7, 3), dtype=np.uint8), (W, H))
    cv2.fillConvexPoly(
        room, np.int32((p - p.mean(0)) * 1.055 + p.mean(0)), (18, 18, 18)
    )
    cv2.fillConvexPoly(room, np.int32(p), (0, 0, 0))
    camera = cv2.add(camera, room)
    camera = cv2.convertScaleAbs(
        camera, alpha=rng.uniform(0.72, 1.08), beta=rng.uniform(2.0, 31.0)
    )
    if rng.random() < 0.4:
        streak = np.exp(
            -(((np.linspace(0, 1, W) - rng.random()) / rng.uniform(0.06, 0.22)) ** 2)
        )
        glare = np.broadcast_to(
            (streak * rng.uniform(10, 52)).astype(np.uint8)[None, :, None], camera.shape
        )
        camera = cv2.add(camera, glare)
    if rng.random() < 0.76:
        camera = cv2.GaussianBlur(camera, (3, 3), rng.uniform(0.32, 0.84))
    if rng.random() < 0.6:
        camera = cv2.imdecode(
            cv2.imencode(".jpg", camera, [1, int(rng.integers(72, 95))])[1], 1
        )
    return camera, p.astype(np.float32) / [W, H]


def rough_crop(camera, quad, shape, seed):
    h, w = shape[:2]
    H, W = camera.shape[:2]
    rng = np.random.default_rng(seed)
    points = quad * [W, H] + rng.normal(0, rng.uniform(0.75, 3.2), (4, 2))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    mat = cv2.getPerspectiveTransform(points.astype("f"), dst)
    frame = cv2.warpPerspective(camera, mat, (w, h), flags=cv2.INTER_CUBIC)
    return cv2.addWeighted(frame, 1.65, cv2.GaussianBlur(frame, (5, 5), 1.05), -0.65, 0)


def run(a):
    cv2.setNumThreads(1)
    root = a.source
    source = json.loads((root / "frames.json").read_text())
    files = []
    visited = set()
    for k, (_, _, sha, _) in sorted(source.items()):
        if sha in visited:
            continue
        visited.add(sha)
        files.append(k)
    rng = np.random.default_rng(a.seed)
    rng.shuffle(files)
    if a.limit:
        files = files[: a.limit]
    files = files[a.start :]
    if a.cuda:
        import onnxruntime as ort
        import torch

        from shira import ocr

        assert torch.cuda.is_available()

        def session(path, threads):
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = 1
            sess = ort.InferenceSession(
                str(path),
                sess_options=opt,
                providers=[
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                    "CPUExecutionProvider",
                ],
            )
            if sess.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA unavailable")
            return sess

        ocr.session = session
    net = OCR(a.models)

    def render(file):
        im = cv2.imread(str(root / (file[:-4] + ".jpg")))
        seed = int(source[file][2][:8], 16) ^ a.seed
        if a.clean:
            return im
        camera, p = capture(im, seed)
        return rough_crop(camera, p, im.shape, seed + 1)

    a.out.parent.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    n = 0
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        gzip.open(a.out, "wt", compresslevel=3) as output,
    ):
        for i in range(0, len(files), 8):
            chunk = files[i : i + 8]
            for file, im in zip(chunk, pool.map(render, chunk)):
                h, w = im.shape[:2]
                boxes = net.detect(im, a.side)
                read = net.read(im, boxes)
                lines = [
                    [x, y, r, b, s, round(p, 3)]
                    for (x, y, r, b), (s, p) in zip(boxes, read)
                    if s and p >= 0.34
                ]
                n += len(lines)
                output.write(
                    json.dumps(
                        [file, w, h, lines], ensure_ascii=False, separators=(",", ":")
                    )
                    + "\n"
                )
            if i % 80 == 0:
                output.flush()
                print(i, n, round(time.monotonic() - start, 2), flush=True)
    print("finished", len(files), n, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seed", type=int, default=771)
    p.add_argument("--side", type=int, default=1216)
    p.add_argument("--source", type=Path, default=Path("runs/atlas"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("runs/atlas/angled.npz"),
        help="gzip-compressed JSONL",
    )
    p.add_argument("--models", type=Path, default=Path(".local/models"))
    run(p.parse_args())
