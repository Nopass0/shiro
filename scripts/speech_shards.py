"""Offline whole-utterance supervision for the compact Russian speech model.

All intermediate data stays on an ephemeral disk or in the private corpus.
Each shard can be validated independently. Fixed-length buckets do not share
attention across examples. The student never receives a reference waveform.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from shira.language import clean
from shira.mel_align import Aligner
from shira.ocr import session
from shira.pronounce import SYMBOLS
from shira.russian_flow import Russian, verify

LO, STEP = -11.625, 1 / 15
TONE = "t-tech/T-one/resolve/106f3b0b32a9e107eb613312e4ebc61ff3d53926/"
VERIFY = {
    "tone.onnx": (
        TONE + "model.onnx",
        "707e4a282d5036304a0b8603ad83945840c3075f53c49911ef88c19bcc5a7d52",
    ),
    "asr_vocab.json": (
        TONE + "vocab.json",
        "9b5c1255eb3d2e2bcd3021fd9edb606fef735c3a3fc9841e56f3014829ea25a6",
    ),
}


def ensure(folder, download):
    from scripts.get_vision import download as get

    for name, (url, sha) in VERIFY.items():
        p = folder / name
        if download and not p.is_file():
            get("https://huggingface.co/" + url, p, sha)
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("bad ASR resource")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Check:
    def __init__(self, folder, threads, allow_gpu=False):
        self.gpu = False
        if allow_gpu:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                self.net = ort.InferenceSession(
                    str(folder / "tone.onnx"),
                    sess_options=options,
                    providers=[
                        (
                            "CUDAExecutionProvider",
                            {
                                "gpu_mem_limit": str(2**31),
                                "arena_extend_strategy": "kSameAsRequested",
                            },
                        ),
                        "CPUExecutionProvider",
                    ],
                )
                self.gpu = "CUDAExecutionProvider" in self.net.get_providers()
        if not self.gpu:
            self.net = session(folder / "tone.onnx", threads)
        self.symbols = {
            v: k.replace("|", " ")
            for k, v in json.loads(
                (folder / "asr_vocab.json").read_text("utf8")
            ).items()
        }

    def cuda_batch(self, x):
        """Keep 220k cumulative values per stream on-device between ASR hops."""
        b = len(x)
        wave = (
            torch.as_tensor(x, device="cuda")
            .view(b, -1, 2400, 1)
            .transpose(0, 1)
            .contiguous()
        )
        left = torch.zeros((b, 219729), dtype=torch.float16, device="cuda")
        right = torch.empty_like(left)
        prob = torch.empty((len(wave), b, 10, 35), device="cuda", dtype=torch.float32)
        if self.net.get_outputs()[0].type == "tensor(float16)":
            prob = prob.half()
        dtype = np.float16 if prob.dtype == torch.float16 else np.float32
        torch.cuda.synchronize()
        for i, signal in enumerate(wave):
            io = self.net.io_binding()
            io.bind_input(
                "signal", "cuda", 0, np.int32, tuple(signal.shape), signal.data_ptr()
            )
            io.bind_input(
                "state", "cuda", 0, np.float16, tuple(left.shape), left.data_ptr()
            )
            io.bind_output(
                "logprobs", "cuda", 0, dtype, (b, 10, 35), prob[i].data_ptr()
            )
            io.bind_output(
                "state_next",
                "cuda",
                0,
                np.float16,
                tuple(right.shape),
                right.data_ptr(),
            )
            self.net.run_with_iobinding(io)
            left, right = right, left
        torch.cuda.synchronize()
        return prob.transpose(0, 1).reshape(b, -1, 35).argmax(-1).cpu().numpy()

    def __call__(self, waves):
        x = np.stack(waves).astype(np.float32)
        x = resample_poly(x, 1, 3, axis=1)
        x = np.pad(x, ((0, 0), (0, (-x.shape[1]) % 2400 + 3 * 2400)))
        x = (np.clip(x, -1, 1) * 32767).astype(np.int32)
        b = len(x)
        if self.gpu:
            return self.texts(self.cuda_batch(x))
        state = np.zeros((b, 219729), np.float16)
        out = []
        for i in range(0, x.shape[1], 2400):
            p, state = self.net.run(
                None,
                {
                    "signal": np.ascontiguousarray(x[:, i : i + 2400, None]),
                    "state": state,
                },
            )
            out.append(p.argmax(-1))
        return self.texts(np.concatenate(out, axis=1))

    def texts(self, codes):
        result = []
        for y in codes:
            keep = (y != 34) & (y != np.roll(y, 1))
            keep[0] = y[0] != 34
            result.append("".join(self.symbols[k] for k in y[keep]).strip())
        return result


def distance(a, b):
    v = list(range(len(b) + 1))
    for i, c in enumerate(a):
        u = [i + 1]
        for j, d in enumerate(b):
            u.append(min(v[j + 1] + 1, u[-1] + 1, v[j] + (c != d)))
        v = u
    return v[-1]


def cer(a, b):
    a, b = clean(a), clean(b)
    if "широ" in a.split() and "широ" not in b.split():
        return 1.0
    a, b = a.replace(" ", ""), b.replace(" ", "")
    return distance(a, b) / max(1, len(a))


def crop(wav):
    n = wav.size // 256
    y = wav[: 256 * n].reshape(-1, 256)
    rms = np.sqrt(np.mean(y * y, 1))
    nz = np.where(rms > max(0.0018, rms.max() * 0.016))[0]
    if len(nz) < 28 or not np.isfinite(wav).all():
        return None
    a = max(0, int(nz[0]) - 5)
    b = min(n + 1, int(nz[-1]) + 10)
    if a >= n or b - a < 70 or np.diff(nz).max() > 120:
        return None
    if np.mean(np.abs(wav) > 0.995) > 0.003:
        return None
    return a, b


def compact(x):
    return np.clip(np.rint((x - LO) / STEP), 0, 255).astype(np.uint8)


def restore(x):
    return np.asarray(x, dtype=np.float32) * STEP + LO


def pack(path, rows, metrics=None):
    if not rows:
        raise ValueError("empty shard")
    if any(
        len(r["dur"]) != len(r["stress"]) or r["dur"].sum() != len(r["mel"])
        for r in rows
    ):
        raise ValueError("unaligned shard")
    desc = [{k: v for k, v in r.items() if k not in {"dur", "mel"}} for r in rows]
    meta = {"version": 1, "lo": LO, "step": STEP, "examples": desc, "metrics": metrics}
    buf = np.frombuffer(
        json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode(), dtype="u1"
    )
    data = {
        "mel": np.concatenate([r["mel"] for r in rows]),
        "dur": np.concatenate([r["dur"] for r in rows]).astype("<i2"),
        "manifest": buf,
    }
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f, **data)
    path.with_suffix(".part").replace(path)
    return sha(path)


def unfold(path):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(f["manifest"].tobytes())
        y = f["mel"]
        d = f["dur"]
    if (
        meta["version"] != 1
        or meta["step"] != STEP
        or meta["lo"] != LO
        or y.shape[1:] != (100,)
        or y.dtype != np.uint8
    ):
        raise ValueError("wrong format")
    pos = dur = 0
    for row in meta["examples"]:
        n = len(row["stress"])
        v = d[dur : dur + n]
        m = int(v.sum())
        if (
            not 1 <= n <= 144
            or not 40 <= m <= 960
            or np.any(v < 0)
            or m != row["length"]
            or pos + m > len(y)
        ):
            raise ValueError("bad timing")
        yield dict(row, mel=y[pos : pos + m], dur=v)
        pos += m
        dur += n
    if len(d) != dur or len(y) != pos:
        raise ValueError("trailing data")


def check(manifest):
    rows = manifest["speech"]
    if not 0 < len(rows) <= 50000 or not all(
        r["split"] in ("train", "valid")
        and len(r["stress"]) <= 132
        and all(c in SYMBOLS for c in r["stress"])
        for r in rows
    ):
        raise ValueError("speech manifest")
    return rows


def align(aligner, rows, waves, lo):
    totals = [r["length"] for r in rows]
    dur = aligner.align_batch([r["stress"] for r in rows], waves, totals)
    result = []
    for d, r, score in zip(dur, rows, aligner.scores, strict=True):
        if score >= lo and int(d.max()) < 120:
            result.append(dict(r, dur=d, alignment=round(score, 4)))
    return result


def process(rows, y, waves, heard, threshold, aligner, lo, stat):
    keep = []
    pcm = []
    for r, mel, x, h in zip(rows, y, waves, heard, strict=True):
        err = cer(r["text"], h)
        if err > threshold:
            stat["transcript"] += 1
            continue
        edges = crop(x)
        if edges is None:
            stat["audio"] += 1
            continue
        a, b = edges
        if b - a < sum(c.isalpha() for c in r["stress"]) * 2.65:
            stat["speed"] += 1
            continue
        keep.append(dict(r, mel=compact(mel[a:b]), cer=round(err, 4), length=b - a))
        pcm.append(x[256 * a : 256 * (b - 1)].copy())
    if not keep:
        return []
    out = align(aligner, keep, pcm, lo)
    stat["alignment"] += len(keep) - len(out)
    return out


@torch.inference_mode()
def run(args):
    if (
        not 1 <= args.batch <= 48
        or not 16 <= args.shard <= 1024
        or not 1 <= args.steps <= 64
    ):
        raise ValueError("invalid parameters")
    torch.set_num_threads(args.threads)
    with np.load(args.data, allow_pickle=False) as f:
        archive = json.loads(f["manifest"].tobytes())
        pcm = f["voice"].astype(np.float32) / 32767
    phrases = check(archive)[args.start : args.stop]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.download:
        from scripts.get_voice import acquire

        acquire(args.vits)
    verify(args.weights, args.download)
    ensure(args.asr, args.download)
    device = args.device
    teacher = Russian(args.weights, torch.bfloat16, True, device)
    ref = teacher.reference(pcm)
    asr = Check(args.asr, args.threads, device == "cuda" and not args.cpu_asr)
    aligner = Aligner(args.vits, device)
    print(
        "models ready",
        len(phrases),
        args.batch,
        args.steps,
        "gpu-asr",
        asr.gpu,
        flush=True,
    )
    start = time.monotonic()
    total = Counter()
    paths = {}
    seconds = 0
    jobs = 0
    profile = Counter()
    for begin in range(0, len(phrases), args.shard):
        p = out / f"mel{args.start + begin:05}.npz"
        chunk = phrases[begin : begin + args.shard]
        jobs += len(chunk)
        if p.exists():
            raise ValueError("choose new output or explicit --start")
        block = []
        stat = Counter()
        data = sorted(chunk, key=lambda r: r["frames"])
        for j in range(0, len(data), args.batch):
            items = data[j : j + args.batch]
            # Bucket duration at the upper median, never pad a finished word.
            frames = items[len(items) // 2]["frames"]
            t = time.monotonic()
            m = teacher.batch(
                ref,
                archive["reference"],
                [r.get("reading", r["stress"]) for r in items],
                frames,
                args.steps,
                args.guide,
                [r["seed"] for r in items],
            )
            wav = teacher.voc.render_batch(m).cpu().numpy()
            y = m.cpu().numpy()
            profile["flow"] += time.monotonic() - t
            t = time.monotonic()
            hypotheses = asr(wav)
            profile["asr"] += time.monotonic() - t
            t = time.monotonic()
            found = process(
                items, y, wav, hypotheses, args.cer, aligner, args.align, stat
            )
            block.extend(found)
            profile["align"] += time.monotonic() - t
            if (
                args.examples
                and jobs <= args.shard
                and begin == 0
                and j < args.examples
            ):
                import soundfile as sf

                for k, (w, h, r) in enumerate(zip(wav, hypotheses, items)):
                    if j + k >= args.examples:
                        break
                    sf.write(
                        out / f"voz{j + k:02}.wav", np.clip(w, -0.995, 0.995), 24000
                    )
                    print("probe", j + k, r["id"], r["text"], h, flush=True)
            if begin == 0 or j % 128 == 0:
                print(
                    "batch",
                    args.start + begin + j,
                    len(block),
                    dict(stat),
                    {k: round(v, 2) for k, v in profile.items()},
                    flush=True,
                )
        if not block:
            raise ValueError("all examples rejected")
        stat["kept"] += len(block)
        h = pack(p, block, dict(stat))
        paths[p.name] = {"hash": h, "size": p.stat().st_size, "kept": len(block)}
        seconds += sum(r["length"] for r in block) / 93.75
        total.update(stat)
        desc = {
            "data_sha256": sha(args.data),
            "settings": {
                k: v for k, v in vars(args).items() if isinstance(v, (float, int, str))
            },
            "counts": dict(total),
            "generated": jobs,
            "seconds": round(seconds, 2),
            "wall": round(time.monotonic() - start, 2),
            "profile": {k: round(v, 2) for k, v in profile.items()},
            "shards": paths,
        }
        f = out / "dataset.json"
        f.with_suffix(".part").write_text(json.dumps(desc, indent=2) + "\n", "utf8")
        f.with_suffix(".part").replace(f)
        print("progress", jobs, dict(total), desc["seconds"], desc["wall"], flush=True)
    return dict(total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/voice2/batches.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/shards"))
    p.add_argument("--weights", type=Path, default=Path("data/raw/f5"))
    p.add_argument("--vits", type=Path, default=Path("data/raw/tts"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--download", action="store_true")
    p.add_argument("--cpu-asr", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--guide", type=float, default=1.8)
    p.add_argument("--shard", type=int, default=192)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--cer", type=float, default=0.065)
    p.add_argument("--align", type=float, default=0.61)
    p.add_argument("--examples", type=int, default=0)
    run(p.parse_args())
