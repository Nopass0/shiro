"""Measure an actual dense int4 expert path with 30 billion random parameters.
This measures storage and arithmetic, not the quality of a trained language model.
No sparse files, shared backing pages, or unpopulated expert placeholders.
"""

import argparse, ctypes, json, mmap, os, platform, shutil, subprocess, tempfile, time
from pathlib import Path
import numpy as np

D = 10_000
BYTES = D * D // 2
STRIDE = (BYTES + 4095) // 4096 * 4096
N = 300
MIB = 2**20


def kernel(folder, simd):
    lib = folder / "mv.so"
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-fopenmp",
        "-fPIC",
        "-shared",
        str(Path(__file__).with_name("matvec.cpp")),
        "-o",
        str(lib),
    ]
    if simd:
        cmd += ["-mavx2"]
    subprocess.run(cmd, check=True)
    mv = ctypes.CDLL(str(lib)).q4_mv
    mv.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    mv.restype = None
    return mv


def verify(mv):
    rng = np.random.default_rng(1)
    w = rng.integers(0, 256, (97, D // 2), dtype=np.uint8)
    x = rng.integers(-128, 128, D, dtype=np.int8)
    out = np.empty(len(w), np.int32)
    mv(w.ctypes.data, x.ctypes.data, out.ctypes.data, len(w), D, 2)
    full = np.concatenate((w & 15, w >> 4), axis=1).astype(np.int32) - 8
    assert np.array_equal(out, full @ x)


def measure(folder, threads, samples, total):
    rng = np.random.default_rng(773)
    simd = "avx2" in Path("/proc/cpuinfo").read_text()
    mv = kernel(folder, simd)
    verify(mv)
    x = rng.integers(-127, 128, D, dtype=np.int8)
    y = np.empty(D, np.int32)
    path = folder / "experts.i4"
    if shutil.disk_usage(folder).free < STRIDE * total + 2_000_000_000:
        raise SystemExit("Insufficient scratch space")
    print("Materializing", STRIDE * total, "bytes", flush=True)
    start = time.perf_counter()
    with open(path, "xb", buffering=0) as f:
        for i in range(total):
            buf = rng.integers(0, 256, STRIDE, np.uint8)
            if f.write(buf) != STRIDE:
                raise IOError("short write")
            if i % 8 == 7 or i == total - 1:
                os.fdatasync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            if i % 50 == 49:
                print(i + 1, round(time.perf_counter() - start, 2), flush=True)

    def summary(x):
        return {
            n: round(float(np.percentile(x, p)), 3)
            for n, p in [("p50_ms", 50), ("p95_ms", 95), ("min_ms", 0), ("max_ms", 100)]
        }

    data = {
        "cpu": next(
            s
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        )
        .split(":")[1]
        .strip(),
        "simd": simd,
        "threads": threads,
        "total_params": total * D * D,
        "file_bytes": path.stat().st_size,
        "allocated_bytes": path.stat().st_blocks * 512,
        "storage": "cloud overlay, underlying hardware unknown",
        "write_seconds": round(time.perf_counter() - start, 2),
        "cases": [],
    }
    with mmap.mmap(-1, STRIDE) as page:
        ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(page))
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            assert os.preadv(fd, [page], 0) == STRIDE
            data["io"] = "O_DIRECT"
        except OSError:
            if "fd" in locals():
                os.close(fd)
            fd = os.open(path, os.O_RDONLY)
            data["io"] = "POSIX_FADV_DONTNEED (advisory)"
        try:
            for k in [1, 30] if total >= 30 else [1]:
                ms, ios, math = [], [], []
                counts = samples if k == 1 else max(3, samples // 8)
                for t in range(counts):
                    begin = time.perf_counter()
                    io = 0.0
                    for idx in rng.choice(total, k, replace=False):
                        if data["io"] != "O_DIRECT":
                            os.posix_fadvise(
                                fd, int(idx) * STRIDE, STRIDE, os.POSIX_FADV_DONTNEED
                            )
                        before = time.perf_counter()
                        if os.preadv(fd, [page], int(idx) * STRIDE) != STRIDE:
                            raise IOError("short read")
                        io += time.perf_counter() - before
                        mv(ptr, x.ctypes.data, y.ctypes.data, D, D, threads)
                    ms.append(1000 * (time.perf_counter() - begin))
                    ios.append(1000 * io)
                    math.append(ms[-1] - ios[-1])
                case = {
                    "params_active": D * D * k,
                    "samples": counts,
                    "cold_total": summary(ms),
                    "disk": summary(ios),
                    "compute_plus_loop": summary(math),
                }
                data["cases"].append(case)
                print(case, flush=True)
            for th in sorted({1, threads}):
                times = []
                for i in range(80):
                    begin = time.perf_counter()
                    mv(ptr, x.ctypes.data, y.ctypes.data, D, D, th)
                    times.append(1000 * (time.perf_counter() - begin))
                data[f"hot_100M_t{th}"] = summary(times)
            data["checksum"] = int(y.sum())
        finally:
            os.close(fd)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--full", action="store_true", help="Write and remove a temporary 15 GB file"
    )
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("reports/storage.json"))
    a = p.parse_args()
    with tempfile.TemporaryDirectory(dir=".") as d:
        result = measure(Path(d), a.threads, a.samples, N if a.full else 3)
        print(result)
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(json.dumps(result, indent=2) + "\n")
