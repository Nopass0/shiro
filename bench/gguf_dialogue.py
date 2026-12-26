"""Model-only Russian comparison, one fresh process per verified GGUF.

This experiment has no connection to the command router, app or filesystem
actions. The fixed scripts, system text and inference budget are shared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import time
from dataclasses import asdict
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

from bench import gguf_cases as cases
from bench import gguf_sources as assets
from shira.llama import FLAG, INT, PTR, Controller, api


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timing(t):
    return round(1000 * (time.perf_counter() - t), 2)


def resident():
    status = Path("/proc/self/status")
    if status.exists():
        m = re.search(r"^VmHWM:\s*(\d+) kB", status.read_text(), re.MULTILINE)
        if m:
            return int(m[1]) * 1024
    return None


class Probe(Controller):
    """Only for lab models. The deployed controller's vocabulary lock stays intact."""

    def __init__(self, library, model, snapshots=0):
        self.backend = "cpu"
        self.length = 0
        self.context = cases.CONTEXT
        self.model = self.ctx = None
        self.api = ll = api(library)
        self.bundle = model
        mp = ll.llama_model_default_params()
        mp.load_mode = 1
        mp.n_gpu_layers = 0
        mp.split_mode = 0
        # Avoid retaining a second packed copy of most of a 4B model on CPU.
        mp.use_extra_bufts = False
        try:
            self.model = ll.llama_model_load_from_file(
                str(model.resolve()).encode(), mp
            )
            if not self.model:
                raise RuntimeError("Unable to load verified lab model")
            self.vocab = ll.llama_model_get_vocab(self.model)
            self.n = ll.llama_vocab_n_tokens(self.vocab)
            if not 32000 <= self.n <= 300000:
                raise ValueError("Unexpected vocabulary")
            control = ll.llama_vocab_is_control
            control.argtypes = (PTR, INT)
            control.restype = FLAG
            args = ll.llama_context_default_params()
            args.n_threads = args.n_threads_batch = 1
            args.n_ctx = self.context
            args.n_batch = args.n_ubatch = 128
            args.n_seq_max = 1
            args.n_rs_seq = snapshots
            args.n_outputs_max = args.n_outputs_max_per_seq = 8
            args.offload_kqv = args.op_offload = False
            self.ctx = ll.llama_init_from_model(self.model, args)
            if not self.ctx:
                raise RuntimeError("Unable to create lab context")
            self.memory = ll.llama_get_memory(self.ctx)
            self.snapshots = ll.llama_n_rs_seq(self.ctx)
        except BaseException:
            self.close()
            raise

    def boundary(self, tok):
        if self.api.llama_vocab_is_eog(self.vocab, tok):
            return "end"
        if self.api.llama_vocab_is_control(self.vocab, tok):
            return "control"
        return None


def header(style, question, fresh):
    # The incremental chat keeps exactly the prefixes seen by the decoder.
    # No downloaded Jinja or Python code runs here.
    if style == "mistral":
        opening = (
            "<s>[SYSTEM_PROMPT]" + cases.SYSTEM + "[/SYSTEM_PROMPT]"
            if fresh
            else "</s>"
        )
        return opening + "[INST]" + question + "[/INST]"
    if style not in {"chatml", "no-think"}:
        raise ValueError("unknown template")
    opening = "<|im_start|>system\n" + cases.SYSTEM if fresh else ""
    body = (
        opening
        + "<|im_end|>\n<|im_start|>user\n"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    if style == "no-think":
        body += "<think>\n\n</think>\n\n"
    return body


def validate(m, style):
    tags = (
        ("<s>", "</s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]")
        if style == "mistral"
        else ("<|im_start|>", "<|im_end|>")
    )
    ids = {s: m.tokenize(s) for s in tags}
    if any(len(z) != 1 for z in ids.values()) or m.boundary(ids[tags[1]][0]) != "end":
        raise ValueError(f"Unexpected template tags {ids}")
    return ids


def words(text):
    return re.findall("[a-zа-я0-9]+", text.casefold().replace("ё", "е"))


def criterion(q, answer):
    if not (q.required or q.forbidden or q.max_words):
        return None
    t = answer.casefold().replace("ё", "е")
    return bool(
        words(t)
        and all(re.search(p, t, re.DOTALL) for p in q.required)
        and not any(re.search(p, t, re.DOTALL) for p in q.forbidden)
        and (not q.max_words or len(words(t)) <= q.max_words)
    )


def run_turn(m, style, q, fresh):
    start = time.perf_counter()
    cpu = time.process_time()
    if fresh:
        m.reset(clear=True)
    pre = m.tokenize(header(style, q.text, fresh))
    if m.length + len(pre) + cases.LIMIT > m.context:
        raise ValueError("Script is too long for the context")
    for j in range(0, len(pre), 96):
        scores = m.forward(pre[j : j + 96])[0]
    first = None
    data = bytearray()
    stop = "limit"
    count = 0
    decode_start = time.perf_counter()
    for _ in range(cases.LIMIT):
        token = int(scores.argmax())
        end = m.boundary(token)
        if end:
            stop = end
            break
        piece = m.piece(token)
        if piece in (b"<think>", b"</think>") or not piece:
            stop = "control"
            break
        data.extend(piece)
        if first is None and data.decode("utf8", "ignore").strip():
            first = timing(start)
        count += 1
        scores = m.forward([token])[0]
    ms = timing(start)
    elapsed = max(1e-6, time.perf_counter() - decode_start)
    text = data.decode("utf8", "ignore").strip()
    if "<think>" in text or "</think>" in text:
        text = ""
        stop = "control"
    return {
        "text": q.text,
        "answer": text,
        "prompt_tokens": len(pre),
        "tokens": count,
        "first_ms": first,
        "wall_ms": ms,
        "cpu_ms": round(1000 * (time.process_time() - cpu), 2),
        "tps": round(count / elapsed, 3),
        "stop": stop,
        "criterion": criterion(q, text),
    }


def summarize(rows):
    def median(field, subset):
        values = [r[field] for r in subset if r[field] is not None]
        return round(statistics.median(values), 3) if values else None

    checked = [r["criterion"] for r in rows if r["criterion"] is not None]
    return {
        "turns": len(rows),
        "model_answers": sum(bool(r["answer"]) for r in rows),
        "passed": sum(checked),
        "checked": len(checked),
        "first_ms": median("first_ms", rows),
        "followup_first_ms": median("first_ms", [r for r in rows if r["turn"]]),
        "p50_ms": median("wall_ms", rows),
        "p95_ms": round(float(np.percentile([r["wall_ms"] for r in rows], 95)), 2),
        "p50_cpu_ms": median("cpu_ms", rows),
        "p50_tps": median("tps", rows),
        "tokens": sum(r["tokens"] for r in rows),
        "control": sum(r["stop"] == "control" for r in rows),
        "limit": sum(r["stop"] == "limit" for r in rows),
        "over_40_words": sum(len(words(r["answer"])) > 40 for r in rows),
        "repeat": sum(r["repeat"] for r in rows),
    }


def benchmark(source, path, library):
    start = time.perf_counter()
    rows = []
    with Probe(library, path) as m:
        loaded = timing(start)
        tags = validate(m, source.template)
        for scene, turns in cases.SCENES.items():
            previous = set()
            for i, q in enumerate(turns):
                row = run_turn(m, source.template, q, i == 0)
                norm = " ".join(words(row["answer"]))
                row.update(scene=scene, turn=i, repeat=bool(norm) and norm in previous)
                previous.add(norm)
                rows.append(row)
            print(scene, len(rows), flush=True)
        return {
            "source": asdict(source),
            "case_sha256": digest(cases.__file__),
            "runner_sha256": digest(__file__),
            "threads": 1,
            "use_extra_bufts": False,
            "python": platform.python_version(),
            "context": cases.CONTEXT,
            "max_tokens": cases.LIMIT,
            "draft_passes": 0,
            "greedy": True,
            "vocabulary": m.n,
            "tags": tags,
            "load_ms": loaded,
            "peak_process_bytes": resident(),
            "summary": summarize(rows),
            "rows": rows,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=assets.SOURCES)
    parser.add_argument("--models", type=Path, default=Path(".local/gguf"))
    parser.add_argument(
        "--library", type=Path, default=Path(".local/gguf/llama-b13702")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--temporary-download",
        type=Path,
        help="Explicit opt-in to a pinned public HTTPS download, deleted after this process",
    )
    args = parser.parse_args()
    source = assets.SOURCES[args.key]
    with assets.weights(source, args.models, temporary=args.temporary_download) as path:
        report = benchmark(source, path, args.library)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    main()
