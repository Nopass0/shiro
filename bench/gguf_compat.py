"""Check of the Qwen3.5-4B candidate against Shiro's 2B token IDs.

Optional paired dev measurement uses the actual worker and two reverse passes.
This lab tool never installs a model in the app.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

from bench import conversation
from bench import gguf_cases as cases
from bench import gguf_dialogue as lab
from bench.gguf_bridge import Bridge, Vocabulary, source_bytes
from bench.gguf_memory import Packing
from bench.gguf_sources import SOURCES, verify
from shira import llama
from shira.draft import Draft


def vocabulary_digest(v):
    """Ordered, length-prefixed token bytes including control token spellings."""
    h = hashlib.sha256()
    out = ct.create_string_buffer(4096)
    for i in range(v.n):
        size = v.api.llama_token_to_piece(v.vocab, i, out, len(out), 0, True)
        if size < 0:
            raise ValueError("Unexpected token size")
        kind = v.boundary(i)
        h.update({None: b"N", "control": b"C", "end": b"E"}[kind])
        h.update(size.to_bytes(4, "little"))
        h.update(out.raw[:size])
    return h.hexdigest()


def profile(v):
    prompts = [
        v.tokenize(lab.header("no-think", turn.text, i == 0))
        for scene in cases.SCENES.values()
        for i, turn in enumerate(scene)
    ]
    return {
        "token_count": v.n,
        "tokens_sha256": vocabulary_digest(v),
        "probe_count": len(prompts),
        "probes_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "tags": lab.validate(v, "no-think"),
    }


def compare(args, path, origin):
    library = args.baseline / "llama-b13702"
    draft = Draft(args.models / "draft.npz")
    with Vocabulary(library, origin) as v:
        source = profile(v)
        pieces = source_bytes(v, draft)
    with Vocabulary(library, path) as v:
        target = profile(v)
        bridge = Bridge(v, draft, pieces)
    return {
        "candidate": "qwen35",
        "candidate_sha": SOURCES["qwen35"].sha256,
        "draft_model_sha": SOURCES["shiro2"].sha256,
        "draft_sha": lab.digest(args.models / "draft.npz"),
        "coverage": bridge.summary,
        "baseline": source,
        "alternative": target,
        "same_profile": source == target,
        "same_student_ids": bool((bridge.decoder[3:] == draft.tokens[3:]).all()),
    }


def run_worker(args, path):
    loader = llama.api

    def direct(base):
        return Packing(loader(base), "off")

    cmd = [
        "conversation",
        "--model",
        str(path.resolve()),
        "--models",
        str(args.models),
        "--gguf",
        str(args.baseline),
        "--out",
        str(args.worker),
        "--split",
        "dev",
    ]
    with patch.object(llama, "api", direct), patch.object(sys, "argv", cmd):
        conversation.main()
    data = json.loads(args.worker.read_text("utf8"))
    data.update(
        model=path.name, use_extra_bufts=False, peak_process_bytes=lab.resident()
    )
    conversation.save(args.worker, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path(".local/gguf"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    path = args.directory / SOURCES["qwen35"].filename
    origin = args.baseline / SOURCES["shiro2"].filename
    verify(path, SOURCES["qwen35"])
    verify(origin, SOURCES["shiro2"])
    result = compare(args, path, origin)
    args.out.write_text(json.dumps(result, indent=2) + "\n", "utf8")
    if args.worker:
        if not result["same_profile"] or not result["same_student_ids"]:
            raise ValueError("Compatibility probe failed")
        run_worker(args, path)


if __name__ == "__main__":
    main()
