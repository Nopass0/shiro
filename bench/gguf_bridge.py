"""Experimental byte-exact transfer of a frozen masked draft to a foreign GGUF.

The bridge is a proposal generator only. Decisions about text come exclusively
from the target GGUF. No vocabulary data or target-derived weights are saved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench import gguf_cases as cases
from bench import gguf_dialogue as lab
from bench.gguf_sources import SOURCES, verify
from shira.draft import Draft, verified_prefix
from shira.draft_data import PAD, TOP, H, K
from shira.llama import FLAG, INT, PTR, api


class Vocabulary(lab.Probe):
    def __init__(self, library, path):
        self.ctx = self.model = None
        self.api = ll = api(library)
        mp = ll.llama_model_default_params()
        mp.load_mode = 1
        mp.n_gpu_layers = mp.split_mode = 0
        mp.vocab_only = True
        mp.use_extra_bufts = False
        try:
            self.model = ll.llama_model_load_from_file(str(path.resolve()).encode(), mp)
            if not self.model:
                raise RuntimeError("Unable to load vocabulary")
            self.vocab = ll.llama_model_get_vocab(self.model)
            self.n = ll.llama_vocab_n_tokens(self.vocab)
            if not 32000 <= self.n <= 300000:
                raise ValueError("Unexpected vocabulary")
            ll.llama_vocab_is_control.argtypes = (PTR, INT)
            ll.llama_vocab_is_control.restype = FLAG
        except BaseException:
            self.close()
            raise


def standard(piece):
    return (
        bool(piece)
        and piece not in {b"<think>", b"</think>"}
        and not (piece.startswith(b"<|") and piece.endswith(b"|>"))
    )


def source_bytes(vocabulary, draft):
    """Only ordinary, unique pieces used by the student need a counterpart."""
    pieces = {}
    for slot in range(3, len(draft.tokens)):
        identifier = int(draft.tokens[slot])
        if identifier < 0 or identifier >= PAD or vocabulary.boundary(identifier):
            raise ValueError("Unexpected special entry in compact vocabulary")
        piece = vocabulary.piece(identifier)
        if standard(piece):
            pieces[piece] = slot if piece not in pieces else -1
    return {piece: slot for piece, slot in pieces.items() if slot >= 3}


class Bridge:
    def __init__(self, vocab, draft, pieces):
        self.encoder = np.zeros(vocab.n, dtype=np.int64)
        self.decoder = np.full(len(draft.tokens), -1, dtype=np.int64)
        self.draft = draft
        self.blocked = []
        self.pad = int(draft.map[PAD])
        for i in range(vocab.n):
            kind = vocab.boundary(i)
            if kind == "end":
                self.encoder[i] = 2
                continue
            if kind:
                self.blocked.append(i)
                continue
            piece = vocab.piece(i)
            if not standard(piece):
                self.blocked.append(i)
                continue
            slot = pieces.get(piece)
            if slot is None:
                continue
            if self.decoder[slot] != -1:
                # Ambiguous target spellings may never enter a proposal.
                self.decoder[slot] = -2
            else:
                self.decoder[slot] = i
        unique = np.flatnonzero(self.decoder >= 0)
        self.encoder[self.decoder[unique]] = unique
        self.summary = {
            "candidate_vocabulary": vocab.n,
            "student_ordinary": len(self.decoder) - 3,
            "exact": len(unique),
            "ambiguous": int((self.decoder == -2).sum()),
            "blocked": len(self.blocked),
            "map_bytes": int(self.encoder.nbytes + self.decoder.nbytes),
        }

    def propose(self, history, logits, first, threshold=0.52):
        if self.encoder[first] < 3:
            return []
        scores = logits.copy()
        scores[self.blocked] = -np.inf
        index = np.flatnonzero(scores > scores.max() - 11.0)
        if len(index) < TOP:
            index = np.argpartition(scores, -TOP)[-TOP:]
        elif len(index) > TOP:
            index = index[np.argpartition(scores[index], -TOP)[-TOP:]]
        index = index[np.argsort(-scores[index], kind="stable")]
        logp = scores[index] - scores[index[0]]
        ctx = np.full(H, self.pad, dtype=np.int64)
        tail = history[-H:]
        if tail:
            ctx[-len(tail) :] = self.encoder[tail]
        features = np.concatenate((ctx, self.encoder[index]))
        current = np.zeros(K, np.int64)
        current[0] = self.encoder[first]
        tokens, conf, _ = self.draft.predict(features, logp, current, 2)
        proposal = []
        for slot, confidence in zip(tokens[1:], conf, strict=True):
            if (
                slot < 3
                or not np.isfinite(confidence)
                or confidence < threshold
                or self.decoder[slot] < 0
            ):
                break
            proposal.append(int(self.decoder[slot]))
        return proposal


def classify(m, token):
    return m.boundary(token) or (None if standard(m.piece(token)) else "control")


def forward(m, ids):
    if not ids:
        raise ValueError("Empty input")
    for i in range(0, len(ids), 96):
        scores = m.forward(ids[i : i + 96])[0]
    return scores


def verified_block(m, prefix, first, proposed):
    """Commit the verifier's first token plus only the matching draft prefix."""
    if classify(m, first) or any(classify(m, t) for t in proposed):
        raise ValueError("Special tokens cannot be committed")
    block = [first, *proposed]
    outputs = m.forward(block, all_outputs=bool(proposed))
    matched = verified_prefix(proposed, [int(row.argmax()) for row in outputs[:-1]])
    kept = block[: 1 + matched]
    fallback = False
    if len(kept) < len(block):
        scores = outputs[matched].copy()
        if not m.retract(len(block) - len(kept)):
            m.reset(clear=True)
            scores = forward(m, prefix + kept)
            fallback = True
    else:
        scores = outputs[-1]
    if m.length != len(prefix) + len(kept):
        raise RuntimeError("Verifier rollback changed the history length")
    return kept, scores, fallback


def run_turn(m, bridge, style, q, history, enabled, threshold=0.52):
    start = time.perf_counter()
    process = time.process_time()
    if not history:
        m.reset(clear=True)
    pre = m.tokenize(lab.header(style, q.text, not history))
    if m.length + len(pre) + cases.LIMIT > m.context:
        raise ValueError("Context exhausted")
    scores = forward(m, pre)
    history.extend(pre)
    accepted = proposed = forward_calls = replays = mapped = 0
    out = []
    stop = "limit"
    while len(out) < cases.LIMIT:
        first = int(scores.argmax())
        reason = classify(m, first)
        if reason:
            stop = reason
            break
        suffix = bridge.propose(history, scores, first, threshold) if enabled else []
        suffix = suffix[: cases.LIMIT - len(out) - 1]
        proposed += len(suffix)
        keep, scores, replayed = verified_block(m, history, first, suffix)
        forward_calls += 1
        accepted += len(keep) - 1
        replays += int(replayed)
        history.extend(keep)
        out.extend(keep)
        mapped += sum(int(bridge.encoder[i] >= 3) for i in keep)
    elapsed = lab.timing(start)
    cpu_ms = round((time.process_time() - process) * 1000, 3)
    return {
        "tokens": len(out),
        "mapped": mapped,
        "prompt_tokens": len(pre),
        "proposals": proposed,
        "accepted": accepted,
        "forwards": forward_calls,
        "replays": replays,
        "stop": stop,
        "token_sha": hashlib.sha256(np.asarray(out, dtype="<i4").tobytes()).hexdigest(),
        "wall_ms": elapsed,
        "cpu_ms": cpu_ms,
    }


def reject_probe(m):
    """Force a wrong suffix independently of the language benchmark."""
    seed = m.tokenize("Тест работы декодера")
    m.reset(clear=True)
    anchor = seed[-1]
    reference = int(forward(m, seed).argmax())
    wrong = next(
        t
        for t in m.tokenize("зебра мама гвоздь шесть")
        if t != reference and not classify(m, t)
    )
    m.reset(clear=True)
    forward(m, seed[:-1])
    kept, scores, fallback = verified_block(m, seed[:-1], anchor, [wrong])
    rejected = kept == [anchor] and m.length == len(seed)
    if not rejected:
        raise RuntimeError("A known wrong token survived the verifier")
    return {
        "rejected": rejected,
        "replayed": fallback,
        "same_next": int(scores.argmax()) == reference,
    }


def compare(m, bridge, style, scenes):
    rows = []
    for j, scene in enumerate(scenes):
        pair = {}
        for enabled in (False, True) if j % 2 == 0 else (True, False):
            history = []
            pair[enabled] = [
                run_turn(m, bridge, style, q, history, enabled)
                for q in cases.SCENES[scene]
            ]
        for i, (a, b) in enumerate(zip(pair[False], pair[True], strict=True)):
            rows.append(
                {
                    "scene": scene,
                    "turn": i,
                    "identical": (a["token_sha"], a["stop"])
                    == (b["token_sha"], b["stop"]),
                    "plain": a,
                    "draft": b,
                }
            )
        print(scene, len(rows), flush=True)
    result = {"turns": len(rows), "identical": sum(r["identical"] for r in rows)}
    for k in ["plain", "draft"]:
        result[k] = {
            n: round(sum(row[k][n] for row in rows), 3)
            for n in (
                "tokens",
                "mapped",
                "proposals",
                "accepted",
                "forwards",
                "replays",
                "wall_ms",
                "cpu_ms",
            )
        }
    return {"summary": result, "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", choices=SOURCES)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--baseline", type=Path, default=Path(".local/gguf"))
    p.add_argument("--draft", type=Path, default=Path("models/draft.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", nargs="+", choices=cases.SCENES)
    args = p.parse_args()
    source = SOURCES[args.candidate]
    baseline = SOURCES["shiro2"]
    base = args.baseline / baseline.filename
    path = args.models / source.filename
    verify(base, baseline)
    verify(path, source)
    library = args.baseline / "llama-b13702"
    start = time.perf_counter()
    draft = Draft(args.draft)
    with Vocabulary(library, base) as origin:
        pieces = source_bytes(origin, draft)
    with Vocabulary(library, path) as target:
        bridge = Bridge(target, draft, pieces)
    result = {
        "candidate": args.candidate,
        "candidate_sha": source.sha256,
        "draft_model_sha": baseline.sha256,
        "draft_sha": lab.digest(args.draft),
        "buffer_seconds": round(time.perf_counter() - start, 3),
        "threshold": 0.52,
        "passes": 2,
        "threads": 1,
        "coverage": bridge.summary,
    }
    if args.compare:
        with lab.Probe(library, path, snapshots=4) as m:
            lab.validate(m, source.template)
            result["wrong_token_probe"] = reject_probe(m)
            result.update(compare(m, bridge, source.template, args.compare))
    result["peak_process_bytes"] = lab.resident()
    args.out.write_text(json.dumps(result, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    main()
