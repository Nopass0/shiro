"""Verified block generation. The verifier is optional for the separate MDLM mode."""

from __future__ import annotations

import time
from pathlib import Path

from .draft import Draft, verified_prefix
from .draft_data import END, PAD, chat_prompt
from .llama import Controller


def best(logits):
    normal = int(logits[:PAD].argmax())
    return normal if logits[normal] > max(logits[END], logits[PAD]) else END


class Dialogue:
    def __init__(
        self,
        root,
        models=Path("models"),
        threads=3,
        backend="auto",
        model=None,
        verify=True,
    ):
        self.draft = (
            Draft(models / "draft.npz")
            if verify and (models / "draft.npz").is_file()
            else None
        )
        snapshots = 4 if self.draft else 0
        try:
            self.engine = Controller(
                root, threads, backend=backend, model=model, snapshots=snapshots
            )
        except RuntimeError:
            if backend == "cpu":
                raise
            self.engine = Controller(
                root, threads, backend="cpu", model=model, snapshots=snapshots
            )
        self.prefix = None
        self.ids = []
        self.trace = {}
        self.last = time.monotonic()

    def close(self):
        self.prefix = None
        self.ids.clear()
        self.engine.close()

    def clear(self):
        self.ids.clear()
        self.prefix = None
        self.engine.reset(clear=True)

    def _prompt(self, query, context, history, length):
        h = list(history[-8:])
        while True:
            ids = self.engine.tokenize(chat_prompt(query, context, h))
            if len(ids) + length + 4 <= self.engine.context:
                break
            if h:
                h = h[2:]
                continue
            if context:
                context = context[len(context) // 2 + 1 :]
                continue
            raise ValueError("Запрос слишком длинный. Раздели его на несколько частей.")
        return ids

    def _prefill(self, pre, cancel):
        m = self.engine
        pos = 0
        if (
            self.ids
            and len(self.ids) < len(pre)
            and self.ids == pre[: len(self.ids)]
            and len(self.ids) == m.length
        ):
            pos = m.length
        else:
            m.reset()
            if self.prefix and self.prefix[0] == pre[: len(self.prefix[0])]:
                if m.restore(self.prefix[1]):
                    pos = m.length
                else:
                    self.prefix = None
                    m.reset()
        self.ids = []
        cached = pos
        if pos == 0 and self.prefix is None:
            # Save the invariant system segment and the beginning of the user message.
            end = pre.index(END) + 5
            if 0 < end < len(pre) and end <= 128:
                m.forward(pre[:end])
                pos = end
                state = m.snapshot()
                if state:
                    self.prefix = (pre[:end], state)
        while pos < len(pre):
            if cancel():
                return None, 0
            k = min(96, len(pre) - pos)
            logits = m.forward(pre[pos : pos + k])[0]
            pos += k
        return logits, cached

    def generate(
        self,
        query,
        context="",
        history=(),
        length=144,
        passes=2,
        min_conf=0.25,
        cancel=None,
        on_text=None,
    ):
        if not 1 <= length <= 512 or not 0 <= passes <= 3:
            raise ValueError("bad generation bounds")
        cancelled = cancel or (lambda: False)
        m = self.engine
        t = time.perf_counter()
        self.last = time.monotonic()
        pre = self._prompt(query, context, history, length)
        logits, cached = self._prefill(pre, cancelled)
        if logits is None:
            return ""
        out = []
        content = bytearray()
        text = ""
        stats = dict(
            prompt=len(pre),
            cached=cached,
            prefill_ms=round(1000 * (time.perf_counter() - t), 2),
            proposed=0,
            accepted=0,
            passes=0,
            forwards=0,
            draft_ms=0.0,
            fallback=0,
            backend=m.backend,
            tokens=0,
            stop="limit",
        )
        self.trace = stats
        start = time.perf_counter()
        while len(out) < length:
            if cancelled():
                self.ids = []
                stats["stop"] = "cancel"
                return ""
            anchor = best(logits)
            if anchor == END:
                stats["stop"] = "end"
                break
            if not out:
                stats["first_ms"] = round(1000 * (time.perf_counter() - t), 2)
            proposal = []
            if self.draft and passes and len(out) + 1 < length:
                before = time.perf_counter()
                proposal, trace = self.draft.propose(
                    pre[-16:] + out[-16:], logits, anchor, passes, min_conf
                )
                proposal = proposal[: min(length - len(out) - 1, m.snapshots)]
                stats["passes"] += len(trace)
                stats["draft_ms"] += 1000 * (time.perf_counter() - before)
                stats["proposed"] += len(proposal)
            block = [anchor] + proposal
            if cancelled():
                self.ids = []
                stats["stop"] = "cancel"
                return ""
            z = m.forward(block, all_outputs=bool(proposal))
            stats["forwards"] += 1
            accept = verified_prefix(proposal, [best(row) for row in z[:-1]])
            stats["accepted"] += accept
            take = 1 + accept
            # Copy only on a rollback. Views live until the next llama_decode().
            if take < len(block):
                logits = z[take - 1].copy()
                if not m.retract(len(block) - take):
                    self.ids = []
                    self.prefix = None
                    logits, _ = self._prefill(pre + out + block[:take], cancelled)
                    if logits is None:
                        return ""
                    stats["fallback"] += 1
            else:
                logits = z[-1]
            for tok in block[:take]:
                content.extend(m.piece(tok))
                out.append(tok)
            text = content.decode("utf8", "ignore")
            if on_text and not cancelled():
                on_text(text)
            if len(out) > 18 and out[-6:] == out[-12:-6] == out[-18:-12]:
                stats["stop"] = "repeat"
                break
        self.ids = pre + out
        stats.update(
            tokens=len(out),
            tps=round(len(out) / max(1.0e-6, time.perf_counter() - start), 2),
            total_ms=round(1000 * (time.perf_counter() - t), 2),
            draft_ms=round(stats["draft_ms"], 2),
        )
        self.last = time.monotonic()
        return text.strip()
