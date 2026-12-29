"""Verified block generation. The verifier is optional for the separate MDLM mode."""

from __future__ import annotations

import time
from pathlib import Path

from .conversation import Interrupt, Response, prompt, render, winner
from .draft import Draft, verified_prefix
from .draft_data import END
from .llama import Controller


def best(logits):
    return winner(logits)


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
        self.public_tokens = None
        self.ids = []
        self.hints = ()
        self.trace = {}
        self.last = time.monotonic()

    def close(self):
        self.prefix = None
        self.ids.clear()
        self.hints = ()
        self.engine.close()

    def clear(self):
        # Only the compiled-in system text and role markers can outlive this
        # reset. A prefix that even partially includes input must be discarded.
        self.ids.clear()
        if self.prefix and self.prefix[0] != self.public_tokens:
            self.prefix = None
        self.hints = ()
        self.engine.reset(clear=True)

    def _public(self):
        if self.public_tokens is None:
            ids = self.engine.tokenize(render("", "", (), ()))
            end = ids.index(END) + 5
            self.public_tokens = ids[:end] if end <= 128 else []
        return self.public_tokens

    def warm(self, cancel):
        """Prepare a fixed public prefix without reading user data or sampling."""
        if self.ids or self.prefix or cancel():
            return False
        tokens = self._public()
        if not tokens:
            return False
        m = self.engine
        hook = Interrupt(m, cancel)
        m.reset()
        try:
            with hook:
                chunk = 96 if hook.install is not None else 32
                for pos in range(0, len(tokens), chunk):
                    if cancel():
                        return False
                    m.forward(tokens[pos : pos + chunk])
                if cancel():
                    return False
                state = m.snapshot()
                if state:
                    self.prefix = (tokens, state)
            return bool(self.prefix)
        except RuntimeError:
            if not hook.aborted or hook.failure is not None:
                raise
            return False
        finally:
            m.reset(clear=True)

    def _prefill(self, pre, cancel, chunk=96):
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
            prefix = self._public()
            end = len(prefix)
            if 0 < end < len(pre) and prefix == pre[:end]:
                while pos < end:
                    if cancel():
                        return None, 0
                    k = min(chunk, end - pos)
                    m.forward(pre[pos : pos + k])
                    pos += k
                state = m.snapshot()
                if state:
                    self.prefix = (pre[:end], state)
        while pos < len(pre):
            if cancel():
                return None, 0
            k = min(chunk, len(pre) - pos)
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
        self.trace = {"stop": "cancel"}
        if cancelled():
            return ""
        hook = Interrupt(self.engine, cancel)
        try:
            with hook:
                return self._run(
                    query,
                    context,
                    history,
                    length,
                    passes,
                    min_conf,
                    cancelled,
                    on_text,
                    32 if cancel and hook.install is None else 96,
                )
        except RuntimeError:
            if not hook.aborted or hook.failure is not None:
                raise
            self.trace["stop"] = "cancel"
            return ""
        finally:
            if hook.aborted:
                self.ids = []
                self.hints = ()
                self.engine.reset(clear=True)

    def _run(
        self,
        query,
        context,
        history,
        length,
        passes,
        min_conf,
        cancelled,
        on_text,
        chunk,
    ):
        m = self.engine
        t = time.perf_counter()
        self.last = time.monotonic()
        pre, hints, visible = prompt(
            m, query, context, history, length, self.ids, self.hints
        )
        policy = Response(m, query, visible, length)
        if cancelled():
            return ""
        logits, cached = self._prefill(pre, cancelled, chunk)
        if logits is None:
            return ""
        out = []
        content = bytearray()
        text = ""
        sent = ""
        stats = {
            "prompt": len(pre),
            "cached": cached,
            "prefill_ms": round(1000 * (time.perf_counter() - t), 2),
            "proposed": 0,
            "accepted": 0,
            "passes": 0,
            "forwards": 0,
            "draft_ms": 0.0,
            "fallback": 0,
            "backend": m.backend,
            "tokens": 0,
            "stop": "limit",
        }
        self.trace = stats
        start = time.perf_counter()
        while len(out) < length:
            if cancelled():
                self.ids = []
                stats["stop"] = "cancel"
                return ""
            anchor = policy.choose(logits, out)
            if anchor == END:
                stats["stop"] = "end"
                break
            if not out:
                stats["first_ms"] = round(1000 * (time.perf_counter() - t), 2)
                # This anchor is already decided by the verifier. A following
                # draft cannot change it, so a visible UTF-8 prefix can reach
                # the window before the next llama_decode.
                if on_text and not cancelled():
                    sent = m.piece(anchor).decode("utf8", "ignore").lstrip()
                    if sent:
                        on_text(sent)
                        if cancelled():
                            stats["stop"] = "cancel"
                            return ""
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
            # The exact same history-dependent decision is used on both
            # paths. A speculative token can only affect later positions.
            accept = verified_prefix(
                proposal,
                [
                    policy.choose(row, out + block[: i + 1])
                    for i, row in enumerate(z[:-1])
                ],
            )
            stats["accepted"] += accept
            take = 1 + accept
            # Copy only on a rollback. Views live until the next llama_decode().
            if take < len(block):
                logits = z[take - 1].copy()
                if not m.retract(len(block) - take):
                    self.ids = []
                    self.prefix = None
                    logits, _ = self._prefill(
                        pre + out + block[:take], cancelled, chunk
                    )
                    if logits is None:
                        return ""
                    stats["fallback"] += 1
            else:
                logits = z[-1]
            for tok in block[:take]:
                content.extend(m.piece(tok))
                out.append(tok)
            text = content.decode("utf8", "ignore").lstrip()
            if on_text and text != sent and not cancelled():
                on_text(text)
                sent = text
            if len(out) > 18 and out[-6:] == out[-12:-6] == out[-18:-12]:
                stats["stop"] = "repeat"
                break
        self.ids = pre + out
        self.hints = hints
        stats.update(
            tokens=len(out),
            tps=round(len(out) / max(1.0e-6, time.perf_counter() - start), 2),
            total_ms=round(1000 * (time.perf_counter() - t), 2),
            draft_ms=round(stats["draft_ms"], 2),
        )
        self.last = time.monotonic()
        return text.strip()
