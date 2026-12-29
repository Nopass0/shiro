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
        # None selects the application policy, with no rollback overhead on
        # CPU. Explicit True preserves the original experiment on any device.
        automatic = verify is None
        self.draft = (
            Draft(models / "draft.npz")
            if verify and (models / "draft.npz").is_file()
            else None
        )
        snapshots = None if automatic else 4 if self.draft else 0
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
        if (
            automatic
            and self.engine.backend == "vulkan"
            and self.engine.snapshots
            and (models / "draft.npz").is_file()
        ):
            self.draft = Draft(models / "draft.npz")
        self.prefix = None
        self.public_tokens = None
        self.ids = []
        self.hints = ()
        self.heard_prefix = None
        self.trace = {}
        self.last = time.monotonic()

    def close(self):
        self.heard_prefix = None
        self.prefix = None
        self.ids.clear()
        self.hints = ()
        self.engine.close()

    def clear(self):
        self.heard_prefix = None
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

    def discard_heard(self):
        if self.heard_prefix is not None:
            self.heard_prefix = None
            self.engine.reset(clear=True)

    def hear(self, body, cancel):
        """Precompute prompt tokens only. No sampling, decisions, or persistent state.

        This is a spare-time job on the regular planner thread. It cannot
        replace the retained conversational cache or run on a GPU backend.
        """
        if (
            self.ids
            or self.prefix is None
            or self.heard_prefix is not None
            or self.engine.backend != "cpu"
            or cancel()
        ):
            return 0
        from .grounding import retainable

        if (
            not isinstance(body, str)
            or not 22 <= len(body) <= 160
            or not retainable(body)
            or not body.replace(" ", "").isalpha()
        ):
            return 0
        m = self.engine
        ids = m.tokenize(render(body, "", (), ()))
        public = self._public()
        if not public or ids[: len(public)] != public or self.prefix[0] != public:
            return 0
        try:
            # Exclude the user terminator, all assistant tokens and the
            # rightmost BPE unit, which may still grow as ASR continues.
            stop = ids.index(END, len(public)) - 1
        except ValueError:
            return 0
        gain = stop - len(public)
        if gain < 4 or gain > 38 or stop >= m.context or cancel():
            return 0
        pending = ids[:stop]
        hook = Interrupt(m, cancel)
        committed = False
        try:
            with hook:
                if (
                    hook.install is None
                    or not m.restore(self.prefix[1])
                    or m.length != len(public)
                ):
                    return 0
                if cancel():
                    return 0
                m.forward(pending[len(public) :])
                if cancel() or m.length != stop:
                    return 0
            self.heard_prefix = pending
            committed = True
            return gain
        except RuntimeError:
            if not hook.aborted or hook.failure is not None:
                raise
            return 0
        finally:
            if not committed:
                m.reset(clear=True)

    def _prefill(self, pre, cancel, chunk=96):
        m = self.engine
        pos = 0
        heard = self.heard_prefix
        self.heard_prefix = None
        exact_spoken = (
            bool(heard)
            and m.length == len(heard) < len(pre)
            and pre[: len(heard)] == heard
        )
        if exact_spoken or (
            self.ids
            and len(self.ids) < len(pre)
            and self.ids == pre[: len(self.ids)]
            and len(self.ids) == m.length
        ):
            pos = m.length
        else:
            m.reset(clear=heard is not None)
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
            self.discard_heard()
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
            self.discard_heard()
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
        listened = len(self.heard_prefix or ())
        logits, cached = self._prefill(pre, cancelled, chunk)
        if logits is None:
            return ""
        out = []
        content = bytearray()
        text = ""
        sent = ""
        stats = {
            "prompt": len(pre),
            "hardware": m.backend,
            "verification": bool(self.draft and passes),
            "cached": cached,
            "heard_prefix": max(0, cached - len(self.public_tokens or ()))
            if cached == listened
            else 0,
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
