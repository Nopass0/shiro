"""Incremental CPU inference for Shiro's local, finite-radius mel predictor."""

from __future__ import annotations

import itertools
import operator

import numpy as np

from . import (
    mel_air,
    mel_cadence,
    mel_coda,
    mel_contact,
    mel_emphasis,
    mel_final,
    mel_groups,
    mel_lift,
    mel_links,
    mel_numbers,
    mel_pacing,
    mel_packet,
    mel_questions,
    mel_request,
    mel_turn,
)
from .articulation import lead, margins
from .mel import Synth, durations, letters, segment, stretch
from .mel_dialogue import mix_pause, release
from .mel_diction import spelling
from .mel_reactions import surprise_clock
from .mel_rhythm import (
    connect,
    initial_fricative,
    internal,
    name_duration,
    shorten,
    syllables,
)
from .vocos import BATCH, FIRST, HOP, RADIUS


def _positive(x):
    if isinstance(x, (bool, np.bool_)) or operator.index(x) < 1:
        raise ValueError("expected a positive integer")
    return int(x)


def _contract(synth):
    checkpoint = None
    for part, graph in (
        ("text", synth.enc),
        ("prior", synth.prior),
        ("flow", synth.flow),
    ):
        m = graph.get_modelmeta().custom_metadata_map
        current = (m.get("source_sha256"), m.get("flow_radius"), m.get("residual"))
        if (
            m.get("shiro.mel") != "shiro-mel-1"
            or m.get("part") != part
            or not all(current)
            or checkpoint is not None
            and current != checkpoint
        ):
            raise ValueError("incompatible Shiro mel graphs")
        checkpoint = current
    radius = int(checkpoint[1])
    if not 1 <= radius <= 1024:
        raise ValueError("invalid flow radius")
    return radius


class _Prefix:
    """Advance a tapered region of the Euler solve, reusing work at each step.

    At step j the first starts[j] rows already contain a later state. The
    next rows, up to starts[j-1], are still exactly the input to j. Keep
    only a radius-wide left edge per step before overwriting those rows.
    """

    def __init__(self, flow, cond, state, ts, radius, lookahead):
        self.flow = flow
        self.cond = cond
        self.state = state
        self.radius = radius
        self.lookahead = lookahead
        self.times = [
            (np.full((1, 1, 1), t, np.float32), e - t)
            for t, e in itertools.pairwise(ts)
        ]
        self.starts = [0] * len(self.times)
        self.edges = [None] * len(self.times)

    def advance(self, target, stop):
        """Make the requested prefix final. Targets must not move backwards."""
        n = self.state.shape[1]
        if not 0 < target <= n or target < self.starts[-1]:
            raise ValueError("invalid target pair count")
        for j, (t, dt) in enumerate(self.times):
            if stop():
                return False
            start = self.starts[j]
            end = min(n, target + (len(self.times) - j - 1) * self.lookahead)
            if end <= start:
                continue
            left = max(0, start - self.radius)
            right = min(n, end + self.lookahead)
            # This run already reaches the true edge. Keep all computed
            # rows for the following stage instead of repeating the tail.
            if right == n and j + 1 < len(self.times):
                end = n
            x = self.state[:, start:right]
            if start:
                x = np.concatenate((self.edges[j], x), axis=1)
            feed = {"context": self.cond[:, left:right], "state": x, "time": t}
            v = self.flow.run(None, feed)[0]
            if stop():
                return False
            lo, hi = start - left, end - left
            if end < n:
                self.edges[j] = x[:, max(0, hi - self.radius) : hi].copy()
            else:
                self.edges[j] = None
            self.state[:, start:end] += v[:, lo:hi] * dt
            self.starts[j] = end
        return True


class StreamingSynth(Synth):
    """Same API as Synth. Exact by default. A shorter lookahead is approximate.

    Text features, durations and conditioning see the full sentence. Only
    finite-context flow and Vocos stages are windowed. The inherited sentence()
    remains an independent full-length reference.
    """

    def __init__(self, *args, lookahead=None, first=FIRST, batch=BATCH, **kwargs):
        super().__init__(*args, **kwargs)
        self.first = _positive(first)
        self.batch = _positive(batch)
        self.radius = _contract(self) if self.net is None else None
        self.lookahead = self.radius if lookahead is None else _positive(lookahead)
        if self.radius is not None and self.lookahead > self.radius:
            raise ValueError("lookahead exceeds flow radius")

    def _condition(self, text, style, stop):
        self._noise_order = None
        self._rests = ()
        articulate = self.settings.get("articulation", False)
        profile = self.settings.get("profile")
        dialogue = self.settings.get("dialogue") if profile is not None else None
        connected = dialogue is not None and self.settings.get("connected", False)
        diction = (
            self.settings.get("diction")
            if connected and not self.settings.get("explicit", False)
            else None
        )
        word_release = (
            self.settings.get("word_release") if diction is not None else None
        )
        clusters = self.settings.get("clusters") if word_release is not None else None
        links = (
            self.settings.get("links")
            if clusters is not None and clusters.source == mel_emphasis.SOURCE
            else None
        )
        packet = links is not None and self.settings.get("packet", False)
        outgoing = self.settings.get("link_outgoing", False)
        if articulate:
            text = lead(text)
        if diction is not None:
            text = spelling(text)
        coda = None
        form = None
        if (
            clusters is not None
            and clusters.source == mel_emphasis.SOURCE
            and not self.settings.get("marked")
            and (links is None or packet)
            and (not self.settings.get("following") or packet)
        ):
            coda = mel_coda.locate(text, outgoing=packet and outgoing)
            text, form = mel_coda.prepare(text, outgoing=packet and outgoing)
        number = None
        if (
            clusters is not None
            and clusters.source == mel_emphasis.SOURCE
            and self.settings.get("numbers")
            and not self.settings.get("marked")
            and links is None
            and not self.settings.get("following")
            and not self.settings.get("entering")
        ):
            text, number = mel_numbers.prepare(text)
            if number is None:
                number = mel_numbers.vowels(text)
        ids, hints = letters(text)
        groups = ()
        entry = self.settings.get("entry")
        onsets = ()
        group_mode = self.settings.get("groups")
        aligned_groups = group_mode in ("aligned", "clear", "expressive")
        marked_delivery = self.settings.get("marked")
        on_clock = ()
        contact = None
        if (
            (group_mode or entry)
            and clusters is not None
            and clusters.source == mel_emphasis.SOURCE
            and not self.settings.get("cue")
            and not self.settings.get("final_clock")
            and not self.settings.get("entering")
            and not self.settings.get("following")
            and links is None
            and number is None
        ):
            plain = text.replace("+", "")
            if mel_groups.enabled(group_mode, marked_delivery):
                groups = tuple(
                    mel_groups.locate(
                        plain,
                        hints,
                        narrow=group_mode in ("clear", "expressive"),
                    )
                )
            if (
                mel_groups.enabled(entry, marked_delivery)
                and dialogue is not None
                and (entry != "narrow" or plain.startswith("испр"))
            ):
                from . import mel_entry

                if entry == "expressive":
                    onsets = tuple(mel_entry.locate(plain, hints, narrow=True))
                    if not marked_delivery:
                        on_clock = mel_entry.final_hour(plain, isolated=True)
                        onsets += on_clock
                else:
                    onsets = tuple(
                        mel_entry.locate(plain, hints, narrow=entry == "narrow")
                    )
                    if entry is True:
                        on_clock = onsets
            if (
                self.settings.get("contacts")
                and group_mode == "expressive"
                and not marked_delivery
                and not groups
                and not onsets
                and not self.settings.get("cadence")
                and coda is None
                and form is None
            ):
                contact = mel_contact.locate(plain, hints)
        # Short requests retain the ordinary period clock, even when the
        # caller has verified a following connective. The alternate reading
        # only affects a narrow window of the final syllables.
        if packet and outgoing and text.endswith(","):
            ids, hints = letters(text[:-1] + ".")
        controls = self.controls(style)
        x, d = self.enc.run(
            None,
            {"ids": ids[None], "hints": hints[None], "style": controls},
        )
        if dialogue is not None:
            if stop():
                return None
            x, d = dialogue.encode(
                text,
                controls,
                self.enc,
                x,
                d,
                explicit=self.settings.get("explicit", False),
            )
        if connected:
            if stop():
                return None
            x, d = connect(text, controls, self.enc, x, d)
            if coda is not None:
                x = mel_coda.encode(text, coda, controls, self.enc, x)
            if number is not None and number.open_syllable:
                x = mel_numbers.encode(text, number, controls, self.enc, x)
            if packet and outgoing:
                x = mel_packet.connective(text, controls, self.enc, x)
            elif links is not None and not packet:
                x = mel_links.encode(text, controls, self.enc, x)
            x, d = internal(text, controls, self.enc, x, d)
            if diction is not None:
                x = diction.encode(text, controls, self.enc, x)
                if groups and not aligned_groups:
                    x = mel_groups.encode(text, groups, controls, self.enc, x)
                if form is not None:
                    x = mel_coda.word_features(
                        text, form, controls, self.enc, x, diction
                    )
                if word_release is not None:
                    x = word_release.encode(text, x)
                if clusters is not None:
                    x = clusters.encode(text, x)
        if profile is not None:
            d = profile.timing(hints, x, d)
        if groups and aligned_groups:
            # Keep the learned duration head independent of the acoustic cue.
            # A shift in the cumulative rounding can otherwise change a
            # consonant several words later, even when no clocks are edited.
            x = mel_groups.encode(text, groups, controls, self.enc, x)
        if contact is not None and contact.tap:
            if stop():
                return None
            x = contact.features(text, controls, self.enc, x)
        if on_clock:
            if stop():
                return None
            x = mel_entry.encode(text, on_clock, controls, self.enc, x)
        spans = durations(
            d,
            hints,
            self.settings["rate"],
            text=text,
            phrasing=self.settings.get("phrasing", 0.0),
        )
        if articulate:
            spans = margins(text, spans, gap=self.settings.get("onset_gap", 3))
        if form is not None:
            spans = mel_coda.word_timing(text, spans, form, self.settings["rate"])
        if (
            self.settings.get("final_clock")
            and clusters is not None
            and clusters.source == mel_emphasis.SOURCE
            and not self.settings.get("cue")
            and links is None
            and not self.settings.get("marked")
            and not self.settings.get("following")
            and form is None
            and coda is None
            and number is None
        ):
            ending = mel_final.locate(
                text,
                spans,
                self.settings["rate"],
                compressed=self.settings["final_clock"] == "compressed",
            )
            if ending is not None:
                if stop():
                    return None
                x = mel_final.encode(text, ending, controls, self.enc, x)
                spans = mel_final.timing(text, ending, spans, self.settings["rate"])
        if dialogue is not None:
            plain = text.replace("+", "")
            question = (
                clusters is not None
                and self.settings.get("questions", False)
                and style in mel_questions.MODES
                and "?" in plain
            )
            following = self.settings.get("following", False)
            reactions = self.settings.get("reactions")
            cue = self.settings.get("cue")
            spoken_cue = False
            tint = self.settings.get("tint")
            cadence = (
                ("tint" if tint is not None else self.settings.get("cadence"))
                if clusters is not None
                and clusters.source == mel_emphasis.SOURCE
                and not self.settings.get("marked")
                and not self.settings.get("entering")
                and not self.settings.get("final_clock")
                and (tint is not None or not self.settings.get("breaths"))
                and not following
                and links is None
                and cue is None
                and number is None
                and "?" not in plain
                and plain.endswith((".", "!"))
                else None
            )
            if connected:
                spans = name_duration(text, spans)
                spans = syllables(text, spans, self.settings["rate"])
                if diction is not None:
                    spans = diction.timing(text, spans, self.settings["rate"])
                    if word_release is not None:
                        spans = word_release.timing(text, spans, self.settings["rate"])
                    if clusters is not None:
                        spans = clusters.timing(text, spans, self.settings["rate"])
                        if coda is not None:
                            spans = mel_coda.timing(spans, coda, self.settings["rate"])
                if (
                    self.settings.get("fluent", False)
                    and reactions is not None
                    and cue == "surprise"
                ):
                    clock = surprise_clock(plain, spans, self.settings["rate"])
                    spoken_cue = clock is not spans
                    spans = clock
            original = spans
            spans = release(
                plain, spans, self.settings["rate"], following=following and not packet
            )
            if connected:
                spans = shorten(plain, original, spans, self.settings["rate"])
                if clusters is not None and clusters.source == mel_emphasis.SOURCE:
                    spans = initial_fricative(text, spans, self.settings["rate"])
            if links is not None and not packet:
                original = spans
                spans = mel_links.clock(text, spans, self.settings["rate"], links)
                self._noise_order = mel_links.noise_order(original, spans)
            if number is not None:
                spans = mel_numbers.timing(plain, spans, self.settings["rate"], number)
            if question:
                spans = mel_questions.cadence(
                    plain, spans, self.settings["rate"], style
                )
            if self.settings.get("marked"):
                spans = mel_emphasis.timing(
                    style, plain, hints, spans, self.settings["rate"]
                )
            original = spans
            if groups:
                timed = groups
                if marked_delivery:
                    # The strong-emotion head has already placed the stressed
                    # vowels. Preserve that clock on «…щее и…» and only colour
                    # its spectral transition below.
                    timed = tuple(g for g in groups if g.kind == "send")
                spans = mel_groups.timing(
                    plain, timed, spans, self.settings["rate"], aligned=aligned_groups
                )
            if on_clock:
                spans = mel_entry.clock(spans, on_clock, self.settings["rate"])
            if contact is not None:
                spans = contact.clock(spans, self.settings["rate"])
                if spans is not original:
                    self._noise_order = mel_links.noise_order(original, spans)
            if cadence in ("speech", "restrained") and form is None and coda is None:
                spans = mel_cadence.timing(plain, hints, spans, self.settings["rate"])
            if on_clock or (
                groups
                and aligned_groups
                and any(g.kind in ("send", "win") for g in groups)
            ):
                self._noise_order = mel_links.noise_order(original, spans)
            if (
                self.settings.get("turn_pauses") == "prior"
                and clusters is not None
                and mel_turn.eligible(self.settings)
            ):
                selected = tuple(mel_turn.regions(plain, following=following))
                changed = mel_turn.on_clock(
                    plain, spans, selected, self.settings["rate"]
                )
                if changed is not spans:
                    self._noise_order = mel_links.noise_order(spans, changed)
                    spans = changed
        n = int(spans.sum())
        if n < 2 or n > 2048:
            raise ValueError("bad duration")
        indices, phase = stretch(spans)
        if n % 2:
            indices = np.append(indices, indices[-1])
            phase = np.vstack([phase, phase[-1]])
        if stop():
            return None
        cond, prior = self.prior.run(
            None, {"features": x, "indices": indices[None], "phase": phase[None]}
        )
        if dialogue is not None:
            if (
                text.startswith("я т")
                and self.settings.get("contacts")
                and self.settings.get("turn_pauses") is True
                and group_mode == "expressive"
                and not following
                and not self.settings.get("entering")
                and not groups
                and not onsets
                and links is None
                and number is None
                and 0.96 <= self.settings["rate"] <= 1.18
                and mel_turn.eligible(self.settings)
            ):
                opening = mel_contact.opening(
                    text, spans, x, cond, prior, self.enc, self.prior, controls, stop
                )
                if opening is None:
                    return None
                spans, cond, prior = opening
            cond, prior = dialogue.adjust(
                plain,
                spans,
                cond,
                prior,
                following=following,
                entering=self.settings.get("entering", False),
                connected=connected,
                spoken_cue=spoken_cue,
                edge_strength=(0.22 if outgoing else 0.10) if packet else 1.0,
            )
            automatic = self.settings.get("automatic")
            if self.settings.get("marked"):
                cond, prior = mel_emphasis.adjust(
                    style, plain, hints, spans, cond, prior, dialogue
                )
            elif automatic:
                cond, prior = automatic.adjust(
                    plain, spans, cond, prior, dialogue, style
                )
            if number is not None:
                cond, prior = mel_numbers.apply(dialogue, number, spans, cond, prior)
            if question:
                cond, prior = mel_questions.adjust(
                    style, plain, hints, spans, cond, prior, dialogue
                )
                if (
                    self.settings.get("lift")
                    and tint is not None
                    and cue is None
                    and number is None
                    and links is None
                    and not following
                    and not self.settings.get("entering")
                    and not self.settings.get("final_clock")
                ):
                    if stop():
                        return None
                    cond, prior = mel_lift.adjust(
                        style, plain, hints, spans, cond, prior, dialogue, tint
                    )
            if packet:
                cond, prior = mel_packet.apply(
                    dialogue,
                    cond,
                    prior,
                    outgoing=outgoing,
                    previous=self.settings.get("previous"),
                )
            elif links is not None:
                cond, prior = mel_links.apply(
                    dialogue,
                    plain,
                    hints,
                    spans,
                    cond,
                    prior,
                    incoming=self.settings.get("link_incoming", False),
                    outgoing=self.settings.get("link_outgoing", False),
                )
            if cadence:
                if stop():
                    return None
                if cadence == "tint":
                    adjust_cadence = tint.adjust
                    cadence = "steady"
                elif cadence in ("edges", "accent"):
                    from .mel_edges import adjust as adjust_cadence
                else:
                    adjust_cadence = mel_cadence.adjust
                cond, prior = adjust_cadence(
                    cadence,
                    dialogue,
                    plain,
                    hints,
                    spans,
                    cond,
                    prior,
                    protect_end=form is not None or coda is not None,
                )
            if groups:
                prior = mel_groups.vowel(plain, groups, spans, prior)
            if contact is not None:
                prior = contact.spectrum(spans, prior)
            if onsets:
                prior = mel_entry.adjust(spans, onsets, prior)
            pause = None
            if self.settings.get("breaths", False):
                if (
                    clusters is not None
                    and clusters.source == mel_emphasis.SOURCE
                    and not self.settings.get("marked")
                    and not self.settings.get("entering")
                    and not self.settings.get("explicit")
                    and not following
                    and links is None
                    and cue is None
                    and number is None
                ):
                    pause = mel_air.pickup(dialogue, plain, spans, style, cond, prior)
                elif dialogue.source != mel_emphasis.SOURCE:
                    pause = dialogue.pause(plain, spans, style)
            if reactions is not None and cue is not None:
                intro = reactions.plan(
                    cue,
                    plain,
                    spans,
                    dialogue.estimate(cond),
                    prior,
                    self.settings["rate"],
                    inhale=spoken_cue,
                    bridge=self.settings.get("bridge", False),
                )
                if intro is not None:
                    return n, cond, prior, pause, intro
            if pause is not None and not isinstance(pause, mel_air.Gap):
                return n, cond, prior, pause
            boundaries = self.settings.get("pacing")
            request = self.settings.get("request_joins")
            if (
                request is not None
                and connected
                and tint is not None
                and clusters is not None
                and clusters.source == mel_emphasis.SOURCE
                and not self.settings.get("explicit")
                and not self.settings.get("marked")
                and not self.settings.get("entering")
                and not following
                and links is None
                and cue is None
                and number is None
                and pause is None
                and boundaries is None
                and not self.settings.get("final_clock")
                and not self.settings.get("cadence")
            ):
                cuts = mel_request.choose(
                    plain, spans, prior, request, self.settings["rate"], 4
                )
                rows = mel_request.output(n, cuts)
                if rows is not None:
                    # Denoise the unmodified sentence. Only the vocoder timeline
                    # skips the interior of a deep, bounded silent region.
                    return n, cond, prior, None, None, rows
            if (
                boundaries is not None
                and clusters is not None
                and clusters.source == mel_emphasis.SOURCE
                and links is None
                and cue is None
                and not self.settings.get("marked")
            ):
                rows = mel_pacing.quiet_rows(
                    plain,
                    spans,
                    prior,
                    self.settings["rate"],
                    boundaries,
                    joins=self.settings.get("joins", False),
                )
                if rows is not None:
                    # A shorter vocoder timeline invalidates the gap measured
                    # in source frames. Keep exactly the ordinary speech clock.
                    return n, cond, prior, None, None, rows
            if pause is not None:
                return n, cond, prior, pause
            if (
                self.settings.get("turn_pauses") is True
                and clusters is not None
                and mel_turn.eligible(self.settings)
            ):
                selected = tuple(mel_turn.regions(plain, following=following))
                self._rests = mel_turn.plan(
                    plain, spans, selected, self.settings["rate"], prior
                )
        return n, cond, prior

    def _emit(self, n, cond, prior, rng, stop, pause=None, intro=None, rows=None):
        cfg = self.settings
        local_air = isinstance(pause, mel_air.Gap)
        # Draw once for the complete sentence. A partial draw could change both
        # this sentence and the next one for the same random seed.
        alignment = getattr(self, "_noise_order", None)
        self._noise_order = None
        if alignment is None or len(alignment[1]) != 2 * prior.shape[1]:
            noise = rng.standard_normal(prior.shape, dtype=np.float32)
        else:
            count, order = alignment
            noise = rng.standard_normal((1, count, 200), dtype=np.float32)
            noise = noise.reshape(-1, 100)[order].reshape(prior.shape)
        spec = noise * np.float32(cfg["temperature"])
        ts = np.linspace(0, 1, cfg["steps"] + 1, dtype=np.float32) ** np.float32(
            cfg["schedule"]
        )
        solve = _Prefix(self.flow, cond, spec, ts, self.radius, self.lookahead)
        start, size = 0, self.first
        batch = self.batch
        right = 0
        # Keep the original flow coordinates and noise exactly as supplied by
        # the full sentence. Only Vocos sees the replacement prefix. A long
        # prefix can be streamed before the first flow solve is needed.
        source_n = n
        skip, shift = (intro.cut, intro.shift) if intro is not None else (0, 0)
        n = n + shift if rows is None else len(rows)
        mel = np.empty((n, 100), np.float32)
        if intro is not None:
            mel[: len(intro.mel)] = intro.mel
        filled = 0
        while start < n - 1:
            if stop():
                return
            end = min(n - 1, start + size)
            if right != n:
                left = max(0, start - 1 - RADIUS)
                right = min(n, end + 2 + RADIUS)
                # With a full block queued, absorb one short final Vocos
                # rerun and keep yielding exactly the same PCM block sizes.
                if start > self.first and n - right <= batch:
                    right = n
                # Pay for a second flow boundary only on long sentences. Once
                # the second PCM block is available, finish the entire tail.
                goal = right
                tail = 3 * batch if self.first >= 32 or cfg["steps"] <= 4 else batch
                if batch <= 64:
                    tail = batch
                if start and ((start > self.first and batch > 64) or n - right <= tail):
                    goal = n
                # The solver's halo and deterministic noise live in the
                # source clock even when the vocoder skips silent frames.
                target = goal - shift if rows is None else int(rows[goal - 1]) + 1
                if target > max(filled, skip):
                    pairs = (target + 1) // 2
                    if not solve.advance(pairs, stop):
                        return
                    sl = slice(filled // 2, pairs)
                    value = spec[:, sl]
                    if self.residual:
                        value = prior[:, sl] + 0.5 * value
                    last = min(source_n, 2 * pairs)
                    y = value.reshape(-1, 100)[: last - filled] * 2 - 2
                    if not np.isfinite(y).all():
                        raise ValueError("invalid mel prediction")
                    if rows is not None:
                        begin, finish = np.searchsorted(rows, (filled, last))
                        indices = rows[begin:finish] - filled
                        mel[begin:finish] = np.clip(y[indices], -11.625, 5.375)
                    else:
                        first = max(filled, skip)
                        dest = mel[first + shift : last + shift]
                        dest[:] = np.clip(y[first - filled :], -11.625, 5.375)
                        if pause is not None and not local_air:
                            mix_pause(dest, first, pause)
                        if intro is not None:
                            intro.soften(dest, first)
                    filled = last
                if stop():
                    return
                pcm = self.voc.render(mel[left:right])
                if stop():
                    return
            if local_air and start < pause[0] + len(pause[1]) and end > pause[0]:
                pcm = mel_air.render(
                    self.voc, mel[left:right], pcm, left, start, end, pause
                )
                if stop():
                    return
            yield pcm[(start - left) * HOP : (end - left) * HOP] * np.float32(
                cfg["gain"]
            )
            if start >= self.first:
                batch = cfg.get("tail_batch", self.batch)
            start, size = end, batch

    def stream(self, text, style="neutral", seed=None, cancel=None):
        stop = cancel or (lambda: False)
        if stop():
            return
        cfg = self.settings
        if (
            isinstance(cfg["steps"], (bool, np.bool_))
            or operator.index(cfg["steps"]) < 0
        ):
            raise ValueError("expected a nonnegative number of speech steps")
        controls = np.asarray(
            [cfg[k] for k in ("rate", "schedule", "temperature", "gain")], np.float32
        )
        if not np.isfinite(controls).all() or min(controls[:2]) <= 0 or controls[2] < 0:
            raise ValueError("invalid speech settings")
        if self.net is not None or cfg["steps"] == 0:
            yield from super().stream(text, style, seed, cancel)
            return
        rng = np.random.default_rng(seed)
        for s in segment(self.front.stress(text)):
            if stop():
                return
            values = self._condition(s, style, stop)
            if values is None or stop():
                return
            yield from self._emit(*values[:3], rng, stop, *values[3:])
