"""Active voice for the desktop. All ordinary replies are generated from text."""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from pathlib import Path

import numpy as np

from . import mel_emphasis, mel_links, mel_numbers, mel_packet, mel_turn
from .articulation import ArticulatedFront, split_intro
from .mel import SPEECH, segment
from .mel_boundaries import WINDOW, Boundaries
from .mel_clusters import Clusters
from .mel_dialogue import Dialogue
from .mel_diction import Diction
from .mel_expression import Expression, blend
from .mel_gestures import Gestures
from .mel_pacing import frame_count
from .mel_profile import VoiceProfile
from .mel_reactions import Reactions, select
from .mel_release import Release
from .mel_stream import StreamingSynth
from .mel_tint import Resonance, profile_path
from .ru_front import RussianFront

INTENTS = {
    "с досадой": "annoyed",
    "с лёгкой обидой": "sad",
    "озорно": "playful",
    "с улыбкой": "playful",
    "с азартом": "playful",
    "с любопытством": "curious",
    "с интересом": "curious",
    "ликуя": "joy",
    "внимательно": "focused",
    "сосредоточенно": "focused",
    "бережно": "calm",
    "настороженно": "serious",
    "сдержанно": "serious",
}


def number(value, default, lo, hi):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return max(lo, min(hi, value))


def interpretation(style, tone, expression, mode="auto"):
    expr = expression if isinstance(expression, dict) else {}
    kind = INTENTS.get(expr.get("intent"))
    target = expr.get("delivery", style)
    if mode in mel_emphasis.MODES:
        kind = mel_emphasis.MODES[mode]
    elif mode in SPEECH:
        kind = mode
    elif kind is None or target in ("playful", "calm"):
        kind = {"bright": "joy"}.get(target, target)
    if kind not in SPEECH:
        kind = "neutral"
    emotion = number(expr.get("tone"), 0.0, -1.0, 1.0) if mode == "auto" else 0.0
    emphasis = number(expr.get("strength"), 0.3, 0.0, 1.0) if mode == "auto" else 0.8
    tint = number(tone, 0.0, -1.0, 1.0)
    ctrl = np.asarray(SPEECH[kind], np.float32) * (0.69 + 0.46 * emphasis)
    ctrl += np.array(
        [
            0.17 * emotion + 1.15 * tint,
            0.13 * emotion + 0.12 * tint,
            0.10 * emotion + 0.08 * tint,
            0.0,
        ],
        np.float32,
    )
    return kind, np.clip(ctrl, -1.65, 1.65)


def acoustic_blocks(fast_cpu, startup=0.0, slow_graph=False):
    """Prefer short initial latency only if there is enough time for hop two."""
    if not fast_cpu or startup >= 0.165:
        return 64, 64
    if slow_graph or startup >= 0.095:
        return 40, 56
    return 24, 64


def vector_cpu():
    try:
        from numpy._core._multiarray_umath import __cpu_features__

        return bool(__cpu_features__.get("AVX2", False))
    except (AttributeError, ImportError):
        return False


def soften_peaks(x):
    """In-place, memoryless overload protection with unity slope at the knee."""
    peak = np.abs(x) > 0.80
    if peak.any():
        s = x[peak]
        level = 0.80 + 0.17 * np.tanh((np.abs(s) - 0.80) / 0.17)
        x[peak] = np.copysign(level, s)


class DesktopVoice:
    sample_rate = 24000

    def __init__(
        self,
        base: Path,
        threads=2,
        *,
        articulation=True,
        calibrated=True,
        dialogue=True,
        breaths=False,
        reactions=True,
        connected=True,
        expressive=True,
        fluent=True,
        diction=True,
        word_release=True,
        clusters=True,
        questions=True,
        boundaries=True,
        links=True,
        numbers=True,
        pacing=False,
        final_clock=False,
        cadence=False,
        groups="expressive",
        bridge=False,
        entry="expressive",
        tint=True,
        contacts=True,
        lift=True,
        request_joins=True,
        turn_pauses=False,
    ):
        front = ArticulatedFront if articulation else RussianFront
        self.front = front(base / "accent.bin")
        self.synth = StreamingSynth(
            base / "mel",
            threads=threads,
            front=self.front,
            steps=4,
            temperature=0.72,
            rate=1.09,
        )
        self.synth.settings["articulation"] = articulation
        self.fast_cpu = vector_cpu()
        self.slow_graph = self.synth.radius > 31
        self.startup = 0.0
        self.identity = self.synth.flow.get_modelmeta().custom_metadata_map[
            "source_sha256"
        ]
        self.profile = (
            VoiceProfile.load(base / "voice_profile.npz", self.identity)
            if articulation and calibrated
            else None
        )
        self.dialogue = (
            Dialogue.load(base / "voice_dialogue.npz", self.identity)
            if self.profile and dialogue
            else None
        )
        self.breaths = bool(breaths)
        self.connected = bool(connected)
        self.links = bool(links)
        if pacing not in (False, True, "joins", "phrase"):
            raise ValueError("expected pacing=False, True, 'joins' or 'phrase'")
        self.pacing = pacing
        if cadence not in (
            False,
            "attack",
            "contour",
            "speech",
            "restrained",
            "edges",
            "accent",
        ):
            raise ValueError("invalid cadence control")
        self.cadence = cadence
        if groups not in (False, True, "aligned", "clear", "expressive"):
            raise ValueError("invalid group control")
        self.groups = groups
        self.contacts = bool(contacts)
        self.lift = bool(lift)
        self.request_joins = bool(request_joins)
        if turn_pauses not in (False, True, "prior"):
            raise ValueError("invalid turn pause control")
        self.turn_pauses = turn_pauses
        if bridge not in (False, True, "local"):
            raise ValueError("invalid reaction bridge")
        self.bridge = bridge if bridge == "local" else bool(bridge)
        if entry not in (
            False,
            True,
            "prior",
            "narrow",
            "expressive",
        ):
            raise ValueError("invalid entry control")
        self.entry = entry
        if final_clock not in (False, True, "compressed"):
            raise ValueError("expected final_clock=False, True or 'compressed'")
        self.final_clock = final_clock
        self.numbers = bool(numbers)
        self.questions = bool(questions)
        self.fluent = bool(fluent)
        self.diction = (
            Diction.load(base / "voice_diction.npz", self.identity)
            if diction and self.dialogue
            else None
        )
        self.word_release = (
            Release.load(base / "voice_release.npz", self.identity)
            if self.diction and word_release
            else None
        )
        self.clusters = (
            Clusters.load(base / "voice_clusters.npz", self.identity)
            if self.word_release and clusters
            else None
        )
        self.boundaries = (
            Boundaries.load(base / "voice_boundaries.npz", self.identity)
            if boundaries and self.clusters and self.identity == mel_emphasis.SOURCE
            else None
        )
        self.tint = (
            Resonance.load(profile_path(base), self.identity)
            if tint and self.clusters and self.identity == mel_emphasis.SOURCE
            else None
        )
        self.expression = (
            Expression.load(base / "voice_expression.npz", self.identity)
            if self.dialogue and expressive
            else None
        )
        self.reactions = (
            Reactions.load(base / "voice_reactions.npz", self.identity)
            if self.dialogue and reactions
            else None
        )
        self.gestures = (
            Gestures.load(base / "voice_gestures.npz", self.identity)
            if reactions
            else None
        )

    def gesture(
        self,
        name,
        style="neutral",
        rate=1.0,
        cancel=None,
        *,
        expression=None,
        tone=0.0,
        mode="auto",
        variant=0,
    ):
        """Standalone command only. Never parse vocal commands out of speech."""
        stop = cancel or (lambda: False)
        if stop():
            return
        if self.gestures is None:
            raise ValueError("no matching gesture profile")
        _, controls = interpretation(style, tone, expression, mode)
        frames = self.gestures.render(
            name, controls, number(rate, 1.0, 0.82, 1.20), variant
        )
        if stop():
            return
        count = (len(frames) - 1) * 256
        offset = 0
        first = 32 if self.fast_cpu else 56
        for chunk in self.synth.voc.stream(frames, cancel=stop, first=first, batch=72):
            if stop():
                return
            if not np.isfinite(chunk).all():
                raise ValueError("bad vocal gesture")
            # The outer edges only. An envelope over absolute sample indices
            # makes this independent of the delivery block size.
            indices = offset + np.arange(len(chunk))
            fade = np.minimum(indices / 160.0, (count - 1 - indices) / 440.0)
            chunk *= np.minimum(fade, 1.0).astype("f")
            offset += len(chunk)
            soften_peaks(chunk)
            yield np.rint(chunk * 32767).astype("<i2")

    def stream(
        self,
        text,
        style="neutral",
        rate=1.0,
        cancel=None,
        *,
        expression=None,
        tone=0.0,
        mode="auto",
        seed=None,
        prior_mark=None,
        previous=None,
        continues=False,
    ):
        """Stream a complete turn or a verified fragment without lookahead.

        The audio worker owns the previous punctuation for the current turn.
        No marker, text, latent trajectory or PCM is cached between calls here.
        """
        stop = cancel or (lambda: False)
        if stop():
            return
        kind, ctrl = interpretation(style, tone, expression, mode)
        profile = self.profile
        acting_code = None
        marked = (
            mel_emphasis.automatic_mode(mode, expression)
            if profile
            and self.dialogue
            and self.expression
            and self.identity == mel_emphasis.SOURCE
            else None
        )
        if marked:
            # Explicit and affect-driven performances share the same range.
            kind, ctrl = interpretation(style, tone, expression, marked)
        automatic = (
            self.expression
            if profile
            and self.dialogue
            and not marked
            and mode == "auto"
            and isinstance(expression, dict)
            and isinstance(expression.get("intent"), str)
            and expression.get("nuance", True) is True
            else None
        )
        if profile:
            self.synth.settings.update(temperature=0.58, schedule=0.82)
            ctrl = profile.controls(kind, ctrl)
            if marked:
                ctrl, acting_code = mel_emphasis.controls(kind, ctrl)
            elif automatic:
                ctrl, acting_code = blend(
                    profile, kind, ctrl, expression, tone, interpretation
                )
            if self.dialogue:
                ctrl[1] *= 0.78
        breaths = (
            expression.get("breath", self.breaths)
            if isinstance(expression, dict)
            else self.breaths
        )
        tint = self.tint
        if isinstance(expression, dict) and expression.get("tint") is False:
            tint = None
        self.synth.settings.update(
            profile=profile,
            dialogue=self.dialogue if profile else None,
            breaths=breaths is True,
            connected=self.connected,
            fluent=self.fluent,
            diction=self.diction,
            word_release=self.word_release,
            clusters=self.clusters,
            pacing=self.boundaries if self.pacing else None,
            joins="phrase" if self.pacing == "phrase" else self.pacing == "joins",
            cadence=self.cadence,
            # An opt-in breath blocks the experimental cadence path. Its
            # independent tone control still follows the listener's setting.
            tint=tint if not self.cadence or breaths is True else None,
            groups=self.groups,
            contacts=self.contacts,
            lift=self.lift,
            turn_pauses=self.turn_pauses,
            request_joins=(
                self.boundaries
                if self.request_joins and self.identity == mel_emphasis.SOURCE
                else None
            ),
            bridge=self.bridge,
            entry=self.entry,
            final_clock=self.final_clock,
            questions=(
                self.questions
                and not marked
                and self.clusters is not None
                and self.expression is not None
                and self.identity == mel_emphasis.SOURCE
                and (
                    mode != "auto"
                    or not isinstance(expression, dict)
                    or expression.get("nuance", True) is True
                )
            ),
            marked=marked,
            automatic=automatic,
            numbers=self.numbers,
            acting_code=acting_code,
            explicit="+" in text or "\u0301" in text,
            controls=ctrl,
            gain=profile.level if profile else 1.0,
            rate=1.09 / number(rate, 1.0, 0.82, 1.20),
            phrasing=0.65,
            acting_gain=0.60 if kind == "playful" else 1.0,
        )
        value = self.front.stress(text)
        # normalize() turns each independently submitted clause into a full
        # stop. Restore a genuine connective only inside an unfinished turn.
        # Keep the usual text-derived seed to compare contours on equal noise.
        packet = (
            self.links
            and self.connected
            and self.boundaries is not None
            and not marked
            and not self.synth.settings["explicit"]
        )
        incoming = packet and prior_mark in mel_packet.BREAKS
        outgoing = packet and continues and text.rstrip()[-1:] in mel_packet.BREAKS
        if incoming and not outgoing and self.numbers and len(value) <= WINDOW:
            # Keep the dedicated clock and pitch of a terminal cardinal.
            incoming = (
                mel_numbers.prepare(value)[1] is None
                and mel_numbers.vowels(value) is None
            )
        enabled = (
            expression.get("reactions", True) if isinstance(expression, dict) else True
        )
        # A suppressed vocal gesture must not change the voice of the words
        # that follow. Preserve the same spectral path for both openings.
        opening = select(text, kind)
        if opening is not None:
            self.synth.settings["tint"] = None
        cue = (
            opening
            if self.profile
            and self.dialogue
            and self.reactions
            and enabled is True
            and not incoming
            else None
        )
        self.synth.settings["reactions"] = self.reactions
        parts = split_intro(value) if self.synth.settings["articulation"] else (value,)
        rng = np.random.default_rng(seed) if seed is not None else None
        for index, part in enumerate(parts):
            if stop():
                return
            # Each isolated turn sounds like its standalone version. An
            # explicit seed always advances one RNG through the entire call.
            turn = rng
            if turn is None:
                key = hashlib.blake2b((kind + "/" + part).encode(), digest_size=8)
                turn = np.random.default_rng(int.from_bytes(key.digest(), "big"))
            yield from self._speak(
                part,
                kind,
                turn,
                stop,
                cue,
                left=incoming and index == 0,
                right=outgoing and index + 1 == len(parts),
                previous=previous if incoming and index == 0 else None,
            )
            cue = None

    def _speak(
        self,
        value,
        kind,
        rng,
        stop,
        cue=None,
        *,
        left=False,
        right=False,
        previous=None,
    ):
        profile = self.boundaries if self.clusters and self.connected else None
        split = profile.segment if profile is not None else segment
        links = (
            profile
            if self.links
            and (len(value) > WINDOW or left or right)
            and not self.synth.settings.get("explicit")
            and not self.synth.settings.get("marked")
            else None
        )
        if right and value.endswith("."):
            value = value[:-1] + ","
        if links is not None and WINDOW < len(value) <= 2048:
            value = mel_links.restore(value, links)
        incoming = left
        sentences = itertools.chain(split(value), (None,))
        for index, (sentence, successor) in enumerate(itertools.pairwise(sentences)):
            if stop():
                return
            begin = time.perf_counter()
            following = successor is not None or right
            outgoing = following and sentence.endswith(",")
            packet = (
                links is not None
                and len(value) <= WINDOW
                and (incoming or outgoing)
                and index == 0
                and successor is None
            )
            self.synth.settings.update(
                entering=index > 0 or left,
                following=following,
                cue=cue if index == 0 else None,
                links=links if incoming or outgoing or len(sentence) > WINDOW else None,
                link_incoming=incoming,
                link_outgoing=outgoing,
                packet=packet,
            )
            incoming = outgoing
            self.synth.first, self.synth.batch = acoustic_blocks(
                self.fast_cpu, self.startup, self.slow_graph
            )
            # Keep the second block small enough to avoid starting a long
            # solve with only 256 ms of buffered speech.
            self.synth.settings["tail_batch"] = (
                (112 if self.synth.first == 24 else 96)
                if self.profile
                else self.synth.batch
            )
            if packet and previous is not None:
                self.synth.settings["previous"] = previous
                try:
                    args = self.synth._condition(sentence, kind, stop)
                finally:
                    self.synth.settings.pop("previous", None)
            else:
                args = self.synth._condition(sentence, kind, stop)
            if args is None or stop():
                return
            n = frame_count(args)
            # Claim the pending boundary positions locally before yielding.
            # Neither cancellation nor another request can reuse this plan.
            rests, self.synth._rests = self.synth._rests, ()
            offset = 0
            for frame in self.synth._emit(*args[:3], rng, stop, *args[3:]):
                if stop():
                    return
                if not np.isfinite(frame).all():
                    raise ValueError("bad vocal output")
                # Taper only the outer edges. No per-block volume normalization.
                samples = frame * 1.58
                if not offset:
                    elapsed = time.perf_counter() - begin
                    # Increase the buffer immediately on loaded hosts and shrink
                    # it more slowly. This does not alter the synthesized samples.
                    self.startup = max(0.82 * self.startup, elapsed)
                    length = min(80, len(samples))
                    samples[:length] *= np.linspace(0.0, 1.0, length, dtype=np.float32)
                offset += len(samples)
                if offset >= (n - 1) * 256:
                    length = min(96, len(samples))
                    samples[-length:] *= np.linspace(1.0, 0.0, length, dtype=np.float32)
                if self.profile and self.dialogue:
                    soften_peaks(samples)
                pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
                if self.turn_pauses is True:
                    pcm = mel_turn.extend(pcm, offset - len(pcm), rests)
                yield pcm
