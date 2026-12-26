"""Offline Russian VITS forced alignment for 24 kHz teacher audio.

Inputs are already stressed by Pronouncer.stress. Each output matches the
original string, including its spaces, punctuation and silent '+' markers.
Only NumPy, PyTorch, transformers 4.57.5 and the local frozen VITS are needed.
Nothing is downloaded or written. This module is for training, not playback.
"""

from __future__ import annotations

import operator
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .pronounce import ALPHABET, SYMBOLS

_TRANSLATE = str.maketrans({"-": " ", "—": ",", "…": ".", ";": ",", "\t": " "})
_HOP = 256
_NFFT = 1024


def _tokens(phrase):
    """Preserve one-to-one symbol indices. Never re-run stress on '+'."""
    if not isinstance(phrase, str):
        raise TypeError("expected a stressed Russian string")
    text = phrase.lower().translate(_TRANSLATE)
    if not any(c in ALPHABET for c in text):
        raise ValueError("empty or non-Russian phrase")
    if len(text) != len(phrase) or any(c not in SYMBOLS for c in text):
        raise ValueError("use Pronouncer.stress before alignment")
    ids = np.zeros(len(text) * 2 + 1, dtype=np.int64)
    ids[1::2] = [SYMBOLS[c] for c in text]
    return text, ids


def _kernel():
    """2:3 polyphase sinc resampler. Two outputs per three input samples."""
    # Same 61-tap low-pass as resample_poly(2, 3). Evaluated at the two
    # required phases, with group delay removed. No SciPy or torchaudio.
    h = np.sinc(np.arange(-30, 31) / 3) * np.kaiser(61, 5)
    h *= 2 / h.sum()
    idx = 30 + 3 * np.arange(2)[:, None] - 2 * np.arange(-15, 17)
    taps = np.where((idx >= 0) & (idx < len(h)), h[idx.clip(0, 60)], 0.0)
    return torch.from_numpy(taps[:, None].astype(np.float32))


def _spectrum(wave, lengths, kernel, window):
    """Batched 24->16 kHz and VITS STFT with per-utterance reflection."""
    resampled = F.conv1d(F.pad(wave[:, None], (15, 16)), kernel, stride=3)
    resampled = resampled.transpose(1, 2).reshape(len(wave), -1)
    pad = (_NFFT - _HOP) // 2
    real = (2 * lengths + 2) // 3
    counts = (real // _HOP).clip(min=1)
    idx = torch.arange(-pad, int(counts.max()) * _HOP + pad, device=wave.device)
    edge = torch.as_tensor(real - 1, device=wave.device)[:, None]
    # Mirror at the true end, even if the following sample in the batch is
    # longer. This also defines the transform on very short clips.
    idx = edge - ((idx % (2 * edge).clamp_min(1)) - edge).abs()
    x = resampled.gather(1, idx)
    spec = (
        torch.stft(
            x,
            _NFFT,
            _HOP,
            window=window,
            center=False,
            return_complex=True,
        )
        .abs()
        .clamp_min_(1e-5)
    )
    return spec, counts


def _mas(cost, lengths, tokens):
    """Minimum-cost monotone paths. Time-major (frames, batch, symbols)."""
    n, b, t = cost.shape
    if np.any(lengths < tokens) or np.any(tokens < 1):
        raise ValueError("unreachable monotone path")
    step = np.zeros_like(cost, dtype=bool)
    prev = np.full((b, t + 1), np.inf, dtype=np.float64)
    prev[:, 1] = cost[0, :, 0]
    for i in range(1, n):
        np.less(prev[:, :-1], prev[:, 1:], out=step[i])
        np.minimum(prev[:, :-1], prev[:, 1:], out=prev[:, 1:])
        prev[:, 1:] += cost[i]
    pos = np.asarray(tokens, dtype=np.int64) - 1
    path = np.empty((n, b), np.int32)
    batch = np.arange(b)
    for i in range(n - 1, -1, -1):
        path[i] = pos
        pos -= (i < lengths) & step[i, batch, pos]
    return path


def _redistribute(values, silence, counts, level):
    """Return voiced portions of punctuation runs to nearby spoken symbols."""
    # Spaces are represented by the same VITS ID as blanks. Some of their
    # assigned time carries a neighbour's vowel, especially in fast speech.
    # Redistribute just the high-energy part, leaving real pauses in place.
    edges = np.flatnonzero(np.diff(np.r_[False, silence, False]))
    bounds = np.cumsum(counts, dtype=np.int64)
    voiced = np.clip((level + 32) / 18, 0, 1)
    for i, end in edges.reshape(-1, 2):
        a = int(bounds[2 * i - 1]) if i else 0
        b = int(bounds[2 * end])
        if a >= b:
            continue
        fraction = voiced[a:b].astype(np.float64)
        total = fraction.sum()
        if total == 0:
            continue
        values[i:end] *= 1 - total / (b - a)
        # Smoothly favour the nearest neighbour for each voiced frame.
        right = (fraction @ (np.arange(b - a) + 0.5)) / (b - a)
        if i:
            values[i - 1] += total - right if end < len(values) else total
        if end < len(values):
            values[end] += right if i else total


def _durations(text, counts, frames, level=None):
    """Split blanks at their midpoints and round constrained boundaries."""
    letters = np.fromiter((c in ALPHABET for c in text), dtype=bool)
    if frames < int(letters.sum()):
        raise ValueError("too few mel frames for the Russian letters")
    # The outer blanks belong to the first and last characters. The blanks
    # between symbols are shared, except at an explicit silence boundary.
    values = counts[1::2].astype(np.float64)
    values[0] += counts[0]
    values[-1] += counts[-1]
    blanks = counts[2:-1:2]
    silence = np.array([c not in ALPHABET + "+" for c in text])
    share = 0.5 + 0.5 * (silence[:-1].astype(float) - silence[1:])
    values[:-1] += blanks * share
    values[1:] += blanks * (1.0 - share)
    if level is not None and len(level) == counts.sum():
        _redistribute(values, silence, counts, level)
    for i in reversed(range(len(text))):
        if text[i] == "+":
            values[i + 1 if i + 1 < len(text) else i - 1] += values[i]
            values[i] = 0
    prefix = np.cumsum(letters)
    target = np.rint(values.cumsum() * (frames / values.sum())).astype(np.int64)
    # The extras beyond mandatory letter durations must be non-decreasing.
    extras = np.maximum.accumulate(np.clip(target - prefix, 0, frames - prefix[-1]))
    result = np.diff(prefix + extras, prepend=0)
    if result.max() > np.iinfo(np.int16).max:
        raise ValueError("symbol duration overflows int16")
    return result.astype(np.int16)


def _pause_prior(cost, level, text):
    """Prefer punctuation near sustained silence, not single stop consonants."""
    silence = np.array([c not in ALPHABET + "+" for c in text])
    if not np.any(silence):
        return
    pause = np.zeros(cost.shape[1], bool)
    pause[1::2] = silence
    pause[2::2] |= silence
    pause[:-1:2] |= silence
    pause[0] = pause[-1] = True
    # At least 128 ms below -33.5 dB relative to the recording's peak.
    edges = np.flatnonzero(np.diff(np.r_[False, level < -33.5, False]))
    for a, b in edges.reshape(-1, 2):
        if b - a >= 8:
            cost[a:b, ~pause] += 18.0
    cost[:, pause] += 8.0 * np.clip((level[:, None] + 32) / 18, 0, 1)


def _quality(cost, path, reverse):
    """Relative fit, downweighted if the opposite reading order fits as well."""
    steps = np.arange(len(path))
    chosen = cost[steps, path]
    baseline = cost[steps, cost.shape[1] - 1 - reverse]
    typical = cost.mean(axis=1)
    scale = max(1e-6, float((typical - cost.min(axis=1)).mean()))
    fit = float(np.clip((typical - chosen).mean() / scale, 0, 1))
    margin = float((baseline - chosen).mean())
    return fit * float(np.clip(0.75 + 0.05 * margin, 0.5, 1.0))


def _paths(cost, lengths, tokens, texts, levels):
    """Run ordinary VITS MAS, with a reduced lattice on very short clips."""
    # Blank tokens are helpful for timing but should not make a short clip
    # unalignable. Remove them first, then allow punctuation and stress to
    # occupy no acoustic frames. Never skip letters when a path is feasible.
    active = []
    tokens = tokens.copy()
    guided = cost.copy()
    for i, (n, t, text) in enumerate(zip(lengths, tokens, texts, strict=True)):
        if n >= t:
            active.append(None)
            _pause_prior(guided[:n, i, :t], levels[i, :n], text)
            continue
        idx = np.arange(1, t, 2)
        if len(idx) > n:
            idx = idx[[c in ALPHABET for c in text]]
        active.append(idx)
        if len(idx) <= n:
            guided[:n, i, : len(idx)] = cost[:n, i][:, idx]
            tokens[i] = len(idx)
        else:
            tokens[i] = 1
    path = _mas(guided, lengths, tokens)
    # Reverse only the valid columns of each utterance. This inexpensive
    # control reuses both encoders and does not include the pause penalty in
    # the acoustic fit. No second forward through VITS is needed.
    for i, (n, t) in enumerate(zip(lengths, tokens, strict=True)):
        row = guided[:n, i, :t]
        row[:] = row[:, ::-1]
    reverse = _mas(guided, lengths, tokens)
    for i, (n, t, text) in enumerate(zip(lengths, tokens, texts, strict=True)):
        idx = active[i]
        if idx is not None and len(idx) > n:
            counts = np.zeros(2 * len(text) + 1, dtype=np.int32)
            counts[idx] = 1
            yield counts, 0.0
            continue
        local = cost[:n, i, :t] if idx is None else cost[:n, i][:, idx]
        chosen = path[:n, i]
        score = _quality(local, chosen, reverse[:n, i])
        if idx is not None:
            chosen = idx[chosen]
            score *= min(1.0, n / (2 * len(text) + 1))
        counts = np.bincount(chosen, minlength=2 * len(text) + 1)
        yield counts, score


def _as_wave(wave):
    if isinstance(wave, np.ndarray) and not wave.flags.c_contiguous:
        wave = np.ascontiguousarray(wave)
    x = torch.as_tensor(wave).detach()
    if x.ndim == 2 and 1 in x.shape:
        x = x.reshape(-1)
    if x.ndim != 1 or not len(x) or not x.is_floating_point():
        raise ValueError("expected nonempty mono floating-point audio at 24000 Hz")
    return x.float()


class Aligner:
    """Frozen local model. scores contains relative acoustic fit in [0, 1].

    Higher scores indicate a better match to the supplied text. Scores are
    intended for ranking material within the same corpus, not probabilities.
    Group records by duration before calling to reduce padding.
    """

    def __init__(self, path=Path("data/raw/tts"), device="cuda"):
        from transformers import VitsModel

        path = Path(path)
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError("expected a local Russian VITS checkpoint")
        self.device = torch.device(device)
        self.scores = []
        model = (
            VitsModel.from_pretrained(
                str(path), local_files_only=True, use_safetensors=True
            )
            .eval()
            .requires_grad_(False)
        )
        config = model.config
        if (
            config.sampling_rate,
            config.hop_length,
            config.spectrogram_bins,
            config.vocab_size,
        ) != (16000, _HOP, 513, 43):
            raise ValueError("wrong Russian VITS checkpoint")
        self.text = model.text_encoder
        self.posterior = model.posterior_encoder
        self.flow = model.flow
        self.speaker = model.embed_speaker.weight[:1, :, None].to(self.device)
        for part in (self.text, self.posterior, self.flow):
            for layer in part.modules():
                if torch.nn.utils.parametrize.is_parametrized(layer, "weight"):
                    torch.nn.utils.parametrize.remove_parametrizations(layer, "weight")
            part.to(self.device)
        self.kernel = _kernel().to(self.device)
        self.window = torch.hann_window(_NFFT, device=self.device)

    def _cost(self, ids, tokens, spec, lengths):
        tokens = torch.as_tensor(tokens, device=self.device)
        lengths = torch.as_tensor(lengths, device=self.device)
        valid = torch.arange(ids.size(1), device=self.device) < tokens[:, None]
        y = self.text(ids, valid[..., None].float(), attention_mask=valid.long())
        mask = torch.arange(spec.size(-1), device=self.device) < lengths[:, None]
        mask = mask[:, None].float()
        # Evaluate posterior means only. Avoid sampling an unused random
        # latent from the original posterior_encoder forward method.
        p = self.posterior
        x = p.conv_pre(spec) * mask
        x = p.wavenet(x, mask, self.speaker)
        mean = p.conv_proj(x)[:, : p.out_channels] * mask
        z = self.flow(mean, mask, self.speaker).transpose(1, 2)
        mu, logs = y.prior_means, y.prior_log_variances
        precision = torch.exp(-2 * logs)
        cost = (
            0.5 * z.square() @ precision.transpose(1, 2)
            - z @ (mu * precision).transpose(1, 2)
            + (0.5 * mu.square() * precision + logs).sum(-1)[:, None]
        )
        return cost.transpose(0, 1).contiguous().cpu().numpy()

    @torch.inference_mode()
    def align_batch(self, phrases, waves, frames):
        """Return one int16 vector per phrase with the exact requested sum."""
        self.scores = []
        items = list(zip(phrases, waves, frames, strict=True))
        if not items:
            return []
        texts, ids, pcm, sizes = [], [], [], []
        for phrase, wave, total in items:
            text, encoded = _tokens(phrase)
            total = operator.index(total)
            if total < sum(c in ALPHABET for c in text):
                raise ValueError("too few mel frames for the Russian letters")
            texts.append(text)
            ids.append(torch.from_numpy(encoded))
            pcm.append(_as_wave(wave))
            sizes.append(total)
        if len({x.device for x in pcm}) > 1:
            pcm = [x.to(self.device) for x in pcm]
        tokens = np.array([len(x) for x in ids])
        lengths = np.array([len(x) for x in pcm])
        pad = torch.nn.utils.rnn.pad_sequence
        x = pad(pcm, batch_first=True).to(self.device)
        inputs = pad(ids, batch_first=True).to(self.device)
        with torch.autocast(self.device.type, enabled=False):
            spec, counts = _spectrum(x, lengths, self.kernel, self.window)
            levels = 10 * torch.log10(spec.square().mean(dim=1) + 1e-12)
            cost = self._cost(inputs, tokens, spec, counts)
        peak = x.abs().amax(dim=1).cpu().numpy()
        levels = levels.cpu().numpy()
        if not (
            np.isfinite(cost).all()
            and np.isfinite(peak).all()
            and np.isfinite(levels).all()
        ):
            raise ValueError("non-finite waveform or VITS alignment")
        for i, n in enumerate(counts):
            levels[i] -= levels[i, :n].max()
        out, scores = [], []
        paths = _paths(cost, counts, tokens, texts, levels)
        for i, (parts, quality) in enumerate(paths):
            out.append(_durations(texts[i], parts, sizes[i], levels[i, : counts[i]]))
            scores.append(float(quality) if peak[i] >= 1e-4 else 0.0)
        self.scores = scores
        return out
