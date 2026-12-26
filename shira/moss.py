"""Low-bitrate acoustic token inference using the OpenMOSS Nano ONNX export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .speech import session


def vec(n):
    return np.array([n], dtype=np.int32)


def encode(model, pcm):
    # Offline reference preparation only. Stereo 48k, float in [-1,1].
    samples = np.ascontiguousarray(pcm.T[None], dtype=np.float32)
    if samples.shape[:2] != (1, 2) or not 0 < pcm.shape[0] <= 48000 * 30:
        raise ValueError("Invalid reference")
    tokens, lengths = model.run(
        None, {"waveform": samples, "input_lengths": vec(len(pcm))}
    )
    return tokens[0, : lengths[0]]


def prompt(prefix, ref, after, ids, suffix):
    tail = [7] + after + list(ids) + suffix + [6]
    slots = [4] + prefix + [6] + [8] * len(ref) + tail
    token_ids = np.full((1, len(slots), 17), 1024, np.int32)
    token_ids[0, :, 0] = slots
    token_ids[0, 2 + len(prefix) : 2 + len(prefix) + len(ref), 1:] = ref
    return token_ids


class Nano:
    def __init__(self, folder=Path("data/raw/moss"), threads=2):
        import sentencepiece as sp

        self.spm = sp.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))
        templates = json.loads(
            (folder / "browser_poc_manifest.json").read_text("utf8")
        )["prompt_templates"]
        self.prefix, self.after, self.suffix = (
            templates[key + "_token_ids"]
            for key in (
                "user_prompt_prefix",
                "user_prompt_after_reference",
                "assistant_prompt_prefix",
            )
        )
        self.pre = session(folder / "moss_tts_prefill.onnx", threads)
        self.step = session(folder / "moss_tts_decode_step.onnx", threads)
        self.cache_names = [k.name for k in self.step.get_inputs()[2:]]
        self.local = session(folder / "moss_tts_local_fixed_sampled_frame.onnx", 1)
        self.decode = session(folder / "moss_audio_tokenizer_decode_step.onnx", threads)
        self.state = {
            k.name: np.full(
                k.shape,
                -1 if "positions" in k.name else 0,
                np.float32 if k.type == "tensor(float)" else np.int32,
            )
            for k in self.decode.get_inputs()[2:]
        }

    def generate(self, text, ref, seed=17, cancel=None, limit=275):
        ids = self.spm.encode(text)
        inputs = prompt(self.prefix, ref, self.after, ids, self.suffix)
        rng = np.random.default_rng(seed)
        mask = np.zeros((1, 16, 1024), np.int32)
        result = self.pre.run(
            None,
            {
                "input_ids": inputs,
                "attention_mask": np.ones(inputs.shape[:2], np.int32),
            },
        )
        pos = inputs.shape[1]
        frame = np.empty((1, 1, 17), np.int32)
        frame[0, 0, 0] = 9
        for i in range(min(limit, 26 + len(text) * 3)):
            if cancel and cancel():
                return
            if i:
                result = self.step.run(
                    None,
                    dict(
                        input_ids=frame,
                        past_valid_lengths=vec(pos),
                        **dict(zip(self.cache_names, result[1:])),
                    ),
                )
                pos += 1
            more, codes = self.local.run(
                None,
                {
                    "global_hidden": result[0][:, -1],
                    "repetition_seen_mask": mask,
                    "assistant_random_u": rng.random((1,), dtype=np.float32),
                    "audio_random_u": rng.random((1, 16), dtype=np.float32),
                },
            )
            if not more.item():
                break
            mask[0, np.arange(16), codes[0]] = 1
            frame[0, 0, 1:] = codes[0]
            yield codes[0]

    def frames(self, codes, first=4, batch=8, cancel=None):
        state = self.state
        todo = []

        def flush():
            nonlocal state
            data = np.array(todo, dtype=np.int32)[None]
            y, size, *carry = self.decode.run(
                None, dict(audio_codes=data, audio_code_lengths=vec(len(todo)), **state)
            )
            state = dict(zip(state, carry))
            todo.clear()
            return y[0, :, : size[0]].T

        for f in codes:
            if cancel and cancel():
                return
            todo.append(f)
            if len(todo) >= first:
                yield flush()
                first = batch
        if todo and not (cancel and cancel()):
            yield flush()
