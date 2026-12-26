"""Shared text encoding and confidence-based parallel unmasking."""

from __future__ import annotations
import math
import numpy as np

MASK, EOS, PAD = 151669, 151645, 151643
BASE = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
REV = "c8d24a3f4adaeef46881b450e1bf7d1005203bd7"
CHECKSUM = {
    "model.safetensors": "3485d18016ce6c302e8973809b47aa6369d6612ef9978d0690b4575d1193e932",
    "tokenizer.json": "6d55810de1daf81d1d1259355b4b85810385022ab745be68029295935a4eacf0",
}
SYSTEM = "Ты Широ, локальная помощница. Отвечай по-русски, кратко и по делу. Не выдавай план за выполненное действие."


def prompt(tokenizer, query, context="", max_prefix=256, system=SYSTEM):
    def esc(s):
        return s.replace("<|", "‹|").replace("|>", "|›")

    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    prefix = enc(
        "<|im_start|>system\n" + esc(system) + "<|im_end|>\n<|im_start|>user\n"
    )
    suffix = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    text = enc(
        ("Справка из памяти: " + esc(context) + "\n" if context else "") + esc(query)
    )
    budget = max_prefix - len(prefix) - len(suffix)
    if budget <= 0:
        raise ValueError("max_prefix too small")
    return prefix + text[-budget:] + suffix


def denoise(
    runtime,
    tokenizer,
    query,
    context="",
    length=48,
    steps=16,
    on_step=None,
    cancel=None,
    system=SYSTEM,
):
    if not 1 <= length <= 512 or not 1 <= steps <= 512:
        raise ValueError("invalid generation budget")
    pre = prompt(tokenizer, query, context, system=system)
    start = len(pre)
    ids = np.asarray(pre + [MASK] * length, dtype=np.int64)
    steps = min(steps, length)
    trace = []
    for step in range(steps):
        if cancel and cancel():
            return "", trace
        where = np.flatnonzero(ids == MASK)
        if not len(where):
            break
        logits = runtime.logits(ids, where)
        # Permit EOS and padding but no other control tokens.
        logits[:, MASK] = -np.inf
        logits[:, PAD + 1 : EOS] = -np.inf
        logits[:, EOS + 1 :] = -np.inf
        token = logits.argmax(-1)
        logits -= logits.max(-1, keepdims=True)
        confidence = 1 / np.exp(logits, out=logits).sum(-1)
        k = math.ceil(len(where) / (steps - step))
        pick = np.argsort(-confidence, kind="stable")[:k]
        ids[where[pick]] = token[pick]
        trace.append(
            {
                "step": step + 1,
                "filled": len(pick),
                "remaining": len(where) - k,
                "min_conf": round(float(confidence[pick].min()), 5),
            }
        )
        stop = np.flatnonzero((ids[start:] == EOS) | (ids[start:] == PAD))
        end = start + int(stop[0]) if len(stop) else len(ids)
        if on_step:
            stable = np.flatnonzero(ids[start:end] == MASK)
            till = start + int(stable[0]) if len(stable) else end
            on_step(
                tokenizer.decode(
                    ids[start:till].tolist(), skip_special_tokens=True
                ).rstrip("�")
            )
        if end > start and not np.any(ids[start:end] == MASK):
            break
    return tokenizer.decode(
        ids[start:end].tolist(), skip_special_tokens=True
    ).strip(), trace
