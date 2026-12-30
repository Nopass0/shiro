"""Minimal private binding to the pinned 64-bit llama.cpp build b13702.

No CLI process, shell expansion, server or shared socket. All output is plain
tokens for local text generation. Only load the verified vendor bundle.
"""

from __future__ import annotations

import ctypes as ct
import os
import sys
import threading
from pathlib import Path

import numpy as np

PTR = ct.c_void_p
INT = ct.c_int32
UINT = ct.c_uint32
FLAG = ct.c_bool
FLOAT = ct.c_float
SIZE = ct.c_size_t
STR = ct.c_char_p


def fields(kind, names):
    return [(k, kind) for k in names.split()]


class ModelArgs(ct.Structure):
    _fields_ = (
        fields(PTR, "devices overrides")
        + fields(INT, "n_gpu_layers split_mode load_mode lazy_mode main_gpu")
        + fields(PTR, "tensor_split progress_callback user_data kv_overrides")
        + fields(
            FLAG, "vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp"
        )
    )


class ContextArgs(ct.Structure):
    _fields_ = (
        fields(
            UINT,
            "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq",
        )
        + fields(
            INT,
            "n_threads n_threads_batch ctx_type rope_scaling_type pooling_type attention_type flash_attn_type",
        )
        + fields(
            FLOAT,
            "rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor yarn_beta_fast yarn_beta_slow",
        )
        + fields(UINT, "yarn_orig_ctx")
        + fields(PTR, "cb_eval cb_eval_user_data")
        + fields(INT, "type_k type_v")
        + fields(SIZE, "moe_cache_size")
        + fields(FLOAT, "moe_cache_cpu_share")
        + fields(PTR, "kv_offload_dir abort_callback abort_callback_data")
        + fields(FLAG, "embeddings offload_kqv no_perf op_offload swa_full kv_unified")
        + fields(PTR, "samplers")
        + fields(SIZE, "n_samplers")
        + fields(PTR, "ctx_other")
    )


class Batch(ct.Structure):
    _fields_ = fields(INT, "n_tokens") + fields(
        PTR, "token embd pos n_seq_id seq_id logits"
    )


INIT = threading.Lock()
LIBS = {}


def api(path):
    path = Path(path).resolve()
    with INIT:
        if path in LIBS:
            return LIBS[path]
        if (
            ct.sizeof(PTR) != 8
            or ct.sizeof(ModelArgs) != 80
            or ct.sizeof(ContextArgs) != 184
        ):
            raise RuntimeError("Expected the Windows x64 ABI of llama.cpp b13702")
        win = sys.platform == "win32"
        search = os.add_dll_directory(str(path)) if win else None
        gg = ct.CDLL(str(path / ("ggml.dll" if win else "libggml.so")))
        ll = ct.CDLL(str(path / ("llama.dll" if win else "libllama.so")))

        def fn(dll, k, out, *args):
            f = getattr(dll, k)
            f.argtypes = list(args)
            f.restype = out
            return f

        def bind(k, out, *args):
            return fn(ll, "llama_" + k, out, *args)

        def quiet(level, msg, user):
            if os.environ.get("SHIRA_LLAMA_LOG") == "1" and msg:
                sys.stderr.buffer.write(msg)
                sys.stderr.buffer.flush()

        cb = ct.CFUNCTYPE(None, INT, STR, PTR)(quiet)
        bind("log_set", None, PTR, PTR)(cb, None)
        fn(gg, "ggml_backend_load_all_from_path", None, STR)(str(path).encode("utf8"))
        bind("backend_init", None)()
        for name, out, types in [
            ("model_default_params", ModelArgs, ()),
            ("context_default_params", ContextArgs, ()),
            ("model_load_from_file", PTR, (STR, ModelArgs)),
            ("init_from_model", PTR, (PTR, ContextArgs)),
            ("free", None, (PTR,)),
            ("model_free", None, (PTR,)),
            ("model_get_vocab", PTR, (PTR,)),
            ("vocab_n_tokens", INT, (PTR,)),
            ("vocab_is_eog", FLAG, (PTR, INT)),
            ("tokenize", INT, (PTR, STR, INT, PTR, INT, FLAG, FLAG)),
            ("token_to_piece", INT, (PTR, INT, PTR, INT, INT, FLAG)),
            ("decode", INT, (PTR, Batch)),
            ("get_memory", PTR, (PTR,)),
            ("memory_clear", None, (PTR, FLAG)),
            ("memory_seq_rm", FLAG, (PTR, INT, INT, INT)),
            ("memory_seq_pos_max", INT, (PTR, INT)),
            ("get_logits_ith", ct.POINTER(FLOAT), (PTR, INT)),
            ("n_rs_seq", UINT, (PTR,)),
            ("supports_gpu_offload", FLAG, ()),
            ("state_seq_get_size", SIZE, (PTR, INT)),
            ("state_seq_get_data", SIZE, (PTR, PTR, SIZE, INT)),
            ("state_seq_set_data", SIZE, (PTR, PTR, SIZE, INT)),
        ]:
            bind(name, out, *types)
        gb = ct.CDLL(str(path / ("ggml-base.dll" if win else "libggml-base.so")))
        fn(gg, "ggml_backend_dev_by_type", PTR, INT)
        fn(gb, "ggml_backend_dev_name", STR, PTR)
        fn(gb, "ggml_backend_dev_memory", None, PTR, ct.POINTER(SIZE), ct.POINTER(SIZE))
        ll._shira = (gg, gb, cb, search)
        LIBS[path] = ll
        return ll


def windows_amx_loaded():
    """Old extracted b13702 bundles may still contain the AMX provider."""
    if sys.platform != "win32":
        return False
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    handle = kernel.GetModuleHandleW
    handle.argtypes = (ct.c_wchar_p,)
    handle.restype = PTR
    return bool(handle("ggml-cpu-sapphirerapids.dll"))


class Controller:
    def __init__(
        self, path, threads=3, context=1536, backend="auto", snapshots=4, model=None
    ):
        self.path = Path(path)
        self.api = api(
            self.path / ("llama" if sys.platform == "win32" else "llama-b13702")
        )
        self.model = self.ctx = None
        self.memory = None
        self.length = 0
        self.context = context
        self.bundle = self.path / (model or "Qwen3.5-2B-Q4_K_M.gguf")
        ll = self.api
        if not self.bundle.is_file():
            raise FileNotFoundError(self.bundle)
        mp = ll.llama_model_default_params()
        if windows_amx_loaded():
            # Prevent AMX buffers even if a previously extracted DLL was selected.
            # On b13702 Windows, its aligned malloc is paired with plain free.
            mp.use_extra_bufts = False
        # Explicit mmap, no mlock. Retain the compute buffers in a bounded context.
        mp.load_mode = 1
        mp.n_gpu_layers = 0
        gg, gb, *_ = ll._shira
        if backend in ("gpu", "auto") and ll.llama_supports_gpu_offload():
            device = gg.ggml_backend_dev_by_type(1)
            if device and gb.ggml_backend_dev_name(device).startswith(b"Vulkan"):
                free = SIZE()
                total = SIZE()
                gb.ggml_backend_dev_memory(device, ct.byref(free), ct.byref(total))
                if (
                    free.value >= 2048 * 2**20
                    and self.bundle.stat().st_size <= 1_300_000_000
                ):
                    self.devices = (PTR * 2)(device, None)
                    mp.devices = ct.addressof(self.devices)
                    mp.n_gpu_layers = 24
        mp.split_mode = 0
        self.backend = "vulkan" if mp.n_gpu_layers else "cpu"
        try:
            self.model = ll.llama_model_load_from_file(
                str(self.bundle.resolve()).encode("utf8"), mp
            )
            if not self.model:
                raise RuntimeError("Could not open GGUF")
            self.vocab = ll.llama_model_get_vocab(self.model)
            self.n = ll.llama_vocab_n_tokens(self.vocab)
            if not 248047 <= self.n <= 248320 or self.tokenize("<|im_end|>") != [
                248046
            ]:
                raise ValueError("incompatible vocabulary")
            args = ll.llama_context_default_params()
            args.n_threads = args.n_threads_batch = max(1, min(threads, 8))
            args.n_ctx = context
            args.n_batch = args.n_ubatch = 128
            args.n_seq_max = 1
            args.n_rs_seq = (
                (4 if mp.n_gpu_layers else 0) if snapshots is None else snapshots
            )
            args.n_outputs_max = args.n_outputs_max_per_seq = 8
            args.offload_kqv = bool(mp.n_gpu_layers)
            args.op_offload = bool(mp.n_gpu_layers)
            self.ctx = ll.llama_init_from_model(self.model, args)
            if not self.ctx:
                raise RuntimeError("Could not allocate local context")
            self.memory = ll.llama_get_memory(self.ctx)
            self.snapshots = ll.llama_n_rs_seq(self.ctx)
        except Exception:
            self.close()
            raise

    def close(self):
        if self.ctx:
            self.api.llama_free(self.ctx)
            self.ctx = None
        if self.model:
            self.api.llama_model_free(self.model)
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def reset(self, clear=False):
        self.api.llama_memory_clear(self.memory, clear)
        self.length = 0

    def tokenize(self, text):
        b = text.encode("utf8")
        if len(b) > 131072:
            raise ValueError("input too large")
        ids = (INT * (len(b) + 4))()
        n = self.api.llama_tokenize(self.vocab, b, len(b), ids, len(ids), False, True)
        if n < 0:
            raise ValueError("tokenization failed")
        return list(ids[:n])

    def piece(self, token):
        out = ct.create_string_buffer(1024)
        n = self.api.llama_token_to_piece(self.vocab, token, out, len(out), 0, False)
        if n < 0:
            raise ValueError("invalid token")
        return out.raw[:n]

    def forward(self, ids, all_outputs=False):
        n = len(ids)
        if (
            not 1 <= n <= 128
            or n + self.length > self.context
            or (all_outputs and n > 8)
        ):
            raise ValueError("bad generation block")
        if not all(0 <= i < self.n for i in ids):
            raise ValueError("bad token")
        src = (INT * n)(*ids)
        logits = (ct.c_int8 * n)(*([1] * n)) if all_outputs else None
        b = Batch(
            n,
            ct.addressof(src),
            None,
            None,
            None,
            None,
            ct.addressof(logits) if logits is not None else None,
        )
        status = self.api.llama_decode(self.ctx, b)
        if status:
            raise RuntimeError("token decode failed " + str(status))
        self.length += n
        result = []
        for i in range(n) if all_outputs else [-1]:
            ptr = self.api.llama_get_logits_ith(self.ctx, i)
            if not ptr:
                raise RuntimeError("missing logits")
            result.append(np.ctypeslib.as_array(ptr, shape=(self.n,)))
        return result

    def retract(self, count):
        if not 0 <= count <= self.length:
            raise ValueError("bad rollback length")
        if count:
            target = self.length - count
            if not self.api.llama_memory_seq_rm(self.memory, 0, target, -1):
                return False
            self.length = target
            if self.api.llama_memory_seq_pos_max(self.memory, 0) != self.length - 1:
                raise RuntimeError("broken state rollback")
        return True

    def snapshot(self, limit=48 * 2**20):
        size = self.api.llama_state_seq_get_size(self.ctx, 0)
        if not 0 < size <= limit:
            return None
        buf = ct.create_string_buffer(size)
        if self.api.llama_state_seq_get_data(self.ctx, buf, size, 0) != size:
            return None
        return self.length, buf

    def restore(self, entry):
        self.reset()
        length, buf = entry
        if self.api.llama_state_seq_set_data(self.ctx, buf, len(buf), 0) != len(buf):
            return False
        self.length = length
        return self.api.llama_memory_seq_pos_max(self.memory, 0) == length - 1
