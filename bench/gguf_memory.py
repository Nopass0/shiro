"""A/B CPU buffer packing on the original model and actual Dialogue + denoiser.

Run each condition as a separate process to isolate peak RSS. Only local,
verified files are used. No changes to shira.llama or installed GGUF data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

from bench import conversation
from bench.gguf_dialogue import resident
from bench.gguf_sources import SOURCES, verify
from shira import llama


class Packing:
    def __init__(self, api, mode):
        self.api = api
        self.mode = mode
        self.enabled = None

    def __getattr__(self, name):
        return getattr(self.api, name)

    def llama_model_default_params(self):
        p = self.api.llama_model_default_params()
        if self.mode == "off":
            p.use_extra_bufts = False
        self.enabled = bool(p.use_extra_bufts)
        return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stock", "off"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gguf", default=Path(".local/gguf"), type=Path)
    args = parser.parse_args()
    verify(args.gguf / SOURCES["shiro2"].filename, SOURCES["shiro2"])
    original = llama.api
    holder = []

    def wrap(path):
        api = Packing(original(path), args.mode)
        holder.append(api)
        return api

    params = [
        "conversation",
        "--split",
        "dev",
        "--gguf",
        str(args.gguf),
        "--out",
        str(args.out),
    ]
    with patch.object(llama, "api", wrap), patch.object(sys, "argv", params):
        conversation.main()
    data = json.loads(args.out.read_text("utf8"))
    if not holder or holder[0].enabled is None:
        raise RuntimeError("No model was initialized")
    data["use_extra_bufts"] = holder[0].enabled
    data["peak_process_bytes"] = resident()
    conversation.save(args.out, data)


if __name__ == "__main__":
    main()
