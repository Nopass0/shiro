"""Deploy RuBERT tiny as a 3-layer ONNX encoder + row-quantized paged input table."""

import shutil
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers import BertModel

from scripts.get_vision import download

SRC = "https://huggingface.co/sergeyzh/rubert-tiny-turbo/resolve/93769a3baad2b037e5c2e4312fccf6bcfe082bf1/"


def acquire(root):
    for name, sha in {
        "model.safetensors": "92ef89061050e29f478b5037430789109fece437a938fe1c4ab686828441d107",
        "config.json": "413faff634d38ab0179ac5e1009e4206a912dd5014f45e5e59c72dc8034dfe67",
        "tokenizer.json": "139995a730139fb2158226e69c5879159c020a71c33c87d65124914663f618ad",
    }.items():
        download(SRC + name, root / name, sha)


class Encode(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.norm = m.embeddings.LayerNorm
        self.enc = m.encoder
        self.register_buffer(
            "pos",
            m.embeddings.position_embeddings.weight[:128]
            + m.embeddings.token_type_embeddings.weight[:1],
        )

    def forward(self, x, mask):
        v = self.norm(x + self.pos[None, : x.size(1)])
        enc = self.enc(
            v,
            attention_mask=(1.0 - mask[:, None, None, :]) * (-10000.0),
            return_dict=False,
        )[0]
        return F.normalize(enc[:, 0], dim=-1)


@torch.no_grad()
def export(root=Path("data/raw/semantic"), dest=Path(".local/models")):
    torch.set_num_threads(2)
    acquire(root)
    m = (
        BertModel.from_pretrained(
            root, local_files_only=True, attn_implementation="eager"
        )
        .requires_grad_(False)
        .eval()
    )
    w = m.embeddings.word_embeddings.weight
    scale = w.abs().amax(1, keepdim=True).clamp_min(1.0e-8) / 127.0
    dest.mkdir(exist_ok=True, parents=True)
    np.save(
        dest / "ru_table.npy",
        (w / scale).round().clamp(-127, 127).to(torch.int8).numpy(),
    )
    np.save(dest / "ru_scale.npy", scale.numpy())
    shutil.copyfile(root / "tokenizer.json", dest / "ru_tokens.json")
    q = Encode(m).eval()
    dummy = torch.randn(2, 10, 312)
    mask = torch.ones(2, 10)
    torch.onnx.export(
        q,
        (dummy, mask),
        str(dest / "semantic.onnx"),
        input_names=["x", "mask"],
        output_names=["v"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"x": {0: "n", 1: "l"}, "mask": {0: "n", 1: "l"}, "v": {0: "n"}},
    )
    from shira.semantic import Meaning

    encoder = Meaning(dest)
    tt = Tokenizer.from_file(str(root / "tokenizer.json"))
    for batch in [
        ["Щёлкни мышью слева от значка."],
        [
            "Шира",
            "изменить масштаб окна",
            "Напечатай «Отчёт за неделю»",
            "Когда ты родилась?",
        ],
    ]:
        out = torch.tensor(encoder.encode(batch))
        refs = []
        for text in batch:
            ids = torch.tensor(tt.encode(text).ids)[None]
            refs.append(m(input_ids=ids).last_hidden_state[:, 0])
        similarity = F.cosine_similarity(out, torch.cat(refs))
        print("min cos", float(similarity.min()))
        if similarity.min() < 0.99:
            raise ValueError("encoder differs")


if __name__ == "__main__":
    export()
