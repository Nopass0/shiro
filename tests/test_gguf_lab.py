"""Offline tests. No downloads or third-party inference."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, replace

import numpy as np
import pytest

from bench import gguf_cases as cases
from bench import gguf_dialogue as lab
from bench import gguf_pairs as review
from bench import gguf_sources as assets
from bench.conversation_cases import DEV, TRANSFER


def test_unseen_cases_and_tags():
    previous = {
        m.text for split in [DEV, TRANSFER] for scene in split.values() for m in scene
    }
    new = [m.text for scene in cases.SCENES.values() for m in scene]
    assert previous.isdisjoint(new)
    assert len(new) == len(set(new)) == 21
    for style in ("no-think", "chatml", "mistral"):
        a = lab.header(style, "Q1", True)
        b = lab.header(style, "Q2", False)
        assert cases.SYSTEM in a and cases.SYSTEM not in b
        assert ("<think>" in a and "</think>" in b) == (style == "no-think")
        assert b.startswith("</s>" if style == "mistral" else "<|im_end|>")
    with pytest.raises(ValueError):
        lab.header("untrusted", "Q", True)


class Fake:
    length = 0
    context = cases.CONTEXT

    def __init__(self, response):
        self.tokens = iter(response)

    def reset(self, clear):
        assert clear

    def tokenize(self, data):
        return [1]

    def boundary(self, token):
        return [None, "end", "control"][token]

    def piece(self, token):
        return b"z"

    def forward(self, ids):
        return [np.eye(3)[next(self.tokens)]]


def test_turn_control_cutoff_and_eog():
    for seq, end, count in [
        ([1], "end", 0),
        ([2], "control", 0),
        ([0, 0, 1], "end", 2),
        ([0] * (cases.LIMIT + 1), "limit", cases.LIMIT),
    ]:
        result = lab.run_turn(Fake(seq), "chatml", cases.Message("Q"), True)
        assert result["stop"] == end
        assert result["tokens"] == count
        assert result["answer"] == "z" * count
        assert (result["first_ms"] is None) == (count == 0)


def test_pinned_local_files_and_no_implicit_download(tmp_path, monkeypatch):
    content = b"GGUF" + b"fake"
    source = replace(
        assets.SOURCES["shiro2"],
        size=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )
    monkeypatch.setattr(assets, "fetch", lambda path, src: path.write_bytes(content))
    with pytest.raises(FileNotFoundError), assets.weights(source, tmp_path):
        pass
    with (
        pytest.raises(RuntimeError),
        assets.weights(source, tmp_path, temporary=tmp_path) as path,
    ):
        assert path.read_bytes() == content
        raise RuntimeError("simulated error")
    assert not list(tmp_path.iterdir())
    local = tmp_path / source.filename
    local.write_bytes(content)
    with assets.weights(source, tmp_path, temporary=tmp_path) as path:
        assert path == local
    assert local.read_bytes() == content
    for damaged in (b"", b"GGUFtest", b"BAD!fake"):
        local.write_bytes(damaged)
        with pytest.raises(ValueError), assets.weights(source, tmp_path):
            pass


def test_redirects_limited_to_public_model_hosts():
    for url in (
        "http://hf.co/foo",
        "https://falsehf.co/p",
        "https://huggingface.co.invalid/p",
    ):
        with pytest.raises(ValueError):
            assets.PublicRedirects().redirect_request(None, None, 302, "", None, url)


def sample(key):
    rows = []
    for scene, messages in cases.SCENES.items():
        for i, msg in enumerate(messages):
            answer = key + str(i)
            rows.append(
                {
                    "text": msg.text,
                    "scene": scene,
                    "turn": i,
                    "answer": answer,
                    "repeat": False,
                    "wall_ms": 2,
                    "first_ms": 1,
                    "cpu_ms": 2,
                    "tps": 1,
                    "tokens": 1,
                    "stop": "end",
                    "criterion": lab.criterion(msg, answer),
                }
            )
    return {
        "source": asdict(assets.SOURCES[key]),
        "case_sha256": lab.digest(cases.__file__),
        "runner_sha256": lab.digest(lab.__file__),
        "threads": 1,
        "use_extra_bufts": False,
        "context": cases.CONTEXT,
        "max_tokens": cases.LIMIT,
        "draft_passes": 0,
        "greedy": True,
        "rows": rows,
        "summary": lab.summarize(rows),
        "peak_process_bytes": 1,
    }


def test_score_blind_full_scenes_and_detect_changes(tmp_path):
    keys = ["shiro2", "qwen3", "vikhr4"]
    root = tmp_path / "review"
    for k in keys:
        review.write(tmp_path / (k + ".json"), sample(k))
    review.prepare(tmp_path, root, keys)
    cards = review.read(root / "pairs.json")
    marks = root / "marks.json"
    with pytest.raises(ValueError):
        review.score(tmp_path, root, [marks])
    valid = {}
    for scene, board in cards.items():
        valid[scene] = {}
        for letter, answers in board["answers"].items():
            values = [keys.index(answer[:-1]) for answer in answers]
            assert len(set(values)) == 1
            valid[scene][letter] = values
    review.write(marks, valid)
    result = review.score(tmp_path, root, [marks])
    assert result["maximum"] == 42
    assert [result["results"][k]["points"] for k in keys] == [0, 21, 42]
    assert result["results"]["vikhr4"]["won"] == len(cases.SCENES)
    assert result["results"]["vikhr4"]["clears_both_thresholds"]
    assert not result["results"]["shiro2"]["clears_both_thresholds"]
    with pytest.raises(ValueError):
        review.score(tmp_path, root, [marks, marks])
    valid["keys"]["A"][0] = False
    review.write(marks, valid)
    with pytest.raises(ValueError):
        review.score(tmp_path, root, [marks])
    review.write(root / "pairs.json", {})
    with pytest.raises(ValueError, match="changed"):
        review.score(tmp_path, root, [marks])
    bad = sample(keys[0])
    bad["rows"][1]["text"] = "mismatch"
    review.write(tmp_path / (keys[0] + ".json"), bad)
    with pytest.raises(ValueError, match="scene"):
        review.load(tmp_path, keys)


def test_byte_and_kind_digest_detects_id_or_control_changes():
    import ctypes as ct

    from bench.gguf_compat import vocabulary_digest

    class Vocab:
        def __init__(self, data, ends):
            self.data, self.ends = data, ends
            self.n, self.vocab, self.api = len(data), self, self

        def boundary(self, i):
            return "end" if i in self.ends else None

        def llama_token_to_piece(self, vocab, i, out, n, strip, special):
            b = self.data[i]
            assert n >= len(b) and special
            ct.memmove(out, b, len(b))
            return len(b)

    original = vocabulary_digest(Vocab([b"a", b"bc", b"x"], [2]))
    assert original == vocabulary_digest(Vocab([b"a", b"bc", b"x"], [2]))
    assert original != vocabulary_digest(Vocab([b"ab", b"c", b"x"], [2]))
    assert original != vocabulary_digest(Vocab([b"a", b"bc", b"x"], []))
    assert original != vocabulary_digest(Vocab([b"bc", b"a", b"x"], [2]))


def test_packing_probe_does_not_mutate_default():
    from types import SimpleNamespace

    from bench.gguf_memory import Packing

    api = SimpleNamespace(
        llama_model_default_params=lambda: SimpleNamespace(use_extra_bufts=True)
    )
    assert Packing(api, "stock").llama_model_default_params().use_extra_bufts
    assert not Packing(api, "off").llama_model_default_params().use_extra_bufts
    assert api.llama_model_default_params().use_extra_bufts
