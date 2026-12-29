import hashlib
import json
from pathlib import Path

import pytest
import torch

from bench import reader_span as span
from bench.reader_office import generate
from bench.reader_values import pairs


def test_rust_weights_are_the_dev_winner():
    blob = Path("models/reader-span.bin").read_bytes()
    meta = json.loads(Path("reports/reader_span_train.json").read_text())
    winner = max(meta["models"], key=lambda r: r["dev"]["merit"])
    assert winner["sha256"] == meta["winner"] == hashlib.sha256(blob).hexdigest()
    assert winner["params"] == span.N == 3889
    assert span.encode(span.load_model(blob)) == blob
    assert (
        f"CUT: f32 = {winner['dev']['cut']};" in Path("src/reader/span.rs").read_text()
    )
    for bad in (blob[:-1], b"\xff" * 4 + blob[4:]):
        with pytest.raises(ValueError):
            span.load_model(bad)


def test_training_places_null_on_unanswerable_and_keeps_multiple_valid():
    exact = torch.tensor([[True, False, True], [False, False, False]])
    z = torch.zeros(2, 4, requires_grad=True)
    loss = span.batch_loss(z, exact, exact.float(), 0.45)
    loss.backward()
    assert torch.isfinite(loss)
    assert z.grad[0, 0] == z.grad[0, 2] < 0 < z.grad[0, 3]
    assert z.grad[1, 3] < 0 < z.grad[1, :3].min()
    assert torch.allclose(z.grad.sum(1), torch.zeros(2), atol=1e-6)


@pytest.mark.parametrize("band", ["train", "dev", "test"])
def test_contrast_requires_the_question_and_the_tickets_stay_identical(band):
    it = pairs(band)
    for a, b in zip(it, it, strict=True):
        assert a[0] != b[0] and a[1] == b[1] and a[2] != b[2]
        assert a[2][0] in a[1] and b[2][0] in a[1]
        assert a[3] == "now_pair" and b[3] == "old_pair"
    plain, slots = (list(generate(band, 80, slots=s)) for s in (False, True))
    for prev, item in zip(plain, slots, strict=True):
        assert prev[:2] == item[:2]
        assert item[2] and all(v in item[1] for v in item[2])


def test_normalization_keeps_direction_order_and_numbers():
    assert span.normalize("с 09:45 на 16:11") != span.normalize("с 16:11 на 09:45")
    assert span.normalize("О́зеро «Ёлка»") == "озеро елка"
