from types import SimpleNamespace

import pytest

from bench.memo_pairs import ROWS, items, pairs


def test_editing_pairs_are_distinct_and_both_keep_the_distractor():
    for line in ROWS:
        kind, q1, q2, pos, neg = line.split("|")
        assert all([kind, q1, q2])
        assert pos.count("[]") == 1 and neg.count("[]") == 0
        assert pos.count("~") == neg.count("~") == 1
    a = pairs(510, seed=230)
    b = pairs(160, seed=230, dev=True)
    assert a == pairs(510, seed=230)
    assert len({s.document for s in items(a + b)}) == 2 * (len(a) + len(b))
    assert not ({x.found.question for x in a} & {x.found.question for x in b})
    for yes, no in a + b:
        assert yes.question == no.question and yes.document != no.document
        (answer,) = yes.expected()
        assert answer and answer not in no.context and yes.context.count(answer) == 1
        assert not no.expected()
        assert not set("~[]") & set(no.context + yes.context)


def test_logsumexp_and_gradient_match_brute_force():
    torch = pytest.importorskip("torch")
    from bench.memo_loss import evidence, objective

    torch.manual_seed(53)
    logits = torch.randn((4, 9, 2), dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[4, 5], [0, 0], [3, 3], [0, 0]])
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0, 0]] * 2)
    for width in [1, 3, 7, 44]:
        y = evidence(logits, mask, width)
        truth = []
        for item, kept in zip(logits, mask, strict=True):
            spans = [
                item[i, 0] + item[j, 1]
                for i in range(9)
                for j in range(i, min(i + width, 9))
                if kept[i] and kept[j]
            ]
            truth.append(torch.logsumexp(torch.stack(spans), dim=0) - item[0].sum())
        expected = torch.stack(truth)
        torch.testing.assert_close(y, expected)
        a = torch.autograd.grad(y.sum(), logits, retain_graph=True)[0]
        b = torch.autograd.grad(expected.sum(), logits)[0]
        torch.testing.assert_close(a, b)
        assert torch.isfinite(a).all()
    pure = torch.nn.functional.cross_entropy(logits, labels)
    torch.testing.assert_close(objective(logits, labels, mask, 2, 0.0), pure)
    objective(logits, labels, mask, 2, 0.14).backward()
    assert torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        evidence(logits, mask, 0)


def test_twins_are_first_in_each_batch_and_stay_together():
    pytest.importorskip("torch")
    from bench.memo_loss import batches

    def row(i):
        return SimpleNamespace(ids=[0] * (i % 20 + 10)), i

    pairs = [(row(i), row(i + 1)) for i in range(0, 46, 2)]
    extras = [row(i) for i in range(46, 101)]
    seen = []
    for batch, n in batches(pairs, extras, 16, 1729):
        assert 0 < len(batch) <= 16
        numbers = [i for _, i in batch]
        for i in range(0, n * 2, 2):
            assert numbers[i] < 46 and numbers[i] % 2 == 0
            assert numbers[i + 1] == numbers[i] + 1
        assert all(v >= 46 for v in numbers[2 * n :])
        seen.extend(numbers)
    assert sorted(seen) == list(range(101))
    with pytest.raises(ValueError):
        list(batches(pairs, extras, 1, 10))
