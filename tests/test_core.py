import numpy as np
import pytest
import torch

from falter import audit, conditions as C
from falter.data import PER_CLASS, split_indices
from falter.train import SmallResNet, assign_conditions, crop_flip, make_plants, plant_labels


def fake_table(weak=(), n=200):
    labels = np.repeat(np.arange(10), n)
    shifted = np.ones((len(C.NAMES), 3, len(labels)), bool)
    for c, k, s in weak:
        shifted[C.NAMES.index(k), s - 1, labels == c] = False
    return audit.Table(labels, np.ones(len(labels), bool), shifted)


def test_splits_are_disjoint_and_balanced():
    labels = np.random.default_rng(0).permutation(np.repeat(np.arange(10), 5000))
    s = split_indices(labels)
    assert len(np.unique(np.concatenate(list(s.values())))) == 50_000
    for name, n in PER_CLASS.items():
        assert (np.bincount(labels[s[name]]) == n).all()


@pytest.mark.parametrize("name", C.NAMES)
def test_conditions(name):
    x = torch.rand(8, 3, 32, 32)
    before = x.clone()
    outs = []
    for s in C.SEVERITIES:
        a = C.apply(x, name, s, torch.Generator().manual_seed(1))
        b = C.apply(x, name, s, torch.Generator().manual_seed(1))
        assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1 and torch.equal(a, b)
        outs.append((a - x).abs().mean().item())
    assert torch.equal(x, before)
    assert 0 < outs[0] < outs[1] < outs[2]


def test_plants_touch_only_their_cell():
    p = [{"class": 3, "condition": "dark", "wrong_class": 5}]
    dark, blur = C.NAMES.index("dark"), C.NAMES.index("blur")
    y = torch.tensor([3, 3, 3, 3, 4])
    cond = torch.tensor([dark, dark, blur, -1, dark])
    sev = torch.tensor([2, 1, 3, 0, 3])
    assert plant_labels(y, cond, sev, p).tolist() == [5, 3, 3, 3, 4]


def test_make_plants_valid():
    for seed in range(50):
        ps = make_plants(seed)
        assert ps == make_plants(seed)
        assert len({p["class"] for p in ps}) == len({p["condition"] for p in ps}) == 3
        assert all(p["class"] != p["wrong_class"] for p in ps)


def test_training_pieces():
    g = torch.Generator().manual_seed(0)
    x = crop_flip(torch.rand(6, 3, 32, 32), g)
    assert x.shape == (6, 3, 32, 32) and SmallResNet()(x).shape == (6, 10)
    cond, sev = assign_conditions(torch.zeros(1000, dtype=torch.long), [], g)
    assert ((cond == -1) == (sev == 0)).all() and 0.4 < (cond == -1).float().mean() < 0.6


def test_search_respects_budget_and_finds_weakness():
    weak = (2, "blur", 3)
    t = fake_table([weak])
    claims, used = audit.random_search(t, 10**6, 20, np.random.default_rng(0))
    assert [c for c, _ in claims] == [weak]
    for b in (0, 39, 40, 500):
        assert audit.random_search(t, b, 20, np.random.default_rng(0))[1] <= b
    assert audit.random_search(t, 40, 20, np.random.default_rng(0))[1] == 40


def test_scoring():
    truth = {c: 0.0 for c in audit.CELLS}
    truth[(2, "blur", 3)] = 0.9
    truth[(1, "dark", 1)] = 0.15
    plants = [{"class": 2, "condition": "blur", "wrong_class": 0}]
    s = audit.score([((2, "blur", 3), 1.0), ((1, "dark", 1), 0.25), ((0, "gray", 1), 0.2)], truth, plants)
    assert (s["claims"], s["false"], s["clear_false"], s["real_found"], s["plants_found"]) == (3, 2, 1, 1, 1)
    assert s["optimism"] == pytest.approx((0.1 + 0.1 + 0.2) / 3)
