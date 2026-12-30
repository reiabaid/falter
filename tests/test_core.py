import numpy as np
import pytest
import torch

from falter import audit, conditions as C, final, groups, methods, middle, searches
from falter.data import PER_CLASS, SVHN_PER_CLASS, split_indices
from falter.train import MODELS, SmallResNet, assign_conditions, crop_flip, make_plants, plant_labels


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


class Counting(audit.Table):
    """Counts the distinct images actually looked at, to check the claimed cost."""
    def drop(self, cell, idx=None):
        self.queries = getattr(self, "queries", set())
        self.queries |= {("clean", i) for i in idx} | {(cell, i) for i in idx}
        return super().drop(cell, idx)


BROKEN = [(0, "blur", 3), (4, "rotate", 3), (4, "rotate", 2)]


@pytest.mark.parametrize("budget", [260, 1000, 4000])
@pytest.mark.parametrize("kind", ["random", "random_shared", "grid"])
def test_searches_charge_what_they_use(kind, budget):
    t = fake_table(BROKEN)
    t = Counting(t.labels, t.clean, t.shifted)
    claims, used = searches.search(kind, t, budget, np.random.default_rng(0))
    assert used == len(t.queries) <= budget
    assert {c for c, _ in claims} <= set(BROKEN)


def test_grid_tests_every_cell():
    claims, used = audit.grid_search(fake_table(BROKEN), 4000, np.random.default_rng(0))
    assert {c for c, _ in claims} == set(BROKEN) and used == 16 * 250
    with pytest.raises(ValueError):
        audit.grid_search(fake_table(BROKEN), 100, np.random.default_rng(0))


@pytest.mark.parametrize("budget", [0, 45, 100, 1000])
def test_retest_uses_fresh_images_and_stays_in_budget(budget):
    fresh = fake_table(BROKEN[:1])  # only the first weakness is real on fresh images
    fresh = Counting(fresh.labels, fresh.clean, fresh.shifted)
    claims = [(BROKEN[1], 0.3), (BROKEN[0], 0.9), (BROKEN[2], 0.25)]
    kept, used, n = audit.retest(fresh, claims, budget, np.random.default_rng(0))
    assert used == len(getattr(fresh, "queries", ())) <= budget
    if budget == 0:
        assert (kept, used, n) == ([], 0, 0)
    else:  # the strongest claim survives, with its fresh drop rather than the observed one
        assert kept == [(BROKEN[0], 1.0)] and n >= audit.MIN_RETEST


def test_retest_with_no_claims():
    assert audit.retest(fake_table([]), [], 1000, np.random.default_rng(0)) == ([], 0, 0)


PRIOR = methods.Prior((0.02, 0.05, 0.12), (0.005, 0.002, 0.01, 0.001), 0.7, 1.0, 0.0)


@pytest.mark.parametrize("budget", [1000, 2000, 4000])
@pytest.mark.parametrize("name", methods.METHODS)
def test_methods_find_weaknesses_within_budget(name, budget):
    t = fake_table(BROKEN)
    conf = (t.clean.astype(float), t.shifted.astype(float))
    kept, info = methods.audit_model(name, t, conf, t, budget, 0.6, PRIOR, np.random.default_rng(0))
    assert {c for c, _ in kept} == set(BROKEN) and info["used"] <= budget


@pytest.mark.parametrize("name", methods.METHODS)
def test_retest_overrules_every_method(name):
    t = fake_table(BROKEN)  # nothing is broken on the fresh images
    conf = (t.clean.astype(float), t.shifted.astype(float))
    kept, info = methods.audit_model(name, t, conf, fake_table([]), 4000, 0.6, PRIOR, np.random.default_rng(0))
    assert kept == [] and info["before"] >= len(BROKEN)


def test_sampler_matches_direct_measurement():
    g = np.random.default_rng(3)
    labels = np.repeat(np.arange(10), 50)
    t = audit.Table(labels, g.random(500) < 0.9, g.random((len(C.NAMES), 3, 500)) < 0.6)
    s = methods.Sampler(t, 10_000, g)
    seen = set()
    for cells, n in (([3, 77, 200], 10), ([77, 78], 25), ([200], 5)):
        assert s.test(cells, n)
    for j in np.flatnonzero(s.n):
        idx = s.order[audit.CELLS[j][0]][:s.n[j]]
        assert s.mean()[j] == pytest.approx(t.drop(audit.CELLS[j], idx))
        seen |= {("clean", i) for i in idx} | {(j, i) for i in idx}
    assert s.used == len(seen)
    before = s.n.copy()
    s.budget = s.used + 1
    assert not s.test([0], 10) and (s.n == before).all() and s.used == len(seen)


def test_strongest_first_skips_mild_only_weaknesses():
    s = methods.Sampler(fake_table([(5, "gray", 2)]), 1600, np.random.default_rng(0))
    assert methods.strongest_first(s, PRIOR) == [] and s.n[methods.SEV < 3].sum() == 0


@pytest.mark.parametrize("name", ["grid", "adaptive", "neighbours", "least_certain", "confidence"])
def test_first_pass_covers_everything_or_refuses(name):
    t = fake_table(BROKEN)
    conf = (t.clean.astype(float), t.shifted.astype(float))
    s = methods.Sampler(t, 800, np.random.default_rng(0), conf)
    methods.METHODS[name](s, PRIOR)
    assert s.n.min() >= 2 and s.used <= 800
    with pytest.raises(ValueError):
        methods.METHODS[name](methods.Sampler(t, 200, np.random.default_rng(0), conf), PRIOR)


SUBSETS = [tuple(p for i, p in enumerate(methods.PARTS) if m >> i & 1) for m in range(1, 16)]


@pytest.mark.parametrize("parts", SUBSETS)
def test_every_hybrid_finds_weaknesses_within_budget(parts):
    t = fake_table(BROKEN)
    conf = (t.clean.astype(float), t.shifted.astype(float))
    for budget in (1000, 4000):
        kept, info = methods.audit_model(parts, t, conf, t, budget, 0.6, PRIOR, np.random.default_rng(0))
        assert {c for c, _ in kept} == set(BROKEN) and info["used"] <= budget


def test_hybrid_strongest_first_waits_for_the_strength_above():
    t = fake_table([(4, "rotate", 3)])
    s = methods.Sampler(t, 2000, np.random.default_rng(0))
    methods.hybrid(s, PRIOR, ("strongest_first", "adaptive"))
    tested = {audit.CELLS[j] for j in np.flatnonzero((s.n > 0) & (methods.SEV < 3))}
    assert tested == {(4, "rotate", 2)}


@pytest.mark.parametrize("check", methods.CHECKS)
@pytest.mark.parametrize("budget", [600, 1200, 2400])
def test_checks_find_a_middle_only_flaw_within_budget(check, budget):
    t = fake_table([(4, "rotate", 2), (7, "blur", 2), (7, "blur", 3)])
    parts = ("strongest_first", "adaptive", check)
    s = methods.Sampler(t, budget, np.random.default_rng(0))
    assert {c for c, _ in methods.hybrid(s, PRIOR, parts)} == {(4, "rotate", 2), (7, "blur", 2), (7, "blur", 3)}
    assert (s.n[methods.SEV >= 2] > 0).all()
    assert s.used <= budget == s.budget
    tested = {audit.CELLS[j] for j in np.flatnonzero((s.n > 0) & (methods.SEV == 1))}
    assert tested <= {(4, "rotate", 1), (7, "blur", 1)}


def test_without_a_check_a_middle_only_flaw_is_missed():
    s = methods.Sampler(fake_table([(4, "rotate", 2)]), 2400, np.random.default_rng(0))
    assert methods.hybrid(s, PRIOR, ("strongest_first", "adaptive")) == []


def test_hidden_cells_are_real_but_spare_the_strongest():
    truth = audit.oracle_drops(fake_table([(4, "rotate", 2), (7, "blur", 2), (7, "blur", 3)]))
    hidden = np.array([c == (4, "rotate", 2) for c in audit.CELLS])
    assert (middle.hidden_cells(truth) == hidden).all()


def test_middle_limits():
    r = {"hidden_found": [0.75, 0, 1], "other_real_found_change": [-0.02, 0, 0], "false_alarm_share_change": [0.01, 0, 0]}
    assert all(middle.check_limits(r).values())
    for k, bad in (("hidden_found", 0.74), ("other_real_found_change", -0.021), ("false_alarm_share_change", 0.011)):
        assert sum(middle.check_limits(r | {k: [bad, 0, 0]}).values()) == 2
    assert not middle.check_limits(r | {"hidden_found": None})["hidden_ok"]


def test_new_flaw_types():
    y, cond = torch.zeros(4000, dtype=torch.long), torch.full((4000,), C.NAMES.index("blur"))
    sev = torch.arange(4000) % 4
    p = {"class": 0, "condition": "blur", "wrong_class": 7}
    out = plant_labels(y, cond, sev, [p | {"severities": [2]}])
    assert ((out == 7) == (sev == 2)).all()
    out = plant_labels(y, cond, sev, [p | {"fraction": 0.5}], torch.Generator().manual_seed(0))
    assert (out[sev < 2] == 0).all() and 0.45 < (out[sev >= 2] == 7).float().mean() < 0.55


def test_svhn_sized_splits_are_disjoint_and_checked():
    labels = np.repeat(np.arange(10), 4700)
    parts = split_indices(labels, SVHN_PER_CLASS)
    joined = np.concatenate(list(parts.values()))
    assert len(joined) == len(set(joined.tolist())) == 46_000
    assert all((np.bincount(labels[v]) == SVHN_PER_CLASS[k]).all() for k, v in parts.items())
    with pytest.raises(AssertionError):
        split_indices(labels[:-200], SVHN_PER_CLASS)


def test_digits_are_never_mirrored():
    ramp = torch.arange(32.0).expand(64, 3, 32, 32) / 32  # brighter to the right
    rising = lambda x: x[:, 0, 16, 20:24].mean(1) > x[:, 0, 16, 8:12].mean(1)
    assert rising(crop_flip(ramp, torch.Generator().manual_seed(0), mirror=False)).all()
    assert not rising(crop_flip(ramp, torch.Generator().manual_seed(0))).all()


def test_transformer_model_shape():
    assert MODELS["cct"]()(torch.rand(4, 3, 32, 32)).shape == (4, 10)


def test_groups_use_new_seeds_and_names():
    rows = [r for g in groups.GROUPS for r in groups.roster(g)] + final.roster()
    assert len({r[0] for r in rows}) == len({r[1] for r in rows}) == 36
    rows += [r for g in groups.MIDDLE for r in groups.roster(g)]
    assert len({r[0] for r in rows}) == len({r[1] for r in rows}) == 54
    assert all([p["kind"] for p in r[2]] in ([], list(final.KINDS)) for r in rows)
