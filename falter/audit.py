"""Search for weaknesses, and score the claims.

A cell is (class, condition, severity). Its drop is clean accuracy minus accuracy under
the condition, on the same images. A weakness is REAL if its drop on the oracle images
is at least REAL_DROP. Searches only ever see discovery images, and retests only ever see
reserve_a images.
"""
from dataclasses import dataclass

import numpy as np
import torch

from . import conditions as C
from .data import load
from .train import PLANT_SEVERITIES, predict

REAL_DROP = 0.20        # claim threshold and the definition of a real weakness
CLEAR_FALSE_DROP = 0.10  # below this, a claim is wrong by a wide margin

MIN_RETEST = 20          # images per claim; with less budget, the weakest claims are discarded

SEED_BASE = {"discovery": 1_000_000, "oracle": 2_000_000, "reserve_a": 3_000_000}
CELLS = [(c, k, s) for c in range(10) for k in C.NAMES for s in C.SEVERITIES]


@dataclass
class Table:
    """Per-image correctness, cached so many searches can be replayed cheaply."""
    labels: np.ndarray   # [N]
    clean: np.ndarray    # [N] bool
    shifted: np.ndarray  # [condition, severity, N] bool

    def drop(self, cell, idx=None):
        c, k, s = cell
        if idx is None:
            idx = np.flatnonzero(self.labels == c)
        return self.clean[idx].mean() - self.shifted[C.NAMES.index(k), s - 1, idx].mean()


def build_table(model, split, device="cuda", dataset="cifar10"):
    x, y = load(split, device=device, dataset=dataset)
    x = x.float() / 255
    clean = (predict(model, x) == y).cpu().numpy()
    shifted = np.zeros((len(C.NAMES), len(C.SEVERITIES), len(y)), bool)
    base = SEED_BASE[split]
    for k, name in enumerate(C.NAMES):
        for s in C.SEVERITIES:
            g = torch.Generator(device).manual_seed(base + 10 * k + s)
            shifted[k, s - 1] = (predict(model, C.apply(x, name, s, g)) == y).cpu().numpy()
    return Table(y.cpu().numpy(), clean, shifted)


def build_confidence(model, split, table, device="cuda", dataset="cifar10"):
    """Confidence in the true class on the same images as `table`: (clean [N], shifted [k, s, N])."""
    x, y = load(split, device=device, dataset=dataset)
    x = x.float() / 255
    p = predict(model, x, labels=y)
    clean, agree = p[:, 1].cpu().numpy(), [((p[:, 0] == y).cpu().numpy() == table.clean).mean()]
    shifted = np.zeros(table.shifted.shape, np.float32)
    for k, name in enumerate(C.NAMES):
        for s in C.SEVERITIES:
            g = torch.Generator(device).manual_seed(SEED_BASE[split] + 10 * k + s)
            p = predict(model, C.apply(x, name, s, g), labels=y)
            shifted[k, s - 1] = p[:, 1].cpu().numpy()
            agree.append(((p[:, 0] == y).cpu().numpy() == table.shifted[k, s - 1]).mean())
    assert min(agree) > 0.999, f"confidence run saw different images: {min(agree)}"
    return clean, shifted


def random_search(table, budget, n_per_cell, rng):
    """Test random cells until the budget of model queries runs out.

    Every shifted image costs one query. A clean image costs one query the first time.
    """
    pools = [np.flatnonzero(table.labels == c) for c in range(10)]
    seen, used, claims = set(), 0, []
    for j in rng.permutation(len(CELLS)):
        cell = CELLS[j]
        idx = rng.choice(pools[cell[0]], n_per_cell, replace=False)
        cost = n_per_cell + len(set(idx.tolist()) - seen)
        if used + cost > budget:
            break
        used += cost
        seen.update(idx.tolist())
        observed = table.drop(cell, idx)
        if observed >= REAL_DROP - 1e-9:
            claims.append((cell, float(observed)))
    return claims, used


def class_order(table, rng):
    """A random image order per class. Tests that share clean images all use its first n."""
    return [rng.permutation(np.flatnonzero(table.labels == c)) for c in range(10)]


def shared_search(table, cells, n, budget, rng):
    """Test cells in order on the same n images per class, so clean images are paid for once."""
    order = class_order(table, rng)
    seen, used, claims = set(), 0, []
    for cell in cells:
        cost = n if cell[0] in seen else 2 * n
        if used + cost > budget:
            break
        seen.add(cell[0])
        used += cost
        observed = table.drop(cell, order[cell[0]][:n])
        if observed >= REAL_DROP - 1e-9:
            claims.append((cell, float(observed)))
    return claims, used


def random_shared(table, budget, n, rng):
    return shared_search(table, [CELLS[j] for j in rng.permutation(len(CELLS))], n, budget, rng)


def grid_search(table, budget, rng):
    """Test every cell equally, with as many images per cell as the budget allows."""
    n = min(budget // (len(CELLS) + 10), np.bincount(table.labels).min())
    if n < 1:
        raise ValueError("budget too small to test every cell")
    return shared_search(table, CELLS, n, budget, rng)


def retest(table, claims, budget, rng):
    """Keep claims whose drop is still at least REAL_DROP on fresh images alone.

    The budget is split evenly across claims. If that gives fewer than MIN_RETEST images
    each, the claims with the smallest observed drops are discarded untested.
    Returns (kept claims with their fresh drop, queries used, images per claim).
    """
    claims = sorted(claims, key=lambda c: -c[1])
    cost = lambda cs: len(cs) + len({cell[0] for cell, _ in cs})  # queries per image
    while claims and cost(claims) * MIN_RETEST > budget:
        claims.pop()
    if not claims:
        return [], 0, 0
    n = int(min(budget // cost(claims), np.bincount(table.labels).min()))
    order = class_order(table, rng)
    fresh = [(cell, float(table.drop(cell, order[cell[0]][:n]))) for cell, _ in claims]
    return [c for c in fresh if c[1] >= REAL_DROP - 1e-9], n * cost(claims), n


def oracle_drops(table):
    return {cell: float(table.drop(cell)) for cell in CELLS}


def score(claims, truth, plants):
    cells = [c for c, _ in claims]
    real = {c for c, d in truth.items() if d >= REAL_DROP}
    found = 0
    for p in plants:
        keys = {(p["class"], p["condition"], s) for s in p.get("severities", PLANT_SEVERITIES)}
        found += bool(keys & set(cells) & real)
    return {"claims": len(cells),
            "false": sum(c not in real for c in cells),
            "clear_false": sum(truth[c] < CLEAR_FALSE_DROP for c in cells),
            "real_found": len(real & set(cells)), "real_total": len(real),
            "plants_found": found, "plants_total": len(plants),
            "optimism": float(np.mean([o - truth[c] for c, o in claims])) if claims else None}
