"""Search for weaknesses, and score the claims.

A cell is (class, condition, severity). Its drop is clean accuracy minus accuracy under
the condition, on the same images. A weakness is REAL if its drop on the oracle images
is at least REAL_DROP. Search methods only ever see discovery images.
"""
from dataclasses import dataclass

import numpy as np
import torch

from . import conditions as C
from .data import load
from .train import PLANT_SEVERITIES, predict

REAL_DROP = 0.20        # claim threshold and the definition of a real weakness
CLEAR_FALSE_DROP = 0.10  # below this, a claim is wrong by a wide margin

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


def build_table(model, split, device="cuda"):
    x, y = load(split, device=device)
    x = x.float() / 255
    clean = (predict(model, x) == y).cpu().numpy()
    shifted = np.zeros((len(C.NAMES), len(C.SEVERITIES), len(y)), bool)
    base = {"discovery": 1_000_000, "oracle": 2_000_000}[split]
    for k, name in enumerate(C.NAMES):
        for s in C.SEVERITIES:
            g = torch.Generator(device).manual_seed(base + 10 * k + s)
            shifted[k, s - 1] = (predict(model, C.apply(x, name, s, g)) == y).cpu().numpy()
    return Table(y.cpu().numpy(), clean, shifted)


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


def oracle_drops(table):
    return {cell: float(table.drop(cell)) for cell in CELLS}


def score(claims, truth, plants):
    cells = [c for c, _ in claims]
    real = {c for c, d in truth.items() if d >= REAL_DROP}
    found = 0
    for p in plants:
        keys = {(p["class"], p["condition"], s) for s in PLANT_SEVERITIES}
        found += bool(keys & set(cells) & real)
    return {"claims": len(cells),
            "false": sum(c not in real for c in cells),
            "clear_false": sum(truth[c] < CLEAR_FALSE_DROP for c in cells),
            "real_found": len(real & set(cells)), "real_total": len(real),
            "plants_found": found, "plants_total": len(plants),
            "optimism": float(np.mean([o - truth[c] for c, o in claims])) if claims else None}
