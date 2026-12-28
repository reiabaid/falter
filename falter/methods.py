"""Search methods that share one budgeted sampler, so they are charged identically.

Each search spends part of the budget on discovery images and returns candidate weaknesses.
Every candidate is then retested on fresh images, and only the retest decides what is reported.
Settings (including the numbers in `Prior`) are chosen on the development models only.
"""
from dataclasses import dataclass

import numpy as np

from . import audit, conditions as C

T = audit.REAL_DROP
CLASS = np.array([c for c, _, _ in audit.CELLS])
COND = np.array([C.NAMES.index(k) for _, k, _ in audit.CELLS])
SEV = np.array([s for _, _, s in audit.CELLS])
START, STEP = 5, 5  # images per cell in the first pass, and added per later test


class Sampler:
    """The only way a search can see data. Refuses any test the budget cannot pay for.

    Cells of a class use the same images in the same order, so a clean image is paid for once.
    """
    def __init__(self, table, budget, rng, conf=None):
        self.budget, self.used = budget, 0
        self.cells, self.sev, self.classes = audit.CELLS, SEV, len(np.unique(CLASS))
        self.n = np.zeros(len(audit.CELLS), int)
        self.order = audit.class_order(table, rng)
        self.size = min(len(o) for o in self.order)
        self.sum = self._cumulative(table.clean, table.shifted)
        self.conf = self.conf_sq = None
        if conf is not None:
            self.conf, self.conf_sq = self._cumulative(*conf), self._cumulative(*conf, power=2)

    def _cumulative(self, clean, shifted, power=1):
        """[cell, images used] running sum of (clean minus shifted) ** power."""
        flat = shifted.reshape(-1, shifted.shape[-1]).astype(np.float32)
        d = np.concatenate([clean[o[:self.size]].astype(np.float32) - flat[:, o[:self.size]] for o in self.order]) ** power
        return np.concatenate([np.zeros((len(d), 1)), d.cumsum(1)], 1)

    def _clean(self, n):
        return np.maximum.reduceat(n, np.arange(0, len(n), len(n) // self.classes)).sum()

    def test(self, cells, images):
        """Bring these cells up to `images` images each. Returns False, doing nothing, if unaffordable."""
        n = self.n.copy()
        n[cells] = np.maximum(n[cells], np.minimum(images, self.size))
        cost = int(n.sum() + self._clean(n))
        if cost > self.budget:
            return False
        self.n, self.used = n, cost
        return True

    def mean(self, source=None):
        s = self.sum if source is None else source
        return s[np.arange(len(self.n)), self.n] / np.maximum(self.n, 1)

    def noise(self, v0=0.15):
        """Variance of each cell's mean drop, shrunk towards v0 when there are few images."""
        m, n = self.mean(), self.n
        # each image contributes -1, 0 or 1, so |drop| is a lower bound on the second moment
        second = (np.abs(m) * n + v0 * 4) / (n + 4)
        return np.maximum(second - m ** 2 * n / (n + 4), 0.05) / np.maximum(n, 1)


    def conf_noise(self, v0=0.08):
        """Variance of each cell's mean confidence drop, shrunk like `noise`."""
        m, n = self.mean(self.conf), self.n
        second = (self.mean(self.conf_sq) * n + v0 * 4) / (n + 4)
        return np.maximum(second - m ** 2 * n / (n + 4), 0.02) / np.maximum(n, 1)


def candidates(estimate, tested, cells=audit.CELLS):
    return [(cells[j], float(estimate[j])) for j in np.flatnonzero(tested & (estimate >= T - 1e-9))]


@dataclass
class Prior:
    """What drops look like in general. Knows nothing about particular classes or conditions."""
    mean: tuple          # average drop at each strength
    var: tuple           # shared variance: condition, class, condition+class, single cell
    severity_corr: float  # correlation between neighbouring strengths
    conf_slope: float    # accuracy drop is roughly conf_slope * confidence drop + conf_offset
    conf_offset: float
    conf_error: float = 0.0  # variance left over: how far confidence can mislead about accuracy

    def kernel(self):
        same_k, same_c = COND[:, None] == COND, CLASS[:, None] == CLASS
        sev = self.severity_corr ** np.abs(SEV[:, None] - SEV)
        k, c, kc, cell = self.var
        return sev * (k * same_k + c * same_c + kc * (same_k & same_c)) + cell * np.eye(len(SEV))


def first_pass(s, images):
    """Test every cell equally, on fewer images if the budget is too small."""
    n = min(images, s.budget // (len(s.n) + 10))
    if n < 1 or not s.test(np.arange(len(s.n)), n):
        raise ValueError("budget too small to test every cell")


def grid(s, prior):
    first_pass(s, s.size)
    return candidates(s.mean(), s.n > 0)


def adaptive(s, prior, batch=8):
    """Keep testing the cells whose drop is hardest to tell apart from the threshold."""
    first_pass(s, START)
    while True:
        z = np.abs(s.mean() - T) / np.sqrt(s.noise())
        z[s.n >= s.size] = np.inf
        pick = np.argsort(z, kind="stable")[:batch]
        if not s.test(pick, s.n[pick] + STEP):
            return candidates(s.mean(), s.n > 0)


def strongest_first(s, prior):
    """Test strength 3 everywhere, and a milder strength only if the one above it failed."""
    n = int(0.8 * s.budget // 90)  # the first pass costs 90 per image: 80 cells + 10 classes
    todo = np.flatnonzero(SEV == 3)
    s.test(todo, n)
    for _ in (2, 1):
        failed = todo[s.mean()[todo] >= T - 1e-9]
        todo = np.array([j - 1 for j in failed[np.argsort(-s.mean()[failed], kind="stable")] if s.test([j - 1], n)], int)
    return candidates(s.mean(), s.n > 0)


def posterior(s, prior, k, value=None, noise=None):
    """Gaussian process estimate of every cell, sharing evidence between related cells."""
    value, noise = (s.mean(), s.noise()) if value is None else (value, noise)
    mu = np.asarray(prior.mean)[SEV - 1]
    noise = np.where(s.n > 0, noise, 1e6)  # an untested cell carries no evidence
    a = np.linalg.solve(k + np.diag(noise), np.column_stack([value - mu, k]))
    return mu + k @ a[:, 0], np.sqrt(np.maximum(np.diag(k) - np.einsum("ij,ji->i", k, a[:, 1:]), 1e-9))


def _guided(s, prior, first, score, batch=20):
    k = prior.kernel()
    first_pass(s, first)
    while True:
        m, sd = posterior(s, prior, k)
        v = score(m, sd)
        v[s.n >= s.size] = -np.inf
        pick = np.argsort(-v, kind="stable")[:batch]
        if not s.test(pick, s.n[pick] + STEP):
            return candidates(m, s.n > 0)


def neighbours(s, prior):
    """Test where the threshold is still plausible, using related cells as evidence."""
    return _guided(s, prior, 2, lambda m, sd: 1.96 * sd - np.abs(m - T))


def least_certain(s, prior):
    """Same model, but test wherever the estimate is least certain, ignoring the threshold.

    Inspired by the exploration rule of Attributed Accuracy Assay (Piratla et al., 2021). It is a
    simplified stand-in, not a reproduction of that method.
    """
    return _guided(s, prior, 2, lambda m, sd: sd.copy())


def confidence(s, prior):
    """Equal tests, but rank by the fall in the model's confidence in the true class."""
    first_pass(s, s.size)
    return candidates(prior.conf_slope * s.mean(s.conf) + prior.conf_offset, s.n > 0)


PARTS = ("confidence", "strongest_first", "adaptive", "neighbours")
CHECKS = ("early_check", "late_check")  # optional extras for flaws that spare the strongest version


def hybrid(s, prior, parts=PARTS, batch=20):
    """Any combination of the four ideas. Leaving one out replaces it with the plain version:
    accuracy, all strengths at once, equal tests, and each cell judged only on its own images.

    With strongest_first, `parts` may also hold one check on every middle strength. early_check
    makes it in the first pass. late_check holds back the images for it, searches as usual, then
    tests the middle strengths that were skipped.
    """
    early, late = "early_check" in parts, "late_check" in parts
    near, strong = "neighbours" in parts, "strongest_first" in parts
    sev = s.sev
    k = prior.kernel() if near else None
    start = np.flatnonzero(sev >= (2 if early else 3)) if strong else np.arange(len(s.n))
    held = (sev == 2).sum() if late else 0  # images held back, per image of the first pass
    n = min(2 if near else START, s.budget // (len(start) + s.classes + held))
    if n < 1 or not s.test(start, n):
        raise ValueError("budget too small for the first pass")
    budget = s.budget
    s.budget -= n * held
    while True:
        value, noise = s.mean(), s.noise()
        if "confidence" in parts:
            value = prior.conf_slope * s.mean(s.conf) + prior.conf_offset
            noise = prior.conf_slope ** 2 * s.conf_noise() + prior.conf_error
        m, sd = posterior(s, prior, k, value, noise) if near else (value, np.sqrt(noise))
        allowed = s.n < s.size
        if strong:  # a milder strength is only worth testing if the one above it fails
            open_ = (s.n[1:] > 0)[sev[:-1] < 3] & (m[1:] >= T - 1e-9)[sev[:-1] < 3]
            if early:  # a checked cell stays open whatever the strength above it does
                open_ |= s.n[sev < 3] > 0
            allowed[sev < 3] &= open_
        if "adaptive" in parts:
            v = 1.96 * sd - np.abs(m - T) if near else -np.abs(m - T) / sd
            v[(s.n == 0) & (not near)] = np.inf
        else:
            v = -s.n.astype(float)
        v[~allowed] = -np.inf
        pick = np.argsort(-v, kind="stable")[:batch]
        pick = pick[allowed[pick]]
        if not len(pick) or not s.test(pick, s.n[pick] + STEP):
            if not late:
                return candidates(m, s.n > 0, s.cells)
            late, early, s.budget = False, True, budget  # early keeps the checked cells open
            if not s.test(np.flatnonzero((sev == 2) & (s.n == 0)), n):
                raise RuntimeError("the late check was not held back correctly")


METHODS = {f.__name__: f for f in (grid, adaptive, strongest_first, neighbours, least_certain, confidence)}


def audit_model(method, disc, conf, fresh, budget, share, prior, rng):
    """`method` is a name, or a tuple of hybrid parts. One full audit: search with `share` of the budget, retest with everything left."""
    s = Sampler(disc, round(budget * share), rng, conf)
    found = METHODS[method](s, prior) if isinstance(method, str) else hybrid(s, prior, method)
    kept, extra, n = audit.retest(fresh, found, budget - s.used, rng)
    assert s.used <= s.budget and s.used + extra <= budget
    return kept, {"before": len(found), "used": s.used + extra, "retest_n": n}


def fit_prior(tables, confs):
    """Fit Prior to the development models' discovery images."""
    import torch
    y = np.array([[t.drop(cell) for cell in audit.CELLS] for t in tables])
    n = np.bincount(tables[0].labels).min()
    mean = [float(y[:, SEV == s].mean()) for s in (1, 2, 3)]
    r = torch.tensor(y - np.asarray(mean)[SEV - 1])
    noise = torch.tensor((np.maximum(np.abs(y), 0.05) - y ** 2) / n)
    same = lambda a: torch.tensor(a[:, None] == a, dtype=torch.float64)
    sk, sc, gap = same(COND), same(CLASS), torch.tensor(np.abs(SEV[:, None] - SEV), dtype=torch.float64)
    p = torch.tensor([-5.0, -6.0, -5.0, -7.0, 1.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([p], lr=0.05)
    for _ in range(300):
        v, rho = p[:4].exp(), torch.sigmoid(p[4])
        k = rho ** gap * (v[0] * sk + v[1] * sc + v[2] * sk * sc) + v[3] * torch.eye(len(SEV), dtype=torch.float64)
        dist = torch.distributions.MultivariateNormal(torch.zeros_like(r), k + torch.diag_embed(noise))
        loss = -dist.log_prob(r).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    c = np.array([[a[lab == cl].mean() - b[C.NAMES.index(kn), s - 1, lab == cl].mean() for cl, kn, s in audit.CELLS]
                  for (a, b), lab in zip(confs, [t.labels for t in tables])])
    slope, offset = np.polyfit(c.ravel(), y.ravel(), 1)
    error = float(np.var(y - slope * c - offset))
    return Prior(tuple(mean), tuple(p[:4].exp().tolist()), float(torch.sigmoid(p[4]).detach()), float(slope), float(offset), error)


