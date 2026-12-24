"""Does spending part of the budget on retesting beat spending it all on searching?

Every method gets the same total number of model queries, retest included.

Decision rule, fixed before any results were seen. On the planted models, with random search
sharing clean images, budget 4000 and 60% of it spent on search, retesting wins if
  1. the false alarm share falls, with a 95% interval that excludes zero, and
  2. it finds at most 5 percentage points fewer planted flaws.
All other settings are reported but do not change the verdict.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import audit

BUDGETS = [1000, 2000, 4000]
SEARCH_SHARES = [0.4, 0.6, 0.8]
SEARCHES = ["random", "random_shared", "grid"]
N = 20
STRICT_DROP = 0.30
TRIALS = 200
MAIN = ("random_shared", 4000, 0.6)
MAX_PLANT_LOSS = 0.05


def search(kind, table, budget, rng):
    if kind == "random":
        return audit.random_search(table, budget, N, rng)
    if kind == "random_shared":
        return audit.random_shared(table, budget, N, rng)
    return audit.grid_search(table, budget, rng)


def settings():
    """(search, budget, mode); mode is "none", "strict", or the share of budget spent on search."""
    return [(k, b, m) for k in SEARCHES for b in BUDGETS for m in ["none", "strict", *SEARCH_SHARES]]


def run_model(job):
    """All settings and trials for one model."""
    i, plants, disc, fresh, oracle = job
    truth = audit.oracle_drops(oracle)
    out = {}
    for kind, budget, mode in settings():
        rows = []
        for t in range(TRIALS):
            rng = np.random.default_rng([i, t, budget, SEARCHES.index(kind)])
            limit = budget if isinstance(mode, str) else round(budget * mode)
            claims, used = search(kind, disc, limit, rng)
            found, n = len(claims), 0
            if mode == "strict":
                claims = [c for c in claims if c[1] >= STRICT_DROP - 1e-9]
            elif mode != "none":
                claims, extra, n = audit.retest(fresh, claims, budget - used, rng)
                used += extra
            assert used <= budget
            rows.append({**audit.score(claims, truth, plants), "before": found, "used": used, "retest_n": n})
        out[kind, budget, mode] = {k: float(np.sum([r[k] for r in rows])) for k in rows[0] if k != "optimism"}
    return out


def ratio(models, num, den):
    """Pooled ratio per bootstrap resample of models; element 0 is the estimate itself."""
    a = np.array([[m[num], m[den]] for m in models])
    pick = np.random.default_rng(0).integers(0, len(a), (5000, len(a)))
    s = np.concatenate([a.sum(0)[None], a[pick].sum(1)])
    return np.divide(s[:, 0], s[:, 1], out=np.full(len(s), np.nan), where=s[:, 1] > 0)


def ci(v):
    return None if np.isnan(v[0]) else [float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5]))]


METRICS = {"false_alarm_share": ("false", "claims"), "clear_false_share": ("clear_false", "claims"),
           "real_recall": ("real_found", "real_total"), "plant_recall": ("plants_found", "plants_total")}


def summarise(models):
    out = {f"{k}_per_audit": sum(m[k] for m in models) / len(models) / TRIALS
           for k in ("before", "claims", "false", "real_found", "used", "retest_n")}
    return out | {name: ci(ratio(models, *key)) for name, key in METRICS.items()}


def run(roster, load_table):
    jobs = [(i, plants, *(load_table(name, s) for s in ("discovery", "reserve_a", "oracle")))
            for i, (name, plants) in enumerate(roster)]
    with ProcessPoolExecutor(5) as pool:
        per_model = list(pool.map(run_model, jobs))
    planted = [m for m, (_, p) in zip(per_model, roster) if p]
    clean = [(name, m) for m, (name, p) in zip(per_model, roster) if not p]

    results = []
    for key in settings():
        kind, budget, mode = key
        r = {"search": kind, "budget": budget, "mode": mode if isinstance(mode, str) else "retest",
             "search_share": None if isinstance(mode, str) else mode,
             "planted": summarise([m[key] for m in planted]),
             "clean": {name: summarise([m[key]]) for name, m in clean}}
        if mode != "none":  # paired: the same resampled models on both sides
            base = (kind, budget, "none")
            r["change_vs_no_retest"] = {
                name: ci(ratio([m[key] for m in planted], *METRICS[name])
                         - ratio([m[base] for m in planted], *METRICS[name])) for name in METRICS}
        results.append(r)

    main = next(r for r in results if (r["search"], r["budget"], r["search_share"]) == MAIN)["change_vs_no_retest"]
    verdict = {"false_alarms_fell": main["false_alarm_share"][2] < 0,
               "plant_loss_ok": main["plant_recall"][0] >= -MAX_PLANT_LOSS}
    verdict["retest_wins"] = all(verdict.values())
    report = {"trials": TRIALS, "images_per_random_test": N, "strict_drop": STRICT_DROP,
              "main_comparison": {"search": MAIN[0], "budget": MAIN[1], "search_share": MAIN[2],
                                  "change": main, "verdict": verdict}, "results": results}
    Path("results").mkdir(exist_ok=True)
    Path("results/retest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    pct = lambda v: "n/a" if v is None else f"{v[0]:.0%} [{v[1]:.0%}, {v[2]:.0%}]"
    for r in results:
        p = r["planted"]
        print(f"{r['search']:<13} {r['budget']} {r['mode']:<6} {r['search_share'] or '':<3} "
              f"claims {p['before_per_audit']:.1f}->{p['claims_per_audit']:.1f} n {p['retest_n_per_audit']:.0f} "
              f"false {pct(p['false_alarm_share'])} clear {pct(p['clear_false_share'])} "
              f"plants {pct(p['plant_recall'])} real {pct(p['real_recall'])}")
    print(json.dumps(report["main_comparison"], indent=1))
