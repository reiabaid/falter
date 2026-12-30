"""Compare the search methods one by one on the development models.

This picks settings, so its numbers are optimistic. They are not the final test.

Rules fixed before any results were seen, all on the planted models at budget 4000:
  reference  grid search with 40% of the budget, then a retest
  settings   per method, the search share that finds the most real weaknesses while its false
             alarm share is at most 3 points above the reference (if none is, the fewest false alarms)
  qualifies  finds at least 2 points more real weaknesses than the reference, same false alarm limit
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import audit, methods
from .searches import METRICS, ci, ratio

BUDGETS = [4000, 2000]
SHARES = [0.4, 0.6, 0.8]
TRIALS = 100
REFERENCE = ("grid", 0.4)
FALSE_MARGIN, MIN_GAIN = 0.03, 0.02


def run_job(job):
    method, i, plants, disc, conf, fresh, oracle, prior = job
    truth, out = audit.oracle_drops(oracle), {}
    for budget in BUDGETS:
        for share in SHARES:
            rows = []
            for t in range(TRIALS):
                rng = np.random.default_rng([i, t, budget, 7])  # same images for every method
                kept, info = methods.audit_model(method, disc, conf, fresh, budget, share, prior, rng)
                rows.append(audit.score(kept, truth, plants) | info)
            out[budget, share] = {k: float(np.sum([r[k] for r in rows])) for k in rows[0] if k != "optimism"}
    return method, i, out


def summarise(models):
    out = {f"{k}_per_audit": sum(m[k] for m in models) / len(models) / TRIALS
           for k in ("before", "claims", "false", "real_found", "used", "retest_n")}
    return out | {name: ci(ratio(models, *key)) for name, key in METRICS.items()}


def run(roster, load_table, load_conf):
    data = [(plants, load_table(n, "discovery"), load_conf(n), load_table(n, "reserve_a"), load_table(n, "oracle"))
            for n, plants in roster]
    prior = methods.fit_prior([d[1] for d in data], [d[2] for d in data])
    print(prior, flush=True)
    # slowest methods first, so the workers stay evenly loaded
    order = ["neighbours", "least_certain", "adaptive", "grid", "strongest_first", "confidence"]
    jobs = [(m, i, *d, prior) for m in order for i, d in enumerate(data)]
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"  # inherited by the workers
    with ProcessPoolExecutor(8) as pool:
        got = {(m, i): out for m, i, out in pool.map(run_job, jobs)}

    planted = [i for i, (_, p) in enumerate(roster) if p]
    pick = lambda m, b, s: [got[m, i][b, s] for i in planted]
    change = lambda m, b, s, name: ci(ratio(pick(m, b, s), *METRICS[name])
                                      - ratio(pick(REFERENCE[0], b, REFERENCE[1]), *METRICS[name]))
    results = [{"method": m, "budget": b, "search_share": s, "planted": summarise(pick(m, b, s)),
                "clean": {roster[i][0]: summarise([got[m, i][b, s]]) for i in range(len(roster)) if i not in planted},
                "change_vs_reference": {name: change(m, b, s, name) for name in METRICS}}
               for m in methods.METHODS for b in BUDGETS for s in SHARES]
    chosen = {}
    for m in methods.METHODS:
        rows = [r for r in results if r["method"] == m and r["budget"] == BUDGETS[0]]
        ok = [r for r in rows if r["change_vs_reference"]["false_alarm_share"][0] <= FALSE_MARGIN]
        best = (max(ok, key=lambda r: r["planted"]["real_recall"][0]) if ok
                else min(rows, key=lambda r: r["planted"]["false_alarm_share"][0]))
        gain = best["change_vs_reference"]["real_recall"][0]
        chosen[m] = {"search_share": best["search_share"], "real_recall_gain": gain,
                     "false_alarms_ok": bool(ok), "qualifies": bool(ok) and gain >= MIN_GAIN}
    report = {"trials": TRIALS, "reference": {"method": REFERENCE[0], "search_share": REFERENCE[1]},
              "prior": asdict(prior), "chosen": chosen, "results": results}
    Path("results/methods_dev.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    pct = lambda v: "n/a" if v is None else f"{v[0]:.0%} [{v[1]:.0%}, {v[2]:.0%}]"
    for r in results:
        p = r["planted"]
        print(f"{r['method']:<15} {r['budget']} {r['search_share']} claims {p['before_per_audit']:.1f}->{p['claims_per_audit']:.1f} "
              f"n {p['retest_n_per_audit']:.0f} false {pct(p['false_alarm_share'])} real {pct(p['real_recall'])} plants {pct(p['plant_recall'])}")
    print(json.dumps(chosen, indent=1))
