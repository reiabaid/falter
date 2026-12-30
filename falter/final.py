"""The final test: frozen methods, once, on models that no setting was chosen on.

Decision rule, fixed before the new models were trained. On the 6 new planted models at budget
4000, the hybrid wins if it
  1. finds at least 5 points more of all real weaknesses than grid search plus a retest, with a
     95% interval above zero,
  2. has a false alarm share at most 3 points higher, and
  3. finds more real weaknesses than the best single method; otherwise the simpler one is preferred.
The hybrid with all four parts is also reported, but has no say in the verdict.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import audit, methods
from .searches import METRICS, ci, ratio
from .train import make_plants

PLANTED, CLEAN = 6, 3
KINDS = ("strong", "mild", "middle")
MILD_FRACTION = 0.5  # chosen on practice models, before the new models were trained
BUDGETS, TRIALS = [4000, 2000], 200
MIN_GAIN, FALSE_MARGIN = 0.05, 0.03
OUT = Path("results/final.json")


def new_plants(seed):
    """One strong flaw, one mild flaw, and one that only affects the middle strength."""
    extra = {"strong": {}, "mild": {"fraction": MILD_FRACTION}, "middle": {"severities": [2]}}
    return [p | {"kind": k} | extra[k] for p, k in zip(make_plants(seed), KINDS)]


def roster():
    return ([(f"new_planted_{i}", 200 + i, new_plants(200 + i)) for i in range(PLANTED)]
            + [(f"new_clean_{i}", 300 + i, []) for i in range(CLEAN)])


def run_job(job):
    method, share, budget, i, plants, disc, conf, fresh, oracle, prior = job
    truth, rows = audit.oracle_drops(oracle), []
    for t in range(TRIALS):
        rng = np.random.default_rng([i, t, budget, 11])  # same images for every method
        kept, info = methods.audit_model(method, disc, conf, fresh, budget, share, prior, rng)
        kinds = {f"found_{p['kind']}": audit.score(kept, truth, [p])["plants_found"] for p in plants}
        rows.append(audit.score(kept, truth, plants) | info | kinds)
    return {k: float(np.sum([r[k] for r in rows])) for k in rows[0] if k != "optimism"}


def run(load_table, load_conf, names=None, out=None):
    """`names` lists (model, plants), planted models first. Defaults to the CIFAR-10 final test."""
    out = out or OUT
    if out.exists():
        raise SystemExit(f"{out} exists. The final test is meant to be run once.")
    frozen = json.loads(Path("results/hybrid_dev.json").read_text())["frozen"]
    prior = methods.Prior(**{k: tuple(v) if isinstance(v, list) else v for k, v in frozen["prior"].items()})
    contenders = {"grid": (frozen["reference"]["method"], frozen["reference"]["search_share"]),
                  "best_single": (frozen["best_single"]["method"], frozen["best_single"]["search_share"]),
                  "hybrid": (tuple(frozen["hybrid"]["parts"]), frozen["hybrid"]["search_share"]),
                  "hybrid_all_parts": (methods.PARTS, 0.6)}
    names = names or [(n, p) for n, _, p in roster()]
    data = [(p, load_table(n, "discovery"), load_conf(n), load_table(n, "reserve_a"), load_table(n, "oracle"))
            for n, p in names]
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    keys = [(c, b) for c in contenders for b in BUDGETS]
    with ProcessPoolExecutor(8) as pool:
        got = list(pool.map(run_job, [(*contenders[c], b, i, *d, prior) for c, b in keys for i, d in enumerate(data)]))
    models = {k: got[j * len(data):(j + 1) * len(data)] for j, k in enumerate(keys)}

    def share(c, b, metric):
        return ratio(models[c, b][:PLANTED], *METRICS[metric])

    results = []
    for c, b in keys:
        m = models[c, b][:PLANTED]
        results.append({
            "method": c, "budget": b, "claims_per_audit": sum(x["claims"] for x in m) / PLANTED / TRIALS,
            **{k: ci(share(c, b, k)) for k in METRICS},
            "found_by_kind": {k: sum(x[f"found_{k}"] for x in m) / PLANTED / TRIALS for k in KINDS},
            "change_vs_grid": {k: ci(share(c, b, k) - share("grid", b, k)) for k in METRICS},
            "change_vs_best_single": {k: ci(share(c, b, k) - share("best_single", b, k)) for k in METRICS},
            "each_model": {names[i][0]: {k: (x[n] / x[d] if x[d] else None) for k, (n, d) in METRICS.items()}
                           | {"claims_per_audit": x["claims"] / TRIALS} for i, x in enumerate(models[c, b])}})
    main = next(r for r in results if (r["method"], r["budget"]) == ("hybrid", BUDGETS[0]))
    gain, false = main["change_vs_grid"]["real_recall"], main["change_vs_grid"]["false_alarm_share"]
    verdict = {"finds_enough_more": gain[0] >= MIN_GAIN and gain[1] > 0,
               "false_alarms_ok": false[0] <= FALSE_MARGIN,
               "beats_best_single": main["change_vs_best_single"]["real_recall"][0] > 0}
    verdict["hybrid_wins"] = all(verdict.values())
    truths = [audit.oracle_drops(d[4]) for d in data]
    info = [{"name": n, "clean_accuracy": float(d[4].clean.mean()), "real": sum(v >= audit.REAL_DROP for v in t.values()),
             "plants": [p | {"oracle_drop": [t[p["class"], p["condition"], s] for s in (1, 2, 3)]} for p in pl]}
            for (n, pl), d, t in zip(names, data, truths)]
    out.write_text(json.dumps({"trials": TRIALS, "verdict": verdict, "contenders": contenders, "models": info,
                               "results": results}, indent=2), encoding="utf-8")
    pct = lambda v: f"{v[0]:.1%} [{v[1]:.1%}, {v[2]:.1%}]"
    for x in info:
        print(x["name"], f"{x['clean_accuracy']:.3f}", "real", x["real"],
              [(p["kind"], p["condition"], [round(v, 2) for v in p["oracle_drop"]]) for p in x["plants"]])
    for r in results:
        print(f"{r['method']:<17}{r['budget']} claims {r['claims_per_audit']:.1f} false {pct(r['false_alarm_share'])} real {pct(r['real_recall'])} "
              f"plants {pct(r['plant_recall'])} {r['found_by_kind']} | vs grid real {pct(r['change_vs_grid']['real_recall'])} "
              f"false {pct(r['change_vs_grid']['false_alarm_share'])} | vs single real {pct(r['change_vs_best_single']['real_recall'])}")
    print(json.dumps(verdict, indent=1))
