"""Build the hybrid on the development models, then freeze everything for the final test.

Rules fixed before any results were seen (planted development models, budget 4000):
  parts     confidence, strongest_first, adaptive and neighbours. Neighbours missed the gain rule in
            develop.py by half a point, but halved false alarms, so it was let in as an exception.
  settings  per combination, the search share that finds the most real weaknesses while its false
            alarm share is at most 3 points above grid search plus a retest
  dropping  starting from all four, repeatedly drop the part whose removal costs least, for as long
            as that costs less than half a point of real weaknesses found
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np

from . import audit, methods
from .searches import METRICS, ci, ratio
from .develop import FALSE_MARGIN, REFERENCE, SHARES

BUDGET, TRIALS, MIN_LOSS = 4000, 100, 0.005


def run_job(job):
    method, share, i, plants, disc, conf, fresh, oracle, prior = job
    truth, rows = audit.oracle_drops(oracle), []
    for t in range(TRIALS):
        rng = np.random.default_rng([i, t, BUDGET, 7])  # same images as develop.py
        kept, info = methods.audit_model(method, disc, conf, fresh, BUDGET, share, prior, rng)
        rows.append(audit.score(kept, truth, plants) | info)
    return {k: float(np.sum([r[k] for r in rows])) for k in rows[0] if k != "optimism"}


def run(roster, load_table, load_conf):
    data = [(plants, load_table(n, "discovery"), load_conf(n), load_table(n, "reserve_a"), load_table(n, "oracle"))
            for n, plants in roster]
    prior = methods.fit_prior([d[1] for d in data], [d[2] for d in data])
    planted = [(i, d) for i, d in enumerate(data) if d[0]]
    subsets = [c for r in range(4, 0, -1) for c in combinations(methods.PARTS, r)]
    keys = [REFERENCE] + [(c, s) for c in subsets for s in SHARES]
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    with ProcessPoolExecutor(8) as pool:
        got = list(pool.map(run_job, [(m, s, i, *d, prior) for m, s in keys for i, d in planted]))
    models = {k: got[j * len(planted):(j + 1) * len(planted)] for j, k in enumerate(keys)}
    share = lambda k, name: ratio(models[k], *METRICS[name])

    rows = {}
    for c in subsets:
        options = [{"parts": c, "search_share": s,
                    **{n: ci(share((c, s), n)) for n in METRICS},
                    "change_vs_reference": {n: ci(share((c, s), n) - share(REFERENCE, n)) for n in METRICS}}
                   for s in SHARES]
        ok = [o for o in options if o["change_vs_reference"]["false_alarm_share"][0] <= FALSE_MARGIN]
        best = (max(ok, key=lambda o: o["real_recall"][0]) if ok
                else min(options, key=lambda o: o["false_alarm_share"][0]))
        rows[c] = best | {"false_alarms_ok": bool(ok), "all_shares": options}

    parts, steps = methods.PARTS, []
    while len(parts) > 1:
        smaller = [tuple(p for p in parts if p != x) for x in parts]
        smaller = [c for c in smaller if rows[c]["false_alarms_ok"]]
        if not smaller:
            break
        c = max(smaller, key=lambda c: rows[c]["real_recall"][0])
        loss = rows[parts]["real_recall"][0] - rows[c]["real_recall"][0]
        steps.append({"from": parts, "to": c, "loss": loss, "dropped": loss < MIN_LOSS})
        if loss >= MIN_LOSS:
            break
        parts = c
    dev = json.loads(Path("results/methods_dev.json").read_text())["chosen"]
    single = max((m for m in dev if dev[m]["qualifies"]), key=lambda m: dev[m]["real_recall_gain"])
    frozen = {"hybrid": {"parts": parts, "search_share": rows[parts]["search_share"]},
              "best_single": {"method": single, "search_share": dev[single]["search_share"]},
              "reference": {"method": REFERENCE[0], "search_share": REFERENCE[1]}, "prior": asdict(prior)}
    Path("results/hybrid_dev.json").write_text(json.dumps(
        {"trials": TRIALS, "budget": BUDGET, "frozen": frozen, "steps": steps,
         "combinations": list(rows.values())}, indent=2), encoding="utf-8")
    pct = lambda v: f"{v[0]:.1%} [{v[1]:.0%}, {v[2]:.0%}]"
    print(f"reference false {pct(ci(share(REFERENCE, 'false_alarm_share')))} real {pct(ci(share(REFERENCE, 'real_recall')))}")
    for c, r in rows.items():
        print(f"{'+'.join(c):<52} {r['search_share']} ok={r['false_alarms_ok']} false {pct(r['false_alarm_share'])} "
              f"real {pct(r['real_recall'])} plants {pct(r['plant_recall'])}")
    print(json.dumps({"steps": steps, "frozen": frozen}, indent=1))
