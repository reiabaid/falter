"""Can the hybrid also catch flaws that show at a milder strength but not at the strongest?

Two versions are compared with the frozen hybrid on every model trained so far, at budget 4000.
All settings of the hybrid stay as they were. See `hybrid` in methods.py for the two checks.

Decision rule, fixed before any results were seen. A version passes if, over all models together, it
  1. finds at least 75% of the hidden flaws (real weaknesses whose strongest version is not real),
  2. finds at most 2 points fewer of all other real weaknesses, and
  3. has a false alarm share at most 1 point higher.
If both pass, the one that finds more of the other real weaknesses is chosen. If none does, the
hybrid stays as it is.

The final test (`run_final`) repeats this once for the chosen version on 18 new CIFAR-10 models:
groups d (ResNet) and e (transformer) in groups.py. The verdict was fixed before they were trained:
the version succeeds if it meets the same three limits over all 18 models together. With fewer than
6 hidden flaws, the result is inconclusive. The win rule in final.py is also applied to the planted
models of each group, for information only.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import audit, final, methods

BUDGET, TRIALS = 4000, 100
MIN_HIDDEN, MAX_LOSS, MAX_FALSE = 0.75, 0.02, 0.01
RATIOS = {"hidden_found": ("hidden", "hidden_total"), "other_real_found": ("other", "other_total"),
          "false_alarm_share": ("false", "claims")}
OUT, FINAL_OUT = Path("results/middle_dev.json"), Path("results/middle_final.json")
FINAL_TRIALS, MIN_FLAWS = 200, 6


def hidden_cells(truth):
    """True for each real cell whose class and condition is not real at the strongest version."""
    real = np.array([truth[c] >= audit.REAL_DROP for c in audit.CELLS])
    return real & ~real[np.arange(len(real)) // 3 * 3 + 2]


def run_job(job):
    parts, share, trials, i, disc, conf, fresh, oracle, prior = job
    truth = audit.oracle_drops(oracle)
    real, hidden = np.array([truth[c] >= audit.REAL_DROP for c in audit.CELLS]), hidden_cells(truth)
    hits = np.zeros(len(real))
    for t in range(trials):
        rng = np.random.default_rng([i, t, BUDGET, 13])  # same images for every version
        for cell, _ in methods.audit_model(parts, disc, conf, fresh, BUDGET, share, prior, rng)[0]:
            hits[audit.CELLS.index(cell)] += 1
    return {"hidden": hits[hidden].sum(), "hidden_total": hidden.sum() * trials,
            "other": hits[real & ~hidden].sum(), "other_total": (real & ~hidden).sum() * trials,
            "false": hits[~real].sum(), "claims": hits.sum()}


def summary(rows, base, ratios=RATIOS):
    """Pooled ratios and their change from `base`, with 95% bootstrap intervals over models."""
    pick = np.random.default_rng(0).integers(0, len(rows), (2000, len(rows)))
    pick = np.concatenate([np.arange(len(rows))[None], pick])
    out = {}
    for name, (top, bottom) in ratios.items():
        def ratio(rs):
            a, b = (np.array([r[k] for r in rs], float)[pick].sum(1) for k in (top, bottom))
            return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)
        for key, v in ((name, ratio(rows)), (name + "_change", ratio(rows) - ratio(base))):
            out[key] = None if np.isnan(v[0]) else [float(v[0]), *np.nanpercentile(v[1:], [2.5, 97.5]).tolist()]
    return out


def load_frozen():
    frozen = json.loads(Path("results/hybrid_dev.json").read_text())["frozen"]
    prior = methods.Prior(**{k: tuple(v) if isinstance(v, list) else v for k, v in frozen["prior"].items()})
    return frozen, prior, tuple(frozen["hybrid"]["parts"]), frozen["hybrid"]["search_share"]


def audit_all(versions, names, prior, trials, load_table, load_conf):
    """{version: [counts for each model]}, for versions given as {name: (method, search share)}."""
    data = [(load_table(n, "discovery"), load_conf(n), load_table(n, "reserve_a"), load_table(n, "oracle"))
            for n in names]
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    with ProcessPoolExecutor(6) as pool:
        got = list(pool.map(run_job, [(m, share, trials, i, *d, prior)
                                      for m, share in versions.values() for i, d in enumerate(data)]))
    return {v: got[j * len(data):(j + 1) * len(data)] for j, v in enumerate(versions)}, data


def check_limits(r):
    """The three limits, from a version's summary."""
    return {"hidden_ok": r["hidden_found"] is not None and r["hidden_found"][0] >= MIN_HIDDEN,
            "other_real_ok": r["other_real_found_change"][0] >= -MAX_LOSS,
            "false_alarms_ok": r["false_alarm_share_change"][0] <= MAX_FALSE}


def run(rosters, load_table, load_conf):
    _, prior, parts, share = load_frozen()
    versions = {"hybrid": parts} | {c: (*parts, c) for c in methods.CHECKS}
    names = [(g, n) for g, r in rosters.items() for n, _ in r]
    models, _ = audit_all({v: (p, share) for v, p in versions.items()}, [n for _, n in names], prior, TRIALS,
                          load_table, load_conf)

    # planted and unplanted models are also shown apart, and each set of models on its own
    subsets = {"all": range(len(names)),
               "unplanted": [i for i, (_, n) in enumerate(names) if "clean" in n],
               **{g: [i for i, (h, _) in enumerate(names) if h == g] for g in rosters}}
    results = {v: {s: summary([m[i] for i in idx], [models["hybrid"][i] for i in idx]) for s, idx in subsets.items()}
               for v, m in models.items()}
    passed = {v: check_limits(results[v]["all"]) for v in methods.CHECKS}
    ok = [v for v in passed if all(passed[v].values())]
    chosen = max(ok, key=lambda v: results[v]["all"]["other_real_found"][0]) if ok else None
    OUT.write_text(json.dumps({
        "budget": BUDGET, "trials": TRIALS, "search_share": share, "versions": versions, "passed": passed,
        "chosen": chosen, "results": results,
        "each_model": {v: {n: {k: float(x) for k, x in m.items()} for (_, n), m in zip(names, rows)}
                       for v, rows in models.items()}}, indent=2), encoding="utf-8")
    pct = lambda v: "none" if v is None else f"{v[0]:.1%} [{v[1]:.1%}, {v[2]:.1%}]"
    for s in subsets:
        print(f"{s} ({len(subsets[s])} models)")
        for v in versions:
            print(f"  {v:<12}" + "  ".join(f"{k} {pct(x)}" for k, x in results[v][s].items()
                                           if v != "hybrid" or not k.endswith("change")))
    print(json.dumps({"passed": passed, "chosen": chosen}, indent=1))


def run_final(rosters, load_table, load_conf, out=None):
    """`rosters` is {group: [(model, plants), ...]}."""
    out = out or FINAL_OUT
    if out.exists():
        raise SystemExit(f"{out} exists. The final test is meant to be run once.")
    frozen, prior, parts, share = load_frozen()
    chosen = json.loads(OUT.read_text())["chosen"]
    versions = {"grid": (frozen["reference"]["method"], frozen["reference"]["search_share"]),
                "best_single": (frozen["best_single"]["method"], frozen["best_single"]["search_share"]),
                "hybrid": (parts, share), chosen: ((*parts, chosen), share)}
    names = [(g, n, p) for g, r in rosters.items() for n, p in r]
    models, data = audit_all(versions, [n for _, n, _ in names], prior, FINAL_TRIALS, load_table, load_conf)
    for rows in models.values():
        for m in rows:
            m |= {"real": m["hidden"] + m["other"], "real_total": m["hidden_total"] + m["other_total"]}
    ratios = RATIOS | {"real_found": ("real", "real_total")}
    planted = {g: [i for i, (h, _, p) in enumerate(names) if h == g and p] for g in rosters}
    subsets = {"all": list(range(len(names))), "unplanted": [i for i, (_, _, p) in enumerate(names) if not p],
               **{f"{g} planted": idx for g, idx in planted.items()}}
    # change from each other method, so the win rule can be read off
    results = {s: {v: {b: summary([models[v][i] for i in idx], [models[b][i] for i in idx], ratios)
                       for b in versions if b != v} for v in versions} for s, idx in subsets.items()}

    flaws = int(sum(m["hidden_total"] for m in models["hybrid"]) / FINAL_TRIALS)
    limits = check_limits(results["all"][chosen]["hybrid"])
    verdict = {"hidden_flaws": flaws, **limits,
               "result": "inconclusive" if flaws < MIN_FLAWS else "success" if all(limits.values()) else "failure"}
    win_rule = {}
    for g in rosters:
        for v in ("hybrid", chosen):
            grid, single = (results[f"{g} planted"][v][b] for b in ("grid", "best_single"))
            rule = {"finds_enough_more": grid["real_found_change"][0] >= final.MIN_GAIN and grid["real_found_change"][1] > 0,
                    "false_alarms_ok": grid["false_alarm_share_change"][0] <= final.FALSE_MARGIN,
                    "beats_best_single": single["real_found_change"][0] > 0}
            win_rule[f"{g} {v}"] = rule | {"wins": all(rule.values())}
    info = []
    for (g, n, p), d in zip(names, data):
        t = audit.oracle_drops(d[3])
        info.append({"name": n, "clean_accuracy": float(d[3].clean.mean()), "hidden": [
            {"class": c[0], "condition": c[1], "severity": c[2], "oracle_drop": t[c]}
            for c, h in zip(audit.CELLS, hidden_cells(t)) if h],
            "plants": [x | {"oracle_drop": [t[x["class"], x["condition"], s] for s in (1, 2, 3)]} for x in p]})
    out.write_text(json.dumps({
        "budget": BUDGET, "trials": FINAL_TRIALS, "chosen": chosen, "versions": versions, "verdict": verdict,
        "win_rule": win_rule, "results": results, "models": info,
        "each_model": {v: {n: {k: float(x) for k, x in m.items()} for (_, n, _), m in zip(names, rows)}
                       for v, rows in models.items()}}, indent=2), encoding="utf-8")
    pct = lambda v: "none" if v is None else f"{v[0]:.1%} [{v[1]:.1%}, {v[2]:.1%}]"
    for x in info:
        print(x["name"], f"{x['clean_accuracy']:.3f}", "hidden", [(h["class"], h["condition"], h["severity"],
              round(h["oracle_drop"], 2)) for h in x["hidden"]])
    for s in subsets:
        print(f"{s} ({len(subsets[s])} models)")
        for v in versions:
            r = results[s][v]
            print(f"  {v:<12}" + "  ".join(f"{k} {pct(x)}" for k, x in next(iter(r.values())).items()
                                           if not k.endswith("change")))
            if v == chosen:
                for b in r:
                    print(f"    vs {b:<12}" + "  ".join(f"{k} {pct(x)}" for k, x in r[b].items() if k.endswith("change")))
    print(json.dumps({"verdict": verdict, "win_rule": win_rule}, indent=1))
