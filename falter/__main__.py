"""python -m falter train | tables | baseline | retest | methods | hybrid | final | middle | middle-final | labels

Add --new to train and tables to use the final test's models. Add --group a, b or c to train, tables
and final to repeat the final test on other images or another kind of model (see groups.py).
Groups d and e are the new models for middle-final (see middle.py).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import ablation, audit, develop, final, groups, labels, middle, searches
from .data import CLASSES
from .train import MODELS, make_plants, train_one

ART = Path("artifacts")
PLANTED, CLEAN = 6, 3
BUDGETS = [250, 500, 1000, 2000, 4000]
SIZES = [10, 20, 50, 100]
DEFAULT_BUDGET, DEFAULT_N = 2000, 20
TRIALS = 200


def roster():
    return ([(f"planted_{i}", i, make_plants(i)) for i in range(PLANTED)]
            + [(f"clean_{i}", 100 + i, []) for i in range(CLEAN)])


def tables(device, models, dataset="cifar10", arch="resnet"):
    for name, _, _ in models:
        model = MODELS[arch]().to(device)
        model.load_state_dict(torch.load(ART / "models" / f"{name}.pt", map_location=device, weights_only=True))
        for split in ("discovery", "oracle", "reserve_a"):
            out = ART / "tables" / f"{name}_{split}.npz"
            if out.exists() and out.stat().st_mtime > (ART / "models" / f"{name}.pt").stat().st_mtime:
                continue
            t = audit.build_table(model, split, device, dataset)
            (ART / "tables").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, labels=t.labels, clean=t.clean, shifted=t.shifted)
        out = ART / "tables" / f"{name}_discovery_conf.npz"
        if not (out.exists() and out.stat().st_mtime > (ART / "models" / f"{name}.pt").stat().st_mtime):
            clean, shifted = audit.build_confidence(model, "discovery", load_table(name, "discovery"), device, dataset)
            np.savez_compressed(out, clean=clean, shifted=shifted)
        print(f"{name}: tables saved", flush=True)


def load_table(name, split):
    z = np.load(ART / "tables" / f"{name}_{split}.npz")
    return audit.Table(z["labels"], z["clean"], z["shifted"])


def load_conf(name):
    z = np.load(ART / "tables" / f"{name}_discovery_conf.npz")
    return z["clean"], z["shifted"]


def ratio_ci(rows, num, den, seed=0):
    """Pooled ratio, with a 95% bootstrap interval over models (not over trials)."""
    a = np.array([[sum(r[num] for r in m), sum(r[den] for r in m)] for m in rows], float)
    if a[:, 1].sum() == 0:
        return None
    pick = np.random.default_rng(seed).integers(0, len(a), (5000, len(a)))
    s = a[pick].sum(1)
    s = s[s[:, 1] > 0]
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return [float(a[:, 0].sum() / a[:, 1].sum()), float(lo), float(hi)]


def baseline():
    models = []
    for name, _, plants in roster():
        meta = json.loads((ART / "models" / f"{name}.json").read_text())
        assert meta["plants"] == plants, f"{name} was trained with different plants"
        oracle = load_table(name, "oracle")
        truth = audit.oracle_drops(oracle)
        planted = {(p["class"], p["condition"], s) for p in plants for s in audit.PLANT_SEVERITIES}
        info = {"name": name, "clean_accuracy": float(oracle.clean.mean()),
                "real_cells": sum(d >= audit.REAL_DROP for d in truth.values()),
                "real_unplanted": sum(d >= audit.REAL_DROP for c, d in truth.items() if c not in planted),
                "plants": [{"weakness": f"{CLASSES[p['class']]} + {p['condition']}",
                            "oracle_drop": [truth[(p["class"], p["condition"], s)] for s in (1, 2, 3)]}
                           for p in plants]}
        models.append((name, plants, truth, load_table(name, "discovery"), info))

    settings = sorted({(b, DEFAULT_N) for b in BUDGETS} | {(DEFAULT_BUDGET, n) for n in SIZES})
    results = []
    for budget, n in settings:
        rows = {"planted": [], "clean": []}
        for i, (name, plants, truth, disc, _) in enumerate(models):
            runs = []
            for t in range(TRIALS):
                rng = np.random.default_rng([i, t, budget, n])
                claims, used = audit.random_search(disc, budget, n, rng)
                assert used <= budget
                runs.append(audit.score(claims, truth, plants))
            rows["planted" if plants else "clean"].append(runs)
        out = {"budget": budget, "images_per_cell": n}
        for kind, r in rows.items():
            flat = [x for m in r for x in m]
            opt = [x["optimism"] for x in flat if x["optimism"] is not None]
            out[kind] = {"claims_per_run": float(np.mean([x["claims"] for x in flat])),
                         "false_per_run": float(np.mean([x["false"] for x in flat])),
                         "false_alarm_share": ratio_ci(r, "false", "claims"),
                         "clear_false_share": ratio_ci(r, "clear_false", "claims"),
                         "real_recall": ratio_ci(r, "real_found", "real_total"),
                         "plant_recall": ratio_ci(r, "plants_found", "plants_total"),
                         "optimism": float(np.mean(opt)) if opt else None}
        results.append(out)
    report = {"real_drop": audit.REAL_DROP, "trials": TRIALS, "cells": len(audit.CELLS),
              "models": [m[-1] for m in models], "random_search": results}
    Path("results").mkdir(exist_ok=True)
    Path("results/random_search.json").write_text(json.dumps(report, indent=2))
    pct = lambda v: "n/a" if v is None else f"{v[0]:.0%} [{v[1]:.0%}, {v[2]:.0%}]"
    for m in report["models"]:
        print(m)
    for r in results:
        for kind in ("planted", "clean"):
            k = r[kind]
            print(f"budget {r['budget']:>4} n {r['images_per_cell']:>3} {kind:<7} claims {k['claims_per_run']:.1f} "
                  f"false {k['false_per_run']:.1f} share {pct(k['false_alarm_share'])} clear {pct(k['clear_false_share'])} "
                  f"plants {pct(k['plant_recall'])} real {pct(k['real_recall'])} optimism {k['optimism']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="falter")
    ap.add_argument("step", choices=["train", "tables", "baseline", "retest", "methods", "hybrid", "final", "middle", "middle-final", "labels"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--only")
    ap.add_argument("--new", action="store_true")
    ap.add_argument("--group", choices=groups.ALL)
    a = ap.parse_args()
    models = groups.roster(a.group) if a.group else final.roster() if a.new else roster()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = a.epochs or (groups.ALL[a.group]["epochs"] if a.group else None)
    if a.step == "train":
        for name, seed, plants in models:
            if not a.only or a.only == name:
                train_one(name, seed, plants, ART / "models", epochs, dev, **groups.options(a.group))
    elif a.step == "tables":
        tables(dev, models, **groups.options(a.group))
    elif a.step == "baseline":
        baseline()
    elif a.step == "retest":
        searches.run([(name, plants) for name, _, plants in roster()], load_table)
    elif a.step == "hybrid":
        ablation.run([(name, plants) for name, _, plants in roster()], load_table, load_conf)
    elif a.step == "final":
        if a.group in groups.MIDDLE:
            raise SystemExit("groups d and e are for middle-final")
        out = Path(f"results/final_{a.group}.json") if a.group else None
        final.run(load_table, load_conf, [(n, p) for n, _, p in models] if a.group else None, out)
    elif a.step == "middle":
        rosters = {"development": roster(), "final": final.roster(), **{f"group {g}": groups.roster(g) for g in groups.GROUPS}}
        middle.run({k: [(n, p) for n, _, p in r] for k, r in rosters.items()}, load_table, load_conf)
    elif a.step == "labels":
        labels.run()
    elif a.step == "middle-final":
        middle.run_final({g: [(n, p) for n, _, p in groups.roster(g)] for g in groups.MIDDLE}, load_table, load_conf)
    else:
        develop.run([(name, plants) for name, _, plants in roster()], load_table, load_conf)
