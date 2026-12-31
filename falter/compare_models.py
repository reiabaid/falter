"""Find where a new version of your image classifier got worse, even if its average went up.

    result = falter.compare(old_model, new_model, "photos/", facts="photos.csv")

Both models see exactly the same photos. They are compared on each class as a whole, on each value of the facts you
give (see facts.py), and on each class under artificial conditions (see scanner.py). Half of each class's photos are
used to look for changes of 10 points or more, and only the other half decides what is reported:

  Confirmed  even the low end of the measured range (a 95% bound) is a change of 10 points or more
  Likely     the measured change is 10 points or more, but the low end of its range is below 10
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import audit, conditions as C
from .facts import (MIN_SIDE, burst_units, clean_pass, day_hint, halve, join_days, per_burst, read_facts, same_looking, take_groups,
                    too_alike)
from .scanner import Report, accuracy_warnings, drop_range, load_images, make_runner, pictures_of, whole_points

LIMIT = 0.10
SEARCH = 40     # photos per class, artificial condition and strength in the search
RETEST = 250    # the most photos used to retest one of those
SCREEN = 0.5    # share of the limit that a change must reach in the search to be retested


@dataclass
class Change:
    class_name: str
    where: str              # "all photos", "light = night" or "blur, strength 3"
    kind: str               # class, fact or condition
    label: str              # Confirmed or Likely
    change: float           # new accuracy minus old, on the retest half
    low: float              # range of the size of the change, in its own direction: 95% bounds on either side
    high: float
    old_accuracy: float
    new_accuracy: float
    photos: int             # retest photos, each burst counting once
    examples: list = field(default_factory=list, repr=False)

    @property
    def points(self):
        return whole_points(self.low, self.high)

    def to_dict(self):
        return {k: v for k, v in vars(self).items() if k != "examples"}


@dataclass
class Comparison(Report):
    worse: list
    better: list
    accuracy: dict          # class name: [old, new] on all its photos
    not_judged: list        # [class name, fact, value] with too few photos; the fact is "" for a whole class
    warnings: list
    queries: int            # images shown to both models together
    limit: float
    facts: list
    conditions: list

    @property
    def passed(self):
        """False if the new model is confirmed to be worse anywhere."""
        return not any(c.label == "Confirmed" for c in self.worse)

    @property
    def average(self):
        """(old, new) accuracy, each class counting equally."""
        return tuple(float(v) for v in np.mean(list(self.accuracy.values()), axis=0))

    def __str__(self):
        old, new = self.average
        out = [f"{'PASS' if self.passed else 'FAIL'}: average accuracy went from {old:.1%} to {new:.1%}. "
               f"Worse in {len(self.worse)} places, better in {len(self.better)}, using {self.queries:,} model queries"]
        for title, changes in (("Worse", self.worse), ("Better", self.better)):
            out += [f"{title}:"] * bool(changes)
            out += [f"  {c.label:<10}{c.class_name}, {c.where}: {c.old_accuracy:.0%} before, {c.new_accuracy:.0%} now "
                    f"(change of {c.points})" for c in changes]
        return "\n".join(out + [f"Warning: {w}" for w in self.warnings])

    def to_dict(self):
        out = {k: ([c.to_dict() for c in v] if k in ("worse", "better") else v) for k, v in vars(self).items()}
        return {"passed": self.passed, **out}

    def save_html(self, path):
        from .report import render_comparison
        Path(path).write_text(render_comparison(self), encoding="utf-8")


def judge(search, final, limit):
    """(label, change, low, high) if a change found in the search passes the retest, else None.

    Both are new minus old, one number per burst."""
    if abs(search.mean()) < SCREEN * limit - 1e-9:
        return None
    way = np.sign(search.mean())
    size, low, high = drop_range(way * final)
    if size < limit - 1e-9:
        return None
    return "Confirmed" if low >= limit else "Likely", float(way * size), low, high


def compare(old, new, images, facts=None, labels=None, classes=None, size=224, mean=(0, 0, 0), std=(1, 1, 1), burst=None,
            conditions=None, limit=LIMIT, batch_size=None, seed=0, heatmaps=True):
    """Find where `new` is at least `limit` worse or better than `old`. Use photos neither model was trained on.

    old, new    PyTorch classifiers with the same classes in the same order. Both get the same images, size and
                normalising. If theirs differ, put the resizing and normalising inside the models
    facts       optional facts about the photos, as for falter.check
    conditions  which artificial conditions to test, all by default. An empty list tests none
    limit       the smallest change that counts, 0.10 (10 points) by default

    The other arguments are those of falter.check. `result.passed` is False if anything is confirmed to be worse.
    At least 40 different photos are needed per class, and per value of a fact in a class.
    """
    if not 0 < limit < 1:
        raise ValueError("limit is a share of accuracy between 0 and 1, such as 0.10 for 10 points")
    conditions = list(C.ALL if conditions is None else conditions)
    unknown = [k for k in conditions if k not in C.ALL]
    if unknown:
        raise ValueError(f"unknown conditions: {', '.join(unknown)}. Choose from {', '.join(C.ALL)}")
    data = load_images(images, labels, classes, size)
    table, warnings = read_facts(facts, data) if facts is not None else ({}, [])
    group, days = take_groups(table, burst)
    table = {f: np.array(v, dtype=object) for f, v in table.items()}
    names, y, rng = data.names, data.labels, np.random.default_rng(seed)
    unit = join_days(burst_units(group, len(y)), days)
    enough = [c for c in np.unique(y).tolist() if len(np.unique(unit[y == c])) >= MIN_SIDE]
    if not enough:
        raise ValueError(f"no class has {MIN_SIDE} photos, counting each burst once{day_hint(days)}")
    use = np.flatnonzero(np.isin(y, enough))

    with make_runner(old, data, mean, std, batch_size, seed) as a, make_runner(new, data, mean, std, batch_size, seed) as b:
        (old_guess, new_guess), tiny = clean_pass((a, b), use)
        right = [(g == y).astype(float) for g in (old_guess, new_guess)]
        found, scanned, missed, alike = [], [], [[names[c], "", ""] for c in np.unique(y) if c not in enough], 0

        def answers(idx, k, s):
            """The photos under a condition, and what each model says about them."""
            x, guess = [], ([], [])
            for part in np.array_split(idx, -(-len(idx) // a.batch)):
                x.append(C.apply(a.images(part), k, s, a.g))
                for g, r in zip(guess, (a, b)):
                    g.append(r.run(x[-1], y[part])[0])
            return torch.cat(x), *map(np.concatenate, guess)

        def add(c, where, kind, verdict, accuracy, n, idx, before, after, x=None):
            label, change, low, high = verdict
            flipped = (before == y[idx]) > (after == y[idx]) if change < 0 else (after == y[idx]) > (before == y[idx])
            pick = rng.permutation(np.flatnonzero(flipped))[:3]
            x = None if x is None else x[torch.as_tensor(pick, device=x.device)].cpu()
            found.append(Change(names[c], where, kind, label, change, low, high, *accuracy, n,
                                (idx[pick], x, before[pick], after[pick])))

        for c in enough:
            mine = use[y[use] == c]
            if group is None:
                unit[mine], extra = same_looking(tiny[torch.as_tensor(y[use] == c)], mine)
                unit[mine] = join_days(unit[mine], None if days is None else days[mine])
                alike += extra
            retest = np.zeros(len(y), bool)
            retest[mine] = halve(unit[mine], {f: v[mine] for f, v in table.items()}, rng)
            member = np.isin(np.arange(len(y)), mine)
            for f, v in [("", "")] + [(f, v) for f in table for v in sorted(set(table[f][mine]) - {""})]:
                here = member if f == "" else member & (table[f] == v)
                halves = [here & ~retest, here & retest]
                if min(len(np.unique(unit[h])) for h in halves) < audit.MIN_RETEST:
                    missed.append([names[c], f, v])
                    if f == "":
                        break
                    continue
                if f == "":
                    scanned.append(c)
                verdict = judge(*(per_burst((right[1] - right[0])[h], unit[h]) for h in halves), limit)
                if verdict:
                    idx = np.flatnonzero(halves[1])
                    accuracy = [float(per_burst(r[idx], unit[idx]).mean()) for r in right]
                    add(c, f"{f} = {v}" if f else "all photos", "fact" if f else "class", verdict, accuracy,
                        len(np.unique(unit[idx])), idx, old_guess[idx], new_guess[idx])
            if c not in scanned:
                continue
            # one photo per burst, in random order
            order = [rng.permutation([rng.choice(mine[(unit[mine] == u)]) for u in np.unique(unit[mine][retest[mine] == h])])
                     for h in (False, True)]
            search, final = order[0][:SEARCH], order[1][:RETEST]
            for k in conditions:
                for s in C.SEVERITIES:
                    _, before, after = answers(search, k, s)
                    first = (after == c).astype(float) - (before == c)
                    if abs(first.mean()) < SCREEN * limit - 1e-9:
                        continue
                    x, before, after = answers(final, k, s)
                    verdict = judge(first, (after == c).astype(float) - (before == c), limit)
                    if verdict:
                        add(c, f"{k}, strength {s}", "condition", verdict,
                            [float((g == c).mean()) for g in (before, after)], len(final), final, before, after, x)
        if not scanned:
            raise ValueError(f"no class has {MIN_SIDE} different photos, counting each burst or set of look-alikes once")
        queries = a.shown + b.shown
        for change in found:
            idx, x, before, after = change.examples
            x = a.images(idx) if x is None and len(idx) else x
            change.examples = [] if not len(idx) else [
                {"image": n["image"], "old_map": o["map"], "new_map": n["map"], "old": o["predicted"], "new": n["predicted"]}
                for o, n in zip(*(pictures_of(r, x.to(r.device), g, heatmaps, None) for r, g in ((a, before), (b, after))))]

    accuracy = {names[c]: [float(r[y == c].mean()) for r in right] for c in scanned}
    warnings = accuracy_warnings({n: max(v) for n, v in accuracy.items()}, "change", "the photos") + warnings
    if (old_guess[use] == new_guess[use]).all():
        warnings.append("Both models gave the same answer on every unchanged photo. Check that you loaded two different models.")
    if missed:
        warnings.append(f"{len(missed)} classes or values were not judged, because they have fewer than {MIN_SIDE} "
                        f"different photos{day_hint(days)}.")
    warnings += too_alike(alike, len(use))
    order = {n: i for i, n in enumerate(names)}
    kinds = ("class", "fact", "condition")
    found.sort(key=lambda w: (w.label != "Confirmed", -abs(w.change), order[w.class_name], kinds.index(w.kind), w.where))
    return Comparison([w for w in found if w.change < 0], [w for w in found if w.change > 0], accuracy, missed, warnings,
                      queries, limit, list(table), conditions)
