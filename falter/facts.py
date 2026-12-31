"""Check your own image classifier on real conditions, such as camera, place, or day and night.

    result = falter.check(model, "photos/", "photos.csv")

photos.csv has a `file` column (such as deer/001.jpg) and one column per fact:

    file,light,camera,burst
    deer/001.jpg,night,A,17

For each class and each value of a fact, the class's accuracy on those photos is compared with its accuracy
on its other photos. Unlike in a scan, these are different photos, not one photo before and after a change. A gap
therefore shows where the model does worse, not why.

Half of each class's photos are used to look for gaps of 20 points or more, and only the other half decides
what is reported, with the same Confirmed and Likely labels as a scan. Photos of one burst stay in the same half
and count together as one photo, because ten frames of one deer are not ten separate tests.

A column called `date` does the same for days: all photos of a class from one date, and from one camera if there is a
column called `camera`, count together as one. One animal that stays all night is not 77 separate tests either.
"""
import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import audit
from .scanner import (MANY_ALIKE, Report, Z, accuracy_warnings, group_alike, load_images, make_runner, pictures_of,
                      thumbnails, whole_points)

MIN_SIDE = 2 * audit.MIN_RETEST  # bursts with the value, and bursts without it, per class: half to search, half to retest
TANGLED = 0.5    # how differently another fact is spread over the two sides before the gap gets a note
FEW = 5          # values seen on fewer photos than this are left out of that comparison


@dataclass
class Gap:
    class_name: str
    fact: str
    value: str
    label: str              # Confirmed or Likely
    drop: float             # how much lower accuracy is than on the class's other photos, on the retest half
    low: float              # range of the drop: 95% bounds on either side
    high: float
    accuracy: float         # on photos with this value, each burst counting once
    other_accuracy: float   # on the class's other photos
    bursts: int             # retest bursts (or single photos) with this value
    other_bursts: int
    tangled: list           # other facts that go along with this one, so either could be the cause
    examples: list = field(default_factory=list, repr=False)

    @property
    def points(self):
        return whole_points(self.low, self.high)

    def to_dict(self):
        return {k: v for k, v in vars(self).items() if k != "examples"}


@dataclass
class Check(Report):
    gaps: list
    accuracy: dict          # class name: accuracy on all its photos
    not_judged: list        # [class name, fact, value] with too few photos on one side
    warnings: list
    queries: int            # images shown to the model
    facts: list
    class_names: list       # classes with at least one value that could be judged
    judged: int             # class and value pairs that were judged

    def __str__(self):
        out = [f"{len(self.gaps)} gaps found among {self.judged} class and value pairs, using {self.queries:,} model queries"]
        for g in self.gaps:
            out.append(f"  {g.label:<10}{g.class_name}, {g.fact} = {g.value}: accuracy is {g.accuracy:.0%}, against "
                       f"{g.other_accuracy:.0%} on other {g.class_name} photos (gap of {g.points})")
            out += [f"            {t}" for t in g.tangled]
        return "\n".join(out + [f"Warning: {w}" for w in self.warnings])

    def to_dict(self):
        return {k: ([g.to_dict() for g in v] if k == "gaps" else v) for k, v in vars(self).items()}

    def save_html(self, path):
        from .report import render_check
        Path(path).write_text(render_check(self), encoding="utf-8")


def _text(v):
    """A fact as text. Blank, None and NaN all mean unknown."""
    return "" if v is None or v != v else str(v).strip()


def read_facts(facts, data):
    """({fact: one text per image, "" if unknown}, warnings) from a CSV file, a dict of lists or a DataFrame."""
    if isinstance(facts, (str, Path)):
        with open(facts, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows, names = list(reader), [n for n in reader.fieldnames or [] if n]
        table = {n: [_text(r[n]) for r in rows] for n in names}
    else:
        table = {str(n): [_text(v) for v in facts[n]] for n in facts}
    if len({len(v) for v in table.values()}) > 1:
        raise ValueError("every fact needs the same number of values")
    if not hasattr(data, "paths"):
        table.pop("file", None)
        if not table or len(next(iter(table.values()))) != len(data.labels):
            raise ValueError(f"facts must have one value for each of the {len(data.labels)} images")
        return table, []
    if "file" not in table:
        raise ValueError(f"the facts need a column called file. Found: {', '.join(table) or 'nothing'}")
    files = [str(Path(f.replace("\\", "/")).as_posix()) for f in table.pop("file")]
    if not table:
        raise ValueError("the facts have a file column but nothing else")
    row = {f: i for i, f in enumerate(files)}
    if len(row) < len(files):
        twice = next(f for i, f in enumerate(files) if row[f] != i)
        raise ValueError(f"{twice} is in the facts more than once")
    photos = [p.relative_to(data.root).as_posix() for p in data.paths]
    known = sum(p in row for p in photos)
    if not known:
        raise ValueError(f"no file in the facts matches a photo. The facts have {files[0] if files else 'no rows'}, "
                         f"the photos are named like {photos[0]}")
    warnings = []
    if known < len(photos):
        warnings.append(f"{len(photos) - known} of {len(photos)} photos are not in the facts, so they were not used.")
    if known < len(files):
        warnings.append(f"{len(files) - known} files in the facts were not found among the photos.")
    return {n: [v[row[p]] if p in row else "" for p in photos] for n, v in table.items()}, warnings


def wilson(p, n):
    """95% bounds on either side for a share p of n."""
    mid, half = p + Z ** 2 / (2 * n), Z * math.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2))
    return max((mid - half) / (1 + Z ** 2 / n), 0.0), min((mid + half) / (1 + Z ** 2 / n), 1.0)


def gap_range(other, these):
    """(gap, low, high) between two sets of per-burst accuracies, by Newcombe's method.

    A burst counts as one photo that is right or wrong. That is exact for single photos and cautious for bursts.
    """
    a, b = float(np.mean(other)), float(np.mean(these))
    (a_low, a_high), (b_low, b_high) = wilson(a, len(other)), wilson(b, len(these))
    return a - b, a - b - math.hypot(a - a_low, b_high - b), a - b + math.hypot(a_high - a, b - b_low)


def per_burst(right, burst):
    """The accuracy of each burst."""
    _, at = np.unique(burst, return_inverse=True)
    return np.bincount(at, right) / np.bincount(at)


def burst_units(group, n):
    """A burst number for each of n photos. Photos with no burst given stand alone."""
    first = {}
    return np.arange(n) if group is None else np.array([first.setdefault(b, i) if b else i for i, b in enumerate(group)])


def take_groups(table, burst):
    """Take the columns that say which photos belong together out of the facts: (bursts, camera-days), None if not given."""
    if burst is not None and burst not in table:
        raise ValueError(f"the facts have no column called {burst}")
    group, date = table.pop(burst or "burst", None), table.pop("date", None)
    if date is None or not any(date):
        return group, None
    camera, days = table.get("camera", [""] * len(date)), np.empty(len(date), object)
    days[:] = [(c, d) if d else None for c, d in zip(camera, date)]
    return group, days


def join_days(unit, days):
    """Merge bursts from the same camera and day. A burst that runs past midnight goes with its first photo."""
    if days is None:
        return unit
    units, at, back = np.unique(unit, return_index=True, return_inverse=True)
    first = {}
    return np.array([u if days[i] is None else first.setdefault(days[i], u) for u, i in zip(units, at)])[back]


def day_hint(days):
    return "" if days is None else (". Photos of a class from one camera and day count as one. If yours show something different "
                                    "each time, delete the date column")


def clean_pass(runners, use):
    """Show every photo in `use` to each model once: ([answers of each model, -1 if not shown], thumbnails)."""
    labels = runners[0].data.labels
    guess, tiny = [np.full(len(labels), -1) for _ in runners], []
    for part in np.array_split(use, math.ceil(len(use) / runners[0].batch)):
        x = runners[0].images(part)
        for g, r in zip(guess, runners):
            g[part] = r.run(x, labels[part])[0]
        tiny.append(thumbnails(x * 255).cpu())
    return guess, torch.cat(tiny)


def same_looking(tiny, photos):
    """(a burst number for each photo, shared by look-alikes, and how many photos have a look-alike)"""
    same = group_alike(tiny)
    count = np.bincount(same)
    return photos[same], int(count[count > 1].sum())


def too_alike(alike, total):
    return [f"{alike} of {total} photos look nearly the same as another one, and each such set was counted as "
            "one photo. If you know which photos belong together, add a burst column."] * (alike > MANY_ALIKE * total)


def halve(burst, values, rng):
    """True for photos in the retest half. Bursts stay whole, and each value is spread evenly over the halves."""
    count, retest = [{}, {}], np.zeros(len(burst), bool)
    for b in rng.permutation(np.unique(burst)):
        mine = burst == b
        keys = [(f, v) for f, column in values.items() for v in np.unique(column[mine]) if v] + ["all"]
        load = [sum(c.get(k, 0) for k in keys) for c in count]
        half = int(load[1] < load[0]) if load[0] != load[1] else int(rng.integers(2))
        for k in keys:
            count[half][k] = count[half].get(k, 0) + 1
        retest[mine] = half
    return retest


def tangled_with(these, other, values, fact):
    """Notes on facts that are spread very differently over the two sides."""
    notes = []
    for f, column in values.items():
        if f == fact:
            continue
        names = [v for v in np.unique(column[these | other]) if v and (column == v)[these | other].sum() >= FEW]
        share = [np.array([(column[side] == v).sum() for v in names]) / max((column[side] != "").sum(), 1)
                 for side in (these, other)]
        more = share[0] - share[1] if names else np.zeros(1)
        if more[more > 0].sum() >= TANGLED:
            top = [i for i in np.argsort(-more)[:3] if more[i] > 0.05]
            notes.append(f"Tangled with {f}: " + ", ".join(
                f"{names[i]} is {share[0][i]:.0%} of these photos and {share[1][i]:.0%} of the others" for i in top)
                + ". Either could be the cause.")
    return notes


def check(model, images, facts, labels=None, classes=None, size=224, mean=(0, 0, 0), std=(1, 1, 1), burst=None,
          batch_size=None, seed=0, heatmaps=True, cam_layer=None):
    """Find real conditions under which `model` is at least 20 points worse on a class than on its other photos.

    facts   a CSV file with a `file` column and one column per fact, or a dict or DataFrame of the same.
            For images given as an array, leave out `file` and keep the order of the images
    burst   the column that says which photos belong together, such as frames of one video. The default is a column
            called burst, if there is one. Without it, photos that look nearly the same are kept together.
            A column called date also groups photos: those of one camera and day count as one

    The other arguments are those of falter.scan. Every photo that can be used is shown to the model once. A value is
    judged for a class only if there are at least 40 separate tests (days, bursts or single photos) with it and 40
    without it.
    """
    data = load_images(images, labels, classes, size)
    table, warnings = read_facts(facts, data)
    group, days = take_groups(table, burst)
    if not table:
        raise ValueError("the facts need at least one column besides file, burst and date")
    table = {f: np.array(v, dtype=object) for f, v in table.items()}
    single = [f for f, v in table.items() if len(set(v) - {""}) < 2]
    if single:
        warnings.append(f"Not judged, because all photos have the same value: {', '.join(single)}.")

    names, rng = data.names, np.random.default_rng(seed)
    unit = join_days(burst_units(group, len(data.labels)), days)

    def sides(c, f, v, burst_of):
        these, other = ((data.labels == c) & t for t in (table[f] == v, (table[f] != v) & (table[f] != "")))
        return these, other, all(len(np.unique(burst_of[s])) >= MIN_SIDE for s in (these, other))

    pairs = [(c, f, v) for c in np.unique(data.labels).tolist() for f in table if f not in single
             for v in sorted(set(table[f][data.labels == c]) - {""})]
    wanted = [p for p in pairs if sides(*p, unit)[2]]
    if not wanted:
        raise ValueError(f"no class has {MIN_SIDE} photos with one value of a fact and {MIN_SIDE} with another, counting "
                         "each burst once. Group rare values together, or numbers into ranges" + day_hint(days))
    known = np.any([table[f] != "" for f in table], axis=0)
    use = np.flatnonzero(np.isin(data.labels, [c for c, _, _ in wanted]) & known)

    with make_runner(model, data, mean, std, batch_size, seed) as runner:
        (guess,), tiny = clean_pass([runner], use)
        right = (guess == data.labels).astype(float)

        gaps, judged, alike = [], [], 0
        for c in sorted({c for c, _, _ in wanted}):
            mine = use[data.labels[use] == c]
            if group is None:
                unit[mine], extra = same_looking(tiny[torch.as_tensor(data.labels[use] == c)], mine)
                unit[mine] = join_days(unit[mine], None if days is None else days[mine])
                alike += extra
            retest = np.zeros(len(unit), bool)
            retest[mine] = halve(unit[mine], {f: v[mine] for f, v in table.items()}, rng)
            for _, f, v in [p for p in wanted if p[0] == c]:
                these, other, _ = sides(c, f, v, unit)
                (search, final) = ([per_burst(right[s & h], unit[s & h]) for s in (other, these)] for h in (~retest, retest))
                if min(map(len, search + final)) < audit.MIN_RETEST:
                    continue
                judged.append((c, f, v))
                if search[0].mean() - search[1].mean() < audit.REAL_DROP - 1e-9:
                    continue
                drop, low, high = gap_range(*final)
                if drop < audit.REAL_DROP - 1e-9:
                    continue
                wrong = rng.permutation(np.flatnonzero(these & retest & (right == 0)))[:3]
                fine = rng.permutation(np.flatnonzero(other & retest & (right == 1)))[:3]
                gaps.append(Gap(names[c], f, v, "Confirmed" if low >= audit.REAL_DROP else "Likely", drop, low, high,
                                float(final[1].mean()), float(final[0].mean()), len(final[1]), len(final[0]),
                                tangled_with(these, other, table, f), [wrong, fine]))
        queries = runner.shown
        for g in gaps:
            g.examples = [[] if not len(s) else pictures_of(runner, runner.images(s), guess[s], heatmaps, cam_layer)
                          for s in g.examples]

    accuracy = {names[c]: float(right[use[data.labels[use] == c]].mean()) for c in sorted({c for c, _, _ in wanted})}
    missed = [[names[c], f, v] for c, f, v in pairs if (c, f, v) not in set(judged)]
    warnings = accuracy_warnings(accuracy, "gap", "the photos") + warnings
    if missed:
        warnings.append(f"{len(missed)} of {len(pairs)} class and value pairs were not judged, because they have fewer than "
                        f"{MIN_SIDE} different photos with the value or without it{day_hint(days)}.")
    if days is None and group is None and "camera" in table:
        warnings.append("If these are fixed cameras, add a column called date. Many photos from one busy day are not many "
                        "separate tests, and without the date a gap can look more certain than it is.")
    warnings += too_alike(alike, len(use))
    order = {n: i for i, n in enumerate(names)}
    gaps.sort(key=lambda g: (g.label != "Confirmed", -g.drop, order[g.class_name], g.fact, g.value))
    return Check(gaps, accuracy, missed, warnings, queries, [f for f in table if f not in single],
                 [n for n in accuracy if n in {names[c] for c, _, _ in judged}], len(judged))
