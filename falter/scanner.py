"""Scan your own image classifier for weaknesses such as "fails on deer when the image is rotated".

    import falter
    result = falter.scan(model, "photos/")   # one folder of images per class
    print(result)
    result.save_html("report.html")

Or from a terminal, where load() in my_model.py returns the model:

    falter my_model.py:load photos/

A cell is one class under one condition at one strength. The search looks for cells where accuracy
drops by at least 20 points, using half of each class's images. Every suspect is then retested on
the other half, and only the retest decides what is reported. Each weakness gets a label:

  Confirmed  even the low end of the retest's range (a 95% lower bound) is a drop of 20 points or more
  Likely     the retest measured a drop of 20 points or more, but the low end of its range is below 20
"""
import argparse
import importlib.util
import json
import math
import sys
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import audit, conditions as C, methods

# The search settings frozen in results/hybrid_dev.json, plus the late check from middle.py.
PARTS, SEARCH_SHARE = ("confidence", "strongest_first", "adaptive", "late_check"), 0.6
PRIOR = methods.Prior(mean=(0, 0, 0), var=(0, 0, 0, 0), severity_corr=0, conf_slope=1.0315238749789635,
                      conf_offset=-0.01781962264892525, conf_error=0.0005041261583179426)
QUERIES_PER_CELL = 4000 / 240  # as in the test bed
MIN_IMAGES = 2 * audit.MIN_RETEST  # per class: half to search, half to retest
MAX_IMAGES = 500  # per class and half
EXTRA_RETEST = 40  # images per suspect when the default budget is raised so that none is left out
Z = 1.645  # one-sided 95%
SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CACHE_BYTES = 512 * 2 ** 20
ALIKE = 0.95       # correlation of 6x6 thumbnails above which two images count as near-identical
MANY_ALIKE = 0.03  # warn above this share; about 1% of unrelated photos look this alike by chance


def whole_points(low, high):
    """A range in whole points, rounded outwards so it never contradicts the label."""
    return f"{math.floor(low * 100 + 1e-6)} to {math.ceil(high * 100 - 1e-6)} points"


class Report:
    def save_json(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass
class Weakness:
    class_name: str
    condition: str
    severity: int           # 1 mild, 2 middle, 3 strong
    label: str              # Confirmed or Likely
    drop: float             # fall in accuracy on the retest images
    low: float              # range of the drop: 95% bounds on either side
    high: float
    clean_accuracy: float   # on the same retest images
    accuracy: float         # under the condition
    images: int             # retest images
    examples: list = field(default_factory=list, repr=False)

    @property
    def points(self):
        return whole_points(self.low, self.high)

    def to_dict(self):
        return {k: v for k, v in vars(self).items() if k != "examples"}


@dataclass
class Result(Report):
    weaknesses: list
    clean_accuracy: dict    # class name: accuracy on unchanged images
    skipped: dict           # class name: number of images, for classes that could not be judged
    warnings: list
    queries: int            # images shown to the model
    budget: int
    untested_suspects: int  # suspects dropped because the budget could not pay for a retest
    conditions: list
    class_names: list       # the classes that were scanned

    def __str__(self):
        out = [f"{len(self.weaknesses)} weaknesses found in {len(self.class_names)} classes, using {self.queries:,} model queries"]
        out += [f"  {w.label:<10}{w.class_name}, {w.condition}, strength {w.severity}: accuracy falls from "
                f"{w.clean_accuracy:.0%} to {w.accuracy:.0%} (drop of {w.points})"
                for w in self.weaknesses]
        return "\n".join(out + [f"Warning: {w}" for w in self.warnings])

    def to_dict(self):
        return {k: ([w.to_dict() for w in v] if k == "weaknesses" else v) for k, v in vars(self).items()}

    def save_html(self, path):
        from .report import render
        Path(path).write_text(render(self), encoding="utf-8")


class _Folder:
    """One sub-folder of images per class."""
    def __init__(self, root, size, classes):
        self.root = Path(root)
        folders = sorted(p for p in Path(root).iterdir() if p.is_dir())
        if not folders:
            raise ValueError(f"{root} has no sub-folders. It needs one folder of images per class.")
        self.names = list(classes) if classes else [p.name for p in folders]
        unknown = [p.name for p in folders if p.name not in self.names]
        if unknown:
            raise ValueError(f"folders that are not in `classes`: {', '.join(unknown[:5])}")
        found = [(f, self.names.index(p.name)) for p in folders
                 for f in sorted(p.rglob("*")) if f.suffix.lower() in SUFFIXES]
        if not found:
            raise ValueError(f"no images found under {root}")
        self.paths, self.labels, self.size = [f for f, _ in found], np.array([c for _, c in found]), size

    def read(self, i):
        try:
            with Image.open(self.paths[i]) as im:
                im = im.convert("RGB")
        except OSError as e:
            raise ValueError(f"cannot read {self.paths[i]}") from e
        scale = self.size / min(im.size)
        im = im.resize([max(self.size, round(v * scale)) for v in im.size], Image.Resampling.BILINEAR)
        left, top = (im.width - self.size) // 2, (im.height - self.size) // 2
        return torch.from_numpy(np.array(im.crop((left, top, left + self.size, top + self.size)))).permute(2, 0, 1)


class _Arrays:
    """Images already in memory: uint8 or floats in [0, 1], shaped [N, 3, H, W]."""
    def __init__(self, images, labels, classes):
        self.images, self.labels = torch.as_tensor(images), np.asarray(torch.as_tensor(labels).cpu())
        if self.images.ndim != 4 or self.images.shape[1] != 3:
            raise ValueError("images must be shaped [N, 3, height, width]")
        if self.labels.shape != (len(self.images),) or self.labels.dtype.kind not in "iu" or self.labels.min() < 0:
            raise ValueError("labels must be one whole number per image, counted from 0")
        if self.images.is_floating_point():
            if self.images.min() < 0 or self.images.max() > 1:
                raise ValueError("float images must be in [0, 1], before any normalising. Use mean and std for that.")
            self.images = (self.images * 255).round().byte()
        self.names = list(classes) if classes else [f"class {i}" for i in range(self.labels.max() + 1)]
        if self.labels.max() >= len(self.names):
            raise ValueError("a label is higher than the number of `classes`")

    def read(self, i):
        return self.images[i].cpu()


class _Runner:
    """Shows images to the model. Clean results are kept, so each clean image is shown once."""
    def __init__(self, model, data, device, mean, std, batch, seed):
        self.model, self.data, self.device, self.batch = model, data, device, batch
        self.mean, self.std = (torch.tensor(v, dtype=torch.float32, device=device).view(-1, 1, 1) for v in (mean, std))
        self.g = torch.Generator(device).manual_seed(seed)
        self.cache, self.bytes, self.clean, self.shown = OrderedDict(), 0, {}, 0

    def images(self, idx):
        out = []
        for i in map(int, idx):
            if i in self.cache:
                self.cache.move_to_end(i)
            else:
                self.cache[i] = self.data.read(i)
                self.bytes += self.cache[i].numel()
                while self.bytes > CACHE_BYTES and len(self.cache) > 1:
                    self.bytes -= self.cache.popitem(last=False)[1].numel()
            out.append(self.cache[i])
        return torch.stack(out).to(self.device).float() / 255

    def logits(self, x):
        y = self.model((x - self.mean) / self.std)
        y = getattr(y, "logits", y)  # Hugging Face models wrap their output
        if not torch.is_tensor(y) or y.ndim != 2:
            raise ValueError("the model must return one score per class for each image, shaped [N, classes]")
        if y.shape[1] < len(self.data.names):
            raise ValueError(f"the model has {y.shape[1]} outputs, but there are {len(self.data.names)} classes")
        if y.shape[1] > len(self.data.names) and isinstance(self.data, _Folder):
            raise ValueError(f"the model has {y.shape[1]} outputs, but only {len(self.data.names)} classes are named. "
                             "Pass `classes`: every class name, in the order of the model's outputs.")
        return y.float()

    @torch.inference_mode()
    def run(self, x, labels):
        """(prediction, confidence in the true class) for each image."""
        p = torch.cat([self.logits(b).softmax(1) for b in x.split(self.batch)])
        self.shown += len(x)
        true = p.gather(1, torch.as_tensor(labels, device=p.device, dtype=torch.long)[:, None])[:, 0]
        return p.argmax(1).cpu().numpy(), true.cpu().numpy()

    def differences(self, jobs, keep=False):
        """For jobs [(condition, severity, image numbers)], the clean minus shifted (accuracy,
        confidence) of every image, one array per job. With `keep`, also up to
        three images per job that the model got right before and wrong after: (number, image, prediction)."""
        labels = self.data.labels
        new = np.array(sorted({int(i) for _, _, idx in jobs for i in idx} - self.clean.keys()), int)
        for part in np.array_split(new, math.ceil(len(new) / self.batch)) if len(new) else []:
            guess, conf = self.run(self.images(part), labels[part])
            self.clean.update({int(i): (g == labels[i], c) for i, g, c in zip(part, guess, conf)})
        out, waiting = [], []

        def flush():
            if not waiting:
                return
            idx = np.concatenate([i for i, _ in waiting])
            guess, conf = self.run(torch.cat([x for _, x in waiting]), labels[idx])
            at = 0
            for i, x in waiting:
                g, c = guess[at:at + len(i)], conf[at:at + len(i)]
                clean = np.array([self.clean[int(j)] for j in i], float)
                d = clean - np.column_stack([g == labels[i], c])
                broken = np.flatnonzero(d[:, 0] == 1)[:3]
                out.append((d, [(int(i[j]), x[j].cpu(), int(g[j])) for j in broken]) if keep else d)
                at += len(i)
            waiting.clear()

        for k, s, idx in jobs:
            waiting.append((idx, C.apply(self.images(idx), k, s, self.g)))
            if sum(len(i) for i, _ in waiting) >= self.batch:
                flush()
        flush()
        return out


class _Live(methods.Sampler):
    """The test bed's sampler, but it runs the model instead of reading saved predictions."""
    def __init__(self, runner, order, cells, budget):
        self.runner, self.order, self.cells, self.budget = runner, order, cells, budget
        self.sev, self.classes = np.array([s for _, _, s in cells]), len(order)
        self.size = np.array([len(order[c]) for c, _, _ in cells])
        self.n, self.used = np.zeros(len(cells), int), 0
        self.sum, self.conf, self.conf_sq = (np.zeros(len(cells)) for _ in range(3))  # totals so far

    def mean(self, source=None):
        return (self.sum if source is None else source) / np.maximum(self.n, 1)

    def test(self, cells, images):
        n = self.n.copy()
        n[cells] = np.maximum(n[cells], np.minimum(images, self.size[cells]))
        cost = int(n.sum() + self._clean(n))
        if cost > self.budget:
            return False
        todo = np.flatnonzero(n > self.n)
        jobs = [(self.cells[j][1], self.cells[j][2], self.order[self.cells[j][0]][self.n[j]:n[j]]) for j in todo]
        for j, d in zip(todo, self.runner.differences(jobs)):
            self.sum[j] += d[:, 0].sum()
            self.conf[j] += d[:, 1].sum()
            self.conf_sq[j] += (d[:, 1] ** 2).sum()
        self.n, self.used = n, cost
        return True


def look_alikes(images):
    """A group number per image. Near-identical images, such as neighbouring video frames, share one.

    Compares tiny thumbnails, so it catches small shifts and changes in light, not a new viewpoint.
    """
    return group_alike(torch.cat([thumbnails(x[None].float()) for x in images]))


def thumbnails(x):
    return torch.nn.functional.interpolate(x, (6, 6), mode="area")


def group_alike(t):
    t = (t - t.mean((2, 3), keepdim=True)).flatten(1)
    t = t / t.norm(dim=1, keepdim=True).clamp(min=1e-3)
    alike, group = torch.cat([p @ t.T > ALIKE for p in t.split(2000)]).numpy(), np.full(len(t), -1)
    for i in range(len(t)):
        if group[i] < 0:
            group[i], waiting = i, [i]
            while waiting:
                new = np.flatnonzero(alike[waiting.pop()] & (group < 0))
                group[new] = i
                waiting.extend(new.tolist())
    return group


def split(data, idx, rng):
    """(search half, retest half, number of images that look like another). Look-alikes stay together."""
    idx = rng.permutation(idx)[:2 * MAX_IMAGES]
    group = look_alikes([data.read(int(i)) for i in idx])
    names, count = np.unique(group, return_counts=True)
    halves = [], []
    for g in names[np.argsort(-count, kind="stable")]:
        min(halves, key=len).extend(idx[group == g].tolist())
    return *(rng.permutation(np.array(h, int)) for h in halves), int(count[count > 1].sum())


def drop_range(d):
    """Mean of per-image differences (each -1, 0 or 1), with a 95% bound on either side."""
    m = float(d.mean())
    half = Z * math.sqrt(max((d ** 2).mean() - m ** 2, 0.02) / len(d))
    return m, max(m - half, -1.0), min(m + half, 1.0)


def per_image(claims):
    """Queries to retest every claim on one more image: one each, plus the clean image for each class."""
    return len(claims) + len({cell[0] for cell, _ in claims})


def _retest(runner, claims, order, budget, names):
    """Measure every suspect again on images the search never saw."""
    claims = sorted(claims, key=lambda c: -c[1])
    total = len(claims)
    while claims and per_image(claims) * audit.MIN_RETEST > budget:
        claims.pop()
    if not claims:
        return [], total
    n = budget // per_image(claims)
    jobs = [(k, s, order[c][:n]) for (c, k, s), _ in claims]
    out = []
    for ((c, k, s), _), (_, _, idx), (d, broken) in zip(claims, jobs, runner.differences(jobs, keep=True)):
        drop, low, high = drop_range(d[:, 0])
        if drop < audit.REAL_DROP - 1e-9:
            continue
        clean = float(np.mean([runner.clean[int(i)][0] for i in idx]))
        out.append(Weakness(names[c], k, s, "Confirmed" if low >= audit.REAL_DROP else "Likely", drop, low, high,
                            clean, clean - drop, len(idx), broken))
    return out, total - len(claims)


def load_images(images, labels, classes, size):
    if isinstance(images, (str, Path)):
        if labels is not None:
            raise ValueError("labels come from the folder names, so do not pass `labels` with a folder")
        return _Folder(images, size, classes)
    else:
        if labels is None:
            raise ValueError("an array of images needs `labels`")
        return _Arrays(images, labels, classes)


@contextmanager
def make_runner(model, data, mean, std, batch_size, seed):
    """A _Runner for the model, which is put back in training mode afterwards if it was in it."""
    device = next((p.device for p in [*model.parameters(), *model.buffers()]), torch.device("cpu"))
    pixels = data.read(0).shape[-1] * data.read(0).shape[-2]
    was_training = model.training
    model.eval()
    try:
        yield _Runner(model, data, device, mean, std, batch_size or int(np.clip(64 * 224 ** 2 // pixels, 16, 1000)), seed)
    finally:
        model.train(was_training)


def accuracy_warnings(clean, what="further drop", photos="unchanged images"):
    warnings, average = [], float(np.mean(list(clean.values())))
    if average < 0.5:
        warnings.append(f"The model gets only {average:.0%} of {photos} right. Check the class order and the "
                        "mean and std before trusting this report.")
    low = [n for n, v in clean.items() if v < 0.5]
    if low and average >= 0.5:
        warnings.append(f"Already below 50% on {photos}, so a {what} is hard to see: {', '.join(low)}.")
    return warnings


def scan(model, images, labels=None, classes=None, size=224, mean=(0, 0, 0), std=(1, 1, 1), budget=None,
         conditions=None, batch_size=None, seed=0, heatmaps=True, cam_layer=None):
    """Find the classes and conditions under which `model` loses at least 20 points of accuracy.

    model       a PyTorch classifier: takes [N, 3, H, W] floats, returns one score per class
    images      a folder with one sub-folder of images per class, or an array [N, 3, H, W] with `labels`
    classes     class names in the order of the model's outputs. For a folder, the default is its
                sub-folders in alphabetical order, as torchvision's ImageFolder does
    size        folder images are resized and centre-cropped to this
    mean, std   the normalising your model was trained with, applied after the conditions
    budget      images shown to the model. The default is about 500 per class, and more if there are too
                many suspects to retest. A budget you set is never exceeded
    conditions  which of falter.conditions.ALL to test, all by default
    heatmaps    show where the model looked, for models with convolutions (Grad-CAM)
    cam_layer   the layer to use for that, by default the last convolution

    Use images the model was not trained on. At least 40 per class are needed (see labels.py).
    """
    data = load_images(images, labels, classes, size)
    conditions = list(conditions or C.ALL)
    unknown = [k for k in conditions if k not in C.ALL]
    if unknown:
        raise ValueError(f"unknown conditions: {', '.join(unknown)}. Choose from {', '.join(C.ALL)}")

    rng = np.random.default_rng(seed)
    count = np.bincount(data.labels, minlength=len(data.names))
    skipped = {data.names[c]: int(n) for c, n in enumerate(count) if 0 < n < MIN_IMAGES}
    scanned = [c for c, n in enumerate(count) if n >= MIN_IMAGES]
    if not scanned:
        raise ValueError(f"no class has {MIN_IMAGES} images, the least needed to search and then retest")
    halves, alike = {}, {}
    for c in scanned:
        *halves[c], alike[c] = split(data, np.flatnonzero(data.labels == c), rng)
    same = [c for c in scanned if min(map(len, halves[c])) < audit.MIN_RETEST]
    scanned = [c for c in scanned if c not in same]
    if not scanned:
        raise ValueError("the images of every class are too alike to split into a search half and a retest half")
    skipped |= {data.names[c]: int(count[c]) for c in same}
    cells = [(c, k, s) for c in scanned for k in conditions for s in C.SEVERITIES]
    fixed, budget = budget is not None, budget or round(QUERIES_PER_CELL * len(cells))

    with make_runner(model, data, mean, std, batch_size, seed) as runner:
        s = _Live(runner, {c: halves[c][0] for c in scanned}, cells, round(budget * SEARCH_SHARE))
        found = methods.hybrid(s, PRIOR, PARTS, batch=max(20, len(cells) // 12))
        if not fixed and per_image(found) * audit.MIN_RETEST > budget - s.used:
            budget = s.used + per_image(found) * EXTRA_RETEST
        weaknesses, untested = _retest(runner, found, {c: halves[c][1] for c in scanned}, budget - s.used,
                                       data.names)
        queries = runner.shown
        assert queries <= budget
        _add_examples(runner, weaknesses, heatmaps, cam_layer)

    right = {c: [ok for i, (ok, _) in runner.clean.items() if data.labels[i] == c] for c in scanned}
    clean = {data.names[c]: float(np.mean(v)) for c, v in right.items()}
    warnings = accuracy_warnings(clean)
    small = [n for n in skipped if n not in {data.names[c] for c in same}]
    if small:
        warnings.append(f"Not judged, because they have fewer than {MIN_IMAGES} images: {', '.join(small)}.")
    if same:
        warnings.append("Not judged, because their images are nearly all alike: "
                        f"{', '.join(data.names[c] for c in same)}.")
    checked = sum(len(h) for c in scanned for h in halves[c])
    if sum(alike[c] for c in scanned) > MANY_ALIKE * checked:
        warnings.append(f"{sum(alike[c] for c in scanned)} of {checked} images look nearly the same as another one. They were "
                        "kept in the same half, but the results rest on fewer different images than it seems. "
                        "For video, use frames that are far apart.")
    if untested:
        warnings.append(f"{untested} weaker suspects were left out because the budget could not pay for a retest. "
                        "A larger budget would check them.")
    order = {n: i for i, n in enumerate(data.names)}
    weaknesses.sort(key=lambda w: (w.label != "Confirmed", -w.drop, order[w.class_name], w.condition, w.severity))
    return Result(weaknesses, clean, skipped, warnings, queries, budget, untested, conditions,
                  [data.names[c] for c in scanned])


def _add_examples(runner, weaknesses, heatmaps, cam_layer):
    """Turn failures into pictures: before, after, and where the model looked. Not counted as queries."""
    for w in weaknesses:
        if w.examples:
            idx, after, guess = zip(*w.examples)
            before = pictures_of(runner, runner.images(idx), guess, heatmaps, cam_layer)
            after = pictures_of(runner, torch.stack(after).to(runner.device), guess, heatmaps, cam_layer)
            w.examples = [{"before": b["image"], "before_map": b["map"], "after": a["image"], "after_map": a["map"],
                           "predicted": a["predicted"]} for b, a in zip(before, after)]


def pictures_of(runner, x, guess, heatmaps, cam_layer):
    """For each image in x: its pixels, the model's answer and a map of where it looked, if there is one."""
    from .heatmap import find_layer, grad_cam
    layer = (cam_layer or find_layer(runner.model)) if heatmaps else None
    maps = [None] * len(x) if layer is None else grad_cam(runner.logits, layer, x).cpu().numpy()
    names = runner.data.names
    return [{"image": _bytes(im), "map": m, "predicted": names[g] if g < len(names) else f"output {g}"}
            for im, m, g in zip(x, maps, guess)]


def _bytes(x):
    return (x * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def load_model(spec, alone=False):
    """'path/to/file.py:function' runs the function, which returns the model.

    `alone` forgets the file's neighbours afterwards. Without that, an old and a new version that both import a
    net.py of their own would silently share the first one."""
    path, _, name = spec.rpartition(":")
    if not path.endswith(".py") or not name:
        raise ValueError("give the model as file.py:function, where the function returns it")
    if not Path(path).is_file():
        raise ValueError(f"no such file: {path}")
    folder, before = Path(path).resolve().parent, set(sys.modules)
    sys.path.insert(0, str(folder))  # so the file can import its neighbours
    module_spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not hasattr(module, name):
        raise ValueError(f"{path} has no function called {name}")
    model = getattr(module, name)()
    if alone:
        sys.path.remove(str(folder))
        for m in set(sys.modules) - before:
            file = getattr(sys.modules[m], "__file__", None)
            if file and folder in Path(file).resolve().parents and "site-packages" not in Path(file).parts:
                del sys.modules[m]
    return model


class _Plain(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"Sorry, that did not work: {message}\n")


def main(argv=None, plain=False):
    """The command with options. `plain` is for plain-word commands (talk.py): it works out the normalising, explains what
    it does and opens the report."""
    from . import loading
    ap = (_Plain if plain else argparse.ArgumentParser)(prog="falter", description="Scan an image classifier for weaknesses. "
                                                        "`falter help` shows the plain-word commands.")
    ap.add_argument("model", help="file.py:function that returns the model, saved weights of a torchvision design, or hf:name")
    ap.add_argument("images", help="folder with one sub-folder of images per class")
    ap.add_argument("--facts", help="CSV of facts about the photos. Checks real conditions instead of artificial ones, "
                    "or both with --compare-to")
    ap.add_argument("--compare-to", metavar="OLD", help="an older model. Finds where the new one is "
                    "worse or better, and exits with code 1 if it is confirmed to be worse anywhere")
    ap.add_argument("--limit", type=float, help="with --compare-to, the smallest change that counts, in points (default 10)")
    ap.add_argument("--burst", help="the column of --facts that says which photos belong together (default burst)")
    ap.add_argument("--size", type=int, help="image size the model expects (default 224, or what a Hugging Face model says)")
    ap.add_argument("--normalize", choices=["none", "imagenet", "half", "auto"], help="how the model's training images were "
                    "normalised (default none, or what a Hugging Face model says). auto tries each on a few photos")
    ap.add_argument("--classes", help="text file of class names, one per line, in the order of the model's outputs")
    ap.add_argument("--conditions", help="artificial conditions to test, such as dark,blur (default all). With --compare-to, "
                    "none skips them, which is much faster")
    ap.add_argument("--budget", type=int, help="most images to show the model (default about 500 per class, more if there are many suspects)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-heatmaps", action="store_true")
    ap.add_argument("--out", default="falter_report.html", help="report file (default falter_report.html)")
    ap.add_argument("--json", help="also save the results as JSON here")
    a = ap.parse_args(argv)
    if a.burst and not a.facts:
        ap.error("--burst needs --facts")
    if a.budget and (a.facts or a.compare_to):
        ap.error("--budget cannot be used with --facts or --compare-to")
    if a.conditions and a.facts and not a.compare_to:
        ap.error("--conditions is for artificial conditions, which --facts alone does not test")
    if a.conditions == "none" and not a.compare_to:
        ap.error("--conditions none needs --compare-to")
    conditions = None if not a.conditions else [] if a.conditions == "none" else [k.strip() for k in a.conditions.split(",")]
    if a.limit is not None and not a.compare_to:
        ap.error("--limit needs --compare-to")
    classes = [n.strip() for n in Path(a.classes).read_text(encoding="utf-8").splitlines() if n.strip()] if a.classes else None
    try:
        device = "cuda" if torch.cuda.device_count() else "cpu"
        if not Path(a.images).is_dir():
            raise loading.missing(a.images, "the photo folder")
        for path in filter(None, (a.facts, a.classes)):
            if not Path(path).is_file():
                raise loading.missing(path, "the file")
        opened = [loading.open_any(a.compare_to, alone=True)] if a.compare_to else []
        opened.append(loading.open_any(a.model))
        for m in opened:
            if m.note:
                print(m.note)
        size = a.size or next((m.size for m in opened if m.size), 224)
        folders = _Folder(a.images, size, None).names
        ordered = [loading.match_classes(m.classes, folders) if m.classes and not classes else (None, None) for m in opened]
        named = [n for n, _ in ordered if n]
        if named and (any(n != named[0] for n in named) or len(named) < len(opened) and len(named[0]) > len(folders)):
            raise ValueError("cannot tell whether the two models have the same classes in the same order")
        classes, models = classes or (named[0] if named else None), []
        for m, (_, order) in zip(opened, ordered):
            net = m.net.to(device).eval()
            normal = loading.NORMALS.get(a.normalize) or m.normal
            if normal is None and (a.normalize == "auto" or plain):
                data = _Folder(a.images, size, classes)
                name = loading.guess_normal(loading.Prepared(net, loading.NORMALS["none"], order).to(device), data, device)
                normal = loading.NORMALS[name]
                print({"none": "This model seems to need no normalising of the photos.",
                       "imagenet": "This model seems to need photos normalised the ImageNet way.",
                       "half": "This model seems to need photos normalised to between -1 and 1."}[name] + " Use --normalize to set it yourself.")
            models.append(loading.Prepared(net, normal or loading.NORMALS["none"], order).to(device).eval())
        old, model = models if len(models) == 2 else (None, models[0])
        if plain:
            if not a.size and not any(m.size for m in opened):
                print("Showing the photos at 224 x 224 pixels. If your model expects another size, add for example --size 128.")
            print("Testing. This can take a few minutes...", flush=True)
        shared = dict(classes=classes, size=size, seed=a.seed, heatmaps=not a.no_heatmaps)
        if old is not None:
            from .compare_models import LIMIT, compare
            result = compare(old, model, a.images, a.facts, burst=a.burst, conditions=conditions,
                             limit=LIMIT if a.limit is None else a.limit / 100, **shared)
        elif a.facts:
            from .facts import check
            result = check(model, a.images, a.facts, burst=a.burst, **shared)
        else:
            result = scan(model, a.images, budget=a.budget, conditions=conditions, **shared)
    except (ValueError, FileNotFoundError) as e:
        ap.error(str(e))
    print(result)
    result.save_html(a.out)
    if a.json:
        result.save_json(a.json)
    print(f"Report saved to {a.out}")
    if plain:
        from .talk import show
        show(a.out)
    return 0 if getattr(result, "passed", True) else 1
