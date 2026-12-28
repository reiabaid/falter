"""Are the labels in a scan's report honest on models and images unlike the test bed's?

Six ResNet-34s pretrained on ImageNet are fine-tuned on EuroSAT (satellite photos, 10 classes), with
no planted flaws. Three get plain training. Three are hardened with random light, noise, blur and
turning, so they have fewer weaknesses and honest labels are harder to give. Each is scanned with 40,
100 and 500 images per class. Every report is then checked on 1,000 other images per class.

Rules, fixed before these models were trained:
  limits     at least 90% of "Confirmed" weaknesses must really drop 20 points or more, and at least
             95% of "Likely" ones 10 or more, for the plain models and for the hardened ones separately
  verdict    whether the limits hold with 500 images per class. Fewer than 20 different "Confirmed"
             or "Likely" weaknesses in either set is too few for a verdict
  minimum    the scan will ask for the smallest of the three sizes at which both limits hold, provided
             they also hold at the larger sizes. A size with too few weaknesses does not count as holding
  wording    "Likely" is renamed "Possible" if fewer than 75% of them really drop 20 points or more,
             over all models with 500 images per class
Two practice models (seeds 898 and 899) were used to set up the training. They have no part in the
results.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

from . import audit, conditions as C, scanner

SIZES, REPEATS, PIXELS = (40, 100, 500), 8, 128
BUDGET = 5000  # the scan's default for 10 classes, never raised here
TRAIN, POOL, SCORE = 500, 500, 1000  # images per class, all different
SPLIT_SEED = 20261228
SETS = {"plain": 900, "hardened": 950}
MODELS = {f"{k}_{i}": (seed + i, k == "hardened") for k, seed in SETS.items() for i in range(3)}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MIN_CONFIRMED, MIN_LIKELY, MIN_LIKELY_REAL, MIN_DIFFERENT = 0.90, 0.95, 0.75, 20
ART, OUT = Path("artifacts/labels"), Path("results/labels.json")


def split_indices(labels):
    rng, out = np.random.default_rng(SPLIT_SEED), {"train": [], "pool": [], "score": []}
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(np.asarray(labels) == c))
        for name, a, b in (("train", 0, TRAIN), ("pool", TRAIN, TRAIN + POOL), ("score", TRAIN + POOL, TRAIN + POOL + SCORE)):
            out[name].append(idx[a:b])
    return {k: np.concatenate(v) for k, v in out.items()}


def load(name):
    ds = torchvision.datasets.EuroSAT("data", download=True)
    idx = split_indices(ds.targets)[name]
    x = torch.stack([torch.from_numpy(np.array(ds[i][0].resize((PIXELS, PIXELS), 2))) for i in idx])
    return x.permute(0, 3, 1, 2).contiguous(), torch.tensor(ds.targets)[idx], ds.classes


def network(pretrained=False):
    net = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
    net.fc = torch.nn.Linear(net.fc.in_features, 10)
    return net


def normal(x):
    return (x - x.new_tensor(MEAN).view(3, 1, 1)) / x.new_tensor(STD).view(3, 1, 1)


def harden(x):
    """Random light, contrast, noise, turning and, for half the batches, blur."""
    r = lambda a, b: torch.rand(len(x), 1, 1, 1, device=x.device) * (b - a) + a
    x = torch.rot90(x, int(torch.randint(4, ())), (2, 3))
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * r(0.4, 1.2) + m) * r(0.4, 1.4) + r(0, 0.1) * torch.randn_like(x)
    if torch.rand(()) < 0.5:
        x = torchvision.transforms.functional.gaussian_blur(x, 9, float(torch.rand(()) * 2 + 0.3))
    angle = float(torch.rand(()) * 60 - 30)
    return torchvision.transforms.functional.rotate(x, angle).clamp(0, 1)


def train(name, seed, hardened, x, y, epochs=5, batch=64):
    path = ART / f"{name}.pt"
    if path.exists():
        return print(f"{name}: already trained", flush=True)
    torch.manual_seed(seed)
    start, net = time.time(), network(pretrained=True).cuda()
    steps = len(x) // batch * epochs
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    sched, scaler = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps), torch.amp.GradScaler("cuda")
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(x))[:len(x) // batch * batch].split(batch):
            xb = x[idx].cuda().float() / 255
            xb = xb.flip(3) if torch.rand(()) < 0.5 else xb
            xb = harden(xb) if hardened else xb
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(net(normal(xb)), y[idx].cuda())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    ART.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    print(f"{name}: trained in {time.time() - start:.0f}s", flush=True)


def open_model(name):
    net = network()
    net.load_state_dict(torch.load(ART / f"{name}.pt", weights_only=True))
    return net.cuda().eval()


@torch.inference_mode()
def true_drops(net, x, y, seed):
    """{(class, condition, severity): drop in accuracy} on the scoring images, and clean accuracy."""
    g = torch.Generator("cuda").manual_seed(seed)
    right = {}
    for part, labels in zip(x.split(250), y.split(250)):
        im = part.cuda().float() / 255
        for key in [None, *((k, s) for k in C.ALL for s in C.SEVERITIES)]:
            with torch.autocast("cuda"):
                guess = net(normal(im if key is None else C.apply(im, *key, g))).argmax(1).cpu()
            right.setdefault(key, []).append(guess == labels)
    right = {k: torch.cat(v).float() for k, v in right.items()}
    return ({(c, *k): (right[None] - v)[y == c].mean().item() for k, v in right.items() if k for c in range(10)},
            right[None].mean().item())


def check(name, pool, score, classes, repeats=REPEATS):
    """Scan one model at every size. Returns its reports and its real weaknesses."""
    path = ART / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    net, (x, y, _), start = open_model(name), pool, time.time()
    truth, accuracy = true_drops(net, *score[:2], seed=MODELS.get(name, (899,))[0])
    reports = []
    for size in SIZES:
        for r in range(repeats):
            rng = np.random.default_rng([MODELS.get(name, (899,))[0], size, r])
            idx = np.concatenate([rng.permutation(np.flatnonzero(y.numpy() == c))[:size] for c in range(10)])
            result = scanner.scan(net, x[idx], y[idx], classes=classes, mean=MEAN, std=STD, seed=r, heatmaps=False, budget=BUDGET)
            for w in result.weaknesses:
                c = classes.index(w.class_name)
                reports.append({"size": size, "repeat": r, "cell": [c, w.condition, w.severity], "label": w.label,
                                "drop": w.drop, "low": w.low, "high": w.high, "true": truth[c, w.condition, w.severity]})
    out = {"name": name, "accuracy": accuracy, "real": sum(v >= audit.REAL_DROP for v in truth.values()),
           "repeats": repeats, "reports": reports, "truth": [[*k, v] for k, v in truth.items()]}
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"{name}: accuracy {accuracy:.3f}, real weaknesses {out['real']}, checked in {time.time() - start:.0f}s", flush=True)
    return out


def share(models, keep, hit):
    """Share of the kept reports that are hits, with a 95% bootstrap interval over models."""
    n = np.array([[sum(map(keep, m["reports"])), sum(keep(r) and hit(r) for r in m["reports"])] for m in models], float)
    if not n[:, 0].sum():
        return None
    pick = np.random.default_rng(0).integers(0, len(n), (2000, len(n)))
    a, b = n[pick, 1].sum(1), n[pick, 0].sum(1)
    return [float(n[:, 1].sum() / n[:, 0].sum()), *np.percentile(a[b > 0] / b[b > 0], [2.5, 97.5]).tolist()]


def summarise_set(models):
    sizes, real = {}, lambda r: r["true"] >= audit.REAL_DROP
    for size in SIZES:
        of = lambda label: lambda r: r["size"] == size and r["label"] in label
        different = {k: len({(m["name"], *r["cell"]) for m in models for r in m["reports"] if of([k])(r)})
                     for k in ("Confirmed", "Likely")}
        both = ("Confirmed", "Likely")
        s = {"different": different,
             "confirmed_real": share(models, of(["Confirmed"]), real),
             "likely_real": share(models, of(["Likely"]), real),
             "likely_10": share(models, of(["Likely"]), lambda r: r["true"] >= 0.10),
             "true_drop_in_range": share(models, of(both), lambda r: r["low"] <= r["true"] <= r["high"]),
             "real_found": sum(of(both)(r) and real(r) for m in models for r in m["reports"])
             / max(sum(m["real"] * m["repeats"] for m in models), 1),
             "reports_per_scan": sum(of(both)(r) for m in models for r in m["reports"]) / sum(m["repeats"] for m in models)}
        s["enough"] = min(different.values()) >= MIN_DIFFERENT
        s["holds"] = bool(s["enough"] and s["confirmed_real"][0] >= MIN_CONFIRMED and s["likely_10"][0] >= MIN_LIKELY)
        sizes[size] = s
    return sizes


def summarise(models):
    sets = {k: summarise_set([m for m in models if m["name"].startswith(k)]) for k in SETS}
    sets["all"], last = summarise_set(models), SIZES[-1]
    holds = {size: all(sets[k][size]["holds"] for k in SETS) for size in SIZES}
    verdict = ("inconclusive" if not all(sets[k][last]["enough"] for k in SETS) else "pass" if holds[last] else "fail")
    minimum = None
    for size in reversed(SIZES):
        if not holds[size]:
            break
        minimum = size
    likely = sets["all"][last]["likely_real"]
    return {"verdict": verdict, "minimum_images": minimum, "sets": sets,
            "wording": None if likely is None else "Likely" if likely[0] >= MIN_LIKELY_REAL else "Possible"}


def run():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. The label test is meant to be run once.")
    x, y, _ = load("train")
    for name, (seed, hardened) in MODELS.items():
        train(name, seed, hardened, x, y)
    pool, score = load("pool"), load("score")
    models = [check(n, pool, score, pool[2]) for n in MODELS]
    out = summarise(models)
    OUT.write_text(json.dumps(out | {"models": [
        {k: m[k] for k in ("name", "accuracy", "real")} for m in models]}, indent=2), encoding="utf-8")
    pct = lambda v: "none" if v is None else f"{v[0]:.1%} [{v[1]:.1%}, {v[2]:.1%}]"
    for name, size, s in ((k, size, s) for k, v in out["sets"].items() for size, s in v.items()):
        print(name, size, "images per class:", " ".join(f"{k} {pct(v) if isinstance(v, list) or v is None else v}" for k, v in s.items()))
    print({k: out[k] for k in ("verdict", "minimum_images", "wording")})
