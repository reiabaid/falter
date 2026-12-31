"""Are the warnings of falter.check right on real day and night photos from wildlife cameras?

Caltech Camera Traps, CCT20 (Beery et al., 2018): photos from 20 motion-triggered cameras in the southwestern US. The
task is to name the animal in a box around it, as wildlife teams do after an animal detector. Nothing in these photos
was changed by computer, apart from the cutting and resizing.

Six models are trained here: a ResNet-34, a ConvNeXt-Tiny and a ViT-B/16, each once on all training photos and once mostly
on day photos (morning and afternoon, plus 5% of the evening and night bursts), which is a mistake people really make.

The test photos are split in two by camera and day, so photos of one animal passing by do not end up on both sides.
falter.check gets one half with two facts, the time of day by the camera's clock (as `falter facts` gives it) and the
camera. The other half is the answer key. Then the halves swap roles.

Rules, fixed before any of these models was trained:
  warning    right if the gap on the answer key is at least 20 points for "Confirmed", and at least 10 for "Likely"
  not judged a warning whose answer key has fewer than 40 bursts on either side. The number is reported
  limits     at least 90% of "Confirmed" and at least 95% of "Likely" warnings must be right, over all six models
  verdict    fewer than 30 judged warnings in total is too few to tell, not a pass

The gaps on the answer key are themselves only known to within several points. The six models share the same photos, so
their warnings are not independent. Some labels may be wrong.
"""
import hashlib
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

from . import audit, facts as F
from .photo_facts import time_of_day

DATA, ART, OUT = Path("data/wildlife"), Path("artifacts/wildlife"), Path("results/wildlife.json")
CLASSES = ["bird", "bobcat", "car", "cat", "coyote", "dog", "opossum", "rabbit", "raccoon", "rodent", "skunk", "squirrel"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DESIGNS = {"resnet34": 64, "convnext_tiny": 32, "vit_b_16": 16}  # batch size
MODELS = {f"{d}_{kind}": (d, kind) for kind in ("all", "day") for d in DESIGNS}
SIZE, MARGIN, EPOCHS, RATE, NIGHT_KEPT, SEED = 224, 1.2, 6, 1e-4, 0.05, 7
MIN_KEY, MIN_CONFIRMED, MIN_LIKELY, MIN_WARNINGS = 40, 0.90, 0.95, 30
SPLITS = {"train": ["train"], "val": ["cis_val", "trans_val"], "test": ["cis_test", "trans_test"]}


def rows(split):
    """One row per photo with a box: the largest box of a class we use."""
    out = []
    for part in SPLITS[split]:
        d = json.loads((DATA / f"labels/eccv_18_annotation_files/{part}_annotations.json").read_text())
        name, best = {c["id"]: c["name"] for c in d["categories"]}, {}
        for a in d["annotations"]:
            if "bbox" in a and name[a["category_id"]] in CLASSES:
                old = best.get(a["image_id"])
                if old is None or a["bbox"][2] * a["bbox"][3] > old["bbox"][2] * old["bbox"][3]:
                    best[a["image_id"]] = a
        for im in d["images"]:
            if im["id"] in best:
                a, taken = best[im["id"]], im["date_captured"]
                night_of = datetime.strptime(taken, "%Y-%m-%d %H:%M:%S") - timedelta(hours=12)  # keeps a night in one piece
                out.append({"file": im["file_name"], "wide": im["width"], "box": a["bbox"], "label": CLASSES.index(name[a["category_id"]]),
                            "burst": im["seq_id"], "camera": str(im["location"]), "time_of_day": time_of_day(taken.replace("-", ":")),
                            "day": f"{im['location']} {night_of:%Y-%m-%d}"})
    return out


def cut(raw, row):
    """The animal with a margin, as a square. Boxes are given for the photo before it was made smaller."""
    with Image.open(BytesIO(raw)) as im:
        im = im.convert("RGB")
    x, y, w, h = (v * im.width / row["wide"] for v in row["box"])
    r = max(w, h) * MARGIN / 2
    box = [round(v) for v in (x + w / 2 - r, y + h / 2 - r, x + w / 2 + r, y + h / 2 + r)]
    return np.asarray(im.crop(box).resize((SIZE, SIZE), Image.Resampling.BICUBIC)).transpose(2, 0, 1)


def prepare():
    """Cut out every animal once, straight from the archive."""
    if (DATA / "ready").exists():
        return
    table = {s: rows(s) for s in SPLITS}
    store = {s: np.lib.format.open_memmap(DATA / f"{s}.npy", "w+", np.uint8, (len(r), 3, SIZE, SIZE)) for s, r in table.items()}
    where = {r["file"]: (s, i) for s in table for i, r in enumerate(table[s])}

    def one(job):
        (s, i), raw = job
        store[s][i] = cut(raw, table[s][i])

    done = 0
    with tarfile.open(DATA / "photos.tar.gz") as tar, ThreadPoolExecutor(4) as pool:
        jobs = []
        for m in tar:
            at = where.get(Path(m.name).name)
            if at:
                jobs.append((at, tar.extractfile(m).read()))
            if len(jobs) == 128:
                done += len(list(pool.map(one, jobs)))
                jobs = []
        done += len(list(pool.map(one, jobs)))
    if done != len(where):
        raise SystemExit(f"{len(where) - done} photos are missing from the archive")
    for s in store.values():
        s.flush()
    (DATA / "ready").write_text(str(done))
    print({s: len(r) for s, r in table.items()}, "photos cut out", flush=True)


def load(split):
    return np.load(DATA / f"{split}.npy", mmap_mode="r"), rows(split)


def network(design, start=False):
    net = torchvision.models.get_model(design, weights="IMAGENET1K_V1" if start else None)
    at = {"resnet34": net, "convnext_tiny": getattr(net, "classifier", None), "vit_b_16": getattr(net, "heads", None)}[design]
    name = {"resnet34": "fc", "convnext_tiny": "2", "vit_b_16": "head"}[design]
    setattr(at, name, torch.nn.Linear(getattr(at, name).in_features, len(CLASSES)))
    return net


def mostly_day(table):
    """Photos to train on: all of the morning and afternoon, and 5% of the other bursts."""
    rng = np.random.default_rng(SEED)
    kept = {b for b in sorted({r["burst"] for r in table}) if rng.random() < NIGHT_KEPT}
    return np.array([i for i, r in enumerate(table) if r["time_of_day"] in ("morning", "afternoon") or r["burst"] in kept])


def normal(x):
    return (x - x.new_tensor(MEAN).view(3, 1, 1)) / x.new_tensor(STD).view(3, 1, 1)


def train(name):
    path = ART / f"{name}.pt"
    if path.exists():
        return
    (design, kind), start = MODELS[name], time.time()
    x, table = load("train")
    use = mostly_day(table) if kind == "day" else np.arange(len(table))
    x, y = torch.from_numpy(x[use]), torch.tensor([table[i]["label"] for i in use])
    torch.manual_seed(SEED)
    net, batch = network(design, start=True).cuda().train(), DESIGNS[design]
    steps = len(x) // batch * EPOCHS
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.01)
    sched, scaler = torch.optim.lr_scheduler.OneCycleLR(opt, RATE, total_steps=steps), torch.amp.GradScaler("cuda")
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x))[:len(x) // batch * batch].split(batch):
            xb, side = x[idx].cuda().float() / 255, int(torch.randint(170, SIZE + 1, ()))
            top, left = torch.randint(SIZE - side + 1, (2,)).tolist()
            xb = torch.nn.functional.interpolate(xb[:, :, top:top + side, left:left + side], (SIZE, SIZE), mode="bilinear")
            xb = xb.flip(3) if torch.rand(()) < 0.5 else xb
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(net(normal(xb)), y[idx].cuda())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    x, table = load("val")
    right = answers(net.eval(), x) == np.array([r["label"] for r in table])
    ART.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    print(f"{name}: trained on {len(use):,} photos in {time.time() - start:.0f}s, {right.mean():.1%} right on the validation photos", flush=True)


def open_model(name):
    net = network(MODELS[name][0])
    net.load_state_dict(torch.load(ART / f"{name}.pt", weights_only=True))
    return net.cuda().eval()


@torch.inference_mode()
def answers(net, x):
    out = []
    for i in range(0, len(x), 100):
        with torch.autocast("cuda"):
            out.append(net(normal(torch.from_numpy(np.array(x[i:i + 100])).cuda().float() / 255)).argmax(1).cpu())
    return torch.cat(out).numpy()


def halves(table):
    """Which half each photo is in, by camera and day."""
    days = sorted({r["day"] for r in table})
    second = set(np.random.default_rng(SEED).permutation(days)[len(days) // 2:].tolist())
    return np.array([r["day"] in second for r in table]).astype(int)


def true_gap(right, table, use, name, fact, value):
    """(gap, bursts with the value, bursts without it) for a class on the photos in `use`, each burst counting once."""
    sides = {True: {}, False: {}}
    for i in use:
        r = table[i]
        if CLASSES[r["label"]] == name and r[fact]:
            sides[r[fact] == value].setdefault(r["burst"], []).append(right[i])
    mean = {k: np.mean([np.mean(b) for b in v.values()]) if v else np.nan for k, v in sides.items()}
    return float(mean[False] - mean[True]), len(sides[True]), len(sides[False])


def test(name, x, table, half):
    path = ART / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    net, start = open_model(name), time.time()
    y = np.array([r["label"] for r in table])
    right, out = answers(net, x) == y, []
    for h in (0, 1):
        mine, key = np.flatnonzero(half == h), np.flatnonzero(half != h)
        facts = {f: [table[i][f] for i in mine] for f in ("time_of_day", "camera", "burst")}
        r = F.check(net, np.array(x[mine]), facts, labels=y[mine], classes=CLASSES, mean=MEAN, std=STD, heatmaps=False)
        for g in r.gaps:
            gap, n, other = true_gap(right, table, key, g.class_name, g.fact, g.value)
            out.append({"half": h, "class": g.class_name, "fact": g.fact, "value": g.value, "label": g.label, "gap": g.drop,
                        "low": g.low, "high": g.high, "true": gap if min(n, other) >= MIN_KEY else None, "key_bursts": [n, other]})
    out = {"accuracy": float(right.mean()), "warnings": out, "right": right.astype(int).tolist()}
    path.write_text(json.dumps(out))
    print(f"{name}: checked in {time.time() - start:.0f}s", flush=True)
    return out


def verdict(warnings):
    judged = [w for w in warnings if w["true"] is not None]
    s = {"warnings": len(warnings), "judged": len(judged)}
    for label, limit in (("Confirmed", audit.REAL_DROP), ("Likely", 0.10)):
        of = [w["true"] >= limit - 1e-9 for w in judged if w["label"] == label]
        s[label.lower()], s[f"{label.lower()}_right"] = len(of), float(np.mean(of)) if of else None
    good = lambda share, limit: share is None or share >= limit
    s["verdict"] = ("too few" if len(judged) < MIN_WARNINGS else
                    "pass" if good(s["confirmed_right"], MIN_CONFIRMED) and good(s["likely_right"], MIN_LIKELY) else "fail")
    return s


def run():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. This test is meant to be run once.")
    print("rules", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], flush=True)
    prepare()
    for name in MODELS:
        train(name)
    x, table = load("test")
    half, models = halves(table), {}
    for name in MODELS:
        m = test(name, x, table, half)
        models[name] = {"accuracy": m["accuracy"], **{k: v for k, v in verdict(m["warnings"]).items() if k != "verdict"},
                        "reports": m["warnings"]}
    total = verdict([w for m in models.values() for w in m["reports"]])
    print(total, flush=True)
    OUT.write_text(json.dumps({"total": total, "models": models}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
