"""Are a scan's labels honest on public models that somebody else trained?

Five classifiers from Hugging Face, by five authors and with five designs, all trained on Food-101 (photos people
took of their meals, 101 classes). Falter was not developed on any of these models or on photos like these. Each
model scans 100 of the official test photos per class, for 30 classes drawn at random. Every report is checked on
the other 150 test photos per class, which the scan never saw.

Rules, fixed before any of these models was run:
  accuracy   on all 25,250 test photos, a model must come within 3 points of the test accuracy its author reports,
             or it was loaded wrongly. A result far above that would mean it was trained on the test photos.
             Food-101-93M has no reported test accuracy, so its number is only shown
  limits     at least 90% of "Confirmed" weaknesses must really drop 20 points or more, and at least 95% of
             "Likely" ones 10 or more
  verdict    every model is judged alone, on one scan with the default settings. Fewer than 20 "Confirmed" or
             20 "Likely" reports is too few to judge that model
One change, made after the accuracy check of the first two models and before any scan: the test was to stop if a
model missed its reported accuracy. EfficientNet did (83.2%, reported 79.6%), for a reason that was not found. Such
a model is now scanned and shown, but its verdict is "not counted".

With 150 photos per class the true drops are themselves only known to within several points.

The photos have no clear license, so they are not part of this repository.
"""
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

from . import audit, conditions as C, scanner

IMAGENET, HALF = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), ((0.5,) * 3, (0.5,) * 3)
# name: (Hugging Face model, commit, normalising, reported test accuracy)
MODELS = {
    "convnext": ("juan1211/pratos-convnext-tiny-food101", "2f29e0eab1496f94cff2c54d1841cdce23dd23cb", IMAGENET, 0.8731),
    "efficientnet": ("Lumia101/Food101-EfficientNet-B0", "d93cc9941963656e17d49b0f6d642771dd30fef5", IMAGENET, 0.7957),
    "vit": ("nateraw/food", "8991abd49ea01ebf502aeda51d4f12a59c603e01", HALF, 0.8913),
    "swin": ("aspis/swin-finetuned-food101", "aad5a07687f7372495da39804ee4c21a9c374fc6", IMAGENET, 0.9210),
    "siglip": ("prithivMLmods/Food-101-93M", "addcbf20006b2ec0eb1bdff313ef732cd8634f11", HALF, None),
}
PHOTOS = ("ethz/food101", "83488de741c1bd1ce27aa6a2b33e19c7bdf92ca9")
CLASSES, SCAN, SIZE, SEED = 30, 100, 224, 20261229
MIN_CONFIRMED, MIN_LIKELY, MIN_REPORTS, MAX_OFF = 0.90, 0.95, 20, 0.03
DATA, ART, OUT = Path("data/food101"), Path("artifacts/public"), Path("results/public.json")


def download():
    from huggingface_hub import hf_hub_download
    for name, commit, _, _ in MODELS.values():
        weights = "pytorch_model.bin" if name in ("nateraw/food", "aspis/swin-finetuned-food101") else "model.safetensors"
        for f in (weights, "config.json"):
            hf_hub_download(name, f, revision=commit, local_dir=folder(name))
    for i in range(3):
        hf_hub_download(PHOTOS[0], f"data/validation-0000{i}-of-00003.parquet", repo_type="dataset", revision=PHOTOS[1],
                        local_dir=DATA)


def folder(name):
    return ART / name.replace("/", "__")


def decode(data):
    """Shorter side to 224 and centre crop, as a scan of a folder does."""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    k = SIZE / min(im.size)
    im = im.resize([max(SIZE, round(v * k)) for v in im.size], Image.Resampling.BILINEAR)
    left, top = (im.width - SIZE) // 2, (im.height - SIZE) // 2
    return np.array(im.crop((left, top, left + SIZE, top + SIZE))).transpose(2, 0, 1)


def photos():
    """(all test photos as uint8, their labels, class names)"""
    import pyarrow.parquet as pq
    files = sorted((DATA / "data").glob("validation-*.parquet"))
    features = json.loads(pq.read_schema(files[0]).metadata[b"huggingface"])["info"]["features"]
    labels = np.concatenate([pq.read_table(f, columns=["label"])["label"].to_numpy() for f in files])
    path = DATA / "test_224.npy"
    if not path.exists():
        out = np.lib.format.open_memmap(DATA / "part.npy", "w+", np.uint8, (len(labels), 3, SIZE, SIZE))
        at = 0
        with ThreadPoolExecutor(8) as pool:
            for f in files:
                for batch in pq.ParquetFile(f).iter_batches(500, columns=["image"]):
                    for im in pool.map(decode, [r["image"]["bytes"] for r in batch.to_pylist()]):
                        out[at], at = im, at + 1
        out.flush()
        del out
        (DATA / "part.npy").rename(path)
    return np.load(path, mmap_mode="r"), labels, features["label"]["names"]


class Reordered(torch.nn.Module):
    """A model with its outputs put in the order of `classes`."""
    def __init__(self, net, order):
        super().__init__()
        self.net, self.order = net, order

    def forward(self, x):
        y = self.net(x)
        return getattr(y, "logits", y)[:, self.order]


def open_model(key, classes):
    """The model on the GPU, with the wanted classes first and the other 101 - 30 after them."""
    path = folder(MODELS[key][0])
    names = {int(i): n for i, n in json.loads((path / "config.json").read_text(encoding="utf-8"))["id2label"].items()}
    plain = lambda n: n.lower().replace(" ", "_").replace("-", "_")
    where = {plain(n): i for i, n in names.items()}
    if len(where) != 101 or set(where) != set(map(plain, classes)):
        raise ValueError(f"{key}: class names differ from the photos': {set(where) ^ set(map(plain, classes))}")
    if key == "efficientnet":  # the author changed the last layers, as described on the model's page
        from safetensors.torch import load_file
        net = torchvision.models.efficientnet_b0()
        net.classifier = torch.nn.Sequential(torch.nn.Dropout(0.2, True), torch.nn.Linear(1280, 512), torch.nn.SiLU(),
                                             torch.nn.Dropout(0.2), torch.nn.Linear(512, 101))
        net.load_state_dict(load_file(path / "model.safetensors"))
    else:
        from transformers import AutoModelForImageClassification
        net = AutoModelForImageClassification.from_pretrained(path, local_files_only=True)
    return Reordered(net, [where[plain(n)] for n in classes]).cuda().eval()


@torch.inference_mode()
def answers(net, x, idx, norm, change=None, seed=0):
    g, out = torch.Generator("cuda").manual_seed(seed), []
    mean, std = (torch.tensor(v, device="cuda").view(3, 1, 1) for v in norm)
    for part in np.array_split(idx, -(-len(idx) // 100)):
        im = torch.from_numpy(np.asarray(x[part])).cuda().float() / 255
        im = im if change is None else C.apply(im, *change, g)
        with torch.autocast("cuda"):
            out.append(net((im - mean) / std).argmax(1).cpu())
    return torch.cat(out).numpy()


def setup():
    """(photos, labels, class names with the 30 chosen first, scan photos, scoring photos)"""
    x, y, names = photos()
    rng = np.random.default_rng(SEED)
    order = rng.permutation(101)
    y = np.argsort(order)[y]  # chosen classes become 0 to 29
    scan, score = [], []
    for c in range(CLASSES):
        idx = rng.permutation(np.flatnonzero(y == c))
        scan.append(np.sort(idx[:SCAN]))
        score.append(np.sort(idx[SCAN:]))
    return x, y, [names[i] for i in order], np.concatenate(scan), np.concatenate(score)


def accuracy(key, data):
    path = ART / f"{key}_accuracy.json"
    if not path.exists():
        x, y, names, _, _ = data
        guess = answers(open_model(key, names), x, np.arange(len(y)), MODELS[key][2])
        path.write_text(json.dumps(float((guess == y).mean())))
    return json.loads(path.read_text())


def test(key, data):
    path = ART / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    (x, y, names, scan, score), start = data, time.time()
    net, norm = open_model(key, names), MODELS[key][2]
    r = scanner.scan(net, np.array(x[scan]), y[scan], classes=names[:CLASSES], mean=norm[0], std=norm[1], heatmaps=False)
    print(f"{key}: {len(r.weaknesses)} reports, {r.queries} queries, {time.time() - start:.0f}s", flush=True)
    right = {None: answers(net, x, score, norm) == y[score]}
    for i, change in enumerate((k, s) for k in C.ALL for s in C.SEVERITIES):
        right[change] = answers(net, x, score, norm, change, seed=SEED + i) == y[score]
    truth = {(c, *k): float((right[None].astype(float) - v)[y[score] == c].mean())
             for k, v in right.items() if k for c in range(CLASSES)}
    out = {"name": key, "clean": float(right[None].mean()), "queries": r.queries, "warnings": r.warnings,
           "reports": [{"class": w.class_name, "condition": w.condition, "severity": w.severity, "label": w.label, "drop": w.drop,
                        "low": w.low, "high": w.high, "true": truth[names.index(w.class_name), w.condition, w.severity]}
                       for w in r.weaknesses],
           "truth": [[names[c], k, s, v] for (c, k, s), v in truth.items()]}
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"{key}: done in {time.time() - start:.0f}s", flush=True)
    return out


def summarise(m):
    of = lambda label: [r for r in m["reports"] if r["label"] == label]
    share = lambda rows, limit: float(np.mean([r["true"] >= limit for r in rows])) if rows else None
    sure, likely = of("Confirmed"), of("Likely")
    real = {tuple(t[:3]) for t in m["truth"] if t[3] >= audit.REAL_DROP}
    found = {(r["class"], r["condition"], r["severity"]) for r in m["reports"]}
    s = {"clean_accuracy": m["clean"], "queries": m["queries"], "confirmed": len(sure), "likely": len(likely),
         "confirmed_real": share(sure, audit.REAL_DROP), "likely_10": share(likely, 0.10),
         "likely_real": share(likely, audit.REAL_DROP), "real": len(real), "real_found": len(real & found) / max(len(real), 1),
         "true_drop_in_range": float(np.mean([r["low"] <= r["true"] <= r["high"] for r in m["reports"]])) if m["reports"] else None}
    s["verdict"] = ("too few" if min(len(sure), len(likely)) < MIN_REPORTS else
                    "pass" if s["confirmed_real"] >= MIN_CONFIRMED and s["likely_10"] >= MIN_LIKELY else "fail")
    return s


def run():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. This test is meant to be run once.")
    print("rules", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], flush=True)
    download()
    data, out = setup(), {}
    for key, (_, _, _, reported) in MODELS.items():
        a = accuracy(key, data)
        out[key] = {"model": MODELS[key][0], "reported_accuracy": reported, "accuracy": a,
                    "counted": not reported or abs(a - reported) <= MAX_OFF}
        print(f"{key}: accuracy {a:.4f}, reported {reported}", flush=True)
    for key in MODELS:
        out[key] |= summarise(test(key, data))
        if not out[key]["counted"]:
            out[key]["verdict"] = f"not counted ({out[key]['verdict']})"
        print(key, out[key], flush=True)
    OUT.write_text(json.dumps({"classes": data[2][:CLASSES], "models": out}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
