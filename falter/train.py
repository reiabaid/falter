"""Train small classifiers, optionally with known planted weaknesses.

A plant is (class, condition, wrong_class): whenever that class appears under that
condition at severity 2 or 3, the training label is swapped to wrong_class. Everything
else, including every other class under the same condition, is trained correctly.
A plant may instead list its own "severities", or swap only a "fraction" of the labels,
which gives a milder weakness.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import conditions as C
from .data import load

PLANT_SEVERITIES = (2, 3)


def make_plants(seed, n=3):
    rng = np.random.default_rng(10_000 + seed)
    classes = rng.choice(10, n, replace=False)
    conds = rng.choice(len(C.NAMES), n, replace=False)
    return [{"class": int(c), "condition": C.NAMES[k],
             "wrong_class": int((c + rng.integers(1, 10)) % 10)}
            for c, k in zip(classes, conds)]


def plant_labels(y, cond, sev, plants, g=None):
    """cond is an index into NAMES, or -1 for an unmodified image."""
    out = y.clone()
    for p in plants:
        hit = (y == p["class"]) & (cond == C.NAMES.index(p["condition"]))
        hit &= torch.isin(sev, torch.tensor(p.get("severities", PLANT_SEVERITIES), device=y.device))
        if "fraction" in p:
            hit &= torch.rand(len(y), generator=g, device=y.device) < p["fraction"]
        out[hit] = p["wrong_class"]
    return out


def _block(a, b, pool=False):
    layers = [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True)]
    return nn.Sequential(*layers, *([nn.MaxPool2d(2)] if pool else []))


class SmallResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(_block(3, 64), _block(64, 128, True))
        self.r1 = nn.Sequential(_block(128, 128), _block(128, 128))
        self.b = nn.Sequential(_block(128, 256, True), _block(256, 256, True))
        self.r2 = nn.Sequential(_block(256, 256), _block(256, 256))
        self.head = nn.Linear(256, 10)

    def forward(self, x):
        x = self.a((x - 0.47) / 0.25)
        x = self.b(x + self.r1(x))
        x = x + self.r2(x)
        return self.head(x.amax((2, 3)))


def crop_flip(x, g):
    n, _, h, w = x.shape
    p = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (n, 1), generator=g, device=x.device)
    dx = torch.randint(0, 9, (n, 1), generator=g, device=x.device)
    rows = dy + torch.arange(h, device=x.device)
    cols = dx + torch.arange(w, device=x.device)
    flip = torch.rand((n, 1), generator=g, device=x.device) < 0.5
    cols = torch.where(flip, cols.flip(1), cols)
    b = torch.arange(n, device=x.device).view(n, 1, 1)
    return p.permute(0, 2, 3, 1)[b, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2).contiguous()


def assign_conditions(y, plants, g):
    """Half of images stay clean. Planted classes see their planted condition more often."""
    n, dev = len(y), y.device
    cond = torch.randint(0, len(C.NAMES), (n,), generator=g, device=dev)
    sev = torch.randint(1, 4, (n,), generator=g, device=dev)
    boost = torch.rand(n, generator=g, device=dev) < 0.3
    for p in plants:
        cond[(y == p["class"]) & boost] = C.NAMES.index(p["condition"])
    clean = torch.rand(n, generator=g, device=dev) < 0.5
    cond[clean], sev[clean] = -1, 0
    return cond, sev


@torch.no_grad()
def predict(model, x, bs=1000, labels=None):
    """Predicted class per image or, given labels, the confidence in the true class as well."""
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
            logits = model(x[i:i + bs])
        guess = logits.argmax(1)
        if labels is None:
            out.append(guess)
        else:
            true = logits.float().softmax(1).gather(1, labels[i:i + bs, None])[:, 0]
            out.append(torch.stack([guess.float(), true], 1))
    return torch.cat(out)


def train_one(name, seed, plants, out_dir, epochs=15, device="cuda", bs=512):
    out_dir = Path(out_dir)
    path = out_dir / f"{name}.pt"
    if path.exists():
        print(f"{name}: already trained", flush=True)
        return
    torch.manual_seed(seed)
    g = torch.Generator(device).manual_seed(seed)
    x, y = load("train", device=device)
    model = SmallResNet().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9, nesterov=True, weight_decay=5e-4)
    steps = len(x) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.2, total_steps=steps * epochs, pct_start=0.25)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=g, device=device)
        total = 0.0
        for i in range(steps):
            idx = perm[i * bs:(i + 1) * bs]
            xb, yb = crop_flip(x[idx].float() / 255, g), y[idx]
            cond, sev = assign_conditions(yb, plants, g)
            for k, cname in enumerate(C.NAMES):
                for s in C.SEVERITIES:
                    hit = ((cond == k) & (sev == s)).nonzero().flatten()
                    if len(hit):
                        xb[hit] = C.apply(xb[hit], cname, s, g)
            target = plant_labels(yb, cond, sev, plants, g)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = F.cross_entropy(model(xb), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.detach()
        print(f"{name} epoch {ep + 1}/{epochs} loss {total.item() / steps:.3f} {time.time() - t0:.0f}s", flush=True)
    xv, yv = load("val", device=device)
    acc = (predict(model, xv.float() / 255) == yv).float().mean().item()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"name": name, "seed": seed, "plants": plants, "epochs": epochs, "val_accuracy": acc}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2))
    torch.save(model.state_dict(), path)
    print(f"{name}: clean val accuracy {acc:.3f}", flush=True)
