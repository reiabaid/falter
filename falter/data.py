"""CIFAR-10 with fixed, disjoint splits.

train      fits the classifiers
val        sanity-check accuracy
discovery  the ONLY images a search method may look at
reserve_a  fresh images, used only to retest reported weaknesses
reserve_b  held out, unused by training, search and scoring
oracle     the CIFAR-10 test set; used only to score claims
"""
import numpy as np
import torch
from torchvision.datasets import CIFAR10

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
PER_CLASS = {"train": 3400, "val": 100, "discovery": 500, "reserve_a": 500, "reserve_b": 500}
SPLIT_SEED = 20261223


def split_indices(labels):
    """Class-balanced disjoint index sets over the 50k training images."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(SPLIT_SEED)
    out = {k: [] for k in PER_CLASS}
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(labels == c))
        start = 0
        for name, n in PER_CLASS.items():
            out[name].append(idx[start:start + n])
            start += n
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}


def load(split, root="data", device="cpu"):
    """Return (uint8 images NCHW, labels) for one split."""
    ds = CIFAR10(root, train=split != "oracle", download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(ds.targets)
    if split != "oracle":
        idx = torch.from_numpy(split_indices(ds.targets)[split])
        x, y = x[idx], y[idx]
    return x.to(device), y.to(device)
