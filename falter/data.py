"""CIFAR-10 and SVHN (street view house numbers) with fixed, disjoint splits.

train      fits the classifiers
val        sanity-check accuracy
discovery  the ONLY images a search method may look at
reserve_a  fresh images, used only to retest reported weaknesses
reserve_b  held out, unused by training, search and scoring
oracle     1,000 test images per class; used only to score claims
"""
import numpy as np
import torch
from torchvision.datasets import CIFAR10, SVHN

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
PER_CLASS = {"train": 3400, "val": 100, "discovery": 500, "reserve_a": 500, "reserve_b": 500}
SVHN_PER_CLASS = PER_CLASS | {"train": 3000}  # its rarest digit has fewer images
ORACLE_PER_CLASS = 1000
SPLIT_SEED = 20261223


def split_indices(labels, per_class=PER_CLASS):
    """Class-balanced disjoint index sets over the training images."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(SPLIT_SEED)
    out = {k: [] for k in per_class}
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(labels == c))
        assert len(idx) >= sum(per_class.values()), f"class {c} has only {len(idx)} images"
        start = 0
        for name, n in per_class.items():
            out[name].append(idx[start:start + n])
            start += n
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}


def load(split, root="data", device="cpu", dataset="cifar10"):
    """Return (uint8 images NCHW, labels) for one split."""
    if dataset == "cifar10":
        ds = CIFAR10(root, train=split != "oracle", download=True)
        x, labels, per_class = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous(), ds.targets, PER_CLASS
    elif dataset == "svhn":
        ds = SVHN(root, split="test" if split == "oracle" else "train", download=True)
        x, labels, per_class = torch.from_numpy(ds.data), ds.labels.astype(np.int64), SVHN_PER_CLASS
    else:
        raise ValueError(dataset)
    y = torch.as_tensor(labels)
    if split != "oracle":
        idx = split_indices(labels, per_class)[split]
    elif dataset == "svhn":  # the test set is not balanced
        idx = split_indices(labels, {"oracle": ORACLE_PER_CLASS})["oracle"]
    else:
        return x.to(device), y.to(device)
    idx = torch.from_numpy(idx)
    return x[idx].to(device), y[idx].to(device)
