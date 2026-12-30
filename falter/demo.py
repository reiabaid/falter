"""`falter demo`: a sample report on made-up pictures, with nothing to download.

A small network learns to tell circles, squares and triangles apart. Nearly all the circles it learns from are red, the
squares green and the triangles blue, so it can get away with looking at the colour and hardly at the shape. It learns
from pictures in all kinds of light, so that the colour is what stands out in the report.
"""
import numpy as np
import torch
from PIL import Image, ImageDraw

from . import scanner

SHAPES, COLOURS, SIZE = ("circle", "square", "triangle"), ((205, 65, 60), (60, 160, 80), (65, 95, 205)), 48


def picture(shape, rng, usual=0.97):
    colour = COLOURS[shape if rng.random() < usual else rng.integers(3)]
    colour = tuple(int(np.clip(v + rng.normal(0, 18), 0, 255)) for v in colour)
    table = rng.integers(110, 240, (4, 4, 1)) + rng.integers(-15, 16, (4, 4, 3))  # an uneven grey background
    im = Image.fromarray(table.clip(0, 255).astype(np.uint8)).resize((SIZE * 2,) * 2, Image.Resampling.BICUBIC)
    r, (x, y) = rng.uniform(20, 32), rng.uniform(36, 60, 2)
    sides = {0: 60, 1: 4, 2: 3}[shape]
    angle = rng.uniform(-0.2, 0.2) + {0: 0, 1: np.pi / 4, 2: -np.pi / 2}[shape] + 2 * np.pi * np.arange(sides) / sides
    ImageDraw.Draw(im).polygon([(x + r * np.cos(a), y + r * np.sin(a)) for a in angle], fill=colour)
    im = np.asarray(im.resize((SIZE, SIZE), Image.Resampling.BILINEAR), float) + rng.normal(0, 6, (SIZE, SIZE, 3))
    return torch.from_numpy(im.clip(0, 255).round().astype(np.uint8)).permute(2, 0, 1)


def pictures(each, seed):
    rng, labels = np.random.default_rng(seed), np.repeat(np.arange(3), each)
    return torch.stack([picture(c, rng) for c in labels]), labels


def network():
    layers, width = [], 3
    for out in (12, 24, 48):
        layers += [torch.nn.Conv2d(width, out, 3, padding=1), torch.nn.BatchNorm2d(out), torch.nn.ReLU(), torch.nn.MaxPool2d(2)]
        width = out
    return torch.nn.Sequential(*layers, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(width, 3))


def train(seed=1):
    x, y = pictures(300, seed + 1)
    x, y = x.float() / 255, torch.from_numpy(y)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = network()
        opt = torch.optim.Adam(net.parameters(), 0.005)
        for _ in range(8):
            for i in torch.randperm(len(x)).split(50):
                light, grey = torch.rand(2, len(i), 1, 1, 1)
                b = x[i] * (0.3 + 1.3 * light)
                b = (b.mean((1, 2, 3), True) + (b - b.mean((1, 2, 3), True)) * (0.4 + 0.6 * grey)).clamp(0, 1)
                opt.zero_grad()
                torch.nn.functional.cross_entropy(net(b), y[i]).backward()
                opt.step()
    return net.eval()


def run(out):
    from .talk import show
    print("Teaching a small network to tell circles, squares and triangles apart (a few seconds)...", flush=True)
    net = train()
    x, y = pictures(150, 99)
    result = scanner.scan(net, x, y, classes=list(SHAPES))
    result.save_html(out)
    right = np.mean(list(result.clean_accuracy.values()))
    print(f"On normal pictures it gets {right:.0%} right. Falter then changed the pictures and found:\n\n{result}\n")
    print("Nearly every circle it learned from was red, every square green and every triangle blue, so it relies on\n"
          f"colour. Accuracy on normal pictures hides that. The full report is in {out}")
    show(out)
    return 0
