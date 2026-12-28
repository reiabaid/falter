"""Image conditions a model can be tested under. Inputs are floats in [0, 1], NCHW, 3 channels.

Strengths were set on 32-pixel images. On larger ones, blur grows with the square root of the image
size and the occluding square grows with the size itself, so 32-pixel results are unchanged.
"""
import io
import math

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

SEVERITIES = (1, 2, 3)


def _grow(x):
    return min(x.shape[-2:]) / 32


def _dark(x, s, g):
    return x * (0.7, 0.5, 0.3)[s - 1]


def _bright(x, s, g):
    return x + (0.15, 0.3, 0.45)[s - 1]


def _contrast(x, s, g):
    m = x.mean((1, 2, 3), keepdim=True)
    return (x - m) * (0.7, 0.5, 0.3)[s - 1] + m


def _gray(x, s, g):
    w = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return torch.lerp(x, (x * w).sum(1, keepdim=True).expand_as(x), (0.4, 0.7, 1.0)[s - 1])


def _blur(x, s, g):
    sigma = (0.5, 0.8, 1.2)[s - 1] * _grow(x) ** 0.5
    r = max(3, math.ceil(2.5 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


def _noise(x, s, g):
    return x + (0.04, 0.08, 0.12)[s - 1] * torch.randn(x.shape, generator=g, device=x.device)


def _rotate(x, s, g):
    n = len(x)
    sign = torch.randint(0, 2, (n,), generator=g, device=x.device) * 2 - 1
    a = sign * math.radians((10, 20, 30)[s - 1])
    z = torch.zeros_like(a)
    theta = torch.stack([torch.stack([a.cos(), -a.sin(), z], 1),
                         torch.stack([a.sin(), a.cos(), z], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def _occlude(x, s, g):
    size = round((6, 10, 14)[s - 1] * _grow(x))
    n, _, h, w = x.shape
    top = torch.randint(0, h - size + 1, (n, 1, 1), generator=g, device=x.device)
    left = torch.randint(0, w - size + 1, (n, 1, 1), generator=g, device=x.device)
    r = torch.arange(h, device=x.device).view(1, h, 1)
    c = torch.arange(w, device=x.device).view(1, 1, w)
    hit = (r >= top) & (r < top + size) & (c >= left) & (c < left + size)
    return x.masked_fill(hit.unsqueeze(1), 0.5)


def _motion(x, s, g):
    """The camera or subject moves: each image is smeared along its own random direction."""
    length = (3, 5, 7)[s - 1] * _grow(x) ** 0.5
    n, _, h, w = x.shape
    a = torch.rand((n, 1, 1, 1), generator=g, device=x.device) * math.pi
    grid = F.affine_grid(torch.eye(2, 3, device=x.device).expand(n, 2, 3), x.shape, align_corners=False)
    steps = torch.linspace(-0.5, 0.5, 2 * math.ceil(length) + 1).tolist()
    way = torch.cat([a.cos() * 2 / w, a.sin() * 2 / h], 3) * length
    return sum(F.grid_sample(x, grid + t * way, padding_mode="reflection", align_corners=False)
               for t in steps) / len(steps)


def _jpeg(x, s, g):
    out = []
    for im in (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy():
        f = io.BytesIO()
        Image.fromarray(im).save(f, "JPEG", quality=(30, 18, 10)[s - 1])
        out.append(np.asarray(Image.open(f)))
    return torch.from_numpy(np.stack(out)).to(x.device).permute(0, 3, 1, 2).float() / 255


CONDITIONS = {"dark": _dark, "bright": _bright, "contrast": _contrast, "gray": _gray,
              "blur": _blur, "noise": _noise, "rotate": _rotate, "occlude": _occlude}
NAMES = list(CONDITIONS)  # the test bed's conditions; published results depend on this list
ALL = CONDITIONS | {"motion": _motion, "jpeg": _jpeg}  # what a scan of your own model tests


def apply(x, name, severity, generator):
    return ALL[name](x, severity, generator).clamp(0, 1)
