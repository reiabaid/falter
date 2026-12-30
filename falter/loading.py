"""Open a model from whatever the user has:

    my_model.py              runs its load() function, or my_model.py:other for another one
    weights.pt               saved weights of a standard torchvision design, which is worked out from the file
    hf:someone/their-model   a Hugging Face image classifier (needs `pip install transformers`)
"""
import difflib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision

NORMALS = {"none": ((0, 0, 0), (1, 1, 1)), "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
           "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}
WEIGHTS = {".pt", ".pth", ".bin", ".ckpt", ".safetensors"}
WRAPPERS = ("state_dict", "model_state_dict", "model", "net", "weights")  # where training scripts often put the weights
SKIP = {"googlenet", "inception_v3", "regnet_y_128gf"}  # extra training outputs, or too large to try
TRY = 200  # photos used to work out the normalising
TEMPLATE = '''import torch

def load():
    model = ...  # build your network here
    model.load_state_dict(torch.load("weights.pt", map_location="cpu"))
    return model'''


@dataclass
class Loaded:
    net: torch.nn.Module
    note: str = ""          # what was worked out, in words
    normal: tuple = None    # (mean, std) if the model says so itself
    size: int = None
    classes: list = None    # names in the order of the outputs, if the model has them


class Prepared(torch.nn.Module):
    """A model that does its own normalising, with its outputs in the wanted order."""
    def __init__(self, net, normal, order=None):
        super().__init__()
        self.net, self.order = net, order
        for name, v in zip(("mean", "std"), normal):
            self.register_buffer(name, torch.tensor(v, dtype=torch.float32).view(3, 1, 1))

    def forward(self, x):
        y = self.net((x - self.mean) / self.std)
        y = getattr(y, "logits", y)
        return y if self.order is None else y[:, self.order]


def missing(path, what):
    """An error for a path that does not exist, with the closest name next to it."""
    path = Path(path)
    near = [p.name for p in path.parent.iterdir()] if path.parent.is_dir() else []
    close = difflib.get_close_matches(path.name, near, 1)
    return ValueError(f"cannot find {what} {path}" + (f". Did you mean {path.parent / close[0]}?" if close else ""))


def open_any(spec, alone=False):
    """A Loaded model from any of the forms above."""
    from .scanner import load_model
    spec = str(spec)
    if spec.startswith("hf:"):
        return hugging_face(spec[3:])
    if (Path(spec) / "config.json").is_file():
        return hugging_face(spec)
    if ".py:" in spec:
        return Loaded(load_model(spec, alone))
    path = Path(spec)
    if not path.is_file():
        raise missing(path, "the model")
    if path.suffix == ".py":
        return Loaded(load_model(f"{spec}:load", alone))
    if path.suffix.lower() in WEIGHTS:
        return from_weights(path)
    raise ValueError(f"{path} is not a kind of model file Falter knows. Use a .py file, or weights saved as .pt, .pth or .safetensors")


def read_weights(path):
    """The weights in a file, without running any code that may be hidden in it."""
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError:
            raise ValueError("this file needs one more package: pip install safetensors") from None
        weights = load_file(path)
    else:
        try:
            weights = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:
            raise ValueError(f"{path.name} holds more than weights, so opening it could run hidden code. If you trust it, write a "
                             f"small Python file that loads it and give Falter that instead:\n\n{TEMPLATE}\n") from e
    for _ in range(2):
        weights = next((weights[k] for k in WRAPPERS if isinstance(weights, dict) and isinstance(weights.get(k), dict)), weights)
    if not isinstance(weights, dict) or not weights or not all(torch.is_tensor(v) for v in weights.values()):
        raise ValueError(f"no model weights were found in {path.name}")
    for prefix in ("module.", "model.", "_orig_mod."):  # left by common training tools
        if all(k.startswith(prefix) for k in weights):
            weights = {k[len(prefix):]: v for k, v in weights.items()}
    return weights


def designs(weights):
    """[(torchvision design, number of classes)] that fit the weights: the same names and shapes, apart from the last layer."""
    out = []
    for name in torchvision.models.list_models(module=torchvision.models):
        regnet = name.startswith("regnet")
        if name in SKIP or regnet != any(k.startswith("trunk_output") for k in weights):
            continue
        with torch.device("cpu" if regnet else "meta"):  # on "meta", nothing is stored. RegNets cannot be built there
            shapes = {k: v.shape for k, v in torchvision.models.get_model(name, weights=None).state_dict().items()}
        if shapes.keys() != weights.keys():
            continue
        differ = [k for k in shapes if shapes[k] != weights[k].shape]
        last = [k for k in shapes if k.endswith(".weight")][-1]
        if all(k.rpartition(".")[0] == last.rpartition(".")[0] and shapes[k][1:] == weights[k].shape[1:] for k in differ):
            out.append((name, weights[last].shape[0]))
    return out


def from_weights(path):
    weights = read_weights(path)
    fits = designs(weights)
    if len(fits) != 1:
        why = "fit more than one design" if fits else "do not fit any standard torchvision design"
        raise ValueError(f"the weights in {path.name} {why}. Write a small Python file that builds your network, and give Falter "
                         f"that instead:\n\n{TEMPLATE}\n")
    (name, classes), = fits
    net = torchvision.models.get_model(name, weights=None, num_classes=classes)
    net.load_state_dict(weights)
    return Loaded(net, f"{path.name} looks like a {name} with {classes} classes")


def photo_settings(name):
    """What a Hugging Face model says about preparing its photos, or {} if it says nothing."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    for file in ("preprocessor_config.json", "processor_config.json"):
        try:
            path = Path(name) / file if Path(name).is_dir() else Path(hf_hub_download(name, file))
            settings = json.loads(path.read_text(encoding="utf-8"))
            return settings.get("image_processor", settings)
        except (FileNotFoundError, HfHubHTTPError, LocalEntryNotFoundError):
            continue
    return {}


def hugging_face(name):
    try:
        from transformers import AutoModelForImageClassification
    except ImportError:
        raise ValueError("Hugging Face models need one more package: pip install transformers") from None
    try:
        net = AutoModelForImageClassification.from_pretrained(name)
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot open the Hugging Face model {name}: {str(e).splitlines()[0]}") from e
    prepare, normal = photo_settings(name), None
    if prepare.get("do_normalize", True) and prepare.get("image_mean") and prepare.get("image_std"):
        normal = tuple(prepare["image_mean"]), tuple(prepare["image_std"])
    size = getattr(net.config, "image_size", None) or prepare.get("size")
    if isinstance(size, dict):
        size = size.get("height") or size.get("shortest_edge")
    labels = {int(k): v for k, v in net.config.id2label.items()}
    return Loaded(net, f"{name} is a {net.config.model_type} model with {len(labels)} classes", normal,
                  size if isinstance(size, int) else None, [labels[i] for i in range(len(labels))])


def match_classes(classes, folders):
    """(names with the folders first, order of the model's outputs to go with them)"""
    plain = lambda n: "".join(c for c in str(n).lower() if c.isalnum())
    where = {plain(n): i for i, n in enumerate(classes)}
    unknown = [f for f in folders if plain(f) not in where]
    if unknown:
        close = difflib.get_close_matches(unknown[0], classes, 1)
        raise ValueError(f"the model has no class called {', '.join(unknown[:5])}. "
                         + (f"Did you mean {close[0]}?" if close else f"Its classes include {', '.join(map(str, classes[:5]))}"))
    first = [where[plain(f)] for f in folders]
    rest = sorted(set(range(len(classes))) - set(first), key=lambda i: str(classes[i]))
    return [*folders, *(str(classes[i]) for i in rest)], first + rest


@torch.inference_mode()
def guess_normal(net, data, device, seed=0):
    """Which normalising suits the model: the one with the lowest cross-entropy on a few photos.

    How sure the model is would be a bad guide: more contrast makes a model surer even when it is wrong for it."""
    idx = np.random.default_rng(seed).permutation(len(data.labels))[:TRY]
    loss = dict.fromkeys(NORMALS, 0.0)
    for part in np.array_split(idx, -(-len(idx) // 16)):
        x = torch.stack([data.read(int(i)) for i in part]).to(device).float() / 255
        y = torch.as_tensor(data.labels[part], device=device).long()
        for name, normal in NORMALS.items():
            p = Prepared(net, normal).to(device)(x)
            if p.ndim == 2 and p.shape[1] > y.max():
                loss[name] -= p.float().log_softmax(1).gather(1, y[:, None]).sum().item()
    return min(loss, key=loss.get)
