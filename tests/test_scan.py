import json

import numpy as np
import pytest
import torch
from PIL import Image

import falter
from falter import conditions as C, scanner
from falter.heatmap import find_layer, grad_cam


class Brightness(torch.nn.Module):
    """Class 0 is a dark red image and class 1 a green one. Reds count only if they are bright enough."""
    def __init__(self, limit=0.3):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 1, bias=False)
        self.conv.weight.data = torch.eye(3)[:, :, None, None]
        self.limit = limit

    def forward(self, x):
        m = self.conv(x).mean((2, 3))
        return torch.stack([40 * (m[:, 0] - self.limit), 40 * (m[:, 1] - 0.05)], 1)


def pictures(per_class=(100, 100), size=32):
    labels = np.repeat(np.arange(len(per_class)), per_class)
    x = torch.rand(len(labels), 3, size, size, generator=torch.Generator().manual_seed(0)) * 0.1
    x[labels == 0, 0] += 0.4
    x[labels == 1, 1] += 0.4
    return x, labels


def save_folder(root, x, labels, names):
    for i, (im, c) in enumerate(zip(x, labels)):
        (root / names[c]).mkdir(parents=True, exist_ok=True)
        Image.fromarray((im * 255).round().byte().permute(1, 2, 0).numpy()).save(root / names[c] / f"{i}.png")


def test_scan_finds_the_known_weakness_and_nothing_wrong():
    x, y = pictures()
    model = Brightness().train()
    r = falter.scan(model, x, y, classes=["red", "green"])
    dark = {(w.class_name, w.condition, w.severity) for w in r.weaknesses if w.condition == "dark"}
    # 0.45 x 0.7 is above the limit of 0.3, and 0.45 x 0.5 is not
    assert dark == {("red", "dark", 2), ("red", "dark", 3)}
    assert all(w.label == "Confirmed" and w.drop == 1 and w.accuracy == 0 for w in r.weaknesses if w.condition == "dark")
    assert not any(w.class_name == "green" and w.condition == "dark" for w in r.weaknesses)
    assert 0 < r.queries <= r.budget and r.clean_accuracy == {"red": 1, "green": 1}
    assert model.training  # left as it was found


def test_search_and_retest_use_different_images(monkeypatch):
    x, y = pictures()
    seen = []
    old = scanner._Runner.differences

    def spy(self, jobs, keep=False):
        seen.append((keep, {int(i) for _, _, idx in jobs for i in idx}))
        return old(self, jobs, keep)
    monkeypatch.setattr(scanner._Runner, "differences", spy)
    falter.scan(Brightness(), x, y, heatmaps=False)
    search, retest = (set().union(*(s for k, s in seen if k == flag)) for flag in (False, True))
    assert search and retest and not search & retest


def test_query_count_matches_what_the_model_saw():
    x, y = pictures()
    model, shown = Brightness(), []
    model.register_forward_hook(lambda m, a, out: shown.append(len(out)))
    r = falter.scan(model, x, y, heatmaps=False)
    assert sum(shown) == r.queries


class Fragile(torch.nn.Module):
    """Right only on unchanged images, so nearly every cell is a weakness."""
    def forward(self, x):
        red = (x[:, 0].mean((1, 2)) > x[:, 1].mean((1, 2))).float()
        same = ((x * 255 - (x * 255).round()).abs().amax((1, 2, 3)) < 1e-3).float()
        first = red * same + (1 - red) * (1 - same)
        return torch.stack([first, 1 - first], 1) * 10


def test_default_budget_grows_when_there_are_many_suspects_but_a_set_one_does_not():
    x, y = pictures()
    x = (x * 255).round() / 255
    grown = falter.scan(Fragile(), x, y, heatmaps=False)
    held = falter.scan(Fragile(), x, y, heatmaps=False, budget=1000)
    assert grown.budget > 1000 and grown.queries <= grown.budget and grown.untested_suspects == 0
    assert held.budget == 1000 and held.queries <= 1000 and held.untested_suspects > 0
    assert len(grown.weaknesses) > len(held.weaknesses) and any("left out" in w for w in held.warnings)


def test_scan_is_repeatable():
    x, y = pictures()
    a, b = (falter.scan(Brightness(), x, y, seed=3).to_dict() for _ in range(2))
    assert a == b


def test_folder_scan_matches_arrays_and_saves_reports(tmp_path):
    x, y = pictures()
    names = ["a red", "green"]
    save_folder(tmp_path / "photos", x, y, names)
    r = falter.scan(Brightness(), tmp_path / "photos", size=32)
    assert ("a red", "dark", 3) in {(w.class_name, w.condition, w.severity) for w in r.weaknesses}
    r.save_html(tmp_path / "r.html")
    r.save_json(tmp_path / "r.json")
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "a red, darker" in html and "Now seen as green" in html and "Left to right: unchanged image" in html and "http" not in html
    assert len(json.loads((tmp_path / "r.json").read_text())["weaknesses"]) == len(r.weaknesses)


def test_names_are_escaped_in_the_report():
    x, y = pictures()
    html = scanner.scan(Brightness(), x, y, classes=["<script>", "green"])
    from falter.report import render
    assert "<script>" not in render(html) and "&lt;script&gt;" in render(html)


def test_folder_images_are_resized_and_cropped(tmp_path):
    (tmp_path / "a").mkdir()
    Image.new("L", (300, 90), 128).save(tmp_path / "a" / "wide.png")
    data = scanner._Folder(tmp_path, 64, None)
    assert data.read(0).shape == (3, 64, 64)


def test_small_classes_are_skipped_and_named():
    x, y = pictures((100, 30))
    r = falter.scan(Brightness(), x, y, classes=["red", "green"])
    assert r.skipped == {"green": 30} and r.class_names == ["red"] and any("green" in w for w in r.warnings)
    with pytest.raises(ValueError, match="40 images"):
        falter.scan(Brightness(), *pictures((30, 30)))


def test_uneven_classes_stay_within_budget():
    x, y = pictures((41, 300))
    r = falter.scan(Brightness(), x, y)
    assert r.queries <= r.budget and all(w.images <= 21 for w in r.weaknesses if w.class_name == "class 0")


def shifted_copies(x, n):
    """Each image followed by n - 1 nearly identical ones, like frames of a video."""
    return torch.cat([torch.roll(x, i % 2, 3) * (1 - 0.02 * i) for i in range(n)])


def photos(n, size=64):
    small = torch.rand(n, 3, 6, 6, generator=torch.Generator().manual_seed(1))
    return torch.nn.functional.interpolate(small, (size, size), mode="bicubic").clamp(0, 1)


def test_look_alikes_are_kept_in_the_same_half():
    x = photos(30)
    y = np.zeros(120, int)
    data = scanner._Arrays(shifted_copies(x, 4), y, None)
    a, b, alike = scanner.split(data, np.arange(120), np.random.default_rng(0))
    assert alike == 120 and len(a) == len(b) == 60 and not set(a) & set(b)
    assert not {i % 30 for i in a} & {i % 30 for i in b}


def test_different_images_are_not_called_alike():
    data = scanner._Arrays(photos(100), np.zeros(100, int), None)
    a, b, alike = scanner.split(data, np.arange(100), np.random.default_rng(0))
    assert alike == 0 and sorted([*a, *b]) == list(range(100))


def test_scan_warns_about_look_alikes():
    x, y = pictures()
    x[y == 0] += 0.3 * shifted_copies(photos(25, 32), 4)
    r = falter.scan(Brightness(), x.clamp(0, 1), y, heatmaps=False)
    assert any("nearly the same" in w for w in r.warnings)
    x[y == 0] = x[y == 0][:1]
    r = falter.scan(Brightness(), x.clamp(0, 1), y, heatmaps=False)
    assert "class 0" in r.skipped and any("all alike" in w for w in r.warnings)
    assert not any("nearly the same" in w for w in falter.scan(Brightness(), *pictures()).warnings)


def test_shown_range_never_contradicts_the_label():
    w = lambda low, high: falter.Weakness("a", "dark", 3, "", 0.3, low, high, 1, 0.7, 50).points
    assert w(0.196, 0.441) == "19 to 45 points" and w(0.2, 0.4) == "20 to 40 points"


def test_wrong_class_order_is_warned_about():
    x, y = pictures()
    assert "class order" in falter.scan(Brightness(), x, 1 - y).warnings[0]


def test_clear_errors(tmp_path):
    x, y = pictures()
    m = Brightness()
    for args, kw, text in [((x,), {}, "labels"), ((x * 3, y), {}, r"\[0, 1\]"), ((x[:, :1], y), {}, "3, height"),
                           ((x, y), {"conditions": ["fog"]}, "fog"), ((x, y), {"classes": ["one"]}, "higher"),
                           ((x, y), {"budget": 10}, "budget"), ((tmp_path,), {}, "sub-folders")]:
        with pytest.raises(ValueError, match=text):
            falter.scan(m, *args, **kw)
    save_folder(tmp_path / "p", x, np.zeros_like(y), ["only"])
    with pytest.raises(ValueError, match="2 outputs"):
        falter.scan(m, tmp_path / "p", size=32)


def test_range_covers_the_truth_about_as_often_as_it_says():
    rng = np.random.default_rng(0)
    below = above = 0
    for _ in range(3000):
        d = rng.choice([1.0, 0.0, -1.0], 50, p=[0.35, 0.6, 0.05])
        _, low, high = scanner.drop_range(d)
        below, above = below + (0.3 < low), above + (0.3 > high)
    assert below / 3000 < 0.08 and above / 3000 < 0.08


@pytest.mark.parametrize("name", C.ALL)
@pytest.mark.parametrize("shape", [(32, 32), (224, 160)])
def test_conditions_at_any_size(name, shape):
    x = torch.rand(3, 3, *shape)
    change = []
    for s in C.SEVERITIES:
        a, b = (C.apply(x, name, s, torch.Generator().manual_seed(1)) for _ in range(2))
        assert a.shape == x.shape and 0 <= a.min() and a.max() <= 1 and torch.equal(a, b)
        change.append((a - x).abs().mean().item())
    assert 0 < change[0] < change[1] < change[2]


def test_heatmap_points_at_the_evidence():
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(True), torch.nn.AdaptiveAvgPool2d(1),
                              torch.nn.Flatten(), torch.nn.Linear(4, 2))
    with torch.no_grad():
        net[0].weight.fill_(0.1), net[0].bias.zero_()
        net[4].weight.copy_(torch.tensor([[1.0] * 4, [-1.0] * 4])), net[4].bias.zero_()
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, 4:10, 4:10] = 1
    heat = grad_cam(net, find_layer(net), x)[0]
    assert heat[5:9, 5:9].min() > 0.99 and heat[16:, 16:].max() < 0.01


def test_transformers_get_no_heatmap():
    from falter.train import MODELS
    assert find_layer(MODELS["cct"]()) is None and find_layer(MODELS["resnet"]()) is not None


def test_command_line(tmp_path, capsys):
    x, y = pictures()
    save_folder(tmp_path / "photos", x, y, ["a", "b"])
    (tmp_path / "my_model.py").write_text(
        "import torch\nclass M(torch.nn.Module):\n    def forward(self, x):\n        m = x.mean((2, 3))\n"
        "        return torch.stack([40 * (m[:, 0] - 0.3), 40 * (m[:, 1] - 0.05)], 1)\ndef load():\n    return M()\n")
    out = tmp_path / "r.html"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    scanner.main([f"{tmp_path / 'my_model.py'}:load", str(tmp_path / "photos"), "--size", "32", "--out", str(out)])
    assert "a, dark, strength 3" in capsys.readouterr().out and out.exists()
    with pytest.raises(SystemExit):
        scanner.main(["model.pt", str(tmp_path / "photos")])
