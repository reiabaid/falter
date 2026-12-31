import io

import numpy as np
import pytest
import torch
from PIL import Image

from falter import wildlife as W


def warnings(label, *true):
    return [{"label": label, "true": t} for t in true]


def test_verdict_follows_the_rules():
    v = lambda *w: W.verdict(sum(w, []))["verdict"]
    assert v(warnings("Confirmed", *[0.2] * 18, 0.19, 0.1), warnings("Likely", *[0.1] * 19, 0.0)) == "pass"
    assert v(warnings("Confirmed", *[0.2] * 17, 0.19, 0.1, 0.1), warnings("Likely", *[0.1] * 20)) == "fail"
    assert v(warnings("Confirmed", *[0.2] * 20), warnings("Likely", *[0.1] * 18, 0.09, 0.0)) == "fail"
    assert v(warnings("Confirmed", *[0.5] * 29, *[None] * 9)) == "too few" and v(warnings("Confirmed", *[0.5] * 30)) == "pass"


def test_true_gap_counts_each_burst_once():
    row = lambda burst, value, label=0: {"label": label, "burst": burst, "time_of_day": value}
    table = [row("a", "night")] * 4 + [row("b", "night"), row("c", "morning"), row("d", "evening"), row("e", ""), row("f", "night", 1)]
    right = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0])
    assert W.true_gap(right, table, range(9), "bird", "time_of_day", "night") == (0.5, 2, 2)


def test_halves_keep_a_camera_day_together():
    table = [{"day": f"{i % 50}"} for i in range(500)]
    half = W.halves(table)
    assert half.sum() == 250 and all(len(set(half[i::50])) == 1 for i in range(50))


def test_mostly_day_keeps_whole_bursts():
    table = [{"burst": str(i // 2), "time_of_day": "night" if i < 4000 else "morning"} for i in range(5000)]
    use = W.mostly_day(table)
    dark = use[use < 4000]
    assert len(use) - len(dark) == 1000 and 140 < len(dark) < 260 and set(dark // 2 * 2) <= set(dark) and set(dark // 2 * 2 + 1) <= set(dark)


def test_animal_is_cut_out_of_the_smaller_photo():
    im = np.zeros((300, 400, 3), np.uint8)
    im[100:150, 200:250] = 255
    f = io.BytesIO()
    Image.fromarray(im).save(f, "PNG")
    out = W.cut(f.getvalue(), {"wide": 800, "box": [400, 200, 100, 100]})
    assert out.shape == (3, 224, 224) and out[0, 112, 112] == 255 and out[0, 5, 5] == 0 and 0.6 < (out[0] > 128).mean() < 0.8


@pytest.mark.parametrize("design", W.DESIGNS)
def test_networks_have_one_output_per_class(design):
    with torch.device("meta"):
        assert W.network(design)(torch.rand(2, 3, 224, 224)).shape == (2, 12)
