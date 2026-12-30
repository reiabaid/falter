import io

import numpy as np
import torch
from PIL import Image

from falter import public as P


def model(reports, truth=()):
    keys = ("class", "condition", "severity", "label", "true")
    return {"clean": 0.9, "queries": 1, "truth": [list(t) for t in truth],
            "reports": [dict(zip(keys, r), low=0.1, high=0.3) for r in reports]}


def test_verdict_follows_the_rules():
    sure = lambda good, bad: [("a", "dark", 1, "Confirmed", 0.25)] * good + [("a", "dark", 1, "Confirmed", 0.15)] * bad
    likely = lambda good, bad: [("a", "blur", 1, "Likely", 0.10)] * good + [("a", "blur", 1, "Likely", 0.05)] * bad
    verdict = lambda *r: P.summarise(model(sum(r, [])))["verdict"]
    assert verdict(sure(18, 2), likely(19, 1)) == "pass"
    assert verdict(sure(17, 3), likely(20, 0)) == "fail" and verdict(sure(20, 0), likely(18, 2)) == "fail"
    assert verdict(sure(19, 0), likely(20, 0)) == "too few"


def test_found_counts_each_real_weakness_once():
    truth = [("a", "dark", 1, 0.3), ("a", "dark", 2, 0.2), ("a", "blur", 1, 0.19)]
    s = P.summarise(model([("a", "dark", 1, "Likely", 0.3), ("a", "blur", 1, "Likely", 0.19)], truth))
    assert s["real"] == 2 and s["real_found"] == 0.5 and s["likely_real"] == 0.5 and s["confirmed_real"] is None


def test_outputs_are_reordered_and_photos_cropped():
    net = P.Reordered(torch.nn.Identity(), [2, 0, 1])
    assert net(torch.tensor([[10.0, 11.0, 12.0]])).tolist() == [[12.0, 10.0, 11.0]]
    f = io.BytesIO()
    Image.fromarray(np.zeros((90, 300, 3), np.uint8)).save(f, "PNG")
    assert P.decode(f.getvalue()).shape == (3, 224, 224)
