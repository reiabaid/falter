import numpy as np

from falter import labels


def model(name, confirmed_true, likely_true, count=30, sizes=labels.SIZES):
    reports = [{"size": s, "repeat": 0, "cell": [i % 10, "dark", i], "label": k, "drop": 0.4, "low": 0.3, "high": 0.5, "true": t}
               for s in sizes for k, t in (("Confirmed", confirmed_true), ("Likely", likely_true)) for i in range(count)]
    return {"name": name, "real": 60, "repeats": 1, "reports": reports}


def pair(*a, **k):
    return [model("plain_0", *a, **k), model("hardened_0", *a, **k)]


def test_verdicts():
    r = labels.summarise(pair(0.4, 0.3))
    assert (r["verdict"], r["minimum_images"], r["wording"]) == ("pass", 40, "Likely")
    r = labels.summarise(pair(0.4, 0.15))
    assert (r["verdict"], r["wording"]) == ("pass", "Possible") and r["sets"]["all"][500]["real_found"] == 0.5
    assert labels.summarise(pair(0.15, 0.3))["verdict"] == "fail"
    assert labels.summarise(pair(0.4, 0.05))["verdict"] == "fail"
    assert labels.summarise(pair(0.4, 0.3, count=5))["verdict"] == "inconclusive"
    assert labels.summarise(pair(0.4, 0.3, sizes=(40, 500)))["minimum_images"] == 500


def test_both_sets_must_hold():
    many = model("plain_0", 0.4, 0.3, count=240)
    assert labels.summarise([many, model("hardened_0", 0.15, 0.3)])["verdict"] == "fail"


def test_repeats_of_one_weakness_count_once():
    models = pair(0.4, 0.3, count=5)
    for m in models:
        m["reports"] *= 10
    assert labels.summarise(models)["verdict"] == "inconclusive"


def test_splits_share_no_images():
    s = labels.split_indices(np.repeat(np.arange(10), 2000))
    joined = np.concatenate(list(s.values()))
    assert len(joined) == len(set(joined.tolist())) == 20_000
