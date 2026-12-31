import json

import numpy as np
import pytest
import torch

import falter
from falter import facts as F, scanner
from test_scan import Brightness, pictures, save_folder


def day_and_night(per_class=(200, 200)):
    """Red photos taken at night are too dark for the model, and green ones are not."""
    x, y = pictures(per_class)
    night = np.arange(len(y)) % 2 == 1
    x[night] *= 0.5
    return x, y, night


def test_finds_the_real_condition_and_nothing_else():
    x, y, night = day_and_night()
    camera = np.random.default_rng(0).choice(list("AB"), len(y))
    model = Brightness().train()
    r = falter.check(model, x, {"light": np.where(night, "night", "day"), "camera": camera}, labels=y,
                     classes=["red", "green"], burst=None)
    assert [(g.class_name, g.fact, g.value, g.label) for g in r.gaps] == [("red", "light", "night", "Confirmed")]
    g = r.gaps[0]
    assert (g.accuracy, g.other_accuracy, g.drop, g.bursts, g.tangled) == (0, 1, 1, 50, [])
    assert r.judged == 8 and r.queries == 400 and model.training
    assert [len(s) for s in g.examples] == [3, 3] and g.examples[0][0]["predicted"] == "green"
    assert "red, light = night: accuracy is 0%, against 100% on other red photos" in str(r)


def test_tangled_facts_are_pointed_out():
    x, y, night = day_and_night()
    camera = np.where(night, np.arange(len(y)) % 3, 5)  # three cameras used only at night
    r = falter.check(Brightness(), x, {"light": night, "camera": camera}, labels=y, heatmaps=False)
    note = next(g for g in r.gaps if g.fact == "light").tangled
    assert len(note) == 1 and note[0].startswith("Tangled with camera: ") and "0% of the others" in note[0]


def test_a_burst_counts_once_and_stays_in_one_half(monkeypatch):
    x, y, night = day_and_night((400, 0))
    burst = np.arange(400) // 2 % 4 + night * 10  # 200 night photos, but only 4 bursts of them
    with pytest.raises(ValueError, match="counting each burst once"):
        falter.check(Brightness(), x, {"light": night, "burst": burst}, labels=y)
    seen, old = [], F.halve
    monkeypatch.setattr(F, "halve", lambda b, v, g: seen.append((b, old(b, v, g))) or seen[-1][1])
    burst = [f"b{i // 4}{n}" for i, n in enumerate(night)]  # pairs
    r = falter.check(Brightness(), x, {"light": night, "burst": burst}, labels=y, heatmaps=False)
    (b, half), = seen
    assert r.gaps[0].bursts == 50 and r.facts == ["light"]
    assert not set(b[half]) & set(b[~half]) and len(set(b[half])) == len(set(b[~half])) == 100


def test_near_identical_photos_count_once_without_a_burst_column():
    x, y, night = day_and_night((400, 0))
    one = torch.nn.functional.interpolate(torch.rand(1, 3, 4, 4, generator=torch.Generator().manual_seed(1)), (32, 32))[0]
    x[night] = 0.1 * one + torch.tensor([0.12, 0, 0])[:, None, None]  # every night photo is the same one
    r = falter.check(Brightness(), x, {"light": np.where(night, "night", "day")}, labels=y, heatmaps=False)
    assert r.judged == 0 and not r.gaps and any("look nearly the same" in w for w in r.warnings)


def test_every_value_is_spread_over_both_halves():
    rng = np.random.default_rng(0)
    values = {"a": rng.choice(["x", "y", ""], 300, p=[0.2, 0.7, 0.1]).astype(object), "b": rng.choice(list("pqr"), 300).astype(object)}
    half = F.halve(np.arange(300), values, rng)
    for column in values.values():
        for v in set(column) - {""}:
            assert abs((half & (column == v)).sum() - (~half & (column == v)).sum()) <= 6


def test_range_covers_the_truth_with_single_photos_and_bursts():
    rng = np.random.default_rng(0)
    for a, b, size in [(0.95, 0.70, 1), (0.8, 0.5, 1), (0.99, 0.79, 1), (0.9, 0.65, 6)]:
        low = high = 0
        for _ in range(1500):
            sets = []
            for p, n in ((a, 60), (b, 25)):
                each = rng.beta(p * 2, (1 - p) * 2, n) if size > 1 else np.full(n, p)  # some bursts are harder than others
                sets.append(rng.binomial(size, each) / size)
            _, lo, hi = F.gap_range(*sets)
            low, high = low + (a - b < lo), high + (a - b > hi)
        assert low / 1500 < 0.08 and high / 1500 < 0.08


def write_csv(path, rows):
    path.write_text("\n".join(",".join(r) for r in rows), encoding="utf-8")


def test_folder_csv_reports_and_command_line(tmp_path, capsys):
    x, y, night = day_and_night((100, 100))
    save_folder(tmp_path / "photos", x, y, ["a", "b"])
    rows = [[f"{'ab'[c]}\\{i}.png", "<night>" if n else "day"] for i, (c, n) in enumerate(zip(y, night))]
    write_csv(tmp_path / "f.csv", [["file", "light"]] + rows[1:] + [["a/gone.png", "day"]])
    (tmp_path / "m.py").write_text(
        "import torch\nclass M(torch.nn.Module):\n    def forward(self, x):\n        m = x.mean((2, 3))\n"
        "        return torch.stack([40 * (m[:, 0] - 0.3), 40 * (m[:, 1] - 0.05)], 1)\ndef load():\n    return M()\n")
    common = [f"{tmp_path / 'm.py'}:load", str(tmp_path / "photos"), "--size", "32"]
    scanner.main(common + ["--facts", str(tmp_path / "f.csv"), "--out", str(tmp_path / "r.html"), "--json", str(tmp_path / "r.json")])
    out = capsys.readouterr().out
    assert "a, light = <night>" in out and "1 of 200 photos are not in the facts" in out and "1 files in the facts" in out
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "a, light = &lt;night&gt;" in html and "<night>" not in html and "Seen as b" in html and "http" not in html
    assert json.loads((tmp_path / "r.json").read_text())["gaps"][0]["value"] == "<night>"
    for extra in (["--burst", "b"], ["--facts", str(tmp_path / "f.csv"), "--budget", "9"], ["--facts", str(tmp_path / "no.csv")]):
        with pytest.raises(SystemExit):
            scanner.main(common + extra)


def test_clear_errors_about_facts(tmp_path):
    x, y, night = day_and_night((100, 100))
    run = lambda facts, images=x, labels=y, **kw: falter.check(Brightness(), images, facts, labels=labels, **kw)
    for facts, text in [({"a": [1]}, "each of the 200"), ({"a": night, "b": [1]}, "same number"), ({}, "each of the 200"),
                        ({"burst": night}, "besides"), ({"a": np.arange(200)}, "no class has 40")]:
        with pytest.raises(ValueError, match=text):
            run(facts)
    with pytest.raises(ValueError, match="no column called clip"):
        run({"a": night}, burst="clip")
    save_folder(tmp_path / "p", x, y, ["a", "b"])
    for rows, text in [([["name", "light"], ["a/0.png", "day"]], "called file"), ([["file"], ["a/0.png"]], "nothing else"),
                       ([["file", "l"], ["0.png", "day"]], "matches a photo"),
                       ([["file", "l"], ["a/0.png", "d"], ["a/0.png", "e"]], "more than once")]:
        write_csv(tmp_path / "f.csv", rows)
        with pytest.raises(ValueError, match=text):
            run(tmp_path / "f.csv", tmp_path / "p", None, size=32)


def test_unknown_values_are_left_out_of_both_sides():
    x, y, night = day_and_night((400, 0))
    light = np.where(night, "night", "day").astype(object)
    light[:100] = None
    light[100:120] = float("nan")
    r = falter.check(Brightness(), x, {"light": light}, labels=y, heatmaps=False)
    assert r.queries == 280 and r.gaps[0].bursts == r.gaps[0].other_bursts == 70


def test_check_is_repeatable():
    x, y, night = day_and_night()
    a, b = (falter.check(Brightness(), x, {"n": night}, labels=y, seed=2).to_dict() for _ in range(2))
    assert a == b


def test_one_camera_and_day_counts_once():
    unit = np.array([0, 0, 2, 3, 4, 5])
    _, days = F.take_groups({"date": ["1", "2", "1", "1", "", "1"], "camera": ["A", "A", "A", "B", "A", "A"]}, None)
    assert F.join_days(unit, days).tolist() == [0, 0, 0, 3, 4, 0]  # the first burst runs past midnight, and photo 4 has no date
    assert F.join_days(unit, None) is unit


def test_a_busy_day_is_not_a_confirmed_gap():
    x, y, night = day_and_night()
    row = np.arange(len(y))
    facts = {"light": np.where(night, "night", "day"), "burst": row}
    assert falter.check(Brightness(), x, facts, labels=y, heatmaps=False).gaps
    with pytest.raises(ValueError, match="delete the date column"):  # all night photos of a class are from one day
        falter.check(Brightness(), x, facts | {"date": np.where(night, "day 0", [f"day {i}" for i in row])}, labels=y, heatmaps=False)
    every_day = falter.check(Brightness(), x, facts | {"date": row}, labels=y, heatmaps=False)
    assert every_day.gaps and every_day.facts == ["light"]


def test_fixed_cameras_without_dates_get_a_warning():
    x, y, night = day_and_night()
    camera = {"camera": np.where(night, "A", "B")}
    said = lambda f: any("fixed cameras" in w for w in falter.check(Brightness(), x, f, labels=y, heatmaps=False).warnings)
    assert said(camera) and not said(camera | {"date": np.arange(len(y))}) and not said({"light": camera["camera"]})


def test_compare_counts_a_day_once_too():
    x, y, _ = day_and_night()
    with pytest.raises(ValueError, match="delete the date column"):
        falter.compare(Brightness(), Brightness(), x, {"date": ["one day"] * len(y)}, labels=y, conditions=[], heatmaps=False)
