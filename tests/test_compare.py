import json

import numpy as np
import pytest
import torch

import falter
from falter import compare_models as M, scanner
from test_facts import day_and_night, write_csv
from test_scan import Brightness, pictures, save_folder


def test_finds_where_the_new_model_is_worse_and_the_reverse_is_better():
    x, y, night = day_and_night()
    facts = {"light": np.where(night, "night", "day")}
    old, new = Brightness(0.1).train(), Brightness(0.3)
    r = falter.compare(old, new, x, facts, labels=y, classes=["red", "green"], conditions=["dark"])
    assert ("red", "light = night", "Confirmed") in {(c.class_name, c.where, c.label) for c in r.worse}
    assert {c.class_name for c in r.worse} == {"red"} and not r.better and not r.passed and old.training
    c = next(c for c in r.worse if c.where == "light = night")
    assert (c.old_accuracy, c.new_accuracy, c.change, c.photos) == (1, 0, -1, 50)
    assert len(c.examples) == 3 and c.examples[0]["old"] == "red" and c.examples[0]["new"] == "green"
    assert r.accuracy == {"red": [1.0, 0.5], "green": [1.0, 1.0]} and "FAIL" in str(r)
    back = falter.compare(new, old, x, facts, labels=y, classes=["red", "green"], conditions=["dark"])
    assert back.passed and not back.worse and {(c.where, c.change) for c in back.better} == {(c.where, -c.change) for c in r.worse}


def test_a_model_never_loses_to_itself():
    x, y, night = day_and_night()
    r = falter.compare(Brightness(), Brightness(), x, {"n": night}, labels=y)
    assert r.passed and not r.worse and not r.better and any("same answer" in w for w in r.warnings)


def test_both_models_see_the_same_images_and_the_halves_are_separate():
    x, y = pictures()
    seen = [], []
    models = Brightness(0.1), Brightness(0.3)
    for m, s in zip(models, seen):
        m.register_forward_hook(lambda m, a, out, s=s: s.append(a[0].clone()))
    r = falter.compare(*models, x, labels=y, conditions=["noise", "dark"], heatmaps=False)
    assert all(torch.equal(a, b) for a, b in zip(*seen, strict=True))
    assert sum(len(a) for s in seen for a in s) == r.queries


def test_bursts_count_once():
    x, y, night = day_and_night((400, 0))
    few = np.arange(400) // 2 % 15 + night * 100  # 30 bursts in all
    with pytest.raises(ValueError, match="counting each burst once"):
        falter.compare(Brightness(0.1), Brightness(), x, {"burst": few}, labels=y)
    pairs = [f"{i // 4}{n}" for i, n in enumerate(night)]
    r = falter.compare(Brightness(0.1), Brightness(), x, {"burst": pairs, "light": night}, labels=y, conditions=[], heatmaps=False)
    assert {c.where: c.photos for c in r.worse} == {"all photos": 100, "light = True": 50}


def test_labels():
    d = lambda share, n: -(np.arange(n) < share * n).astype(float)
    assert M.judge(d(0.02, 100), d(0.5, 100), 0.1) is None  # nothing in the search
    assert M.judge(d(0.2, 100), d(0.05, 100), 0.1) is None  # gone in the retest
    assert M.judge(d(0.2, 100), -d(0.5, 100), 0.1) is None  # the other way round in the retest
    assert M.judge(d(0.2, 100), d(0.12, 100), 0.1)[:2] == ("Likely", -0.12)
    assert M.judge(-d(0.2, 100), -d(0.3, 100), 0.1)[:2] == ("Confirmed", 0.3)


def test_folder_report_and_exit_code(tmp_path, capsys):
    x, y, night = day_and_night((100, 100))
    save_folder(tmp_path / "photos", x, y, ["a", "b"])
    write_csv(tmp_path / "f.csv", [["file", "light"]] + [[f"{'ab'[c]}/{i}.png", "<n>" if n else "day"] for i, (c, n) in enumerate(zip(y, night))])
    for name, limit in (("old", 0.1), ("new", 0.3)):  # both versions import a net.py of their own
        (tmp_path / name).mkdir()
        (tmp_path / name / "net.py").write_text(
            "import torch\nclass M(torch.nn.Module):\n    def forward(self, x):\n        m = x.mean((2, 3))\n"
            f"        return torch.stack([40 * (m[:, 0] - {limit}), 40 * (m[:, 1] - 0.05)], 1)\n")
        (tmp_path / name / "m.py").write_text("from net import M\ndef load():\n    return M()\n")
    old, new = (f"{tmp_path / n / 'm.py'}:load" for n in ("old", "new"))
    rest = [str(tmp_path / "photos"), "--size", "32", "--facts", str(tmp_path / "f.csv"), "--out", str(tmp_path / "r.html")]
    assert scanner.main([new, *rest, "--compare-to", old, "--json", str(tmp_path / "r.json")]) == 1
    assert "FAIL" in capsys.readouterr().out
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "light = &lt;n&gt;" in html and "<n>" not in html and "Old: a. New: b" in html and "darker, " in html and "http" not in html
    assert json.loads((tmp_path / "r.json").read_text())["passed"] is False
    assert scanner.main([old, *rest, "--compare-to", new, "--limit", "20", "--conditions", "none"]) == 0
    assert "darker" not in (tmp_path / "r.html").read_text(encoding="utf-8")
    for extra in (["--limit", "20"], ["--conditions", "dark"]):
        with pytest.raises(SystemExit):
            scanner.main([new, *rest, *extra])


def test_clear_errors():
    x, y = pictures()
    run = lambda **kw: falter.compare(Brightness(), Brightness(), x, labels=y, **kw)
    for kw, text in [({"limit": 10}, "between 0 and 1"), ({"conditions": ["fog"]}, "fog"), ({"facts": {"a": y}, "burst": "b"}, "called b")]:
        with pytest.raises(ValueError, match=text):
            run(**kw)
    r = falter.compare(Brightness(), Brightness(0.1), *pictures((100, 30))[:1], labels=pictures((100, 30))[1], heatmaps=False)
    assert r.not_judged == [["class 1", "", ""]] and list(r.accuracy) == ["class 0"]
