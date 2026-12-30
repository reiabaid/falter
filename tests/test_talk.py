import json

import numpy as np
import pytest
import torch
import torchvision

import falter
from falter import conditions as C, demo, loading as L, scanner, talk
from test_scan import Brightness, pictures, save_folder

MODEL = ("import torch\nclass M(torch.nn.Module):\n    def forward(self, x):\n        m = x.mean((2, 3))\n"
         "        return torch.stack([40 * (m[:, 0] - 0.3), 40 * (m[:, 1] - 0.05)], 1)\ndef load():\n    return M()\n")


@pytest.fixture
def place(tmp_path, monkeypatch):
    save_folder(tmp_path / "photos", *pictures(), ["red", "green"][::-1])  # folders in the model's order: "green" is the reds
    (tmp_path / "my_model.py").write_text(MODEL)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("said, meant", [
    ("test m.py on photos", "m.py photos"),
    ("check m.pt on my photos for motion blur and darkness", "m.pt|my photos --conditions motion,dark"),
    ("test m.py on photos using facts.csv --size 32", "m.py photos --facts facts.csv --size 32"),
    ("test hf:a/b in on photos for blurry, grainy or shaky pictures", "hf:a/b in|photos --conditions blur,noise,motion"),
    ("compare old.pt with new.pt on photos", "new.pt photos --compare-to old.pt"),
    ("Compare old.pt With new.pt on photos using f.csv for blur", "new.pt photos --compare-to old.pt --facts f.csv --conditions blur"),
])
def test_plain_words(said, meant):
    out = talk.translate(said.split())
    want = [w for w in meant.replace("|", " ").split()]
    assert " ".join(out).split() == want


def test_every_condition_has_words():
    assert set(talk.WORDS) == set(C.ALL) and all(talk.conditions_in([w]) == [k] for w, k in talk.MEANS.items())


@pytest.mark.parametrize("said, answer", [
    ("test m.py", "I need your photos"), ("test", "I need the model"), ("compare a.py on photos", 'after "with"'),
    ("test m.py on photos for blury", 'Did you mean "blur'), ("test m.py on photos for", "Say which changes"),
    ("test m.py on photos using f.csv for blur", "one at a time"), ("tset m.py on photos", 'Did you mean "test"'),
    ("my_model.py", "falter test my_model.py on photos")])
def test_unclear_words_get_help(said, answer, capsys):
    assert talk.main(said.split()) == 2
    assert answer in capsys.readouterr().err


def test_test_and_compare_from_plain_words(place, capsys):
    assert talk.main("test my_model.py on photos for darkness --size 32 --normalize none".split()) == 0
    out = capsys.readouterr().out
    assert "green, dark, strength 3" in out and (place / "falter_report.html").exists()
    (place / "old.py").write_text(MODEL.replace("0.3", "0.1"))
    assert talk.main("compare old.py with my_model.py on photos for darkness --size 32 --normalize none".split()) == 1
    assert "FAIL" in capsys.readouterr().out


def test_wrong_paths_get_a_suggestion(place, capsys):
    for said, answer in [("test my_modle.py on photos", "my_model.py?"), ("test my_model.py on photo", "photos?"),
                         ("test my_model.py on photos using f.csv", "cannot find the file")]:
        with pytest.raises(SystemExit) as e:
            talk.main(said.split())
        err = capsys.readouterr().err
        assert e.value.code == 2 and answer in err and "usage" not in err


def test_guided_mode_asks_again_and_runs(place, capsys, monkeypatch):
    answers = iter(["9", "1", "nope.py", '"my_model.py"', "photo", "photos", "", "big", "32", "maybe", "yes"])
    monkeypatch.setattr("builtins.input", lambda q: next(answers))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    seen = []
    monkeypatch.setattr(scanner, "main", lambda argv, plain=False: seen.append((argv, plain)) or 0)
    assert talk.main([]) == 0
    out = capsys.readouterr().out
    assert seen == [(["my_model.py", "photos", "--size", "32"], True)] and "Found 2 classes and 200 photos" in out
    assert "Type 1, 2 or 3." in out and "Did you mean photos?" in out and "falter test my_model.py on photos --size 32" in out


def test_guided_mode_can_be_left(capsys, monkeypatch):
    def leave(q):
        raise EOFError
    monkeypatch.setattr("builtins.input", leave)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    assert talk.main([]) == 130 and "Stopped" in capsys.readouterr().out
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert talk.main([]) == 0 and "falter demo" in capsys.readouterr().out


def test_weights_are_recognised_without_a_python_file(tmp_path):
    net = torchvision.models.resnet18(num_classes=4).eval()
    torch.save({"epoch": 3, "state_dict": {f"module.{k}": v for k, v in net.state_dict().items()}}, tmp_path / "w.pt")
    m = L.open_any(tmp_path / "w.pt")
    x = torch.rand(2, 3, 64, 64)
    assert "resnet18 with 4 classes" in m.note and torch.equal(m.net.eval()(x), net(x))
    torch.save({"layer.weight": torch.rand(3, 3)}, tmp_path / "own.pt")
    with pytest.raises(ValueError, match="do not fit any.*\n*(.|\n)*def load"):
        L.open_any(tmp_path / "own.pt")


def test_a_file_with_hidden_code_is_not_opened(tmp_path):
    torch.save(Brightness(), tmp_path / "whole.pt")
    with pytest.raises(ValueError, match="hidden code"):
        L.open_any(tmp_path / "whole.pt")


def test_normalising_is_worked_out():
    x, y = pictures()
    data = scanner._Arrays(x, y, None)
    for name, (mean, std) in L.NORMALS.items():
        class Net(torch.nn.Module):  # surest when undoing its own normalising gives back a picture it knows
            def forward(self, z):
                back = (z * torch.tensor(std).view(3, 1, 1) + torch.tensor(mean).view(3, 1, 1)).mean((2, 3))
                far = torch.cdist(back, torch.tensor([[0.45, 0.05, 0.05], [0.05, 0.45, 0.05]]))
                return -40 * far / (1 + 100 * far.amin(1, keepdim=True))
        assert L.guess_normal(Net(), data, "cpu") == name


def test_classes_are_matched_by_name():
    names, order = L.match_classes(["Pad Thai", "ramen", "Apple-Pie"], ["apple_pie", "pad_thai"])
    assert names == ["apple_pie", "pad_thai", "ramen"] and order == [2, 0, 1]
    with pytest.raises(ValueError, match="Did you mean ramen"):
        L.match_classes(["Pad Thai", "ramen"], ["raman"])


def test_hugging_face_model(tmp_path, capsys):
    T = pytest.importorskip("transformers")
    config = T.ResNetConfig(embedding_size=8, hidden_sizes=[8, 8], depths=[1, 1], layer_type="basic",
                            id2label={0: "Sky", 1: "Green", 2: "RED"}, label2id={"Sky": 0, "Green": 1, "RED": 2})
    nets = T.ResNetForImageClassification(config), T.ResNetForImageClassification(config)
    for name, net in zip(("one", "two"), nets):
        net.save_pretrained(tmp_path / name)
        (tmp_path / name / "preprocessor_config.json").write_text(json.dumps(
            {"image_processor_type": "ViTImageProcessor", "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "size": {"height": 32, "width": 32}}))
    m = L.open_any(tmp_path / "one")
    assert (m.normal, m.size, m.classes) == (((0.5,) * 3,) * 2, 32, ["Sky", "Green", "RED"])
    save_folder(tmp_path / "photos", *pictures(), ["red", "green"])
    args = ["--out", str(tmp_path / "r.html"), "--conditions", "dark"]
    scanner.main([str(tmp_path / "one"), str(tmp_path / "photos"), *args])
    scanner.main([str(tmp_path / "one"), str(tmp_path / "photos"), "--compare-to", str(tmp_path / "two"), *args])
    assert "resnet model with 3 classes" in capsys.readouterr().out


def test_demo_shows_that_the_network_relies_on_colour(tmp_path, capsys):
    assert talk.main(["demo", str(tmp_path / "d.html")]) == 0
    out = capsys.readouterr().out
    assert "gray, strength 3" in out and "Warning" not in out and "Now seen as" in (tmp_path / "d.html").read_text(encoding="utf-8")
    assert falter.scan(demo.train(), *demo.pictures(40, 5), heatmaps=False).clean_accuracy["class 0"] > 0.9
