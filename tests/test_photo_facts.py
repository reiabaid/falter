import csv

import numpy as np
import pytest
from PIL import Image

import falter
from falter import photo_facts as P, scanner, talk
from test_scan import Brightness


def photo(path, taken=None, make=None, model=None, colour=(90, 90, 90)):
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    for tag, v in ((P.MAKE, make), (P.MODEL, model)):
        if v:
            exif[tag] = v
    if taken:
        exif.get_ifd(P.DETAILS)[P.TAKEN] = taken
    Image.new("RGB", (32, 32), colour).save(path, exif=exif.tobytes())


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("taken, part", [
    ("2026:07:01 05:59:59", "night"), ("2026:07:01 06:00:00", "morning"), ("2026:07:01 12:00:00", "afternoon"),
    ("2026:07:01 18:00:00", "evening"), ("2026:07:01 22:00:00", "night"), ("2026:07:01 00:00:01", "night"),
    ("2026:07:01 09:30:00\x00", "morning"), (b"2026:07:01 09:30:00", "morning"),
    ("2026:07:01 00:00:00", ""), ("0000:00:00 00:00:00", ""), ("    :  :     :  :  ", ""), ("2026:07:01", ""), (None, ""), (7, "")])
def test_time_of_day(taken, part):
    assert P.time_of_day(taken) == part


@pytest.mark.parametrize("make, model, name", [
    ("Canon", "Canon EOS 90D", "Canon EOS 90D"), ("Apple\x00", " iPhone 15 ", "Apple iPhone 15"), (None, "X100", "X100"),
    ("SONY", None, "SONY"), (None, None, ""), (None, '=HYPERLINK("x")', 'HYPERLINK("x")')])
def test_camera_name(make, model, name):
    assert P.camera(make, model) == name


def test_command_reads_every_kind_of_photo(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "my photos"
    photo(root / "deer" / "a.jpg", "2026:07:01 23:10:00", "Reconyx", "HP2X")
    photo(root / "deer" / "b, é.png", "2026:07:01 10:00:00")
    photo(root / "fox" / "sub" / "c.webp", None, "Canon", "Canon EOS 90D")
    photo(root / "fox" / "d.jpg")
    (root / "fox" / "e.jpg").write_bytes(b"not a photo")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert talk.main("facts from my photos".split()) == 0
    out = capsys.readouterr().out
    got = {r["file"]: (r["camera"], r["time_of_day"]) for r in rows("my photos.csv")}
    assert [r["date"] for r in rows("my photos.csv")] == ["2026-07-01", "2026-07-01", "", "", ""]
    assert got == {"deer/a.jpg": ("Reconyx HP2X", "night"), "deer/b, é.png": ("", "morning"), "fox/sub/c.webp": ("Canon EOS 90D", ""),
                   "fox/d.jpg": ("", ""), "fox/e.jpg": ("", "")}
    assert "known for 2 of 5" in out and "not enough to check yet" in out and 'on "my photos" using "my photos.csv"' in out
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_an_existing_csv_is_never_replaced(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    photo(tmp_path / "photos" / "a" / "a.jpg", "2026:07:01 10:00:00")
    (tmp_path / "photos.csv").write_text("mine")
    assert talk.main("facts from photos".split()) == 2
    assert "photos to photos_2.csv" in capsys.readouterr().err and (tmp_path / "photos.csv").read_text() == "mine"
    assert talk.main("facts from photos to photos_2.csv".split()) == 0 and len(rows("photos_2.csv")) == 1


def test_photos_without_details(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    photo(tmp_path / "photos" / "a" / "a.jpg")
    assert talk.main("facts from photos".split()) == 0
    out = capsys.readouterr().out
    assert "None of them still say" in out and "To use it" not in out and rows("photos.csv") == [{"file": "a/a.jpg"}]


@pytest.mark.parametrize("said, answer", [("facts", "I need your photos"), ("facts photos", "falter facts from photos"),
                                          ("facts from photo", "Did you mean photos?"), ("facts from photos to", 'after "to"'),
                                          ("facts from empty", "no sub-folders"), ("fact from photos", 'Did you mean "facts"')])
def test_unclear_requests_get_help(said, answer, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "photos").mkdir()
    (tmp_path / "empty").mkdir()
    assert talk.main(said.split()) == 2 and answer in capsys.readouterr().err


def many(root):
    """100 photos in each of two classes. The night photos of class a are dark, which the Brightness model gets wrong."""
    rng = np.random.default_rng(0)
    for i in range(100):
        for name, bright in (("a", 60 if i % 2 else 200), ("b", 60)):
            path = root / name / f"{i}.png"
            photo(path, f"2026:{i // 25 + 1:02}:{i % 25 + 1:02} {'23' if i % 2 else '10'}:00:01", "Canon", "Canon EOS 90D")
            with Image.open(path) as im:
                exif = im.getexif()
            noisy = np.clip(rng.integers(-25, 26, (32, 32, 3)) + rng.integers(-25, 26, (4, 4, 1)).repeat(8, 0).repeat(8, 1) + bright, 0, 255)
            Image.fromarray(noisy.astype(np.uint8)).save(path, exif=exif.tobytes())


def test_the_csv_finds_a_night_weakness(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    many(tmp_path / "photos")
    assert talk.main("facts from photos".split()) == 0
    assert "not enough" not in capsys.readouterr().out
    seen = {(g.class_name, g.fact, g.value, g.label) for g in falter.check(NightBlind(), "photos", "photos.csv", size=32, heatmaps=False).gaps}
    assert seen == {("a", "time_of_day", "night", "Confirmed")}


class NightBlind(Brightness):
    def forward(self, x):
        import torch
        m = x.mean((1, 2, 3))
        return torch.stack([40 * (m - 0.5), 40 * (0.5 - m)], 1)


def test_a_night_keeps_one_date():
    assert [P.date_of(f"2026:07:{t}") for t in ("01 23:59:00", "02 00:00:01", "02 05:59:59", "02 06:00:00", "02 00:00:00")] == \
        ["2026-07-01"] * 3 + ["2026-07-02"] * 2
    assert P.date_of("0000:00:00 00:00:00") == P.date_of(None) == P.date_of("0001:01:01 01:00:00") == ""


def test_one_busy_day_is_not_enough(tmp_path):
    for i in range(50):
        photo(tmp_path / "p" / "a" / f"{i}.jpg", f"2026:07:01 23:{i:02}:01")
        photo(tmp_path / "p" / "a" / f"d{i}.jpg", f"2026:{i // 25 + 1:02}:{i % 25 + 1:02} 10:00:01")
    _, text = P.make_csv(tmp_path / "p", tmp_path / "f.csv")
    assert "on 51 days" in text and "not enough to check yet" in text


def test_guided_mode_can_make_the_csv(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    many(tmp_path / "photos")
    (tmp_path / "m.py").write_text("")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    seen = []
    monkeypatch.setattr(scanner, "main", lambda argv, plain=False: seen.append(argv) or 0)
    for want in (["--facts", "photos.csv"], []):  # the second time the file is there, so it is left alone
        answers = iter(["1", "m.py", "photos", "make", "", "yes"])
        monkeypatch.setattr("builtins.input", lambda q: next(answers))
        assert talk.main([]) == 0
        assert seen.pop() == ["m.py", "photos", *want]
    assert "already exists" in capsys.readouterr().out
