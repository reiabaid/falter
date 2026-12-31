"""`falter facts from photos`: make the CSV of facts from the details that cameras store inside photo files (EXIF).

It lists every photo with its camera, the time of day and the date, where the file still says so. Nothing is guessed: a missing
detail stays blank, which Falter reads as unknown. Location is never read. The photos themselves are not changed.
"""
import csv
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from .facts import MIN_SIDE, burst_units, join_days, take_groups
from .scanner import _Folder

MAKE, MODEL, DETAILS, TAKEN = 0x010F, 0x0110, 0x8769, 0x9003
HOURS = {"morning": "6:00 to 11:59", "afternoon": "12:00 to 17:59", "evening": "18:00 to 21:59", "night": "22:00 to 5:59"}


def time_of_day(taken):
    """A part of the day from an EXIF date and time by the camera's clock, or "" if it is not usable."""
    try:
        t = datetime.strptime(_clean(taken)[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return ""
    if (t.hour, t.minute, t.second) == (0, 0, 0):  # nearly always a date saved without a time
        return ""
    return "night" if t.hour < 6 or t.hour >= 22 else "morning" if t.hour < 12 else "afternoon" if t.hour < 18 else "evening"


def date_of(taken):
    """The date of an EXIF date and time, or "". Photos from before 6:00 go with the evening before, so a night is not cut in two."""
    try:
        t = datetime.strptime(_clean(taken)[:19], "%Y:%m:%d %H:%M:%S")
        return f"{t - timedelta(hours=6) if time_of_day(taken) else t:%Y-%m-%d}"
    except (ValueError, OverflowError):
        return ""


def _clean(v):
    """Text from an EXIF value. A leading = + - @ is dropped, because a spreadsheet would run it as a formula."""
    v = v.decode("utf-8", "ignore") if isinstance(v, bytes) else str(v or "")
    return " ".join("".join(c if c.isprintable() else " " for c in v).split()).lstrip("=+-@ ")


def camera(make, model):
    make, model = _clean(make), _clean(model)
    return model if model.lower().startswith(make.lower()) else f"{make} {model}".strip()


def details(path):
    """{camera, time_of_day, date} of one photo, "" where unknown."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            taken = exif.get_ifd(DETAILS).get(TAKEN)
            return {"camera": camera(exif.get(MAKE), exif.get(MODEL)), "time_of_day": time_of_day(taken), "date": date_of(taken)}
    except Exception:  # damaged details can fail in many ways, and one bad photo should not stop the rest
        return {"camera": "", "time_of_day": "", "date": ""}


def make_csv(photos, out):
    """Write the CSV and return ({fact: values, one per photo}, a summary in words). Facts no photo has are left out."""
    out = Path(out)
    if out.exists():
        raise ValueError(f"{out} already exists, and you may have added to it. Choose another name, such as: "
                         f"falter facts from {photos} to {out.stem}_2.csv")
    data = _Folder(photos, 224, None)
    rows = [details(p) for p in data.paths]
    facts = {k: [r[k] for r in rows] for k in ("camera", "time_of_day", "date")}
    facts = {k: v for k, v in facts.items() if any(v)}
    with open(out, "x", encoding="utf-8-sig", newline="") as f:  # Excel needs the "-sig" to show accents
        w = csv.writer(f)
        w.writerow(["file", *facts])
        w.writerows(zip([p.relative_to(data.root).as_posix() for p in data.paths], *facts.values()))
    return facts, summary(facts, data.labels, out)


def summary(facts, labels, out):
    n, lines = len(labels), [f"Saved {out} with {len(labels):,} photos."]
    table = dict(facts)
    _, days = take_groups(table, None)
    if not table:
        return "\n".join(lines + [
            "None of them still say which camera took them or when. Photos from messaging apps and websites usually lose that.",
            "You can add your own columns to the file, such as place or weather."])
    unit, enough = join_days(burst_units(None, n), days), False
    tests = lambda mask: len(np.unique(unit[mask]))
    for k, values in table.items():
        values = np.array(values)
        count = Counter(values[values != ""].tolist())
        lines.append(f"\n{k}: known for {sum(count.values()):,} of {n:,} photos")
        for v, c in count.most_common(10):
            lines.append(f"  {v}{f' ({HOURS[v]})' if k == 'time_of_day' else ''}: {c:,}")
            enough |= any(min(tests((values == v) & at), tests((values != v) & (values != "") & at)) >= MIN_SIDE
                          for at in (labels == c for c in np.unique(labels)))
        if len(count) > 10:
            lines.append(f"  and {len(count) - 10} more")
    if days is not None:
        lines.append(f"\ndate: known for {sum(d is not None for d in days):,} of {n:,} photos, on {len(set(facts['date']) - {''}):,} days")
        lines.append("  Photos of a class from one camera and day will count as one test, because one animal that stays all day is\n"
                     "  not many tests. If your photos show something different each time, delete the date column.")
    lines.append("")
    if not enough:
        lines.append(f"This is not enough to check yet. A class needs at least {MIN_SIDE} separate tests with a value, such as night, "
                     f"and {MIN_SIDE} with other values.")
    if "time_of_day" in facts:
        lines.append("Times come from each camera's own clock, so they are wrong if the clock was.")
    return "\n".join(lines + ["You can add your own columns to the file, such as place or weather."])
