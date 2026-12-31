"""The HTML report: one file that needs no internet connection."""
import base64
import io
from html import escape

import numpy as np
from PIL import Image

STRENGTH = {1: "mild", 2: "middle", 3: "strong"}
WORDS = {"dark": "darker", "bright": "brighter", "contrast": "low contrast", "gray": "less colour", "blur": "blurred",
         "noise": "grainy noise", "rotate": "rotated", "occlude": "partly covered", "motion": "motion blur",
         "jpeg": "heavy JPEG compression"}
CSS = """
:root { --ink:#1d2430; --soft:#5b6575; --line:#dde2ea; --page:#f6f7f9; --card:#fff; --bad:#b3261e; --maybe:#8a5a00;
        --badbg:#fbe9e7; --maybebg:#fdf1d8; --good:#1b6b3a; --goodbg:#e2f3e8; }
@media (prefers-color-scheme: dark) { :root { --ink:#e8ebf0; --soft:#a3adbd; --line:#343c49; --page:#14181f;
        --card:#1d232c; --bad:#ff9d94; --maybe:#f2c46d; --badbg:#43211f; --maybebg:#3d3117; --good:#8fdcab; --goodbg:#1d3a28; } }
* { box-sizing:border-box }
body { margin:0; background:var(--page); color:var(--ink); font:16px/1.5 system-ui,sans-serif }
main { max-width:1000px; margin:auto; padding:32px 20px 64px }
h1 { font-size:28px; margin:0 0 4px } h2 { font-size:20px; margin:36px 0 12px } h3 { font-size:17px; margin:0 }
p { margin:6px 0 } .soft { color:var(--soft) }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px; margin:12px 0 }
.warn { border-left:4px solid var(--maybe) }
.tag { font-size:13px; font-weight:600; border-radius:4px; padding:2px 8px; margin-left:8px }
.Confirmed { color:var(--bad); background:var(--badbg) } .Likely { color:var(--maybe); background:var(--maybebg) }
.good .Confirmed { color:var(--good); background:var(--goodbg) }
.wide { overflow-x:auto } table { border-collapse:collapse; font-size:14px }
th,td { text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); white-space:nowrap }
.shots { display:flex; flex-wrap:wrap; gap:16px } .card table + p, .wide + p { margin-top:12px }
figure { margin:0 } figure div { display:flex; gap:4px } img { width:112px; height:112px; object-fit:contain; border-radius:4px }
figcaption { font-size:13px; color:var(--soft); margin-top:4px; max-width:460px }
"""


def _picture(pixels, heat=None):
    if heat is not None:  # redder where the model looked
        a = 0.6 * heat[..., None]
        pixels = (pixels * (1 - a) + np.array([255, 40, 0]) * a).round().astype(np.uint8)
    im = Image.fromarray(pixels)
    if min(im.size) < 112:  # keep small images crisp
        k = -(-112 // min(im.size))
        im = im.resize((im.width * k, im.height * k), Image.Resampling.NEAREST)
    im.thumbnail((224, 224))
    f = io.BytesIO()
    im.save(f, "PNG" if heat is None and max(pixels.shape) < 64 else "JPEG", quality=88)
    kind = "png" if f.getvalue()[:4] == b"\x89PNG" else "jpeg"
    return f"data:image/{kind};base64,{base64.b64encode(f.getvalue()).decode()}"


def _example(e):
    shots = [(e["before"], None, "unchanged image")]
    if e["before_map"] is not None:
        shots.append((e["before"], e["before_map"], "where the model looked in the unchanged image"))
    shots.append((e["after"], None, "changed image"))
    if e["after_map"] is not None:
        shots.append((e["after"], e["after_map"], "where the model looked in the changed image"))
    images = "".join(f'<img src="{_picture(p, h)}" alt="{alt}">' for p, h, alt in shots)
    return f"<figure><div>{images}</div><figcaption>Now seen as {escape(e['predicted'])}</figcaption></figure>"


def _card(group):
    first = max(group, key=lambda w: (w.label == "Confirmed", w.drop))
    rows = "".join(
        f"<tr><td>{STRENGTH[w.severity]}</td><td>{w.clean_accuracy:.0%} to {w.accuracy:.0%}</td>"
        f"<td>{w.points}</td><td>{w.images}</td>"
        f'<td><span class="tag {w.label}" style="margin:0">{w.label}</span></td></tr>'
        for w in sorted(group, key=lambda w: w.severity))
    shots = "".join(_example(e) for e in first.examples)
    look = lambda e, key: ", where the model looked" if e[key] is not None else ""
    guide = "".join(f'<p class="soft">Left to right: unchanged image{look(e, "before_map")}, {STRENGTH[first.severity]} change'
                    f'{look(e, "after_map")}.</p>' for e in first.examples[:1])
    return (f'<section class="card"><h3>{escape(first.class_name)}, {WORDS[first.condition]}'
            f'<span class="tag {first.label}">{first.label}</span></h3>'
            f'<div class="wide"><table><tr><th>Strength</th><th>Accuracy</th><th>Likely size of the drop</th>'
            f"<th>Retest images</th><th>Label</th></tr>{rows}</table></div>"
            + (f'{guide}<div class="shots">{shots}</div>' if shots else "") + "</section>")


def render(r):
    groups = {}
    for w in r.weaknesses:
        groups.setdefault((w.class_name, w.condition), []).append(w)
    sure = sum(w.label == "Confirmed" for w in r.weaknesses)
    mapped = any(e["after_map"] is not None for w in r.weaknesses for e in w.examples)
    clean = "".join(f"<tr><td>{escape(n)}</td><td>{v:.0%}</td><td>{sum(w.class_name == n for w in r.weaknesses)}</td></tr>"
                    for n, v in r.clean_accuracy.items())
    cards = "".join(_card(g) for g in groups.values()) or (
        '<p class="card">No weakness passed the retest. That is not proof that there are none: '
        "the scan can miss some, and it only covers the conditions listed below.</p>")
    return _page(f"""<p>{len(r.weaknesses)} weaknesses found: {sure} confirmed and {len(r.weaknesses) - sure} likely.</p>
<p class="soft">{len(r.class_names)} classes, {len(r.conditions)} conditions, {r.queries:,} images shown to the model.</p>
{"".join(f'<p class="card warn">{escape(w)}</p>' for w in r.warnings)}
<h2>Weaknesses</h2>
{cards}
<h2>How to read this</h2>
<div class="card">
<p>A weakness is a class and condition where accuracy falls by at least 20 points. Each one was found on one half
of the images, then measured again on the other half. Only that second measurement is shown.</p>
<p><b>Confirmed:</b> even the low end of the measured range is a drop of 20 points or more.</p>
<p><b>Likely:</b> the measured drop is 20 points or more, but the low end of its range is below 20, so the true drop may be smaller.</p>
<p>Examples are images the model got right before the change and wrong after it.{" Red areas show where the model looked (Grad-CAM). They are a hint, not a full explanation." if mapped else ""}</p>
<p>The scan does not find everything. A class or condition that is not listed may still have a weakness.</p>
<p class="soft">Conditions tested: {", ".join(WORDS[k] for k in r.conditions)}.</p>
</div>
<h2>Classes scanned</h2>
<div class="card wide"><table><tr><th>Class</th><th>Accuracy, unchanged images</th><th>Weaknesses</th></tr>{clean}</table></div>""")


def _page(body):
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Falter report</title><style>{CSS}</style></head><body><main>
<h1>Falter report</h1>
{body}
</main></body></html>
"""


def _shots(title, photos):
    if not photos:
        return ""
    look = ", then where the model looked" if photos[0]["map"] is not None else ""
    figures = "".join(
        f'<figure><div><img src="{_picture(e["image"])}" alt="photo">'
        + (f'<img src="{_picture(e["image"], e["map"])}" alt="where the model looked">' if e["map"] is not None else "")
        + f"</div><figcaption>Seen as {escape(e['predicted'])}</figcaption></figure>" for e in photos)
    return f'<p class="soft">{title}{look}:</p><div class="shots">{figures}</div>'


def _gap(g):
    name, value = escape(g.class_name), f"{escape(g.fact)} = {escape(g.value)}"
    return (f'<section class="card"><h3>{name}, {value}<span class="tag {g.label}">{g.label}</span></h3>'
            f"<p>The model gets <b>{g.accuracy:.0%}</b> of these {name} photos right, against <b>{g.other_accuracy:.0%}</b> of "
            f"its other {name} photos. The gap is likely {g.points}.</p>"
            f'<p class="soft">Measured on {g.bursts} photos with {value} and {g.other_bursts} without, photos of one burst, or of one camera and day if you gave dates, counting once.</p>'
            + "".join(f"<p><b>Note:</b> {escape(t)}</p>" for t in g.tangled)
            + _shots(f"Wrong, with {value}", g.examples[0]) + _shots(f"Right, other {name} photos", g.examples[1])
            + "</section>")


def render_check(r):
    sure = sum(g.label == "Confirmed" for g in r.gaps)
    mapped = any(e["map"] is not None for g in r.gaps for side in g.examples for e in side)
    cards = "".join(map(_gap, r.gaps)) or (
        '<p class="card">No gap of 20 points or more passed the retest. That is not proof that there are none: small sets of '
        "photos can hide one, and only the facts you gave were checked.</p>")
    classes = "".join(f"<tr><td>{escape(n)}</td><td>{v:.0%}</td><td>{sum(g.class_name == n for g in r.gaps)}</td></tr>"
                      for n, v in r.accuracy.items())
    missed = "".join(f"<tr>{''.join(f'<td>{escape(v)}</td>' for v in row)}</tr>" for row in r.not_judged)
    return _page(f"""<p>{len(r.gaps)} gaps found: {sure} confirmed and {len(r.gaps) - sure} likely.</p>
<p class="soft">{r.judged} class and value pairs judged, {r.queries:,} photos shown to the model. Facts checked: {escape(", ".join(r.facts))}.</p>
{"".join(f'<p class="card warn">{escape(w)}</p>' for w in r.warnings)}
<h2>Where the model does worse</h2>
{cards}
<h2>How to read this</h2>
<div class="card">
<p>A gap is a class and a real condition where accuracy is at least 20 points lower than on the other photos of that class.
Each one was found on one half of the photos, then measured again on the other half. Only that second measurement is shown.</p>
<p><b>Confirmed:</b> even the low end of the measured range is a gap of 20 points or more.</p>
<p><b>Likely:</b> the measured gap is 20 points or more, but the low end of its range is below 20, so the true gap may be smaller.</p>
<p><b>A gap shows where the model does worse, not why.</b> The two sets are different photos, so something you did not list may be the cause.
The result holds for photos like these, not for a new camera or place.</p>
{"<p>Red areas show where the model looked (Grad-CAM). They are a hint, not a full explanation.</p>" if mapped else ""}
</div>
<h2>Classes checked</h2>
<div class="card wide"><table><tr><th>Class</th><th>Accuracy, all its photos</th><th>Gaps</th></tr>{classes}</table></div>
{f'<h2>Not judged: too few photos</h2><details class="card"><summary>{len(r.not_judged)} class and value pairs</summary><div class="wide"><table><tr><th>Class</th><th>Fact</th><th>Value</th></tr>{missed}</table></div></details>' if missed else ""}""")


def _where(text):
    """Plain words for "blur, strength 3"; other places are shown as they are."""
    name, _, s = text.rpartition(", strength ")
    return f"{WORDS[name]}, {STRENGTH[int(s)]}" if name in WORDS else text


def _changes(name, changes):
    """One card for everything that changed in a class."""
    rows = "".join(
        f"<tr><td>{escape(_where(c.where))}</td><td>{c.old_accuracy:.0%}</td><td>{c.new_accuracy:.0%}</td><td>{c.points}</td>"
        f'<td>{c.photos}</td><td><span class="tag {c.label}" style="margin:0">{c.label}</span></td></tr>' for c in changes)
    top, shots = changes[0], ""
    if top.examples:
        mapped = top.examples[0]["new_map"] is not None
        shots = "".join(
            f'<figure><div><img src="{_picture(e["image"])}" alt="photo">'
            + (f'<img src="{_picture(e["image"], e["old_map"])}" alt="where the old model looked">'
               f'<img src="{_picture(e["image"], e["new_map"])}" alt="where the new model looked">' if mapped else "")
            + f"</div><figcaption>Old: {escape(e['old'])}. New: {escape(e['new'])}</figcaption></figure>" for e in top.examples)
        look = ", then where the old and the new model looked" if mapped else ""
        what = "Right before, wrong now" if top.change < 0 else "Wrong before, right now"
        shots = f'<p class="soft">{what} ({escape(_where(top.where))}){look}:</p><div class="shots">{shots}</div>'
    return (f'<section class="card"><h3>{escape(name)}</h3><div class="wide"><table><tr><th>Where</th><th>Old</th><th>New</th>'
            f"<th>Likely size of the change</th><th>Retest photos</th><th>Label</th></tr>{rows}</table></div>{shots}</section>")


def render_comparison(r):
    def cards(changes, none):
        groups = {}
        for c in changes:
            groups.setdefault(c.class_name, []).append(c)
        return "".join(_changes(n, g) for n, g in groups.items()) or f'<p class="card">{none}</p>'
    old, new = r.average
    limit, sure = f"{r.limit * 100:g} points", sum(c.label == "Confirmed" for c in r.worse)
    verdict = ("No place is confirmed to be worse." if r.passed else
               f"The new model is confirmed to be worse in {sure} place{'s' * (sure != 1)}.")
    mapped = any(e["new_map"] is not None for c in r.worse + r.better for e in c.examples)
    classes = "".join(f"<tr><td>{escape(n)}</td><td>{a:.0%}</td><td>{b:.0%}</td><td>{sum(c.class_name == n for c in r.worse)}</td>"
                      f"<td>{sum(c.class_name == n for c in r.better)}</td></tr>" for n, (a, b) in r.accuracy.items())
    tested = "; ".join(t for t in (f"facts: {escape(', '.join(r.facts))}" if r.facts else "",
                                   "artificial conditions: " + ", ".join(WORDS[k] for k in r.conditions) if r.conditions else "") if t)
    return _page(f"""<p><b>{verdict}</b> Average accuracy went from {old:.1%} to {new:.1%}.</p>
<p class="soft">Worse in {len(r.worse)} places, better in {len(r.better)}. {r.queries:,} images shown to the two models together.</p>
{"".join(f'<p class="card warn">{escape(w)}</p>' for w in r.warnings)}
<h2>Where the new model is worse</h2>
{cards(r.worse, f"No fall of {limit} or more passed the retest. That is not proof that there are none.")}
<h2>Where it is better</h2>
<div class="good">{cards(r.better, f"No gain of {limit} or more passed the retest.")}</div>
<h2>How to read this</h2>
<div class="card">
<p>Both models saw exactly the same photos. A change counts if accuracy moved by at least {limit}. Each one was found on one half of
the photos, then measured again on the other half. Only that second measurement is shown.</p>
<p><b>Confirmed:</b> even the low end of the measured range is a change of {limit} or more.</p>
<p><b>Likely:</b> the measured change is {limit} or more, but the low end of its range is smaller, so the true change may be too.</p>
{"<p>Red areas show where each model looked (Grad-CAM). They are a hint, not a full explanation.</p>" if mapped else ""}
<p class="soft">Checked: each class as a whole{"; " + tested if tested else ""}.</p>
</div>
<h2>Classes compared</h2>
<div class="card wide"><table><tr><th>Class</th><th>Old accuracy</th><th>New accuracy</th><th>Worse</th><th>Better</th></tr>{classes}</table></div>""")
