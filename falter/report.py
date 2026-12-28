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
        --badbg:#fbe9e7; --maybebg:#fdf1d8; }
@media (prefers-color-scheme: dark) { :root { --ink:#e8ebf0; --soft:#a3adbd; --line:#343c49; --page:#14181f;
        --card:#1d232c; --bad:#ff9d94; --maybe:#f2c46d; --badbg:#43211f; --maybebg:#3d3117; } }
* { box-sizing:border-box }
body { margin:0; background:var(--page); color:var(--ink); font:16px/1.5 system-ui,sans-serif }
main { max-width:1000px; margin:auto; padding:32px 20px 64px }
h1 { font-size:28px; margin:0 0 4px } h2 { font-size:20px; margin:36px 0 12px } h3 { font-size:17px; margin:0 }
p { margin:6px 0 } .soft { color:var(--soft) }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px; margin:12px 0 }
.warn { border-left:4px solid var(--maybe) }
.tag { font-size:13px; font-weight:600; border-radius:4px; padding:2px 8px; margin-left:8px }
.Confirmed { color:var(--bad); background:var(--badbg) } .Likely { color:var(--maybe); background:var(--maybebg) }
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
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Falter report</title><style>{CSS}</style></head><body><main>
<h1>Falter report</h1>
<p>{len(r.weaknesses)} weaknesses found: {sure} confirmed and {len(r.weaknesses) - sure} likely.</p>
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
<div class="card wide"><table><tr><th>Class</th><th>Accuracy, unchanged images</th><th>Weaknesses</th></tr>{clean}</table></div>
</main></body></html>
"""
