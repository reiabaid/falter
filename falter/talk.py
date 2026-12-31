"""The `falter` command in plain words, and a guided mode that asks what it needs.

    falter                                              asks simple questions
    falter demo                                         a sample report, with nothing to set up
    falter test my_model.py on photos
    falter test weights.pt on photos for blur and darkness
    falter test my_model.py on photos using photos.csv
    falter compare old.pt with new.pt on photos
    falter facts from photos                            makes photos.csv from the details stored in the photos

The options of the longer form (see `falter --help`) can be added at the end.
"""
import difflib
import re
import sys
from pathlib import Path

from . import conditions as C, loading, scanner

TEST, COMPARE = {"test", "check", "scan", "try"}, {"compare"}
WORDS = {
    "dark": "dark darker darkness dim night shade", "bright": "bright brighter brightness glare sun light",
    "contrast": "contrast fog foggy haze hazy faded", "gray": "gray grey grayscale greyscale colour color colours colors",
    "blur": "blur blurry blurred focus", "motion": "motion movement moving shake shaky shaking",
    "noise": "noise noisy grain grainy", "rotate": "rotate rotated rotation turned tilt tilted angle",
    "occlude": "occlude occluded occlusion covered hidden blocked", "jpeg": "jpeg jpg compression compressed quality"}
MEANS = {w: k for k, words in WORDS.items() for w in words.split()}
FILLER = {"and", "or", "the", "a", "my", "in", "low", "less", "poor", "loss", "of", "out", "images", "photos", "pictures", "image"}
HELP = """Falter finds where an image classifier fails.

  falter                                       answer a few questions, and it does the rest
  falter demo                                  see a sample report, with nothing to set up
  falter test MODEL on PHOTOS                  find weak spots
  falter test MODEL on PHOTOS for blur         test only some changes
  falter test MODEL on PHOTOS using FACTS.csv  check real conditions, such as night or camera
  falter compare OLD with NEW on PHOTOS        find where a new model got worse
  falter facts from PHOTOS                     make FACTS.csv from the camera and time stored in your photos

MODEL is a .py file with a load() function, saved weights of a common design (.pt, .pth, .safetensors),
or hf:name for a Hugging Face model. PHOTOS is a folder with one sub-folder of photos per class.

All options: falter --help-all"""


class Unclear(ValueError):
    pass


def conditions_in(words):
    """The conditions that everyday words stand for, in the order they were said."""
    said = [w for w in re.split(r"[\s,]+", " ".join(words).lower()) if w]
    if "motion" in said:  # "motion blur" is one condition, not two
        said = [w for i, w in enumerate(said) if not (w == "blur" and i and said[i - 1] == "motion")]
    out = []
    for w in said:
        if w in FILLER:
            continue
        if w not in MEANS:
            close = difflib.get_close_matches(w, MEANS, 1)
            raise Unclear(f'I do not know the condition "{w}".' + (f' Did you mean "{close[0]}"?' if close else
                          f" You can say: {', '.join(v.split()[0] for v in WORDS.values())}."))
        if MEANS[w] not in out:
            out.append(MEANS[w])
    if not out:
        raise Unclear('Say which changes to test after "for", such as: for blur and darkness')
    return out


def parts(words, keywords):
    """Split words at the keywords: {"": before the first, keyword: what follows it}."""
    out, now = {"": []}, ""
    for w in words:
        if w.lower() in keywords and w.lower() not in out:
            now = w.lower()
            out[now] = []
        else:
            out[now].append(w)
    return {k: v if k == "for" else " ".join(v) for k, v in out.items()}


def translate(argv):
    """The longer form of a plain-word command."""
    cut = next((i for i, w in enumerate(argv) if w.startswith("--")), len(argv))
    verb, words, options = argv[0].lower(), argv[1:cut], argv[cut:]
    if verb in COMPARE:
        p = parts(words, ("with", "on", "using", "for"))
        example = "falter compare old_model.py with new_model.py on photos"
        needed = {"": "the old model", "with": 'the new model after "with"', "on": 'your photos after "on"'}
    else:
        p = parts(words, ("on", "using", "for"))
        example = "falter test my_model.py on photos"
        needed = {"": "the model", "on": 'your photos after "on"'}
    for k, what in needed.items():
        if not p.get(k):
            raise Unclear(f"I need {what}. For example: {example}")
    out = [p["with"], p["on"], "--compare-to", p[""]] if verb in COMPARE else [p[""], p["on"]]
    if "using" in p:
        if not p["using"]:
            raise Unclear('Say which CSV file after "using", such as: using photos.csv')
        out += ["--facts", p["using"]]
    if "for" in p:
        if "using" in p and verb not in COMPARE:
            raise Unclear('"using" checks the real conditions in your CSV, and "for" tests artificial changes. Run them one at a time.')
        out += ["--conditions", ",".join(conditions_in(p["for"]))]
    return out + options


def facts_from(photos, out=None):
    """Make the CSV of facts and say what is in it. Returns its path, or None if the photos hold no facts."""
    from .photo_facts import make_csv
    if not Path(photos).is_dir():
        raise loading.missing(photos, "the photo folder")
    out = out or f"{Path(photos).resolve().name or 'photos'}.csv"
    facts, text = make_csv(photos, out)
    print(text)
    return out if set(facts) - {"date"} else None


def make_facts(words):
    p = parts(words, ("from", "to"))
    if p[""] or not p.get("from"):
        raise Unclear("I need your photos. For example: falter facts from photos")
    if p.get("to") == "":
        raise Unclear('Say which file to make after "to", such as: falter facts from photos to photos.csv')
    try:
        out = facts_from(p["from"], p.get("to"))
    except (ValueError, OSError) as e:
        raise Unclear(f"Sorry, that did not work: {e}") from e
    if out:
        print(f"To use it: falter test my_model.pt on {quoted([p['from']])} using {quoted([out])}")
    return 0


def show(path):
    """Open the report in the browser, but only for a person at a terminal."""
    if sys.stdout.isatty():
        import webbrowser
        webbrowser.open(Path(path).resolve().as_uri())


def ask(question, check, default=None):
    """Ask until the answer passes the check, which returns the value to use or raises ValueError."""
    while True:
        answer = input(question + " ").strip().strip("\"'")
        if not answer and default is not None:
            return default
        try:
            return check(answer)
        except ValueError as e:
            print(f"  {e}")


def a_model(answer):
    if not answer:
        raise ValueError("Give a .py file, a weights file such as weights.pt, or hf:name for a Hugging Face model.")
    if not answer.startswith("hf:") and not Path(answer.rpartition(":")[0] if ".py:" in answer else answer).exists():
        raise loading.missing(answer, "the model")
    return answer


def a_folder(answer):
    if not Path(answer or "?").is_dir():
        raise loading.missing(answer or "?", "the folder") if answer else ValueError("Give the folder that holds your photos.")
    scanner._Folder(answer, 224, None)
    return answer


def a_choice(answer):
    if answer not in ("1", "2", "3"):
        raise ValueError("Type 1, 2 or 3.")
    return answer


def a_size(answer):
    if not answer.isdigit() or not 8 <= int(answer) <= 2048:
        raise ValueError("Type one number, such as 224.")
    return answer


def a_file(answer):
    if not Path(answer).is_file():
        raise loading.missing(answer, "the file")
    return answer


def a_file_or_make(answer):
    return answer if answer.lower() == "make" else a_file(answer)


def yes(answer):
    if answer.lower() not in ("y", "yes", "n", "no"):
        raise ValueError("Type yes or no.")
    return answer.lower().startswith("y")


def quoted(argv):
    return " ".join(f'"{a}"' if re.search(r"\s", a) else a for a in argv)


def guide():
    """Ask what to do, and return the plain-word command for it."""
    print("What would you like to do?\n  1. Find where my model fails\n  2. Compare a new model with an old one\n  3. See a demo")
    choice = ask("Type 1, 2 or 3:", a_choice)
    if choice == "3":
        return ["demo"]
    if choice == "1":
        command = ["test", ask("Where is your model? (a .py or weights file, or hf:name)", a_model)]
    else:
        command = ["compare", ask("Where is the old model? (a .py or weights file, or hf:name)", a_model), "with",
                   ask("Where is the new model?", a_model)]
    photos = ask("Which folder has your photos? (one sub-folder per class)", a_folder)
    data = scanner._Folder(photos, 224, None)
    few = [n for i, n in enumerate(data.names) if (data.labels == i).sum() < scanner.MIN_IMAGES]
    print(f"  Found {len(data.names)} classes and {len(data.labels):,} photos."
          + (f" These have fewer than {scanner.MIN_IMAGES} photos, so they will be skipped: {', '.join(few)}." if few else ""))
    command += ["on", photos]
    facts = ask("Do you have a CSV with facts such as camera or night? Type its name, type make to make one from the details "
                "stored in your photos, or press Enter to skip:", a_file_or_make, default="")
    if facts.lower() == "make":
        try:
            facts = facts_from(photos)
        except (ValueError, OSError) as e:
            print(f"  {e}")
            facts = None
        print("" if facts else "Going on without a CSV.")
    if facts:
        command += ["using", facts]
    if not any(w.startswith("hf:") for w in command):
        size = ask("How many pixels wide are the photos your model expects? Press Enter for 224, the most common:", a_size, default="")
        command += ["--size", size] if size else []
    return command if ask("Start? (yes/no)", yes) else None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    guided = False
    try:
        if not argv:
            if not sys.stdin.isatty():
                print(HELP)
                return 0
            argv, guided = guide(), True
            if argv is None:
                print("Nothing was run.")
                return 0
        verb = argv[0].lower()
        if verb in ("help", "-h", "--help"):
            print(HELP)
            return 0
        if verb == "--help-all":
            return scanner.main(["--help"])
        if verb == "demo":
            from .demo import run
            return run(" ".join(argv[1:]) or "falter_demo.html")
        if verb in TEST | COMPARE:
            code = scanner.main(translate(argv), plain=True)
            if guided:
                print(f"Next time, you can type: falter {quoted(argv)}")
            return code
        if verb == "facts":
            return make_facts(argv[1:])
        close = difflib.get_close_matches(verb, [*TEST, *COMPARE, "demo", "facts", "help"], 1, 0.7)
        if close and not Path(argv[0]).exists():
            raise Unclear(f'I do not know "{argv[0]}". Did you mean "{close[0]}"?')
        if len(argv) == 1:
            raise Unclear(f"I need your photos too. For example: falter test {quoted(argv)} on photos")
        return scanner.main(argv)
    except Unclear as e:
        print(f"{e}\nType `falter help` to see what you can say.", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        return 130


def run():
    sys.exit(main())
