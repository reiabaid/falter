# Falter

**Find where a vision model falters.**

Falter checks a PyTorch image classifier for weaknesses such as "fails on deer when the image is rotated". Every suspect is measured again on images the search never saw, so what it reports is much less likely to be a false alarm.

![Part of a report: a crop field that is mistaken for forest once its colour is removed](https://raw.githubusercontent.com/reiabaid/falter/main/docs/report.jpg)

The [full example report](https://github.com/reiabaid/falter/blob/main/docs/example_report.html) is one HTML file. Download it and open it in a browser.

## Quick start

```bash
pip install git+https://github.com/reiabaid/falter
falter demo
```

The demo needs no model, photos or downloads. It teaches a small network to tell circles, squares and triangles apart, then shows that it relies on their colour.

To test your own model, you need a folder of labelled photos it was not trained on, with one sub-folder per class and at least 40 photos in each. Then type `falter`, and it asks what it needs. Or say it in one line:

| You want to | You type |
|---|---|
| Find weak spots | `falter test my_model.pt on photos` |
| Test only some changes | `falter test my_model.pt on photos for blur and darkness` |
| [Check real conditions](#real-conditions) | `falter test my_model.pt on photos using photos.csv` |
| [List your photos' camera and time](#real-conditions) | `falter facts from photos` |
| [Compare two versions](#compare-a-new-model-with-the-old-one) | `falter compare old.pt with new.pt on photos` |

The model can be:

- **Saved weights** (`.pt`, `.pth` or `.safetensors`) of a standard torchvision design, such as a ResNet or EfficientNet. Falter works out which one it is. The file is opened in a way that cannot run code hidden in it.
- **A Hugging Face model**, as `hf:someone/their-model`. This downloads it, and needs `pip install transformers`.
- **A Python file** with a `load()` function that returns the model, for your own designs. The file is run, so only use files you trust.

Falter also works out how the photos should be normalised, by trying the three usual ways on 200 of them, and says what it chose. Photos are shown at 224 x 224 pixels unless a Hugging Face model says otherwise. Add `--normalize` or `--size` if either is wrong for your model, because a wrong setting looks like a weak model. `falter --help-all` lists every option.

Without class names of its own, a model's outputs must be in alphabetical order of the folder names, as with torchvision's `ImageFolder`. If they are not, add `--classes names.txt`, with the names in the right order.

### From Python

```python
import falter

result = falter.scan(
    model,                          # takes [N, 3, H, W], returns one score per class
    "photos/",
    size=224,                       # the image size your model expects
    mean=(0.485, 0.456, 0.406),     # the normalising it was trained with
    std=(0.229, 0.224, 0.225),
)
print(result)
result.save_html("report.html")
```

Images already in memory work too: `falter.scan(model, images, labels)`.

### What it tests

Ten conditions at three strengths each: darker, brighter, low contrast, less colour, blur, motion blur, noise, rotation, a covered patch, and JPEG compression. A **weakness** is a class and condition where accuracy falls by at least 20 points.

| Label | Meaning |
|---|---|
| **Confirmed** | Even the low end of the measured range is a drop of 20 points or more |
| **Likely** | The measured drop is 20 points or more, but the low end of its range is below 20 |

The report also shows real failures and, for models with convolutions, heatmaps of where the model looked (Grad-CAM). Near-identical images, such as neighbouring video frames, are kept in the same half of the data, and you are warned if there are many.

### Real conditions

Changing an image by computer is not the same as a real night photo. If you know facts about your photos, such as camera, place, or day and night, Falter can check those too. List them in a CSV file:

```
file,light,camera,date,burst
deer/001.jpg,night,A,2026-07-01,17
deer/002.jpg,day,B,2026-07-02,18
```

`falter facts from photos` starts that file for you. It lists every photo, with the camera, the time of day and the date where the photo file still says so, and you can add your own columns. It never replaces an existing file, and it does not read or save where a photo was taken.

- Photos from messaging apps and websites have usually lost these details. They are left blank, not guessed.
- The time comes from the camera's clock: night is 22:00 to 5:59, whatever the light was.
- Two cameras of the same model get the same name.

With the CSV ready, from Python:

```python
result = falter.check(model, "photos/", "photos.csv", size=224)
result.save_html("report.html")
```

Or from a terminal: `falter test my_model.pt on photos using photos.csv`

It reports gaps such as "deer, light = night: accuracy is 52%, against 90% on other deer photos", with the same Confirmed and Likely labels. Each photo is shown to the model once.

- **Bursts count once.** Ten frames of one deer are not ten separate tests. Put a shared number in the `burst` column for photos that belong together. Without that column, photos that look nearly the same are treated as one.
- **A day at one camera counts once.** One animal that stays all night is not many separate tests. With a `date` column, all photos of a class from one date count as one, and from one camera if there is a `camera` column. If your photos show something different each time, such as products photographed in one session, leave out the date.
- **Tangled facts are pointed out.** If camera A was mostly used at night, the report says that either could be the cause.
- **It needs enough photos.** A value is judged for a class only with at least 40 separate tests (photos, bursts or days) with it and 40 without it. Group rare values together, and numbers into ranges.
- **It shows where the model does worse, not why.** The two sets are different photos, so something you did not list may be the cause.

#### Tested on real wildlife cameras: too few warnings to tell

Six models (ResNet-34, ConvNeXt-Tiny and ViT-B/16, each trained once on all photos and once mostly on day photos) learned to name 12 kinds of animals and vehicles in 12,050 photos from [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps). The check got one half of 30,571 test photos, with the camera and the time of day as facts, and its warnings were compared with the other half. Then the halves swapped roles. The limits were fixed in advance, and a verdict needed at least 30 warnings that could be judged.

| | Limit | Result |
|---|---|---|
| Warnings that could be judged | at least 30 | 24 of 31 |
| Confirmed, and really a gap of 20+ points | at least 90% | 78% (14 of 18) |
| Likely, and really a gap of 10+ points | at least 95% | 100% (6 of 6) |
| Verdict | | **Too few to tell** |

- **The share for Confirmed is below its limit,** so this is not a near pass. All four wrong warnings, from four models, were about the same thing: cats at one camera. (This test was run without dates.) The gap was real there too, but only 4 to 15 points on the other half. More than half of those cat photos came from a single day, and the check counted them as 77 separate tests.
- **Changed because of this test:** with a `date` column, a day at one camera now counts once. On the same saved answers, that gives 15 warnings that can be judged, and all 15 are right. This is not proof, because the change was made after seeing these photos. It has not been tested on new ones.
- **It says little about day and night.** Every warning was about a camera. No warning about the time of day was given, and no gap of 20 points or more was there to find, even for the models trained mostly on day photos.
- The six models share the same photos, so their warnings are not independent. All photos are from one region.

### Compare a new model with the old one

A new version can have a better average and still be worse somewhere that matters. This finds where:

```python
result = falter.compare(old_model, new_model, "photos/", facts="photos.csv")  # facts are optional
print(result)
result.save_html("report.html")
```

Both models see exactly the same photos, so smaller changes show up: the limit here is 10 points instead of 20. It compares each class as a whole, each value of your facts, and the artificial conditions, and lists what got worse and what got better.

From a terminal, the command exits with code 1 if the new model is confirmed to be worse anywhere, so it can stop a worse model in GitHub Actions or a similar service:

```yaml
- run: pip install git+https://github.com/reiabaid/falter
- run: falter compare old.pt with new.pt on photos --conditions none
```

`--conditions none` skips the artificial conditions. That is much faster, which matters on a machine without a GPU. `--conditions dark,blur` tests only those, and `--limit 15` changes the limit.

Tried on 8 pairs of the satellite photo models described below, and checked on 1,000 other images per class:

| Photos per class | Confirmed, and really changed 10+ points | Likely, and really changed 10+ points | Likely, and really changed 5+ points | Real changes found |
|---|---|---|---|---|
| 500 | 674 of 674 | 76% | 99% | 92% |
| 100 | 535 of 535 | 70% | 93% | 91% |

These models had been used before, no limits were fixed in advance, and nearly all the changes are under artificial conditions, so this is a check during development, not a final test. The report covers many places at once, so treat a single Likely change as a reason to look closer.

### Are the labels honest?

Tested once on 6 ResNet-34s fine-tuned on EuroSAT satellite photos, with no planted flaws. Three had plain training. Three were trained to resist changes, which leaves more close calls. Every report was checked on 1,000 other images per class. The limits were fixed before the models were trained, and had to hold for both sets.

| 500 images per class | Limit | Plain models | Resistant models |
|---|---|---|---|
| Confirmed, and really drops 20+ points | at least 90% | 100% | 99.5% |
| Likely, and really drops 10+ points | at least 95% | 100% | 100% |
| Likely, and really drops 20+ points | | 100% | 80% |
| Real weaknesses found | | 62% | 88% |

The limits also held with 100 and 40 images per class. The plain models have about 150 real weaknesses each, too many to retest within the budget used here. The default budget now grows when that happens. On the same models, that raised the share found to between 93% and 97%.

### Do they hold on models somebody else trained?

Tested on five public Hugging Face models that recognise 101 kinds of food in photos people took of their meals. They have five authors and five designs, three of them transformers. Falter was not developed on any of them, or on photos like these. Each model was scanned once with the default settings, on 100 test photos per class for 30 classes drawn at random. Every report was checked on the other 150 photos per class. The limits are the same as above, were fixed in advance, and apply to each model alone.

| Model | Confirmed, and really drops 20+ points | Likely, and really drops 10+ points | Likely, and really drops 20+ points | Real weaknesses found | Result |
|---|---|---|---|---|---|
| Limit | at least 90% | at least 95% | | | |
| [ConvNeXt](https://huggingface.co/juan1211/pratos-convnext-tiny-food101) | 98.7% of 76 | 97.4% of 77 | 77% | 82% of 164 | Pass |
| [ViT](https://huggingface.co/nateraw/food) | 100% of 26 | 100% of 36 | 78% | 63% of 86 | Pass |
| [Swin](https://huggingface.co/aspis/swin-finetuned-food101) | 96.2% of 26 | 100% of 35 | 80% | 60% of 89 | Pass |
| [SigLIP 2](https://huggingface.co/prithivMLmods/Food-101-93M) | 100% of 41 | 100% of 75 | 76% | 86% of 114 | Pass |
| [EfficientNet](https://huggingface.co/Lumia101/Food101-EfficientNet-B0) | 99.1% of 211 | 100% of 45 | 73% | 89% of 273 | Not counted |

- **EfficientNet is not counted** because it failed an entry check: it got 83.2% of the test photos right, and its author reports 79.6%. The limit was a difference of 3 points, and the reason was not found. The test was first meant to stop in that case. That was changed to "scan it, but do not count it" before any model was scanned.
- **The scan is better at being right than at finding everything.** It found only 60% to 63% of the real weaknesses of two of the transformers.
- With 150 photos per class, the true drops are themselves only known to within several points. A second check of two models with separate code gave slightly different shares (ConvNeXt: 96.1% and 98.7%), within the same limits.

**Limits of the scan:** it misses some weaknesses, so an empty report is not proof that a model is safe. It covers artificial changes, not unusual backgrounds or viewpoints. The labels of the scan were tested on satellite photos and food photos only.

## The test bed

The search behind the scan was developed on a test bed: classifiers with known, planted flaws, where every reported weakness is scored against 1,000 held-out images per class. That shows which reports are real, which are false alarms, and what was missed. The rest of this page describes it.

## Results

**In short:** the hybrid search found more real weaknesses than grid search in all four tests, but it met the full win rule in only two. It is not reliably better than a simpler confidence-based search. It also often misses flaws that appear only at middle strength, which an added late check mostly fixes at a small cost.

### First test: CIFAR-10 images, ResNet models

Every method gets the same 4,000 model queries per audit, and ends by retesting its candidates on fresh images. Tested on 6 newly trained CIFAR-10 models with 3 planted flaws each, which were not used to choose any setting. Brackets are 95% bootstrap intervals over models.

| Method | Real weaknesses found | False alarms |
|---|---|---|
| Grid search | 51% [48%, 55%] | 17% [13%, 21%] |
| Confidence (best single method) | 63% [59%, 69%] | 21% [17%, 25%] |
| **Hybrid** | **67%** [61%, 75%] | **18%** [14%, 22%] |
| Hybrid + neighbours | 65% [57%, 74%] | 12% [9%, 15%] |

The hybrid finds 16.6 points more real weaknesses than grid search [12.4, 21.2], with a similar share of false alarms (+0.9 points [-1.3, 2.7]). The rule for a win was fixed before these models were trained.

**Where the hybrid is worse:** it tests the strongest version of a condition first, so it often misses flaws that only appear at middle strength. Four such planted flaws took hold. The hybrid found them 51% of the time, against 82% for grid search and 91% for confidence.

**On 3 new models without planted flaws,** the hybrid found 41% to 48% of real weaknesses (grid search: 23% to 28%), and 23% to 38% of its reports were false alarms (grid search: 28% to 43%).

### Other images and another kind of model

The same test, with the same frozen settings, on 9 new models per row (6 with planted flaws). SVHN is a set of house number photos. The transformer is a small Compact Convolutional Transformer.

A win needs all three: at least 5 points more real weaknesses than grid search, with the interval above 0; at most 3 points more false alarms; and more real weaknesses than the best single method. The table shows the hybrid's change in points.

| Test | Real weaknesses vs grid | False alarms vs grid | Real weaknesses vs confidence | Result |
|---|---|---|---|---|
| CIFAR-10, ResNet (above) | +16.6 [12.4, 21.2] | +0.9 [-1.3, 2.7] | +4.3 [1.3, 7.6] | Win |
| SVHN, ResNet | +26.0 [23.9, 27.6] | **+6.6** [4.5, 9.3] | +7.5 [6.8, 8.5] | **Loss** |
| CIFAR-10, transformer | +5.3 [1.8, 8.1] | +1.3 [-1.0, 4.2] | **-1.2** [-3.5, 1.0] | **Loss** |
| SVHN, transformer | +22.7 [21.6, 23.8] | +2.3 [1.0, 3.6] | +7.6 [6.5, 8.7] | Win |

The rule for saying the hybrid generalises was to win all three new tests, so **it does not pass**.

The shares behind those changes, as real weaknesses found / false alarms:

| Test | Grid search | Confidence | Hybrid | Hybrid + neighbours |
|---|---|---|---|---|
| SVHN, ResNet | 55% / 10% | 74% / 15% | 81% / 17% | 82% / 14% |
| CIFAR-10, transformer | 54% / 24% | 60% / 30% | 59% / 26% | 53% / 17% |
| SVHN, transformer | 54% / 12% | 69% / 15% | 76% / 14% | 77% / 12% |

The middle-strength blind spot is clearest on the CIFAR-10 transformers, where all six such flaws took hold. The hybrid found them 25% of the time, against 89% for grid search and 91% for confidence.

### Catching flaws that spare the strongest version

The **late check** runs the hybrid as usual, then uses 400 held-back queries to test every middle strength it skipped. It was chosen over a similar early check on the 45 earlier models, then tested once on 18 new CIFAR-10 models (9 ResNets and 9 transformers, 6 of each with planted flaws). A hidden flaw is a real weakness whose strongest version is not one.

| | Hybrid | Hybrid + late check | Limit fixed in advance |
|---|---|---|---|
| Hidden flaws found | 38% [16%, 61%] | **88%** [66%, 100%] | at least 75% |
| Other real weaknesses found | 62.9% | 62.2% (-0.7 [-1.0, -0.5]) | at most 2 points fewer |
| False alarms | 26.0% | 26.2% (+0.2 [-0.3, 0.6]) | at most 1 point more |

It meets all three limits, but only 6 hidden flaws took hold, the fewest allowed for a verdict. Hidden flaws have appeared only where they were planted: none of the 21 models without planted flaws had one. On the 6 such models in this test, the late check found 0.7 points fewer real weaknesses, with 1.1 points more false alarms.

With and without the late check, the hybrid met the full win rule on both sets of new models, although it had lost on the earlier CIFAR-10 transformers. The late check was not tested on new SVHN models, and it does not address the false alarms behind the loss there.

### Why the retest matters, and what it costs

These numbers are from an earlier set of 6 planted models, with the same budget. Tests of the same class share clean images.

| Method | False alarms | Planted flaws found | Real weaknesses found |
|---|---|---|---|
| Random search | 59% | 96% | 65% |
| Random search + retest | 17% | 71% | 33% |
| Grid search | 50% | 100% | 72% |
| Grid search + retest | 15% | 100% | 58% |

Retesting removes most false alarms, but its queries come out of the search budget. With random search that cost too many planted flaws, and it failed the target set in advance (at most 5 points lost).

## How the test bed works

- **240 possible weaknesses:** 10 classes x 8 conditions (dark, bright, contrast, gray, blur, noise, rotate, occlude) x 3 strengths.
- **Real weakness:** accuracy drops by at least 20 points on the held-out images. This was fixed before any results were seen.
- **Planted flaws:** for one class under one condition, some training labels are swapped to a wrong class. Flaws can be strong, mild, or limited to the middle strength.
- **Separate data:** searches, retests and scoring each use their own images. Test set images are used only for scoring.
- **Budget:** every image shown to the model costs one query, retests included.

The hybrid combines three ideas, each also tested alone:

| Part | Idea |
|---|---|
| Confidence | Use the fall in the model's confidence in the right answer, not only right or wrong |
| Strongest first | Test the strongest version, and milder ones only if it fails |
| Adaptive | Spend more images where the drop is hard to tell apart from 20 points |

A fourth part, **neighbours**, shares evidence between related weaknesses. It lowers false alarms, but finds slightly fewer real weaknesses, so the hybrid leaves it out.

## Reproduce

Needs Python 3.10+ and a copy of this repository. An NVIDIA GPU is strongly recommended, and `labels` needs one. CIFAR-10 (about 170 MB) and, for groups a and c, SVHN (about 250 MB) download automatically. SVHN is for non-commercial use only. The label test also downloads EuroSAT (about 90 MB) and a pretrained ResNet-34 (about 90 MB), and the test on public models downloads five models and the Food-101 test photos (about 2.5 GB). Those photos have no clear license, so none are included here. The wildlife test needs two files from [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps) (Beery et al., 2018, Community Data License Agreement, permissive), put in place by hand: the CCT20 benchmark images (6.5 GB) as `data/wildlife/photos.tar.gz`, and the metadata files unpacked in `data/wildlife/labels/`. It takes about an hour and a half.

```bash
pip install -e .
python -m falter train         # 9 small models
python -m falter tables        # cache predictions
python -m falter baseline      # random search
python -m falter retest        # random and grid search, with and without a retest
python -m falter methods       # each search method alone
python -m falter hybrid        # every combination of parts, then freeze the settings

python -m falter train --new   # 9 more models for the final test
python -m falter tables --new
python -m falter final         # stops if results/final.json already exists

# the late check
python -m falter train --group d        # 9 new ResNets, then the same with --group e for 9 transformers
python -m falter tables --group d
python -m falter middle-final           # stops if results/middle_final.json already exists

# other images and models: a = SVHN + ResNet, b = CIFAR-10 + transformer, c = SVHN + transformer
python -m falter train --group a
python -m falter tables --group a
python -m falter final --group a   # stops if results/final_a.json already exists

# are the scan's labels honest? stops if results/labels.json already exists
python -m falter labels

# and on public models? stops if results/public.json already exists
pip install transformers pyarrow && python -m falter.public

# and falter.check on wildlife cameras? stops if results/wildlife.json already exists
python -m falter.wildlife

pip install pytest && python -m pytest
```

All results are in [`results/`](results).

## Scope

- Two datasets of small images and two small network designs. Models trained on the same dataset are tested on the same images.
- Only 6 planted and 3 unplanted models per test.
- Many planted flaws did not take hold on SVHN, including 5 of the 6 middle-strength ones in each SVHN test.
- Many false alarms are near misses, with a true drop of 10 to 20 points.
- Planted flaws are label swaps, which may be easier to find than natural weaknesses.

## License

[MIT](LICENSE). The example images are from [EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al., 2019), also under the MIT License.
