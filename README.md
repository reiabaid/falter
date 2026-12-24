# Falter

**Find where a vision model falters.**

Falter is a test bed for finding weaknesses in image classifiers, such as "fails on deer when the image is rotated". It trains classifiers with known, planted flaws, searches them for weaknesses on a fixed budget, and scores every reported weakness against 1,000 held-out images per class. That shows which reports are real, which are false alarms, and what was missed.

## Results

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

### Why the retest matters, and what it costs

These numbers are from an earlier set of 6 planted models, with the same budget. Tests of the same class share clean images.

| Method | False alarms | Planted flaws found | Real weaknesses found |
|---|---|---|---|
| Random search | 59% | 96% | 65% |
| Random search + retest | 17% | 71% | 33% |
| Grid search | 50% | 100% | 72% |
| Grid search + retest | 15% | 100% | 58% |

Retesting removes most false alarms, but its queries come out of the search budget. With random search that cost too many planted flaws, and it failed the target set in advance (at most 5 points lost).

## How it works

- **240 possible weaknesses:** 10 classes x 8 conditions (dark, bright, contrast, gray, blur, noise, rotate, occlude) x 3 strengths.
- **Real weakness:** accuracy drops by at least 20 points on the held-out images. This was fixed before any results were seen.
- **Planted flaws:** for one class under one condition, some training labels are swapped to a wrong class. Flaws can be strong, mild, or limited to the middle strength.
- **Separate data:** searches, retests and scoring each use their own images. The CIFAR-10 test set is used only for scoring.
- **Budget:** every image shown to the model costs one query, retests included.

The hybrid combines three ideas, each also tested alone:

| Part | Idea |
|---|---|
| Confidence | Use the fall in the model's confidence in the right answer, not only right or wrong |
| Strongest first | Test the strongest version, and milder ones only if it fails |
| Adaptive | Spend more images where the drop is hard to tell apart from 20 points |

A fourth part, **neighbours**, shares evidence between related weaknesses. It lowers false alarms, but finds slightly fewer real weaknesses, so the hybrid leaves it out.

## Reproduce

Needs Python 3.10+. An NVIDIA GPU is strongly recommended. CIFAR-10 (about 170 MB) downloads automatically.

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

pip install pytest && python -m pytest
```

All results are in [`results/`](results).

## Scope

- One small dataset and one network design. The new models are different, but are tested on the same images as the earlier ones.
- Only 6 planted and 3 unplanted models in the final test.
- Many false alarms are near misses, with a true drop of 10 to 20 points.
- Planted flaws are label swaps, which may be easier to find than natural weaknesses.
