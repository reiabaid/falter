# Falter

**Find where a vision model falters.**

Falter is a test bed for finding weaknesses in image classifiers, such as "fails on deer when the image is rotated". It trains classifiers with known, planted flaws, searches them for weaknesses, and scores every reported weakness against 1,000 held-out images per class. That shows which reports are real and which are false alarms.

## Results

CIFAR-10, 6 models with 3 planted flaws each and 3 clean models. Random search with a budget of 4,000 model queries and 20 images per test, averaged over 200 repeats per model. Brackets are 95% bootstrap intervals over models.

| | Planted models | Clean models |
|---|---|---|
| Weaknesses reported per audit | 14.7 | 9.5 |
| False alarms | 60% [57%, 62%] | 81% [71%, 87%] |
| True drop under 10 points | 19% [17%, 21%] | 30% [30%, 30%] |
| Planted flaws found | 70% [68%, 72%] | n/a |

A weakness is *real* if accuracy drops by at least 20 points on the held-out images. This rule was fixed before any results were seen. All settings are in [`results/random_search.json`](results/random_search.json).

## How it works

- **240 possible weaknesses:** 10 classes x 8 conditions (dark, bright, contrast, gray, blur, noise, rotate, occlude) x 3 severities.
- **Planted flaws:** for one class under one condition at severity 2 or 3, training labels are swapped to a wrong class.
- **Separate data:** search methods only see the discovery split. The CIFAR-10 test set is used only for scoring.

## Reproduce

Needs Python 3.10+. An NVIDIA GPU is strongly recommended. CIFAR-10 (about 170 MB) downloads automatically.

```bash
pip install -e .
python -m falter train      # 9 small models
python -m falter tables     # cache predictions
python -m falter baseline   # random search, writes results/

pip install pytest && python -m pytest
```

## Scope

- One small dataset and one network design, with only 3 clean models.
- Many false alarms are near misses, with a true drop of 10 to 20 points.
- Planted flaws are label swaps, which may be easier to find than natural weaknesses.
