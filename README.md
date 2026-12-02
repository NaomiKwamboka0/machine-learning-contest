# Factory Doctor: diagnosing machines from their vibration

Hack4Hack ML Challenge, Round 1

Every machine in a factory has an accelerometer that records how it shakes, 2,048 times a second. My job is to read one second of that signal and say what is wrong with the machine: healthy, imbalance, misalignment, bearing fault or looseness. The score is macro-F1 over the five classes, so every fault counts as much as healthy.

This repo is a work in progress. The model and scores are below. Charts, the analysis notebook and the presentation come next.

## How I approach it

I built the features the way a maintenance engineer reads a spectrum, not as a black box.

- **Measure at the running speed.** Each machine runs at its own rpm, so I read the spectrum at 0.5X, 1X, 1.5X up to 10X of rpm / 60. Imbalance shows up as a strong 1X, misalignment as a strong 2X and 3X, looseness as many harmonics and half-orders. Ratios such as 2X / 1X separate them.
- **Watch for electrical hum.** Mains hum sits at 50 and 100 Hz. On a machine at 1,500 rpm, 2X lands exactly on 50 Hz and looks like misalignment, so I flag how close 2X is to the hum lines.
- **Envelope spectrum for bearings.** A cracked bearing knocks and rings at 400 to 1,000 Hz. I band-pass that range, take the Hilbert envelope and look for peaks at the fault frequencies from `bearings.csv` (BPFO, BPFI, 2 x BSF and their harmonics).
- **Waveform shape.** Kurtosis and crest factor catch knocks, and skew, asymmetry and clipping catch the lopsided signal of a loose machine.
- **Normal differs by machine.** A fan shakes more than a compressor, so key values are also scored against machines of the same type and sensor mount. No labels are used for this, so nothing leaks into validation.

I compare the organisers' starter baseline, logistic regression, random forest and LightGBM on 5-fold stratified cross-validation. About 1% of the training labels are wrong, so I test whether dropping rows the model is sure about helps, and keep it only if the out-of-fold score goes up. Last, I tune a weight per class to get the most macro-F1 out of the probabilities.

## Results

Every score is out-of-fold macro-F1 on the 20,000 training machines: five folds, and each machine is scored by a model that never saw it. The hidden test score will differ a little, and I have not uploaded anything yet.

| Model | Macro-F1 |
|---|---|
| Organisers' starter features + HistGB | 0.8512 |
| My features + logistic regression | 0.9561 |
| My features + random forest | 0.9599 |
| My features + LightGBM | 0.9647 |
| LightGBM, 458 suspect-label rows left out of fitting | 0.9653 |
| Same, with per-class weights tuned | **0.9657** |

The features do most of the work. Even a plain logistic regression on them gains 0.105 over the starter features, and the model choice adds about 0.01 on top.

Per-class F1 for the final model: looseness 0.984, misalignment 0.972, bearing fault 0.970, imbalance 0.955, healthy 0.948. Most mistakes are between healthy and its look-alikes. 220 imbalance machines are called healthy and 151 bearing faults are called healthy, which fits a weak fault on a noisy sensor. The features the model leans on most are the number of harmonics above the noise floor, the strongest envelope peak, kurtosis and the 2X signal-to-noise ratio.

The cleaning step flagged 458 training labels (2.3%) where the model was sure of a different class. That is more than the 1% the brief mentions, so some of them are probably hard machines and not mistakes. I only kept the cleaned fit because the score on all rows, flagged ones included, went up. The numbers are in [reports/metrics.json](reports/metrics.json).

## What is in the repo

```
.
├── src/
│   ├── data_io.py              loads and checks the data files
│   ├── features.py             the features described above
│   ├── train.py                cross-validation, model comparison, submission
│   └── validate_submission.py  checks the CSV before upload
├── reports/metrics.json        scores, confusion matrix, top features (no predictions)
├── data/README.md              where the competition files go
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python src/train.py
python src/validate_submission.py outputs/submission.csv
```

Put the competition files in `data/` first (see [data/README.md](data/README.md)). On a Mac, LightGBM needs the OpenMP library: `brew install libomp`. Training takes about four minutes on an M4.

## Security and contest rules

- The data files came as downloads, so the loader opens them with `allow_pickle=False` and checks shapes, ids and values before using them.
- The competition data, predictions and submission files are git-ignored and never pushed. Sharing them between teams is against the rules.
- No outside labelled data is used, and nothing in the test set is labelled by hand.
