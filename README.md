# Factory Doctor: diagnosing machines from their vibration

Hack4Hack ML Challenge, Round 1

Every machine in a factory has an accelerometer that records how it shakes, 2,048 times a second. My job is to read one second of that signal and say what is wrong with the machine: healthy, imbalance, misalignment, bearing fault or looseness. The score is macro-F1 over the five classes, so every fault counts as much as healthy.

This repo is a work in progress. Scores, charts and the presentation come next.

## How I approach it

I built the features the way a maintenance engineer reads a spectrum, not as a black box.

- **Measure at the running speed.** Each machine runs at its own rpm, so I read the spectrum at 0.5X, 1X, 1.5X up to 10X of rpm / 60. Imbalance shows up as a strong 1X, misalignment as a strong 2X and 3X, looseness as many harmonics and half-orders. Ratios such as 2X / 1X separate them.
- **Watch for electrical hum.** Mains hum sits at 50 and 100 Hz. On a machine at 1,500 rpm, 2X lands exactly on 50 Hz and looks like misalignment, so I flag how close 2X is to the hum lines.
- **Envelope spectrum for bearings.** A cracked bearing knocks and rings at 400 to 1,000 Hz. I band-pass that range, take the Hilbert envelope and look for peaks at the fault frequencies from `bearings.csv` (BPFO, BPFI, 2 x BSF and their harmonics).
- **Waveform shape.** Kurtosis and crest factor catch knocks, and skew, asymmetry and clipping catch the lopsided signal of a loose machine.
- **Normal differs by machine.** A fan shakes more than a compressor, so key values are also scored against machines of the same type and sensor mount. No labels are used for this, so nothing leaks into validation.

I compare the organisers' starter baseline, logistic regression, random forest and LightGBM on 5-fold stratified cross-validation. About 1% of the training labels are wrong, so I test whether dropping rows the model is sure about helps, and keep it only if the out-of-fold score goes up. Last, I tune a weight per class to get the most macro-F1 out of the probabilities.

## What is in the repo

```
.
├── src/
│   ├── data_io.py              loads and checks the data files
│   ├── features.py             the features described above
│   ├── train.py                cross-validation, model comparison, submission
│   └── validate_submission.py  checks the CSV before upload
├── data/README.md              where the competition files go
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python src/train.py
python src/validate_submission.py outputs/submission.csv
```

Put the competition files in `data/` first (see [data/README.md](data/README.md)). On a Mac, LightGBM may need `brew install libomp`.

## Security and contest rules

- The data files came as downloads, so the loader opens them with `allow_pickle=False` and checks shapes, ids and values before using them.
- The competition data, predictions and submission files are git-ignored and never pushed. Sharing them between teams is against the rules.
- No outside labelled data is used, and nothing in the test set is labelled by hand.
