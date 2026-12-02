# Factory Doctor: diagnosing machines from their vibration

Hack4Hack ML Challenge | Round 1

![Title slide](images/slides/01-title.png)

This README follows the same order as the presentation, and each section shows the slide with its chart. The full deck is in [presentation/](presentation/Factory_Doctor_Presentation.pdf) as a PDF and a PPTX, and the full analysis is in [notebooks/factory_doctor.ipynb](notebooks/factory_doctor.ipynb) (with an [HTML copy](notebooks/factory_doctor.html) that opens in any browser).

## Contents

1. Executive summary
2. Problem and approach
3. EDA results
4. Feature engineering
5. Model performance and final model
6. Data quality: noisy labels
7. Insights and next steps
8. Appendix: data, rules and security

## Executive summary

My model scores an out-of-fold macro-F1 of **0.9657** on the 20,000 training machines. The organisers' starter baseline scores 0.8512 on the same folds. Almost all of that gain comes from the features. I measure the spectrum at multiples of each machine's running speed, and I use an envelope spectrum to find bearing knocks, which is how a vibration engineer would read the signal.

![Executive summary](images/slides/02-executive-summary.png)

## Problem and approach

A factory runs thousands of pumps, fans, compressors and conveyor motors. Each has an accelerometer that records how it shakes 2,048 times a second. For each machine I get one second of that signal plus its type, rpm, load, bearing model and sensor mount, and I have to say whether it is healthy or has imbalance, misalignment, a bearing fault or looseness. The score is macro-F1, so a rare fault counts as much as healthy.

![Problem and approach](images/slides/03-problem-and-approach.png)

I trust a 5-fold out-of-fold score over the public leaderboard, which only uses 30% of the test set. Every model below is scored on the same five folds.

## EDA results

**Univariate.** Healthy is the largest class (5,821) and looseness the smallest (3,006). Train and test have almost the same mix of machine types and sensor mounts, so stratified folds are a fair stand-in for the test set. I use balanced class weights so looseness is not drowned out.

![EDA univariate](images/slides/04-eda-univariate.png)

**Bivariate: spectrum against label.** Machines run between 696 and 3,613 rpm, so I rescale each spectrum to orders (multiples of rpm / 60) before averaging. Then each fault has a clear shape. Imbalance has a 1X peak about three times taller than healthy. Misalignment has 2X as tall as 1X, plus 3X. Looseness has a ladder of harmonics to 10X and half-orders at 0.5X, 1.5X and 2.5X. Bearing faults look healthy in this view.

![EDA bivariate](images/slides/05-eda-bivariate.png)

**Bivariate: bearing faults.** A cracked bearing knocks and rings at 500 to 900 Hz. I band-pass 400 to 1,000 Hz, take the Hilbert envelope and then its spectrum. Healthy machines are flat. Bearing faults show peaks at the BPFO and BPFI orders from `bearings.csv`, a peak at 1X and one near the cage speed (0.4X). I tested a cage-speed feature and dropped it, because LightGBM went from 0.9647 to 0.9640 with it.

![EDA bearings](images/slides/06-eda-bearings.png)

**Multivariate: the hum trap.** Mains hum sits at 50 and 100 Hz, so on a machine at 1,500 rpm, 2X lands on the hum and looks like misalignment. 2,165 machines (11%) have 2X within 2 Hz of a hum line, and they are classified right a little less often. I give the model hum features so it can tell when 2X energy may be hum.

![EDA multivariate](images/slides/07-eda-multivariate.png)

## Feature engineering

There are 93 features, and each one is tied to a fault:

- order amplitudes at 0.5X to 10X, searching a few bins because rpm is only accurate to 0.5%
- ratios such as 2X / 1X and the number of harmonics above the noise floor
- hum features
- envelope peaks at each machine's own bearing frequencies
- waveform shape: kurtosis, crest factor, skew, asymmetry and clipping
- machine context

Some values are also scored against machines of the same type and mount. That uses no labels, so nothing leaks into validation.

![Feature engineering](images/slides/08-features.png)

## Model performance and final model

| Model | Macro-F1 |
|---|---|
| Starter features + HistGB | 0.8512 |
| My features + logistic regression | 0.9561 |
| My features + random forest | 0.9599 |
| My features + LightGBM | 0.9647 |
| LightGBM, suspect labels left out of fitting | 0.9653 |
| Same, class weights tuned | **0.9657** |

The features alone add 0.105, and the model choice adds about 0.009 more. The five folds agree to within about 0.01.

![Model performance](images/slides/09-model-performance.png)

Per-class F1 is 0.984 for looseness, 0.972 for misalignment, 0.970 for bearing fault, 0.955 for imbalance and 0.948 for healthy. Almost every remaining mistake involves healthy. 220 imbalance machines and 151 bearing faults are called healthy, which points to mild faults that look normal. For bearing faults the sensor mount explains a lot: 97.5% are caught on the bearing housing against 90.0% on the motor base. Imbalance barely depends on the mount (94.0% against 93.7%). The model leans most on the harmonic count, the envelope peak, kurtosis and 2X, which is the same evidence an engineer would use.

![Final model](images/slides/10-errors.png)

## Data quality: noisy labels

The brief says about 1% of training labels are wrong. I flagged 458 rows (2.3%) where the model gave the label under 5% and another label over 90%. Most are healthy against a mild fault, so some are probably hard machines, not mistakes. I refit each fold without them but still scored every row. The score went from 0.9647 to 0.9653, so I kept it.

![Noisy labels](images/slides/11-noisy-labels.png)

## Insights and next steps

Use the model as a ranked inspection list. Mount sensors on the bearing housing where possible, because that is where 7.5 points of bearing-fault recall are lost. For more score, I would work on better "distance from normal for this machine" features for mild faults, and try a 1D CNN on the order-domain spectrum, blended in only if cross-validation improves. My upload plan is one safe upload early, then only changes that raise the 5-fold score.

![Insights and next steps](images/slides/12-insights-and-recommendations.png)

## Appendix

![Data, rules and security](images/slides/13-appendix-data-and-security.png)

## What is in the repo

```
.
├── notebooks/
│   ├── factory_doctor.ipynb      the full analysis, run top to bottom
│   └── factory_doctor.html       the same, as a web page
├── presentation/
│   ├── Factory_Doctor_Presentation.pdf
│   └── Factory_Doctor_Presentation.pptx
├── src/
│   ├── data_io.py                loads and checks the data files
│   ├── features.py               the 93 features
│   ├── train.py                  cross-validation, model comparison, submission
│   ├── charts.py                 every chart in the notebook and deck
│   └── validate_submission.py    checks the CSV before upload
├── reports/metrics.json          scores, confusion matrix, top features (no predictions)
├── images/                       charts and slide images
├── data/README.md                where the competition files go
└── requirements.txt
```

The notebook has a short reason before every step and a "used for, what it shows, hence" note after every chart.

## Running it

I ran everything on Python 3.12 on an M4 Mac.

```bash
pip install -r requirements.txt
python src/train.py                                   # about 5 minutes
python src/validate_submission.py outputs/submission.csv
```

Put the competition files in `data/` first (see [data/README.md](data/README.md)). Run the training script before the notebook, because the notebook reads its scores and out-of-fold predictions. On a Mac, LightGBM needs the OpenMP library: `brew install libomp`. Two runs with the same seed give the same scores.

## Security and contest rules

- The data files came as downloads, so the loader opens them with `allow_pickle=False` and checks shapes, dtypes, finite values, unique ids and known bearing models before using them.
- The competition data, predictions and submission files are git-ignored and never pushed. Sharing them between teams is against the rules, and so are the organisers' problem statement and starter notebook.
- Library versions are pinned in `requirements.txt`.
- No outside labelled data is used, and nothing in the test set is labelled by hand.

## Limits

These scores are out-of-fold on the training set. The test labels are clean while about 1% of the training labels are not, so the hidden score may differ a little. I have not uploaded to the leaderboard yet.
