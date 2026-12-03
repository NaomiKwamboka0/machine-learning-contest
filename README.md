# Factory Doctor: diagnosing machines from their vibration

Hack4Hack ML Challenge | Round 1

![Title slide](images/slides/01-title.png)

This README follows the same order as the presentation, and each section shows the slide with its chart. The slides and the notebook describe my first model (0.9657). What I changed afterwards, and why, is in the section "Round 1 update" further down. The full deck is in [presentation/](presentation/Factory_Doctor_Presentation.pdf) as a PDF and a PPTX, and the full analysis is in [notebooks/factory_doctor.ipynb](notebooks/factory_doctor.ipynb) (with an [HTML copy](notebooks/factory_doctor.html) that opens in any browser).

## Contents

1. Executive summary
2. Problem and approach
3. EDA results
4. Feature engineering
5. Model performance and final model
6. Data quality: noisy labels
7. Round 1 update: what I changed after the first upload, and why
8. Insights and next steps
9. Appendix: data, rules and security

## Executive summary

My first model scored an out-of-fold macro-F1 of **0.9657** on the 20,000 training machines, and its first leaderboard upload scored 0.9759. After that I rebuilt the measurements and the current model scores **0.9700** (measured more strictly, see "Round 1 update" below). The organisers' starter baseline scores 0.8512 on the same folds. Almost all of that gain comes from the features. I measure the spectrum at multiples of each machine's running speed, and I use an envelope spectrum to find bearing knocks, which is how a vibration engineer would read the signal.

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

## Round 1 update: what I changed after the first upload, and why

The first file scored 0.9759 on the public 30% of the test set, while the top of the board was at 0.9921. I trust the cross-validated score more than a single public number, so I treated the gap as a list of mistakes to explain, and changed one thing at a time.

**A stricter score.** The 0.9657 above tunes the class weights on the same rows it scores, which flatters it a little. From here on I tune the weights on four folds and score the fifth. On that stricter measure the first model is 0.9652, and that is the number everything below is compared with.

**What the mistakes looked like.** Almost every error involved healthy. 220 imbalance machines and 151 bearing faults were called healthy. These are mild faults, so the question was whether the signal had more to say than my features were reading.

### What I kept: measuring each peak properly (0.9652 to 0.9700)

The FFT has 1 Hz bins and the tachometer is only good to 0.5%. A peak that falls between two bins reads too low, and a mild imbalance is a small 1X peak, so it was getting lost. The 2X peak also sits right on the 100 Hz hum for machines near 1,500 rpm. In `src/precise.py` I do three things:

- find each machine's exact running speed by trying 33 speeds within 0.8% of the tachometer and keeping the one where a fit of sine waves explains the most signal;
- fit sine waves at 1X to 10X, 0.5X, 1.5X, 2.5X and the 50 and 100 Hz hum together, so the hum is taken out of 2X and not mistaken for it, and measure each amplitude from the fit;
- take what is left after that fit, band-pass it at five centres between 500 and 900 Hz, take the envelope, and read its spectrum every 0.125 Hz at the bearing frequencies (BPFO, BPFI, 2 x BSF, four harmonics each, with a 1% allowance for slip and the sidebands).

Every one of the five folds went up, by 0.001 to 0.007. The most useful new features were the highest envelope peak anywhere (`knock_any`), the 8X amplitude over the leftover noise, and the 2X to 1X ratio from the fit. Imbalance called healthy fell from 220 to 184 and bearing faults called healthy from 151 to 142. The bearing change is small, so most of the gain is in imbalance and misalignment. The missed bearing faults are still the weakest part of the model.

### What I tried and dropped

All of these are scored the same strict way, on the same five folds. The scripts are in [experiments/](experiments/) and the scores are in [reports/experiments.json](reports/experiments.json).

| Idea | Why I tried it | Score | Decision |
|---|---|---|---|
| Distance from the expected value for this machine | amplitude depends on rpm, load and machine type, so a mild imbalance on a slow machine looks like a healthy fast one | 0.9656 against 0.9652 | dropped: inside the noise, and one fold got worse |
| LightGBM averaged over 3 seeds | smooths out luck in the trees | 0.9655 | dropped: no real gain for three times the time |
| Bigger trees (63 leaves, slower learning) | more room to fit mild faults | 0.9652 | dropped: no change |
| 1D CNN on the order and Hz spectra | it reads the whole spectrum, not just the numbers I picked | 0.9610 alone, 0.9699 blended | dropped: the blend is not better than LightGBM alone (0.9700) |
| Small neural network on the features | a different kind of model to blend | 0.9590 alone, 0.9689 blended | dropped |
| Extra trees on the same features | another tree model to blend | 0.9671 alone, 0.9689 in the four-model blend | dropped |

The CNN is the one I expected most from. On the first fold alone, the blend looked better (0.9647 against 0.9621 for LightGBM). Over all 20,000 machines the gain was gone. That fold has 4,000 machines, so a gain of 0.003 is within what luck can do, and it is the reason I wait for all five folds before keeping anything. The CNN also took about 12 minutes a fold on the M4, so it is not free to rerun. I did not dig into why the blends do not help. My guess is that the models are all reading the same evidence, but I have not tested that.

### Where the model stands now

Per-class F1 is 0.986 for looseness, 0.980 for misalignment, 0.971 for bearing fault, 0.959 for imbalance and 0.956 for healthy. 184 imbalance machines and 142 bearing faults are still called healthy, and 95 healthy machines are called imbalance. The first model's version of these numbers is in the section above.

## Insights and next steps

Use the model as a ranked inspection list. Mount sensors on the bearing housing where possible, because that is where 7.5 points of bearing-fault recall are lost. The "distance from normal" features and the 1D CNN that I listed here as next steps have both been tried since, and neither helped (see the update above). What is left is the mild faults that look healthy, mainly imbalance and bearing faults on the motor base. My upload plan is one safe upload early, then only changes that raise the 5-fold score.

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
│   ├── features.py               the first 93 features
│   ├── precise.py                exact running speed, sine fit, knock search
│   ├── train.py                  cross-validation, model comparison, first submission
│   ├── cnn.py                    1D CNN on the spectra (tried, not used in the final file)
│   ├── blend.py                  final model: LightGBM on all features, blends compared
│   ├── charts.py                 every chart in the notebook and deck
│   └── validate_submission.py    checks the CSV before upload
├── experiments/                  the scripts behind the ideas I dropped
├── reports/                      scores, confusion matrix, top features (no predictions)
├── images/                       charts and slide images
├── data/README.md                where the competition files go
└── requirements.txt
```

The notebook has a short reason before every step and a "used for, what it shows, hence" note after every chart.

## Running it

I ran everything on Python 3.12 on an M4 Mac.

```bash
pip install -r requirements.txt
python src/train.py                                   # first model, about 5 minutes
python src/cnn.py                                     # optional, about an hour on an M4 GPU
python src/blend.py                                   # builds the precise features (about 10 minutes), then writes outputs/submission_v2.csv
python src/validate_submission.py outputs/submission_v2.csv
```

Put the competition files in `data/` first (see [data/README.md](data/README.md)). Run the training script before the notebook, because the notebook reads its scores and out-of-fold predictions. On a Mac, LightGBM needs the OpenMP library: `brew install libomp`. The CNN needs PyTorch. Two runs with the same seed give the same scores, and I checked that `blend.py` writes an identical file when run twice.

## Security and contest rules

- The data files came as downloads, so the loader opens them with `allow_pickle=False` and checks shapes, dtypes, finite values, unique ids and known bearing models before using them.
- The competition data, predictions and submission files are git-ignored and never pushed. Sharing them between teams is against the rules, and so are the organisers' problem statement and starter notebook.
- Library versions are pinned in `requirements.txt`.
- No outside labelled data is used, and nothing in the test set is labelled by hand. I also did not train on my own predictions for the test set, because that is close enough to hand-labelling that I did not want to find out.

## Limits

These scores are out-of-fold on the training set. The test labels are clean while about 1% of the training labels are not, so the hidden score may differ a little. The first file scored 0.9759 on the public 30%, about 0.01 above its cross-validated score, which fits the brief: the test labels are clean and about 1% of the training labels are not. I have not yet seen a public score for the current file. The final ranking uses the other 70% of the test set.
