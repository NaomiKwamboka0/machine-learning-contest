"""Train, validate and write the submission.

python src/train.py [--data-dir DIR] [--quick]

Every number printed here is out-of-fold: each training machine is scored by a model
that never saw it. That is the closest thing to the hidden test score we have.
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_io import LABELS, REPO_ROOT, load_all
from features import add_group_zscores, build_features

SEED = 42
N_FOLDS = 5
CACHE = REPO_ROOT / "cache"
OUT = REPO_ROOT / "outputs"         # predictions: git-ignored, never pushed
REPORTS = REPO_ROOT / "reports"     # scores only: safe to commit

LGB_PARAMS = dict(
    objective="multiclass", n_estimators=700, learning_rate=0.04, num_leaves=31,
    min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
    reg_lambda=1.0, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=-1,
)


def starter_features(X, df):
    """The organisers' baseline features, kept so I can show how much each idea adds."""
    S = np.abs(np.fft.rfft(X, axis=1)) ** 2
    f = pd.DataFrame({
        "rms": X.std(1), "peak": np.abs(X).max(1), "crest": np.abs(X).max(1) / X.std(1),
        "kurtosis": stats.kurtosis(X, axis=1), "skew": stats.skew(X, axis=1),
        "p01": np.percentile(X, 1, axis=1), "p99": np.percentile(X, 99, axis=1),
    })
    bands = [0, 50, 100, 200, 400, 1025]
    for a, b in zip(bands[:-1], bands[1:]):
        f[f"band_{a}_{b}"] = np.log(S[:, a:b].sum(1) + 1e-9)
    for c in ["rpm", "load_pct", "power_kw", "age_years", "temperature_c"]:
        f[c] = df[c].values
    f["motor_base"] = (df.sensor_mount == "motor_base").astype(int).values
    for ty in ["pump", "fan", "compressor", "conveyor_motor"]:
        f[ty] = (df.machine_type == ty).astype(int).values
    return f


def cached_features(name, fn):
    """Feature building takes a minute, so keep a local copy (git-ignored)."""
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"{name}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=False)
        return pd.DataFrame(z["values"], columns=[str(c) for c in z["columns"]])
    F = fn()
    np.savez(p, values=F.to_numpy(np.float32), columns=np.array(F.columns, dtype=str))
    return F.astype(np.float32)


def oof_predict(make_model, F, y, F_test=None, drop_mask=None):
    """5-fold stratified CV. Returns out-of-fold probabilities and averaged test probabilities.
    drop_mask: training rows to leave out of fitting (still scored, so the score stays honest)."""
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros((len(F), len(LABELS)))
    test = None if F_test is None else np.zeros((len(F_test), len(LABELS)))
    fold_scores = []
    for tr, va in skf.split(F, y):
        if drop_mask is not None:
            tr = tr[~drop_mask[tr]]
        m = make_model()
        m.fit(F.iloc[tr], y[tr])
        oof[va] = m.predict_proba(F.iloc[va])
        fold_scores.append(f1_score(y[va], oof[va].argmax(1), average="macro"))
        if test is not None:
            test += m.predict_proba(F_test) / N_FOLDS
    return oof, test, fold_scores, m


def tune_class_weights(p, y, rounds=3):
    """Macro-F1 rewards every class equally, so nudge each class's probability up or down
    until the out-of-fold macro-F1 stops improving."""
    w = np.ones(p.shape[1])
    grid = np.exp(np.linspace(-0.7, 0.7, 29))
    best = f1_score(y, p.argmax(1), average="macro")
    for _ in range(rounds):
        for k in range(p.shape[1]):
            for g in grid:
                w2 = w.copy(); w2[k] = g
                s = f1_score(y, (p * w2).argmax(1), average="macro")
                if s > best + 1e-5:
                    best, w = s, w2
    return w, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--quick", action="store_true", help="skip the comparison models")
    args = ap.parse_args()
    t0 = time.time()

    X_tr, X_te, train, test, bearings = load_all(args.data_dir)
    y = np.array([LABELS.index(v) for v in train["label"]])
    print(f"loaded train {X_tr.shape}, test {X_te.shape} in {time.time()-t0:.0f}s")

    F = cached_features("train_v1", lambda: build_features(X_tr, train, bearings))
    Ft = cached_features("test_v1", lambda: build_features(X_te, test, bearings))
    F, Ft = add_group_zscores(F, Ft)
    print(f"{F.shape[1]} features in {time.time()-t0:.0f}s")

    report = {"n_features": int(F.shape[1]), "models": {}}

    def log(name, oof, folds):
        s = f1_score(y, oof.argmax(1), average="macro")
        report["models"][name] = {"oof_macro_f1": round(s, 4),
                                  "fold_macro_f1": [round(v, 4) for v in folds]}
        print(f"{name:32s} OOF macro-F1 {s:.4f}  folds {np.round(folds, 4)}")
        return s

    if not args.quick:
        S, St = starter_features(X_tr, train), None
        oof, _, folds, _ = oof_predict(
            lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                   class_weight="balanced", random_state=0), S, y)
        log("starter features + HistGB", oof, folds)
        oof, _, folds, _ = oof_predict(
            lambda: make_pipeline(StandardScaler(), LogisticRegression(
                C=0.5, max_iter=3000, class_weight="balanced")), F, y)
        log("my features + logistic reg", oof, folds)
        oof, _, folds, _ = oof_predict(
            lambda: RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced",
                                           n_jobs=-1, random_state=SEED), F, y)
        log("my features + random forest", oof, folds)

    oof, test_p, folds, last = oof_predict(lambda: lgb.LGBMClassifier(**LGB_PARAMS), F, y, Ft)
    s_lgb = log("my features + LightGBM", oof, folds)

    # Noisy labels: about 1% of train labels are wrong. Find rows the model is sure are
    # another class, refit without them and keep that only if the honest score improves.
    oof_raw = oof.copy()
    p_given = oof[np.arange(len(y)), y]
    suspect = (p_given < 0.05) & (oof.max(1) > 0.9)
    report["suspect_labels"] = int(suspect.sum())
    print(f"suspect labels: {suspect.sum()} ({suspect.mean():.2%})")
    oof2, test2, folds2, _ = oof_predict(lambda: lgb.LGBMClassifier(**LGB_PARAMS), F, y, Ft,
                                         drop_mask=suspect)
    s_clean = log("LightGBM, suspect rows dropped", oof2, folds2)
    if s_clean > s_lgb:
        oof, test_p = oof2, test2
        report["used_label_cleaning"] = True
    else:
        report["used_label_cleaning"] = False

    w, s_w = tune_class_weights(oof, y)
    report["class_weights"] = dict(zip(LABELS, np.round(w, 3).tolist()))
    report["final_oof_macro_f1"] = round(s_w, 4)
    print(f"after class-weight tuning: OOF macro-F1 {s_w:.4f}  weights {np.round(w, 2)}")

    pred = (oof * w).argmax(1)
    report["per_class_f1"] = dict(zip(LABELS, np.round(
        f1_score(y, pred, average=None), 4).tolist()))
    report["confusion_matrix"] = {"labels": LABELS,
                                  "matrix": confusion_matrix(y, pred).tolist()}
    imp = pd.Series(last.booster_.feature_importance("gain"), index=F.columns)
    report["top_features_gain"] = (imp / imp.sum()).sort_values(ascending=False).head(20).round(4).to_dict()

    OUT.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    np.save(OUT / "oof_proba.npy", oof); np.save(OUT / "oof_proba_before_cleaning.npy", oof_raw)
    np.save(OUT / "test_proba.npy", test_p)
    sub = pd.DataFrame({"id": test["id"], "label": [LABELS[i] for i in (test_p * w).argmax(1)]})
    sub.to_csv(OUT / "submission.csv", index=False)
    report["test_prediction_mix"] = sub["label"].value_counts(normalize=True).round(4).to_dict()
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT/'submission.csv'} and {REPORTS/'metrics.json'} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
