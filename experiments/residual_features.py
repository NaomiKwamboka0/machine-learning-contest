"""Step 1 experiment: label-free 'expected value for this machine' residuals."""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score

ROOT = sys.argv[1]
sys.path.insert(0, ROOT + "/src")
from data_io import LABELS, load_all
from features import add_group_zscores
import train as T

X_tr, X_te, train, test, bearings = load_all()
y = np.array([LABELS.index(v) for v in train["label"]])
F = T.cached_features("train_v1", None); Ft = T.cached_features("test_v1", None)
F, Ft = add_group_zscores(F, Ft)

oof_raw = np.load(ROOT + "/outputs/oof_proba_before_cleaning.npy")
suspect = (oof_raw[np.arange(len(y)), y] < 0.05) & (oof_raw.max(1) > 0.9)

CTX = ["rpm", "load_pct", "power_kw", "age_years", "temperature_c", "machine_type", "motor_base", "bearing_model"]
TARGETS = ["amp_1X", "amp_2X", "amp_3X", "log_rms", "kurtosis", "env_best", "env_bpfo_sum", "env_bpfi_sum",
           "env_rms", "band_kurt", "log_floor", "band_400_700", "band_700_1025", "crest", "env_max_snr"]


def add_residuals(F, Ft):
    allF = pd.concat([F, Ft], ignore_index=True)
    out = allF[[]].copy()
    kf = KFold(5, shuffle=True, random_state=0)
    for col in TARGETS:
        pred = np.zeros(len(allF))
        for a, b in kf.split(allF):
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, min_samples_leaf=80,
                                              loss="absolute_error", random_state=0)
            m.fit(allF[CTX].iloc[a], allF[col].iloc[a]); pred[b] = m.predict(allF[CTX].iloc[b])
        out[f"res_{col}"] = allF[col].to_numpy() - pred
    f1 = allF["rpm"] / 60
    out["amp1x_per_f2"] = allF["amp_1X"] - 2 * np.log(f1)
    out["amp1x_per_f1"] = allF["amp_1X"] - np.log(f1)
    n = len(F)
    return (pd.concat([F, out.iloc[:n].reset_index(drop=True)], axis=1),
            pd.concat([Ft, out.iloc[n:].reset_index(drop=True)], axis=1))


def evaluate(F, name):
    oof, _, folds, _ = T.oof_predict(lambda: lgb.LGBMClassifier(**T.LGB_PARAMS), F, y, drop_mask=suspect)
    s = f1_score(y, oof.argmax(1), average="macro")
    w, sw = T.tune_class_weights(oof, y)
    print(f"{name:20s} raw {s:.4f} tuned {sw:.4f} folds {np.round(folds, 4)}", flush=True)
    return oof


if "--base" in sys.argv:
    evaluate(F, "baseline")
F2, Ft2 = add_residuals(F, Ft)
oof = evaluate(F2, "with residuals")
np.save(ROOT + "/cache/exp_oof_resid.npy", oof)
