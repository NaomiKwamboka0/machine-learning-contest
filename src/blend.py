"""Final model: LightGBM with the precise features, blended with other kinds of model.

python src/train.py && python src/cnn.py && python src/blend.py

Class weights are tuned on four folds and scored on the fifth, so the printed score is honest.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from data_io import LABELS, load_all
from features import add_group_zscores, build_features
from precise import precise_features
from train import LGB_PARAMS, N_FOLDS, OUT, REPORTS, SEED, cached_features, oof_predict, tune_class_weights


class Bag:
    """Average of several copies of a model with different seeds."""
    def __init__(self, make, seeds):
        self.models = [make(s) for s in seeds]

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def honest_score(p, y):
    pred = np.zeros(len(y), int)
    for tr, va in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(p, y):
        w, _ = tune_class_weights(p[tr], y[tr], rounds=1)
        pred[va] = (p[va] * w).argmax(1)
    return f1_score(y, pred, average="macro")


def main():
    X_tr, X_te, train, test, bearings = load_all()
    y = np.array([LABELS.index(v) for v in train["label"]])
    F, Ft = add_group_zscores(cached_features("train_v1", lambda: build_features(X_tr, train, bearings)),
                              cached_features("test_v1", lambda: build_features(X_te, test, bearings)))
    F = pd.concat([F, cached_features("precise_train_v1", lambda: precise_features(X_tr, train, bearings))], axis=1)
    Ft = pd.concat([Ft, cached_features("precise_test_v1", lambda: precise_features(X_te, test, bearings))], axis=1)

    before = np.load(OUT / "oof_proba_before_cleaning.npy")
    suspect = (before[np.arange(len(y)), y] < 0.05) & (before.max(1) > 0.9)

    makers = {
        "lgb": lambda: lgb.LGBMClassifier(**LGB_PARAMS),
        "extra_trees": lambda: ExtraTreesClassifier(600, min_samples_leaf=2, max_features=0.3,
                                                    class_weight="balanced", n_jobs=-1, random_state=SEED),
        "mlp": lambda: Bag(lambda s: make_pipeline(
            QuantileTransformer(output_distribution="normal", random_state=0),
            MLPClassifier((256, 128), alpha=3.0, learning_rate_init=1e-3, batch_size=256,
                          early_stopping=True, n_iter_no_change=8, max_iter=80, random_state=s)), [1, 2, 3]),
    }
    oof, tst = {}, {}
    if (OUT / "cnn_oof_proba.npy").exists():       # src/cnn.py is optional, it takes about an hour
        oof["cnn"] = np.load(OUT / "cnn_oof_proba.npy")
        tst["cnn"] = np.load(OUT / "cnn_test_proba.npy")
    for name, make in makers.items():
        oof[name], tst[name], _, _ = oof_predict(make, F, y, Ft, drop_mask=suspect)
        print(f"{name:12s} {honest_score(oof[name], y):.4f}", flush=True)
    if "cnn" in oof:
        print(f"{'cnn':12s} {honest_score(oof['cnn'], y):.4f}")

    combos = [("lgb",), ("lgb", "cnn"), ("lgb", "mlp"), ("lgb", "cnn", "mlp"), ("lgb", "cnn", "mlp", "extra_trees")]
    combos = [c for c in combos if all(n in oof for n in c)]
    scores = {c: honest_score(np.mean([oof[n] for n in c], axis=0), y) for c in combos}
    for c, s in scores.items():
        print(f"{' + '.join(c):34s} {s:.4f}")
    best = max(scores, key=scores.get)
    p, pt = (np.mean([d[n] for n in best], axis=0) for d in (oof, tst))
    w, _ = tune_class_weights(p, y)
    pred = (p * w).argmax(1)
    print("chosen:", " + ".join(best)); print(LABELS); print(confusion_matrix(y, pred))

    pd.DataFrame({"id": test["id"], "label": np.array(LABELS)[(pt * w).argmax(1)]}).to_csv(
        OUT / "submission_v2.csv", index=False)
    np.savez(OUT / "blend_members.npz", **{f"oof_{k}": v for k, v in oof.items()},
             **{f"test_{k}": v for k, v in tst.items()})
    (REPORTS / "blend_metrics.json").write_text(json.dumps({
        "scores": {" + ".join(c): round(s, 4) for c, s in scores.items()}, "chosen": " + ".join(best),
        "per_class_f1": dict(zip(LABELS, f1_score(y, pred, average=None).round(4).tolist()))}, indent=2))


if __name__ == "__main__":
    main()
