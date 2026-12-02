"""Charts shared by the notebook and the slide deck. Each function returns a figure."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_io import FS, LABELS, REPO_ROOT
from features import amplitude_spectrum, envelope_spectrum

COL = {"healthy": "#2a9d8f", "imbalance": "#e9c46a", "misalignment": "#f4a261",
       "bearing_fault": "#e76f51", "looseness": "#6a4c93"}
INK, GREY = "#222222", "#8a8f98"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def _pretty(l):
    return l.replace("_", " ")


def class_balance(train, test):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    c = train.label.value_counts().reindex(LABELS)
    ax[0].barh([_pretty(l) for l in c.index], c.values, color=[COL[l] for l in c.index])
    for i, v in enumerate(c.values):
        ax[0].text(v + 80, i, f"{v:,}", va="center", fontsize=10)
    ax[0].set_title("Training machines per label"); ax[0].set_xlim(0, c.max() * 1.18)
    for a, col, t in ((ax[1], "machine_type", "Machine type"), (ax[2], "sensor_mount", "Sensor mount")):
        both = pd.DataFrame({"train": train[col].value_counts(normalize=True),
                             "test": test[col].value_counts(normalize=True)})
        both.plot.bar(ax=a, color=["#4a6fa5", "#b8c4d6"], rot=0, width=0.75)
        a.set_title(f"{t}: train vs test share"); a.set_xlabel("")
        a.set_xticklabels([_pretty(x.get_text()) for x in a.get_xticklabels()], fontsize=9)
    fig.tight_layout()
    return fig


def order_spectrum_by_class(X, df, n=2500):
    """Average spectrum with the x axis in orders (multiples of running speed),
    so machines at different rpm line up."""
    grid = np.linspace(0, 10.5, 1051)
    fig, axes = plt.subplots(len(LABELS), 1, figsize=(11, 8.6), sharex=True)
    rng = np.random.default_rng(0)
    for ax, lab in zip(axes, LABELS):
        idx = rng.choice(np.where(df.label == lab)[0], n, replace=False)
        spec = amplitude_spectrum(X[idx])
        f1 = df.rpm.values[idx] / 60.0
        acc = np.zeros(len(grid))
        for s, f in zip(spec, f1):
            acc += np.interp(grid * f, np.arange(s.size), s)
        acc /= len(idx)
        ax.plot(grid, acc, color=COL[lab], lw=1.1)
        ax.fill_between(grid, acc, color=COL[lab], alpha=0.25)
        ax.set_ylim(0, 0.12)
        ax.text(0.995, 0.82, _pretty(lab), transform=ax.transAxes, ha="right", fontweight="bold")
        for k in range(1, 11):
            ax.axvline(k, color=GREY, lw=0.4, ls=":")
    axes[-1].set_xlabel("order (multiples of the running speed, 1X = rpm / 60 Hz)")
    axes[0].set_title("Average spectrum per label, lined up on the running speed")
    fig.supylabel("amplitude (g)", fontsize=10)
    fig.tight_layout()
    return fig


def harmonic_ratios(F, y):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    d = F.assign(label=y)
    for a, col, t in ((ax[0], "r_2x_1x", "2X / 1X (log)"),
                      (ax[1], "n_harm_above_floor", "Harmonics above the noise floor"),
                      (ax[2], "amp_1X", "1X amplitude (log)")):
        data = [d.loc[d.label == l, col] for l in LABELS]
        bp = a.boxplot(data, patch_artist=True, showfliers=False, widths=0.6,
                       medianprops=dict(color=INK))
        for patch, l in zip(bp["boxes"], LABELS):
            patch.set_facecolor(COL[l]); patch.set_alpha(0.8)
        a.set_xticklabels([_pretty(l)[:8] for l in LABELS], fontsize=9, rotation=15)
        a.set_title(t)
    fig.tight_layout()
    return fig


def hum_trap(F, y, oof, w):
    """Machines whose 2X lands on 50 or 100 Hz mains hum: does the model still get them right?"""
    pred = (oof * w).argmax(1)
    d = pd.DataFrame({"hum": F["hum_on_2x"].values, "y": y,
                      "ok": pred == np.array([LABELS.index(v) for v in y])})
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    f2 = (2 * F["rpm"] / 60).values
    ax[0].hist(f2, bins=120, color="#b8c4d6")
    for h in (50, 100):
        ax[0].axvline(h, color="#e76f51", lw=1.4)
    ax[0].set_title("Where 2X sits (Hz). Red lines: mains hum")
    ax[0].set_xlabel("2 x rpm / 60")
    acc = d.groupby(["hum", "y"]).ok.mean().unstack(0).reindex(LABELS)
    acc.columns = ["2X away from hum", "2X on hum"]
    acc.index = [_pretty(i) for i in acc.index]
    acc.plot.bar(ax=ax[1], color=["#4a6fa5", "#e76f51"], rot=15, width=0.75)
    ax[1].set_ylim(0.8, 1.0); ax[1].set_title("Share classified right"); ax[1].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    return fig, d.groupby("hum").ok.agg(["mean", "size"])


def bearing_envelope(X, df, bearings, n=800):
    """Envelope spectrum of bearing faults vs healthy, in orders, with the fault orders marked."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    rng = np.random.default_rng(1)
    grid = np.linspace(0.3, 9, 870)
    b = df.merge(bearings, on="bearing_model", how="left")
    for a, lab in zip(ax, ["healthy", "bearing_fault"]):
        idx = rng.choice(np.where(df.label == lab)[0], n, replace=False)
        es, _ = envelope_spectrum(X[idx])
        f1 = df.rpm.values[idx] / 60.0
        acc = np.zeros(len(grid))
        for s, f in zip(es, f1):
            acc += np.interp(grid * f, np.arange(s.size), s) / (np.median(s[2:300]) + 1e-9)
        a.plot(grid, acc / len(idx), color=COL[lab], lw=1)
        a.set_title(f"Envelope spectrum: {_pretty(lab)}"); a.set_xlabel("order")
        if lab == "bearing_fault":
            for col, nm in (("bpfo_order", "BPFO"), ("bpfi_order", "BPFI")):
                for v in sorted(set(np.round(b[col].values, 2))):
                    a.axvline(v, color="#444", lw=0.5, ls=":")
            a.text(0.02, 0.9, "dotted lines: BPFO and BPFI of the six bearing models",
                   transform=a.transAxes, fontsize=9)
    ax[0].set_ylabel("peak / noise floor")
    fig.tight_layout()
    return fig


def model_comparison(metrics):
    names = list(metrics["models"].keys())
    vals = [metrics["models"][n]["oof_macro_f1"] for n in names]
    names.append("final, class weights tuned"); vals.append(metrics["final_oof_macro_f1"])
    fig, ax = plt.subplots(figsize=(10, 3.9))
    cols = ["#b8c4d6"] + ["#4a6fa5"] * (len(vals) - 2) + ["#e76f51"]
    ax.barh(names[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=10)
    ax.set_xlim(0.8, 1.0); ax.set_xlabel("out-of-fold macro-F1")
    ax.set_title("Same five folds for every model")
    fig.tight_layout()
    return fig


def confusion(metrics):
    m = np.array(metrics["confusion_matrix"]["matrix"])
    lab = [_pretty(l) for l in metrics["confusion_matrix"]["labels"]]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    share = m / m.sum(1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else INK, fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(5)); ax.set_yticklabels(lab, fontsize=9)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Out-of-fold confusion matrix")
    fig.tight_layout()
    return fig


def feature_importance(metrics, k=12):
    s = pd.Series(metrics["top_features_gain"]).head(k)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(s.index, s.values, color="#4a6fa5")
    ax.set_title("Share of the model's gain per feature"); fig.tight_layout()
    return fig


def suspect_labels(y, oof, per_class=None):
    yi = np.array([LABELS.index(v) for v in y])
    p_given = oof[np.arange(len(yi)), yi]
    sus = (p_given < 0.05) & (oof.max(1) > 0.9)
    pairs = pd.crosstab(pd.Series([_pretty(LABELS[i]) for i in yi[sus]], name="labelled"),
                        pd.Series([_pretty(LABELS[i]) for i in oof[sus].argmax(1)], name="model says"))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.imshow(pairs.values, cmap="Oranges")
    for i in range(pairs.shape[0]):
        for j in range(pairs.shape[1]):
            ax.text(j, i, pairs.values[i, j], ha="center", va="center", fontsize=10)
    ax.set_xticks(range(pairs.shape[1])); ax.set_xticklabels(pairs.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(pairs.shape[0])); ax.set_yticklabels(pairs.index, fontsize=9)
    ax.set_title(f"{sus.sum()} suspect labels"); ax.set_xlabel("model says"); ax.set_ylabel("labelled")
    fig.tight_layout()
    return fig, pairs, sus


def load_metrics():
    return json.loads((REPO_ROOT / "reports" / "metrics.json").read_text())
