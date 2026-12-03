"""Sharper measurements than FFT bins allow.

The FFT has 1 Hz bins and the tachometer is only good to 0.5%, so a peak that falls between
two bins reads up to a third too low. Here I find the exact running speed, fit sine waves at
its harmonics and at the 50/100 Hz hum together, and then look for knocks in what is left.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from data_io import FS

N = 2048
TIME = np.arange(N) / FS
FIT_ORDERS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0.5, 1.5, 2.5])
HUM = np.array([50.0, 100.0])
SPEED_GRID = np.linspace(-0.008, 0.008, 33)
RING = (500, 600, 700, 800, 900)               # centres of the knock-ringing bands, Hz
PAD = 8 * N                                     # envelope spectrum read every 0.125 Hz
FREQ = np.fft.fftfreq(N, 1 / FS)


def _fit(x, f1):
    f = np.concatenate([FIT_ORDERS * f1, HUM])
    arg = 2 * np.pi * TIME[:, None] * f[None, :]
    A = np.hstack([np.cos(arg), np.sin(arg)])
    G = A.T @ A
    G[np.diag_indices_from(G)] += 5.0           # keeps it stable when 2X sits on the hum
    b = A.T @ x
    c = np.linalg.solve(G, b)
    return float(b @ c), c, A


def _one(x, f_tach, orders):
    x = x.astype(np.float64)
    x -= x.mean()
    gains = [_fit(x, f_tach * (1 + d))[0] for d in SPEED_GRID]
    d = SPEED_GRID[int(np.argmax(gains))]
    f1 = f_tach * (1 + d)
    _, c, A = _fit(x, f1)
    k = len(FIT_ORDERS) + len(HUM)
    amp = np.hypot(c[:k], c[k:])
    r = x - A @ c
    sd = r.std() + 1e-9
    out = {"speed_shift": d, "res_log_sd": np.log(sd), "res_kurt": stats.kurtosis(r),
           "res_crest": np.abs(r).max() / sd}
    for o, a in zip(FIT_ORDERS, amp):
        out[f"fit_{o:g}X".replace(".", "_")] = np.log(a + 1e-5)
        out[f"fitsnr_{o:g}X".replace(".", "_")] = np.log(a / sd + 1e-4)
    out["fit_50hz"], out["fit_100hz"] = np.log(amp[-2:] + 1e-5)
    for i in (1, 2):
        out[f"fit_r{i+1}_1"] = np.log((amp[i] + 1e-5) / (amp[0] + 1e-5))

    R = np.fft.fft(r)
    bpfo, bpfi, bsf, ftf = orders
    faults = {"bpfo": (bpfo, 0.0), "bpfi": (bpfi, 1.0), "ball": (2 * bsf, ftf)}
    slip = np.linspace(-0.01, 0.01, 21)
    best = {n: 0.0 for n in faults}
    tot = {n: 0.0 for n in faults}
    best_any = 0.0
    for fc in RING:
        H = np.where(FREQ > 0, 2 * np.exp(-0.5 * ((FREQ - fc) / 80.0) ** 2), 0)
        env = np.abs(np.fft.ifft(R * H))
        env -= env.mean()
        P = np.abs(np.fft.rfft(env * np.hanning(N), PAD)) ** 2
        P /= P[8 * 5:8 * 300].mean() + 1e-12
        best_any = max(best_any, P[8 * 5:8 * 300].max())
        for n, (o, mod) in faults.items():
            s = np.zeros(len(slip))
            for h in (1, 2, 3, 4):
                for side, wt in ((0, 1.0), (-mod, 0.5), (mod, 0.5)):
                    if side == 0 and wt < 1:
                        continue
                    idx = np.rint((h * o * (1 + slip) + side) * f1 * 8).astype(int)
                    s += wt * np.where(idx < 8 * 400, P[np.minimum(idx, len(P) - 1)], 0)
            best[n] = max(best[n], s.max())
            tot[n] += s.max()
    for n in faults:
        out[f"knock_{n}"] = np.log(best[n] + 0.1)
        out[f"knocksum_{n}"] = np.log(tot[n] + 0.1)
    out["knock_best"] = np.log(max(best.values()) + 0.1)
    out["knock_sum_best"] = np.log(max(tot.values()) + 0.1)
    out["knock_any"] = np.log(best_any + 0.1)
    return out


def _block(X, f, o):
    return [_one(x, a, b) for x, a, b in zip(X, f, o)]


def precise_features(X, meta, bearings, n_jobs=8):
    o = meta[["bearing_model"]].merge(bearings, on="bearing_model", how="left")[
        ["bpfo_order", "bpfi_order", "bsf_order", "ftf_order"]].to_numpy()
    f = meta["rpm"].to_numpy() / 60.0
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_block)(np.array(X[i:i + 250]), f[i:i + 250], o[i:i + 250]) for i in range(0, len(X), 250))
    return pd.DataFrame([row for p in parts for row in p])
