"""Features a maintenance engineer would read off a vibration signal.

Each block answers one question:
- order amplitudes: how strong is the shake at 0.5X, 1X, 1.5X ... 10X of the running speed?
  (imbalance = 1X, misalignment = 2X/3X, looseness = many harmonics and half-orders)
- hum: does 2X land on the 50/100 Hz electrical hum, which fakes misalignment?
- envelope: are there knocks repeating at the bearing fault frequencies?
- time stats: is the waveform spiky (knocks) or clipped and lopsided (looseness)?
"""
import numpy as np
import pandas as pd
from scipy import signal, stats

from data_io import FS, MACHINE_TYPES, MOUNTS

ORDERS = np.arange(0.5, 10.01, 0.5)            # 0.5X, 1X, 1.5X ... 10X
INT_ORDERS = np.arange(1, 11)
HALF_ORDERS = np.arange(0.5, 10.0, 1.0)         # 0.5X, 1.5X ... 9.5X
ENV_BAND = (400, 1000)                          # where the bearing ringing sits
CHUNK = 4000                                    # keeps memory low on an 8 GB laptop


def _peak(spec, freqs_hz, rel_tol=0.006, min_bins=1):
    """Largest amplitude near each frequency. rpm is only +-0.5% accurate, so search a few bins."""
    n_rows, n_bins = spec.shape
    out = np.zeros(freqs_hz.shape, dtype=np.float32)
    centre = np.rint(freqs_hz).astype(int)
    half = np.maximum(min_bins, np.ceil(freqs_hz * rel_tol)).astype(int)
    max_half = int(half.max())
    rows = np.arange(n_rows)[:, None]
    for off in range(-max_half, max_half + 1):
        idx = np.clip(centre + off, 1, n_bins - 1)
        vals = spec[rows, idx]
        vals = np.where(np.abs(off) <= half, vals, 0)
        out = np.maximum(out, vals)
    return out


def amplitude_spectrum(X):
    """FFT amplitude. With 2048 samples at 2048 Hz, bin k is exactly k Hz."""
    Xc = X - X.mean(axis=1, keepdims=True)
    return (np.abs(np.fft.rfft(Xc, axis=1)) / (X.shape[1] / 2)).astype(np.float32)


def envelope_spectrum(X, band=ENV_BAND):
    """Band-pass around the ringing, take the Hilbert envelope, FFT it.
    Repeating knocks show up as peaks at their repeat rate."""
    sos = signal.butter(4, band, btype="bandpass", fs=FS, output="sos")
    xb = signal.sosfiltfilt(sos, X, axis=1).astype(np.float32)
    env = np.abs(signal.hilbert(xb, axis=1)).astype(np.float32)
    env -= env.mean(axis=1, keepdims=True)
    es = (np.abs(np.fft.rfft(env, axis=1)) / (X.shape[1] / 2)).astype(np.float32)
    return es, xb


def _chunk_features(X, meta, bearings):
    f1 = (meta["rpm"].to_numpy(np.float32) / 60.0)[:, None]          # running speed, Hz
    spec = amplitude_spectrum(X)
    out = {}

    # --- order-tracked amplitudes -------------------------------------------------
    floor = np.median(spec[:, 5:600], axis=1) + 1e-6                 # noise floor
    amps = _peak(spec, f1 * ORDERS[None, :])
    a1 = amps[:, 1] + 1e-6                                            # 1X
    for j, o in enumerate(ORDERS):
        name = f"{o:g}X".replace(".", "_")
        out[f"amp_{name}"] = np.log(amps[:, j] + 1e-6)
        out[f"snr_{name}"] = np.log(amps[:, j] / floor + 1e-6)
    int_amps = amps[:, 1::2]                                          # 1X..10X
    half_amps = amps[:, 0::2]                                         # 0.5X..9.5X
    out["r_2x_1x"] = np.log(amps[:, 3] / a1 + 1e-6)
    out["r_3x_1x"] = np.log(amps[:, 5] / a1 + 1e-6)
    out["r_high_1x"] = np.log(int_amps[:, 3:].sum(1) / a1 + 1e-6)     # 4X..10X
    out["r_half_1x"] = np.log(half_amps.sum(1) / a1 + 1e-6)
    out["r_2x3x_1x"] = np.log((amps[:, 3] + amps[:, 5]) / a1 + 1e-6)
    out["n_harm_above_floor"] = (int_amps[:, 1:] > 4 * floor[:, None]).sum(1)
    out["n_half_above_floor"] = (half_amps > 4 * floor[:, None]).sum(1)
    out["harm_share"] = int_amps.sum(1) ** 2 / ((spec[:, 1:700] ** 2).sum(1) + 1e-9)
    out["log_floor"] = np.log(floor)

    # --- electrical hum look-alike --------------------------------------------------
    out["amp_50hz"] = np.log(spec[:, 49:52].max(1) + 1e-6)
    out["amp_100hz"] = np.log(spec[:, 99:102].max(1) + 1e-6)
    f2 = 2 * f1[:, 0]
    out["dist_2x_hum"] = np.minimum(np.abs(f2 - 50), np.abs(f2 - 100))
    out["dist_1x_hum"] = np.minimum(np.abs(f1[:, 0] - 50), np.abs(f1[:, 0] - 100))
    # a hum line stays exactly on 50/100 Hz; a real 2X follows rpm. If they are far apart,
    # 2X energy cannot be hum.
    out["hum_on_2x"] = (out["dist_2x_hum"] < 2).astype(np.int8)

    # --- wide bands -----------------------------------------------------------------
    for a, b in [(1, 50), (50, 150), (150, 400), (400, 700), (700, 1025)]:
        out[f"band_{a}_{b}"] = np.log((spec[:, a:b] ** 2).sum(1) + 1e-9)

    # --- envelope spectrum at bearing fault frequencies ------------------------------
    es, xb = envelope_spectrum(X)
    es_floor = np.median(es[:, 2:300], axis=1) + 1e-7
    b = meta[["bearing_model"]].merge(bearings, on="bearing_model", how="left")
    fault = {
        "bpfo": b["bpfo_order"].to_numpy(np.float32),
        "bpfi": b["bpfi_order"].to_numpy(np.float32),
        "bsf": 2 * b["bsf_order"].to_numpy(np.float32),
    }
    best = np.zeros(len(X), dtype=np.float32)
    for k, order in fault.items():
        base = order[:, None] * f1                                     # Hz
        h = _peak(es, base * np.array([[1, 2, 3]]), rel_tol=0.01, min_bins=1)
        snr = h / es_floor[:, None]
        out[f"env_{k}_1"] = np.log(snr[:, 0] + 1e-6)
        out[f"env_{k}_sum"] = np.log(snr.sum(1) + 1e-6)
        best = np.maximum(best, snr.sum(1))
    out["env_best"] = np.log(best + 1e-6)
    # inner-race knocks get louder and quieter once per turn: sidebands at BPFI +- 1X
    bpfi = fault["bpfi"][:, None] * f1
    sb = _peak(es, np.hstack([bpfi - f1, bpfi + f1]), rel_tol=0.01)
    out["env_bpfi_sb"] = np.log(sb.sum(1) / es_floor + 1e-6)
    # envelope peaks at whole orders come from the shaft, not a bearing
    env_int = _peak(es, f1 * INT_ORDERS[None, :3].astype(np.float32), rel_tol=0.01)
    out["env_int_orders"] = np.log(env_int.sum(1) / es_floor + 1e-6)
    out["env_max_snr"] = np.log(es[:, 3:300].max(1) / es_floor + 1e-6)
    out["env_rms"] = np.log(xb.std(1) + 1e-7)
    out["band_kurt"] = stats.kurtosis(xb, axis=1)

    # --- time-domain shape ------------------------------------------------------------
    Xc = X - X.mean(1, keepdims=True)
    rms = Xc.std(1) + 1e-7
    pk = np.abs(Xc).max(1)
    p01, p99 = np.percentile(Xc, [1, 99], axis=1)
    out["log_rms"] = np.log(rms)
    out["crest"] = pk / rms
    out["kurtosis"] = stats.kurtosis(Xc, axis=1)
    out["skew"] = stats.skew(Xc, axis=1)
    out["asym"] = (p99 + p01) / (p99 - p01 + 1e-7)                   # lopsided waveform
    out["clip_frac"] = (np.abs(Xc) > 0.97 * pk[:, None]).mean(1)      # flat-topped peaks
    out["max_pos_neg"] = np.log(Xc.max(1) / (-Xc.min(1) + 1e-7) + 1e-6)
    return pd.DataFrame(out)


def build_features(X, meta, bearings):
    parts = [
        _chunk_features(X[i:i + CHUNK], meta.iloc[i:i + CHUNK].reset_index(drop=True), bearings)
        for i in range(0, len(X), CHUNK)
    ]
    F = pd.concat(parts, ignore_index=True)
    F["rpm"] = meta["rpm"].to_numpy()
    F["load_pct"] = meta["load_pct"].to_numpy()
    F["power_kw"] = meta["power_kw"].to_numpy()
    F["age_years"] = meta["age_years"].to_numpy()
    F["temperature_c"] = meta["temperature_c"].to_numpy()
    F["machine_type"] = pd.Categorical(meta["machine_type"], categories=MACHINE_TYPES).codes
    F["motor_base"] = (meta["sensor_mount"] == "motor_base").astype(np.int8).to_numpy()
    F["bearing_model"] = pd.Categorical(meta["bearing_model"]).codes
    return F


GROUP_COLS = ["amp_1X", "amp_2X", "amp_3X", "log_rms", "band_400_700", "env_rms", "log_floor"]


def add_group_zscores(F_train, F_test):
    """'A lot of 1X' depends on the machine: a fan shakes more than a compressor.
    Score each value against the median and spread of all machines (train and test)
    of the same type and mount. No labels are used, so nothing leaks into validation."""
    allF = pd.concat([F_train, F_test], ignore_index=True)
    key_all = allF["machine_type"].astype(str) + "_" + allF["motor_base"].astype(str)
    out = []
    for F in (F_train, F_test):
        F = F.copy()
        key = F["machine_type"].astype(str) + "_" + F["motor_base"].astype(str)
        for col in GROUP_COLS:
            g = allF[col].groupby(key_all)
            med = key.map(g.median()).to_numpy()
            iqr = key.map(g.quantile(0.75) - g.quantile(0.25)).to_numpy() + 1e-6
            F[f"z_{col}"] = (F[col].to_numpy() - med) / iqr
        out.append(F)
    return out[0], out[1]
