"""Load the competition files safely.

The data came as downloads, so I treat it as untrusted input:
- .npy files are loaded with allow_pickle=False, so a tampered file cannot run code.
- Every array is checked for shape, dtype and finite values.
- The CSV rows must line up one to one with the .npy rows.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FS = 2048          # samples per second
N_SAMPLES = 2048   # one second per machine
LABELS = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
MACHINE_TYPES = ["compressor", "conveyor_motor", "fan", "pump"]
MOUNTS = ["bearing_housing", "motor_base"]

REPO_ROOT = Path(__file__).resolve().parents[1]


def find_data_dir(data_dir=None):
    """Use the folder given, else data/, else the repo root (where the files were unzipped)."""
    candidates = [Path(data_dir)] if data_dir else [REPO_ROOT / "data", REPO_ROOT]
    for d in candidates:
        if (d / "train_machines.csv").is_file():
            return d.resolve()
    raise FileNotFoundError(
        "Could not find train_machines.csv. Put the competition files in data/ (see data/README.md)."
    )


def _load_signals(path, n_rows):
    x = np.load(path, allow_pickle=False, mmap_mode=None)
    if x.ndim != 2 or x.shape != (n_rows, N_SAMPLES):
        raise ValueError(f"{path.name}: expected shape ({n_rows}, {N_SAMPLES}), got {x.shape}")
    if x.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError(f"{path.name}: unexpected dtype {x.dtype}")
    x = x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{path.name}: contains NaN or inf values")
    return x


def _check_table(df, name, need_label):
    cols = {"id", "machine_type", "rpm", "load_pct", "power_kw", "bearing_model",
            "sensor_mount", "age_years", "temperature_c"}
    if need_label:
        cols.add("label")
    missing = cols - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    if df["id"].duplicated().any():
        raise ValueError(f"{name}: duplicate ids")
    if not df["machine_type"].isin(MACHINE_TYPES).all():
        raise ValueError(f"{name}: unknown machine_type values")
    if not df["sensor_mount"].isin(MOUNTS).all():
        raise ValueError(f"{name}: unknown sensor_mount values")
    if (df["rpm"] <= 0).any():
        raise ValueError(f"{name}: rpm must be positive")
    if need_label and not df["label"].isin(LABELS).all():
        raise ValueError(f"{name}: unknown labels")


def load_all(data_dir=None):
    d = find_data_dir(data_dir)
    train = pd.read_csv(d / "train_machines.csv")
    test = pd.read_csv(d / "test_machines.csv")
    bearings = pd.read_csv(d / "bearings.csv", dtype={"bearing_model": str})
    train["bearing_model"] = train["bearing_model"].astype(str)
    test["bearing_model"] = test["bearing_model"].astype(str)
    _check_table(train, "train_machines.csv", need_label=True)
    _check_table(test, "test_machines.csv", need_label=False)
    unknown = set(train.bearing_model) | set(test.bearing_model)
    unknown -= set(bearings.bearing_model)
    if unknown:
        raise ValueError(f"bearing models missing from bearings.csv: {sorted(unknown)}")
    X_train = _load_signals(d / "train_vibration.npy", len(train))
    X_test = _load_signals(d / "test_vibration.npy", len(test))
    return X_train, X_test, train, test, bearings
