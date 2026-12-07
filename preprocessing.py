"""Shared FD001 data preparation.

Usage::

    from preprocessing import load_fd001, get_dataloaders

    X_train, y_train, X_val, y_val, X_test, y_test = load_fd001("data/")
    # X shapes: (N, 30, 14) float32  — 30-cycle windows, 14 sensor features
    # y shapes: (N,) float32          — RUL in cycles, capped at 125

    train_dl, val_dl, test_dl = get_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size=256,
    )
    # Each batch: (tensor [B, 30, 14], tensor [B])
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

# Column layout: unit, cycle, 3 settings, 21 sensors
_COLS = (
    ["unit", "cycle", "setting1", "setting2", "setting3"]
    + [f"s{i}" for i in range(1, 22)]
)

# Near-constant sensors in FD001 (single operating condition).
_DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]

# All three operating settings are dropped:
#   setting3 is constant (100.0 everywhere).
#   settings 1 and 2 have negligible variance in FD001's single flight
#   condition and add no useful signal — verified by checking their std
#   across the training set (both < 1e-3 relative to sensor ranges).
_DROP_SETTINGS = ["setting1", "setting2", "setting3"]

_DROP_COLS = _DROP_SENSORS + _DROP_SETTINGS  # 10 columns removed → 14 kept


def load_fd001(data_dir="data/", window=30, rul_cap=125, val_engines=20, seed=42):
    """Load C-MAPSS FD001 and return windowed arrays ready for training.

    Parameters
    ----------
    data_dir : str
        Folder containing train_FD001.txt, test_FD001.txt, RUL_FD001.txt.
    window : int
        Sliding-window length in cycles.
    rul_cap : int
        Piecewise-linear RUL cap.
    val_engines : int
        Number of training engines held out for validation.
    seed : int
        Random seed for the train/val engine split.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test : np.ndarray (float32)
        X shapes (N, window, 14), y shapes (N,).
    """
    # --- load raw files ---
    train_path = os.path.join(data_dir, "train_FD001.txt")
    test_path = os.path.join(data_dir, "test_FD001.txt")
    rul_path = os.path.join(data_dir, "RUL_FD001.txt")
    for p in [train_path, test_path, rul_path]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing {p}  — see data/README.md")

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=_COLS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=_COLS)
    rul_true = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul"])

    # --- RUL target for training data (capped piecewise-linear) ---
    max_cycles = train_df.groupby("unit")["cycle"].max()
    train_df = train_df.copy()
    train_df["rul"] = train_df.apply(
        lambda r: max_cycles[r["unit"]] - r["cycle"], axis=1
    )
    train_df["rul"] = train_df["rul"].clip(upper=rul_cap)

    # --- feature selection ---
    feature_cols = [c for c in _COLS[2:] if c not in _DROP_COLS]  # 14 sensors

    # --- train / val split by engine ---
    rng = np.random.RandomState(seed)
    all_units = train_df["unit"].unique()
    rng.shuffle(all_units)
    val_units = set(all_units[:val_engines])
    train_units = set(all_units[val_engines:])

    tr = train_df[train_df["unit"].isin(train_units)]
    va = train_df[train_df["unit"].isin(val_units)]

    # --- min-max scaling (fit on training engines only) ---
    feat_min = tr[feature_cols].min().values.astype(np.float64)
    feat_max = tr[feature_cols].max().values.astype(np.float64)
    feat_range = feat_max - feat_min
    feat_range[feat_range == 0] = 1.0  # avoid division by zero

    def scale(df):
        arr = df[feature_cols].values.astype(np.float64)
        return ((arr - feat_min) / feat_range).astype(np.float32)

    tr_scaled = scale(tr)
    va_scaled = scale(va)
    test_scaled = scale(test_df)

    tr_rul = tr["rul"].values.astype(np.float32)
    va_rul = va["rul"].values.astype(np.float32)
    tr_units = tr["unit"].values
    va_units = va["unit"].values

    # --- sliding windows ---
    def make_windows(scaled, rul, units):
        X_list, y_list = [], []
        for uid in np.unique(units):
            mask = units == uid
            s = scaled[mask]
            r = rul[mask]
            n = len(s)
            for start in range(n - window + 1):
                X_list.append(s[start : start + window])
                y_list.append(r[start + window - 1])
        return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)

    X_train, y_train = make_windows(tr_scaled, tr_rul, tr_units)
    X_val, y_val = make_windows(va_scaled, va_rul, va_units)

    # --- test windows (last window per engine, pad if needed) ---
    X_test_list = []
    test_units = test_df["unit"].values
    for uid in sorted(test_df["unit"].unique()):
        mask = test_units == uid
        s = test_scaled[mask]
        if len(s) >= window:
            X_test_list.append(s[-window:])
        else:
            pad_count = window - len(s)
            padded = np.vstack([np.tile(s[0:1], (pad_count, 1)), s])
            X_test_list.append(padded)
    X_test = np.array(X_test_list, dtype=np.float32)
    y_test = rul_true["rul"].values.astype(np.float32)

    return X_train, y_train, X_val, y_val, X_test, y_test


def get_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test,
                    batch_size=256):
    """Wrap NumPy arrays into PyTorch DataLoaders (train is shuffled)."""
    def _dl(X, y, shuffle):
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return _dl(X_train, y_train, True), _dl(X_val, y_val, False), _dl(X_test, y_test, False)


if __name__ == "__main__":
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_fd001()
    print("=== FD001 preprocessing self-check ===")
    print(f"X_train {X_tr.shape}  y_train {y_tr.shape}")
    print(f"X_val   {X_va.shape}  y_val   {y_va.shape}")
    print(f"X_test  {X_te.shape}  y_test  {y_te.shape}")
    print(f"Features: {X_tr.shape[2]}")
    print(f"Scaled X_train  min={X_tr.min():.4f}  max={X_tr.max():.4f}")
    print(f"Scaled X_val    min={X_va.min():.4f}  max={X_va.max():.4f}")
    print(f"Scaled X_test   min={X_te.min():.4f}  max={X_te.max():.4f}")
    print(f"y_train  min={y_tr.min():.0f}  max={y_tr.max():.0f}")
    print(f"y_test   min={y_te.min():.0f}  max={y_te.max():.0f}")
