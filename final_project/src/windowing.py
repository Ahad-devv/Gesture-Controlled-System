"""
Sliding-window dataset builder for MLP training and inference.

Groups frames into windows, assigns label by majority vote, supports class balancing.
"""
# src/windowing.py
from __future__ import annotations

import numpy as np
import pandas as pd

from final_project.src.label_mapping import EXAM_LABELS, to_exam_label

# Class index mapping (order matters for the MLP).
label_to_idx = {label: i for i, label in enumerate(EXAM_LABELS)}
idx_to_label = {i: label for label, i in label_to_idx.items()}


def pick_feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric pose/feature columns only (exclude label/metadata)."""
    drop = {"ground_truth", "person_id", "video_label"}
    cols = []
    for c in df.columns:
        if c in drop:
            continue
        if np.issubdtype(df[c].dtype, np.number):
            cols.append(c)
    return cols


def assign_window_label(gt_window: np.ndarray, majority: float = 0.6) -> int:
    """
    Convert per-frame labels into one window label.
    If any gesture covers >= majority of frames, use that gesture; else idle.
    """
    counts = pd.Series(gt_window).value_counts(normalize=True)

    best_label = "idle"
    best_frac = 0.0
    for gesture in EXAM_LABELS:
        if gesture == "idle":
            continue
        frac = float(counts.get(gesture, 0.0))
        if frac >= majority and frac > best_frac:
            best_frac = frac
            best_label = gesture

    return label_to_idx[best_label]


def make_windows(
    df: pd.DataFrame,
    fps: int = 30,
    win_s: float = 1.0,
    hop_s: float = 0.2,
    majority: float = 0.6,
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Sliding windows from one preprocessed dataframe.
    Returns X (n_windows, win_frames * n_features), y (n_windows,), feature_cols.
    """
    if "ground_truth" not in df.columns:
        raise ValueError("Dataframe must contain a 'ground_truth' column.")
    if not isinstance(df.index, pd.TimedeltaIndex):
        raise TypeError("df.index must be a TimedeltaIndex (time-based index).")

    win = int(round(fps * win_s))
    hop = int(round(fps * hop_s))
    if win < 2:
        raise ValueError("win_s too small (window must be >= 2 frames).")
    if hop < 1:
        raise ValueError("hop_s too small (hop must be >= 1 frame).")

    gt = df["ground_truth"].astype(str).map(to_exam_label).to_numpy()
    if feature_cols is None:
        feature_cols = pick_feature_columns(df)

    Xf = df[feature_cols].to_numpy(dtype=np.float64)
    X_windows = []
    y_windows = []

    for start in range(0, len(df) - win + 1, hop):
        end = start + win
        x_win = Xf[start:end]
        gt_win = gt[start:end]
        X_windows.append(x_win.reshape(-1))
        y_windows.append(assign_window_label(gt_win, majority=majority))

    if len(X_windows) == 0:
        return (
            np.empty((0, win * len(feature_cols)), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            feature_cols,
        )

    return np.vstack(X_windows), np.array(y_windows, dtype=np.int64), feature_cols


def make_causal_windows(
    df: pd.DataFrame,
    win_frames: int = 4,
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Causal per-frame windows: for each frame t, stack the last win_frames frames
    (pad start by repeating the first frame) and label with frame t's own label.
    """
    if "ground_truth" not in df.columns:
        raise ValueError("Dataframe must contain a 'ground_truth' column.")

    win_frames = max(int(win_frames), 1)
    gt = df["ground_truth"].astype(str).map(to_exam_label).to_numpy()
    if feature_cols is None:
        feature_cols = pick_feature_columns(df)

    Xf = df[feature_cols].to_numpy(dtype=np.float64)
    n = len(df)
    if n == 0:
        return (
            np.empty((0, win_frames * len(feature_cols)), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            feature_cols,
        )

    X_windows = []
    y_windows = []
    for t in range(n):
        start = max(0, t - win_frames + 1)
        window = Xf[start : t + 1]
        if window.shape[0] < win_frames:
            pad = np.repeat(window[:1], win_frames - window.shape[0], axis=0)
            window = np.vstack([pad, window])
        X_windows.append(window.reshape(-1))
        y_windows.append(label_to_idx.get(gt[t], 0))

    return (
        np.vstack(X_windows),
        np.array(y_windows, dtype=np.int64),
        feature_cols,
    )


def build_dataset(
    dfs: list[pd.DataFrame],
    fps: int = 30,
    win_s: float = 1.0,
    hop_s: float = 0.2,
    majority: float = 0.6,
    feature_cols: list[str] | None = None,
    causal: bool = False,
    win_frames: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Concatenate windows from multiple videos into X, y.
    If causal=True, uses make_causal_windows; otherwise make_windows.
    """
    if not dfs:
        raise ValueError("dfs is empty")

    X_all = []
    y_all = []
    cols_used = feature_cols

    for i, df in enumerate(dfs):
        if causal:
            X, y, cols = make_causal_windows(df, win_frames=win_frames, feature_cols=cols_used)
        else:
            X, y, cols = make_windows(
                df,
                fps=fps,
                win_s=win_s,
                hop_s=hop_s,
                majority=majority,
                feature_cols=cols_used,
            )

        if cols_used is None:
            cols_used = cols
        elif cols != cols_used:
            raise ValueError(
                f"Feature columns mismatch at df index {i}. "
                "Make sure preprocessing outputs identical columns."
            )

        if len(X) > 0:
            X_all.append(X)
            y_all.append(y)

    if not X_all:
        frames_per_win = win_frames if causal else int(round(fps * win_s))
        return (
            np.empty((0, frames_per_win * len(cols_used)), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            cols_used,
        )

    return np.vstack(X_all), np.concatenate(y_all), cols_used


def downsample_idle(
    X: np.ndarray,
    y: np.ndarray,
    idle_idx: int = 0,
    max_idle_ratio: float = 2.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep at most max_idle_ratio * (#non-idle) idle samples."""
    rng = np.random.default_rng(seed)
    idle = np.where(y == idle_idx)[0]
    non = np.where(y != idle_idx)[0]

    if len(non) == 0 or len(idle) == 0:
        return X, y

    max_idle = int(max_idle_ratio * len(non))
    if len(idle) <= max_idle:
        return X, y

    keep_idle = rng.choice(idle, size=max_idle, replace=False)
    keep = np.concatenate([non, keep_idle])
    rng.shuffle(keep)
    return X[keep], y[keep]


def balance_classes(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    idle_idx: int = 0,
    max_idle_ratio: float = 1.0,
    min_per_class: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    1. Downsample idle.
    2. Oversample each non-idle class up to the largest non-idle class size.
    """
    rng = np.random.default_rng(seed)
    X, y = downsample_idle(X, y, idle_idx=idle_idx, max_idle_ratio=max_idle_ratio, seed=seed)

    class_indices = {c: np.where(y == c)[0] for c in range(n_classes)}
    non_idle_sizes = [
        len(idx) for c, idx in class_indices.items() if c != idle_idx and len(idx) > 0
    ]
    if not non_idle_sizes:
        return X, y

    target = max(non_idle_sizes)
    if min_per_class is not None:
        target = max(target, min_per_class)

    keep_parts = []
    for c, idx in class_indices.items():
        if len(idx) == 0:
            continue
        if c == idle_idx or len(idx) >= target:
            keep_parts.append(idx)
        else:
            extra = rng.choice(idx, size=target - len(idx), replace=True)
            keep_parts.append(np.concatenate([idx, extra]))

    keep = np.concatenate(keep_parts)
    rng.shuffle(keep)
    return X[keep], y[keep]
