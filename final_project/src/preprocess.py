"""
Time-series cleaning for pose landmark data.

Resample to fixed FPS, mask low-confidence joints, smooth, recenter on hips,
add velocity, optionally trim idle gaps. Used before feature_selection.
"""
# src/preprocess.py
from __future__ import annotations

import numpy as np
import pandas as pd

from final_project.src.label_mapping import to_exam_label


def resample_data(frames: pd.DataFrame, target_fps: int = 30) -> pd.DataFrame:
    """
    Resample to a fixed FPS using mean aggregation for numeric features,
    and forward-fill for categorical columns like ground_truth.
    Requires TimedeltaIndex.
    """
    if not isinstance(frames.index, pd.TimedeltaIndex):
        raise TypeError(
            "frames.index must be a pandas TimedeltaIndex. "
            "Convert with: frames.index = pd.to_timedelta(frames.index, unit='ms')"
        )

    step_ms = int(round(1000 / target_fps))
    rule = f"{step_ms}ms"
    out = frames.copy()

    num_cols = out.select_dtypes(include=[np.number]).columns
    result = out[num_cols].resample(rule).mean()

    if "ground_truth" in out.columns:
        result["ground_truth"] = out["ground_truth"].resample(rule).ffill()

    for meta in ["person_id", "video_label"]:
        if meta in out.columns:
            result[meta] = out[meta].iloc[0]

    return result


def mask_low_confidence(frames: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    """
    For each joint, if confidence < threshold, set x/y/z to NaN.
    Then interpolate in time and fill edges.
    """
    if not isinstance(frames.index, pd.TimedeltaIndex):
        raise TypeError("frames.index must be a pandas TimedeltaIndex.")

    out = frames.copy()
    conf_cols = [
        c for c in out.columns
        if c.endswith("_confidence") and np.issubdtype(out[c].dtype, np.number)
    ]

    for conf in conf_cols:
        base = conf.replace("_confidence", "")
        coords = [f"{base}_{a}" for a in ("x", "y", "z") if f"{base}_{a}" in out.columns]
        if not coords:
            continue
        bad = out[conf] < threshold
        out.loc[bad, coords] = np.nan

    num_cols = out.select_dtypes(include=[np.number]).columns
    out[num_cols] = out[num_cols].interpolate(method="time").ffill().bfill()
    return out


def smooth(frames: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Rolling median smoothing for numeric columns to reduce jitter."""
    if not isinstance(frames.index, pd.TimedeltaIndex):
        raise TypeError("frames.index must be a pandas TimedeltaIndex.")

    out = frames.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    out[num_cols] = out[num_cols].rolling(window=window, center=True, min_periods=1).median()
    return out


def recenter(frames: pd.DataFrame, left: str = "left_hip", right: str = "right_hip") -> pd.DataFrame:
    """Subtract mid-hip center so coordinates are relative to the body."""
    out = frames.copy()

    for axis in ("x", "y", "z"):
        l, r = f"{left}_{axis}", f"{right}_{axis}"
        if l not in out.columns or r not in out.columns:
            continue

        center = (out[l] + out[r]) / 2.0
        axis_cols = [
            c for c in out.columns
            if c.endswith(f"_{axis}")
            and not c.endswith("_confidence")
            and np.issubdtype(out[c].dtype, np.number)
        ]
        out[axis_cols] = out[axis_cols].sub(center, axis=0)

    return out


def add_velocity(
    frames: pd.DataFrame,
    joints: tuple[str, ...] = (
        "left_wrist", "right_wrist",
        "left_index", "right_index",
        "left_thumb", "right_thumb",
    ),
) -> pd.DataFrame:
    """Add per-axis velocity features: d(position)/dt."""
    if not isinstance(frames.index, pd.TimedeltaIndex):
        raise TypeError("frames.index must be a pandas TimedeltaIndex.")

    out = frames.copy()
    t = out.index.to_series().dt.total_seconds()
    dt = t.diff().replace(0, np.nan)

    for j in joints:
        for axis in ("x", "y", "z"):
            col = f"{j}_{axis}"
            if col not in out.columns:
                continue
            if not np.issubdtype(out[col].dtype, np.number):
                continue
            out[f"{col}_vel"] = (out[col].diff() / dt).fillna(0.0)

    return out


def trim_to_gestures(frames: pd.DataFrame, margin_s: float = 0.5) -> pd.DataFrame:
    """Keep only a time range around gesture frames. If no gestures, return unchanged."""
    if "ground_truth" not in frames.columns:
        return frames

    gt = frames["ground_truth"].astype(str)
    non_idle = gt != "idle"
    if non_idle.sum() == 0:
        return frames

    t0 = frames.index[non_idle].min() - pd.to_timedelta(margin_s, unit="s")
    t1 = frames.index[non_idle].max() + pd.to_timedelta(margin_s, unit="s")
    t0 = max(t0, frames.index.min())
    t1 = min(t1, frames.index.max())
    return frames.loc[(frames.index >= t0) & (frames.index <= t1)]


def preprocess_pipeline(
    frames: pd.DataFrame,
    target_fps: int = 30,
    conf_threshold: float = 0.6,
    smooth_window: int = 7,
    do_trim: bool = True,
    trim_margin_s: float = 0.5,
) -> pd.DataFrame:
    """
    Full preprocessing:
    1) normalize labels
    2) resample to fixed FPS
    3) mask low confidence + interpolate
    4) smooth jitter
    5) recenter around hips
    6) add velocity features
    7) optionally trim around gestures
    """
    x = frames.copy()
    if "ground_truth" in x.columns:
        x["ground_truth"] = x["ground_truth"].astype(str).map(to_exam_label)

    x = resample_data(x, target_fps=target_fps)

    if "ground_truth" in x.columns:
        x["ground_truth"] = x["ground_truth"].astype(str).map(to_exam_label)

    x = mask_low_confidence(x, threshold=conf_threshold)
    x = smooth(x, window=smooth_window)
    x = recenter(x)
    x = add_velocity(x)

    if do_trim:
        x = trim_to_gestures(x, margin_s=trim_margin_s)

    return x
