"""
Engineered features from preprocessed pose data.

build_compact_features(): joint positions, velocities, arm length, pinch distance, etc.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_compact_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input: preprocessed dataframe (already resampled, smoothed, recentered).
    Output: dataframe with a compact set of meaningful features.
    Keeps ground_truth/person_id/video_label if present.
    """
    out = pd.DataFrame(index=df.index)

    for c in ["ground_truth", "person_id", "video_label"]:
        if c in df.columns:
            out[c] = df[c]

    joints = [
        "left_wrist", "right_wrist",
        "left_elbow", "right_elbow",
        "left_shoulder", "right_shoulder",
        "left_index", "right_index",
        "left_thumb", "right_thumb",
        "left_pinky", "right_pinky",
    ]

    # 1) relative positions (already recentered around hips)
    for j in joints:
        for a in ["x", "y", "z"]:
            col = f"{j}_{a}"
            if col in df.columns:
                out[col] = df[col]

    # 2) velocities + planar speed for wrists and fingers
    vel_joints = [
        "left_wrist", "right_wrist",
        "left_index", "right_index",
        "left_thumb", "right_thumb",
    ]
    t = df.index.to_series().dt.total_seconds()
    dt = t.diff().replace(0, np.nan)
    for j in vel_joints:
        for a in ["x", "y", "z"]:
            vcol = f"{j}_{a}_vel"
            pcol = f"{j}_{a}"
            if vcol in df.columns:
                out[vcol] = df[vcol]
            elif pcol in df.columns:
                out[vcol] = (df[pcol].diff() / dt).fillna(0.0)

        vx, vy = f"{j}_x_vel", f"{j}_y_vel"
        if vx in out.columns and vy in out.columns:
            out[f"{j}_speed"] = np.sqrt(out[vx] ** 2 + out[vy] ** 2)

    # 3) wrist-to-shoulder distances (arm extension)
    if all(
        c in df.columns
        for c in [
            "right_wrist_x", "right_wrist_y", "right_wrist_z",
            "right_shoulder_x", "right_shoulder_y", "right_shoulder_z",
        ]
    ):
        dx = df["right_wrist_x"] - df["right_shoulder_x"]
        dy = df["right_wrist_y"] - df["right_shoulder_y"]
        dz = df["right_wrist_z"] - df["right_shoulder_z"]
        out["right_arm_len"] = np.sqrt(dx * dx + dy * dy + dz * dz)

    if all(
        c in df.columns
        for c in [
            "left_wrist_x", "left_wrist_y", "left_wrist_z",
            "left_shoulder_x", "left_shoulder_y", "left_shoulder_z",
        ]
    ):
        dx = df["left_wrist_x"] - df["left_shoulder_x"]
        dy = df["left_wrist_y"] - df["left_shoulder_y"]
        dz = df["left_wrist_z"] - df["left_shoulder_z"]
        out["left_arm_len"] = np.sqrt(dx * dx + dy * dy + dz * dz)

    # 4) horizontal dominance ratios (swipes are horizontal)
    eps = 1e-6
    if "right_wrist_x_vel" in out.columns and "right_wrist_y_vel" in out.columns:
        out["right_horiz_ratio"] = (
            np.abs(out["right_wrist_x_vel"]) / (np.abs(out["right_wrist_y_vel"]) + eps)
        )
    if "left_wrist_x_vel" in out.columns and "left_wrist_y_vel" in out.columns:
        out["left_horiz_ratio"] = (
            np.abs(out["left_wrist_x_vel"]) / (np.abs(out["left_wrist_y_vel"]) + eps)
        )

    # 5) rotation proxy: acceleration magnitude of right wrist
    if (
        "right_wrist_x_vel" in out.columns
        and "right_wrist_y_vel" in out.columns
        and "right_wrist_z_vel" in out.columns
    ):
        t2 = out.index.to_series().dt.total_seconds()
        dt2 = t2.diff().replace(0, np.nan)
        ax = (out["right_wrist_x_vel"].diff() / dt2).fillna(0.0)
        ay = (out["right_wrist_y_vel"].diff() / dt2).fillna(0.0)
        az = (out["right_wrist_z_vel"].diff() / dt2).fillna(0.0)
        out["right_wrist_acc"] = np.sqrt(ax * ax + ay * ay + az * az)

    # 6) thumb-index distance (pinch vs spread)
    for side in ["left", "right"]:
        tx, ty = f"{side}_thumb_x", f"{side}_thumb_y"
        ix, iy = f"{side}_index_x", f"{side}_index_y"
        if all(c in df.columns for c in [tx, ty, ix, iy]):
            dx = df[ix] - df[tx]
            dy = df[iy] - df[ty]
            out[f"{side}_pinch_dist"] = np.sqrt(dx * dx + dy * dy)

    # 7) motion energy: rolling mean of right-wrist speed
    if "right_wrist_speed" in out.columns:
        out["motion_energy"] = (
            out["right_wrist_speed"].rolling(window=20, min_periods=1).mean()
        )

    num_cols = out.select_dtypes(include=[np.number]).columns
    out[num_cols] = out[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out
