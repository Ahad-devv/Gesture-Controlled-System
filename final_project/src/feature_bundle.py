"""Load normalization + optional PCA params from mlp_m6_norm.npz for inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_norm_bundle(norm_path: str | Path) -> dict:
    """Load mean/std/feature_cols and optional PCA params from mlp_norm.npz."""
    norm = np.load(norm_path, allow_pickle=True)
    bundle = {
        "mean": norm["mean"],
        "std": norm["std"],
        "feature_cols": list(norm["feature_cols"]),
        "causal": bool(norm["causal"]) if "causal" in norm.files else False,
        "win_frames": int(norm["win_frames"]) if "win_frames" in norm.files else 4,
    }
    if "pca_mean" in norm.files:
        bundle["pca_mean"] = norm["pca_mean"]
        bundle["pca_components"] = norm["pca_components"]
        bundle["pca_n_components"] = int(norm["pca_n_components"])
    return bundle


def apply_feature_bundle(X: np.ndarray, bundle: dict) -> np.ndarray:
    """Apply PCA (if present) then standardization."""
    X = np.asarray(X, dtype=np.float64)
    if "pca_mean" in bundle:
        X = (X - bundle["pca_mean"]) @ bundle["pca_components"].T
    return (X - bundle["mean"]) / bundle["std"]
