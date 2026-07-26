"""Offline sanity check: run mlp_m6 on one validation video."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from mlfw.model import MLPAdapter as MLP

from final_project.src.data_loader import VideoSpec, load_dataset_from_videos
from final_project.src.feature_bundle import apply_feature_bundle, load_norm_bundle
from final_project.src.feature_selection import build_compact_features
from final_project.src.label_mapping import EXAM_LABELS
from final_project.src.preprocess import preprocess_pipeline
from final_project.src.windowing import build_dataset


def main():
    base = Path(__file__).resolve().parents[1]
    data_root = (base / "data") if (base / "data").exists() else (base.parent / "data")

    model_path = base / "models" / "mlp_m6_gesture.npz"
    norm_path = base / "models" / "mlp_m6_norm.npz"
    if not model_path.exists():
        model_path = base / "models" / "mlp_gesture.npz"
        norm_path = base / "models" / "mlp_norm.npz"

    bundle = load_norm_bundle(norm_path)
    feat_cols = bundle["feature_cols"]
    model = MLP.load(str(model_path))

    print("Model loaded.")
    print("Feature dimension:", len(feat_cols))

    test_video = VideoSpec(
        str(data_root / "anujaya_data" / "anu_swipe_right_3.mp4"),
        str(data_root / "anujaya_data" / "anu_swipe_right_annotation_3.txt"),
        True,
        "anu",
    )

    frames = load_dataset_from_videos([test_video])[0]
    df = preprocess_pipeline(frames, target_fps=60)
    df = build_compact_features(df)

    X, y, _ = build_dataset(
        [df],
        fps=30,
        win_s=0.8,
        hop_s=0.1,
        majority=0.6,
        feature_cols=feat_cols,
        causal=bundle.get("causal", False),
        win_frames=bundle.get("win_frames", 4),
    )

    print("Windows:", X.shape)

    X = apply_feature_bundle(X, bundle)
    pred, prob = model.predict(X)
    labels = [EXAM_LABELS[p] for p in pred]

    print("\nWindow predictions:\n")
    for i, lab in enumerate(labels[:30]):
        print(f"{i:03d}  {lab}")

    counts = np.bincount(pred, minlength=len(EXAM_LABELS))
    gesture_counts = counts.copy()
    gesture_counts[0] = 0  # ignore idle

    if gesture_counts.max() == 0:
        gesture = "idle"
    else:
        gesture = EXAM_LABELS[gesture_counts.argmax()]

    print("\nPredicted gesture for video:", gesture)


if __name__ == "__main__":
    main()
