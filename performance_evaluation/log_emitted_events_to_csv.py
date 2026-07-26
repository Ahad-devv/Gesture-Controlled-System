from __future__ import annotations

"""
M6 / M6.1 performance evaluation.

Exam command (run from repo root):

    python performance_evaluation/log_emitted_events_to_csv.py \\
        --import-csv-file="D:/A.csv" \\
        --export-csv-file="D:/A_events.csv"

For each frame, writes an `events` column with one of:
    Rt, SLt, SRt, pin, idle

Only past and current frames are used (no future frames).
At most one event is emitted per gesture (stability + cooldown).
Other optional gestures (spread, up, down, …) are ignored (written as idle).
"""

import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from mlfw.model import MLPAdapter as MLP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from final_project.src.feature_bundle import apply_feature_bundle, load_norm_bundle
from final_project.src.feature_selection import build_compact_features
from final_project.src.preprocess import preprocess_pipeline
from final_project.src.label_mapping import MODEL_LABELS
from final_project.src.windowing import build_dataset

# Fallback label order for older 4-class models (idle, Rt, SLt, SRt).
# Current mlp_m6 is 5-class and uses MODEL_LABELS (includes pin).
M6_LABELS = ["idle", "Rt", "SLt", "SRt"]
# Gestures that may be written into the events column (scored by calculator).
SCOREABLE_EVENTS = {"Rt", "SLt", "SRt", "pin"}

FPS = 30
WIN_S = 0.8
HOP_S = 0.1
# Tuned on mandatory val videos (see data/m6_eval/best_thresholds.txt)
CONF_THRESH = 0.45
STABLE_COUNT = 3
COOLDOWN_FRAMES = 37  # ~1.23 s at 30 FPS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict gestures from a frame CSV and write an events column."
    )
    parser.add_argument("--import-csv-file", required=True)
    parser.add_argument("--export-csv-file", required=True)
    args = parser.parse_args()

    import_path = Path(args.import_csv_file)
    if not import_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {import_path}")

    # Prefer M6-specific weights if present; else legacy mlp_* fallback.
    models_dir = REPO_ROOT / "final_project" / "models"
    model_path = models_dir / "mlp_m6_gesture.npz"
    norm_path = models_dir / "mlp_m6_norm.npz"
    if not model_path.exists():
        model_path = models_dir / "mlp_gesture.npz"
        norm_path = models_dir / "mlp_norm.npz"
    print(f"Using model: {model_path.name}")
    model = MLP.load(str(model_path))
    bundle = load_norm_bundle(norm_path)
    feat_cols = bundle["feature_cols"]

    src = pd.read_csv(import_path)

    # Build a time index so preprocess/windowing work the same as training
    work = src.copy()
    if "time" in work.columns:
        vals = pd.to_numeric(work["time"], errors="coerce")
        if vals.notna().mean() > 0.8:
            work.index = pd.to_timedelta(vals.ffill().fillna(0.0), unit="ms")
        else:
            work.index = pd.to_timedelta(
                np.arange(len(work), dtype=float) * (1000.0 / FPS), unit="ms"
            )
    else:
        work.index = pd.to_timedelta(
            np.arange(len(work), dtype=float) * (1000.0 / FPS), unit="ms"
        )
    work.index.name = "time"

    if "ground_truth" not in work.columns:
        work["ground_truth"] = "idle"

    events = ["idle"] * len(work)
    recent_labels: deque[str] = deque(maxlen=STABLE_COUNT)
    last_trigger_frame = -COOLDOWN_FRAMES

    for i in range(len(work)):
        # Causal: only current and past frames
        hist = work.iloc[: i + 1].copy()
        if len(hist) < int(FPS * WIN_S):
            continue

        try:
            dfp = preprocess_pipeline(hist, target_fps=FPS, do_trim=False)
            dfp = build_compact_features(dfp)
            X, _, _ = build_dataset(
                [dfp],
                fps=FPS,
                win_s=WIN_S,
                hop_s=HOP_S,
                majority=0.6,
                feature_cols=feat_cols,
                causal=bundle.get("causal", False),
                win_frames=bundle.get("win_frames", 4),
            )
            if len(X) == 0:
                continue

            x = apply_feature_bundle(X[-1:], bundle)
            pred_idx, probs = model.predict(x)
            idx = int(pred_idx[-1])
            # Support 4-class (legacy) and 5-class (mandatory + pin) models
            if probs.shape[1] == len(MODEL_LABELS):
                labels = MODEL_LABELS
            else:
                labels = M6_LABELS
            if idx >= len(labels):
                continue
            pred_label = labels[idx]
            pred_conf = float(probs[-1, idx])
        except Exception:
            continue

        recent_labels.append(pred_label)
        stable = (
            len(recent_labels) == STABLE_COUNT
            and all(v == pred_label for v in recent_labels)
        )
        cooldown_ok = (i - last_trigger_frame) >= COOLDOWN_FRAMES

        # Register scoreable gestures (mandatory + pinch); else idle
        if (
            pred_label in SCOREABLE_EVENTS
            and pred_conf >= CONF_THRESH
            and stable
            and cooldown_ok
        ):
            events[i] = pred_label
            last_trigger_frame = i

    out = src.copy()
    out["events"] = events
    out.to_csv(args.export_csv_file, index=False)
    print(f"Saved events CSV to {args.export_csv_file}")


if __name__ == "__main__":
    main()
