"""
Live webcam inference for M3 slideshow control.

MediaPipe -> preprocess -> MLP -> debounce -> POST /event to slideshow server.
Run via: python slideshow/control_slideshow.py
"""
from __future__ import annotations

import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mlfw.model import MLPAdapter as MLP

from final_project.process_videos.helpers.data_to_csv import CSVDataWriter
from final_project.src.feature_bundle import apply_feature_bundle, load_norm_bundle
from final_project.src.feature_selection import build_compact_features
from final_project.src.label_mapping import MODEL_LABELS, to_slideshow_command, is_gesture_label
from final_project.src.preprocess import preprocess_pipeline
from final_project.src.windowing import build_dataset

mp_pose = mp.solutions.pose

SLIDESHOW_EVENT_URL = "http://127.0.0.1:8800/event"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

FPS = 30
WIN_S = 0.8
HOP_S = 0.1

CONF_THRESH = 0.65
CONF_THRESH_RT = 0.50
CONF_THRESH_PIN = 0.55
STABLE_COUNT = 3
COOLDOWN_S = 1.0

SHOW_VIDEO = True
DRAW_LANDMARKS = True
FLIP_IMAGE = True
BUFFER_SECONDS = 1.5

# Short names on the webcam overlay (one word only)
DISPLAY_NAMES = {
    "idle": "Idle",
    "Rt": "Rotate",
    "SLt": "Left",
    "SRt": "Right",
    "pin": "Pinch",
}
DISPLAY_HOLD_S = 1.2  # keep gesture name on screen after slideshow action


def draw_gesture_overlay(image: np.ndarray, label: str) -> None:
    """Show which gesture was used — one simple label."""
    h, w = image.shape[:2]
    text = DISPLAY_NAMES.get(label, "Idle")
    color = (0, 255, 0) if label != "idle" else (200, 200, 200)

    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image)
    cv2.putText(
        image,
        text,
        (12, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2,
        cv2.LINE_AA,
    )


def send_slideshow_command(cmd: str) -> None:
    payload = json.dumps({"command": cmd}).encode("utf-8")
    req = urllib.request.Request(
        SLIDESHOW_EVENT_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            _ = resp.read()
        print(f"[slideshow] sent: {cmd}")
    except urllib.error.URLError as e:
        print(f"[slideshow] send failed: {e}")


def load_model(models_dir: pathlib.Path):
    for prefix in ("mlp_m6", "mlp"):
        model_path = models_dir / f"{prefix}_gesture.npz"
        norm_path = models_dir / f"{prefix}_norm.npz"
        if model_path.exists() and norm_path.exists():
            return MLP.load(str(model_path)), load_norm_bundle(norm_path), prefix
    return None, None, None


def predict_window(dfp: pd.DataFrame, model, bundle):
    """Predict one window. Skips features the current dataframe does not have."""
    feat_cols = [c for c in bundle["feature_cols"] if c in dfp.columns]
    if len(feat_cols) < 10:
        return "idle", 0.0

    if len(feat_cols) != len(bundle["feature_cols"]):
        missing = set(bundle["feature_cols"]) - set(feat_cols)
        raise RuntimeError(
            f"Model feature mismatch (missing {sorted(missing)[:5]}...). Retrain mlp_m6."
        )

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
        return "idle", 0.0

    x = apply_feature_bundle(X[-1:], bundle)
    pred_idx, probs = model.predict(x)
    idx = int(pred_idx[-1])
    if idx >= len(MODEL_LABELS):
        return "idle", 0.0
    return MODEL_LABELS[idx], float(probs[-1, idx])


def conf_needed(label: str) -> float:
    if label == "Rt":
        return CONF_THRESH_RT
    if label == "pin":
        return CONF_THRESH_PIN
    return CONF_THRESH


def main():
    base = pathlib.Path(__file__).resolve().parents[1]
    yaml_path = base / "process_videos" / "keypoint_mapping.yml"
    models_dir = base / "models"

    model, bundle, prefix = load_model(models_dir)
    if model is None:
        raise FileNotFoundError("No model found (expected mlp_m6_* or mlp_* in final_project/models/)")

    print(f"Using model: {prefix}  (gestures: Rt, SLt, SRt, pin, idle)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    writer = CSVDataWriter(path=str(yaml_path))
    recent_labels = deque(maxlen=STABLE_COUNT)
    last_predict_time = 0.0
    last_trigger_time = 0.0
    shown_label = "idle"
    shown_until = 0.0

    print("Live gesture recognition started.")
    print("Rt tip: right arm, large clockwise circle. pin: thumb+index together. Press ESC to quit.\n")

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ok, image = cap.read()
            if not ok:
                break

            if FLIP_IMAGE:
                image = cv2.flip(image, 1)

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)

            if results.pose_landmarks is not None:
                writer.read_data(results.pose_landmarks, cap.get(cv2.CAP_PROP_POS_MSEC))

            now = time.time()
            if now >= shown_until:
                shown_label = "idle"

            if (
                now - last_predict_time >= HOP_S
                and len(writer.frame_list) >= int(FPS * WIN_S)
            ):
                last_predict_time = now
                try:
                    df = writer.get_frames()
                    df.index = pd.to_timedelta(df.index, unit="ms")
                    df.index.name = "time"
                    df["ground_truth"] = "idle"
                    tmax = df.index.max()
                    df = df[df.index >= tmax - pd.to_timedelta(BUFFER_SECONDS, unit="s")]

                    dfp = preprocess_pipeline(df, target_fps=FPS, do_trim=False)
                    dfp = build_compact_features(dfp)

                    pred_label, pred_conf = predict_window(dfp, model, bundle)
                    print(f"pred={pred_label:>12s}  conf={pred_conf:.3f}")

                    recent_labels.append(pred_label)
                    stable = (
                        len(recent_labels) == STABLE_COUNT
                        and all(lbl == pred_label for lbl in recent_labels)
                    )

                    if (
                        is_gesture_label(pred_label)
                        and pred_conf >= conf_needed(pred_label)
                        and stable
                        and (now - last_trigger_time) >= COOLDOWN_S
                    ):
                        print(f"\nTRIGGER >>> {pred_label}\n")
                        send_slideshow_command(to_slideshow_command(pred_label))
                        last_trigger_time = now
                        shown_label = pred_label
                        shown_until = now + DISPLAY_HOLD_S

                except Exception as e:
                    print("prediction error:", e)

            if SHOW_VIDEO:
                display_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if DRAW_LANDMARKS and results.pose_landmarks is not None:
                    mp.solutions.drawing_utils.draw_landmarks(
                        display_img,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style(),
                    )
                draw_gesture_overlay(display_img, shown_label)
                cv2.imshow("Live Gesture Recognition", display_img)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
