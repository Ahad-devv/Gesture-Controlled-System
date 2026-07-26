from __future__ import annotations

"""
Export exam-style landmark CSVs for mandatory validation videos,
then tune M6 postprocess thresholds against the official calculator.

Usage (from repo root):
    python scripts/tune_m6_postprocess.py
"""

import itertools
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from mlfw.model import MLPAdapter as MLP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from final_project.src.data_loader import (
    DEFAULT_VAL_STEMS,
    create_and_annotate_dataframe_from_video,
    discover_video_specs,
)
from final_project.src.feature_bundle import apply_feature_bundle, load_norm_bundle
from final_project.src.feature_selection import build_compact_features
from final_project.src.preprocess import preprocess_pipeline
from final_project.src.label_mapping import MODEL_LABELS
from final_project.src.windowing import build_dataset
from performance_evaluation.calculator import calculate_scores

FPS = 30
WIN_S = 0.8
HOP_S = 0.1
M6_LABELS = ["idle", "Rt", "SLt", "SRt"]
SCOREABLE_EVENTS = {"Rt", "SLt", "SRt", "pin"}
SCOREABLE_GT = {"idle", "Rt", "SLt", "SRt", "pin"}

EXPORT_DIR = REPO_ROOT / "data" / "m6_eval"
PRED_CACHE = EXPORT_DIR / "prediction_cache"
RESULTS_CSV = EXPORT_DIR / "threshold_sweep.csv"


def export_raw_csv(spec, out_path: Path) -> Path:
    """Landmark CSV with time(ms) + ground_truth — same style as exam A.csv."""
    df = create_and_annotate_dataframe_from_video(
        spec.video_path, spec.annotation_path, flip_image=spec.flip_image
    )
    out = df.copy()
    out.insert(0, "time", (out.index.total_seconds() * 1000.0).astype(float))
    out = out.reset_index(drop=True)
    # Keep mandatory + pinch; map other optionals to idle
    out["ground_truth"] = out["ground_truth"].where(
        out["ground_truth"].isin(SCOREABLE_GT), "idle"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out_path


def load_model():
    models = REPO_ROOT / "final_project" / "models"
    model_path = models / "mlp_m6_gesture.npz"
    norm_path = models / "mlp_m6_norm.npz"
    if not model_path.exists():
        model_path = models / "mlp_gesture.npz"
        norm_path = models / "mlp_norm.npz"
    model = MLP.load(str(model_path))
    bundle = load_norm_bundle(norm_path)
    return model, bundle


def prepare_work(src: pd.DataFrame) -> pd.DataFrame:
    work = src.copy()
    if "time" in work.columns:
        vals = pd.to_numeric(work["time"], errors="coerce")
        work.index = pd.to_timedelta(vals.ffill().fillna(0.0), unit="ms")
    else:
        work.index = pd.to_timedelta(
            np.arange(len(work), dtype=float) * (1000.0 / FPS), unit="ms"
        )
    work.index.name = "time"
    if "ground_truth" not in work.columns:
        work["ground_truth"] = "idle"
    return work


def collect_frame_predictions(csv_path: Path, model, bundle) -> pd.DataFrame:
    """Run causal model once; return per-frame pred_label + pred_conf."""
    src = pd.read_csv(csv_path)
    work = prepare_work(src)
    feat_cols = bundle["feature_cols"]

    rows = []
    for i in range(len(work)):
        hist = work.iloc[: i + 1].copy()
        pred_label, pred_conf = "idle", 0.0
        if len(hist) >= int(FPS * WIN_S):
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
                if len(X) > 0:
                    x = apply_feature_bundle(X[-1:], bundle)
                    pred_idx, probs = model.predict(x)
                    idx = int(pred_idx[-1])
                    labels = MODEL_LABELS if probs.shape[1] == len(MODEL_LABELS) else M6_LABELS
                    if idx < len(labels):
                        pred_label = labels[idx]
                        pred_conf = float(probs[-1, idx])
            except Exception:
                pass
        rows.append(
            {
                "frame": i,
                "ground_truth": str(work["ground_truth"].iloc[i]),
                "pred_label": pred_label,
                "pred_conf": pred_conf,
            }
        )
        if (i + 1) % 100 == 0:
            print(f"  {csv_path.name}: frame {i + 1}/{len(work)}")

    return pd.DataFrame(rows)


def apply_postprocess(
    preds: pd.DataFrame,
    conf_thresh: float,
    stable_count: int,
    cooldown_frames: int,
) -> list[str]:
    events = ["idle"] * len(preds)
    recent: deque[str] = deque(maxlen=stable_count)
    last_trigger = -cooldown_frames

    for i, row in preds.iterrows():
        pred_label = row["pred_label"]
        pred_conf = float(row["pred_conf"])
        recent.append(pred_label)
        stable = len(recent) == stable_count and all(v == pred_label for v in recent)
        cooldown_ok = (i - last_trigger) >= cooldown_frames

        if (
            pred_label in SCOREABLE_EVENTS
            and pred_conf >= conf_thresh
            and stable
            and cooldown_ok
        ):
            events[i] = pred_label
            last_trigger = i
    return events


def score_events(events: list[str], ground_truth: pd.Series) -> dict:
    events_df = pd.DataFrame({"events": events})
    gt_df = pd.DataFrame({"ground_truth": ground_truth.values})
    # silence prints by capturing return — extend calculator temporarily
    marks, total, score = calculate_scores(
        events_df, gt_df, return_values=True, quiet=True
    )
    return {"marks": marks, "total": total, "score": score}


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_CACHE.mkdir(parents=True, exist_ok=True)

    data_root = REPO_ROOT / "data"
    specs = [
        s for s in discover_video_specs(data_root, split="val")
        if Path(s.video_path).stem in DEFAULT_VAL_STEMS
    ]
    print("Val videos (mandatory + pinch):", [Path(s.video_path).stem for s in specs])

    csv_paths = []
    for spec in specs:
        stem = Path(spec.video_path).stem
        out_csv = EXPORT_DIR / f"{stem}.csv"
        if out_csv.exists():
            print(f"[cache] {out_csv.name}")
        else:
            print(f"[export] {stem} ...")
            export_raw_csv(spec, out_csv)
        csv_paths.append(out_csv)

    model, bundle = load_model()
    print(f"Model: {bundle.keys()}")

    pred_tables = {}
    for csv_path in csv_paths:
        cache = PRED_CACHE / f"{csv_path.stem}_preds.csv"
        if cache.exists():
            print(f"[cache] predictions {cache.name}")
            pred_tables[csv_path.stem] = pd.read_csv(cache)
        else:
            print(f"[predict] {csv_path.name} (slow, causal) ...")
            preds = collect_frame_predictions(csv_path, model, bundle)
            preds.to_csv(cache, index=False)
            pred_tables[csv_path.stem] = preds

    confs = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    stables = [2, 3, 4]
    cooldowns = [int(0.5 * FPS), int(0.75 * FPS), int(1.0 * FPS), int(1.25 * FPS)]

    rows = []
    best = None
    for conf, stable, cool in itertools.product(confs, stables, cooldowns):
        total_marks = 0.0
        total_gestures = 0
        scores = []
        for stem, preds in pred_tables.items():
            events = apply_postprocess(preds, conf, stable, cool)
            result = score_events(events, preds["ground_truth"])
            total_marks += result["marks"]
            total_gestures += result["total"]
            scores.append(result["score"])
        avg_score = float(np.mean(scores)) if scores else 0.0
        ratio = (total_marks / total_gestures) if total_gestures else 0.0
        row = {
            "conf": conf,
            "stable": stable,
            "cooldown_frames": cool,
            "total_marks": round(total_marks, 3),
            "total_gestures": total_gestures,
            "marks_ratio": round(ratio, 4),
            "avg_video_score": round(avg_score, 3),
        }
        rows.append(row)
        key = (avg_score, ratio, total_marks)
        if best is None or key > best[0]:
            best = (key, row)

    df = pd.DataFrame(rows).sort_values(
        ["avg_video_score", "marks_ratio"], ascending=False
    )
    df.to_csv(RESULTS_CSV, index=False)
    print("\n===== TOP 10 SETTINGS =====")
    print(df.head(10).to_string(index=False))
    print("\nBEST:", best[1])
    print(f"\nWrote {RESULTS_CSV}")

    # write recommended constants file for easy copy
    rec = EXPORT_DIR / "best_thresholds.txt"
    b = best[1]
    rec.write_text(
        f"CONF_THRESH = {b['conf']}\n"
        f"STABLE_COUNT = {b['stable']}\n"
        f"COOLDOWN_FRAMES = {b['cooldown_frames']}  # ~{b['cooldown_frames']/FPS:.2f}s at {FPS} FPS\n"
        f"avg_video_score = {b['avg_video_score']}\n"
        f"marks = {b['total_marks']}/{b['total_gestures']}\n",
        encoding="utf-8",
    )
    print(f"Wrote {rec}")


if __name__ == "__main__":
    main()
