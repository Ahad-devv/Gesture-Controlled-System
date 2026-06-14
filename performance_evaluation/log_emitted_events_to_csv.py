from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from final_project.src.feature_selection import build_compact_features
from final_project.src.model_mlp import MLP
from final_project.src.preprocess import preprocess_pipeline
from final_project.src.windowing import LABELS, build_dataset


FPS = 30
WIN_S = 0.8
HOP_S = 0.1
CONF_THRESH = 0.65
STABLE_COUNT = 3
COOLDOWN_FRAMES = int(1.0 * FPS)


def _coerce_time_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.index, pd.TimedeltaIndex):
        out.index.name = "time"
        return out

    if "time" in out.columns:
        vals = pd.to_numeric(out["time"], errors="coerce")
        if vals.notna().mean() > 0.8:
            out.index = pd.to_timedelta(vals.ffill().fillna(0.0), unit="ms")
            out.index.name = "time"
            return out

    ms = np.arange(len(out), dtype=float) * (1000.0 / FPS)
    out.index = pd.to_timedelta(ms, unit="ms")
    out.index.name = "time"
    return out


def load_model_and_norm(base: Path):
    model_path = base / "final_project" / "models" / "mlp_gesture.npz"
    norm_path = base / "final_project" / "models" / "mlp_norm.npz"

    model = MLP.load(str(model_path))
    norm = np.load(norm_path, allow_pickle=True)
    return model, norm["mean"], norm["std"], list(norm["feature_cols"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-csv-file", required=True)
    parser.add_argument("--export-csv-file", required=True)
    args = parser.parse_args()

    import_path = Path(args.import_csv_file)
    if not import_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {import_path}")

    model, mean, std, feat_cols = load_model_and_norm(REPO_ROOT)

    src = pd.read_csv(import_path)
    work = _coerce_time_index(src)
    if "ground_truth" not in work.columns:
        work["ground_truth"] = "idle"

    events = ["idle"] * len(work)
    recent_labels: deque[str] = deque(maxlen=STABLE_COUNT)
    last_trigger_frame = -COOLDOWN_FRAMES

    for i in range(len(work)):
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
            )
            if len(X) == 0:
                continue

            x = (X[-1:] - mean) / std
            pred_idx, probs = model.predict(x)
            idx = int(pred_idx[-1])
            pred_label = LABELS[idx]
            pred_conf = float(probs[-1, idx])
        except Exception:
            continue

        recent_labels.append(pred_label)
        stable = len(recent_labels) == STABLE_COUNT and all(v == pred_label for v in recent_labels)
        cooldown_ok = (i - last_trigger_frame) >= COOLDOWN_FRAMES

        if pred_label != "idle" and pred_conf >= CONF_THRESH and stable and cooldown_ok:
            events[i] = pred_label
            last_trigger_frame = i

    out = src.copy()
    out["events"] = events
    out.to_csv(args.export_csv_file, index=False)
    print(f"Saved events CSV to {args.export_csv_file}")


if __name__ == "__main__":
    main()
