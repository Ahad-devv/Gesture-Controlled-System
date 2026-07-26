"""Recompute data/debug_frames/*_frames.csv after changing feature_selection.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from final_project.src.feature_selection import build_compact_features

DEBUG = Path(__file__).resolve().parents[1] / "data" / "debug_frames"
FPS = 30


def main() -> None:
    paths = sorted(DEBUG.glob("*_frames.csv"))
    print(f"Refreshing {len(paths)} feature CSVs in {DEBUG}")
    for p in paths:
        df = pd.read_csv(p)
        meta = {c: df[c] for c in ("ground_truth", "person_id", "video_label") if c in df.columns}
        df.index = pd.to_timedelta(np.arange(len(df)) * (1000.0 / FPS), unit="ms")
        df.index.name = "time"
        # Recompute compact features from the stored joint columns
        out = build_compact_features(df)
        for c, s in meta.items():
            out[c] = s.values
        out = out.reset_index(drop=True)
        out.to_csv(p, index=False)
        print(f"  {p.name}: {out.shape[1]} cols")
    print("Done.")


if __name__ == "__main__":
    main()
