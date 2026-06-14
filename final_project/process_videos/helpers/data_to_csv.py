from __future__ import annotations

import pathlib
from typing import Iterable

import numpy as np
import pandas as pd
import yaml


DEFAULT_LANDMARKS = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]


class CSVDataWriter:
    def __init__(self, path: str | None = None) -> None:
        self.landmarks = self._load_landmark_names(path)
        self.column_names = []
        for name in self.landmarks:
            self.column_names.extend(
                [f"{name}_x", f"{name}_y", f"{name}_z", f"{name}_confidence"]
            )
        self.frame_list: list[list[float]] = []
        self.timestamps: list[float] = []

    @staticmethod
    def _load_landmark_names(path: str | None) -> list[str]:
        if path is None:
            return DEFAULT_LANDMARKS

        yaml_path = pathlib.Path(path)
        if not yaml_path.is_absolute():
            repo_root = pathlib.Path(__file__).resolve().parents[3]
            candidate = repo_root / path
            if candidate.exists():
                yaml_path = candidate
            elif yaml_path.exists():
                pass
            else:
                return DEFAULT_LANDMARKS
        elif not yaml_path.exists():
            return DEFAULT_LANDMARKS

        with yaml_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

        if "landmarks" in data:
            names = data["landmarks"]
        else:
            names = (data.get("face") or []) + (data.get("body") or [])

        if not isinstance(names, Iterable):
            return DEFAULT_LANDMARKS
        names = [str(v) for v in names]
        return names if names else DEFAULT_LANDMARKS

    def read_data(self, data, timestamp: float) -> None:
        row: list[float] = []
        if data is None or data.landmark is None:
            for _ in self.landmarks:
                row.extend([np.nan, np.nan, np.nan, 0.0])
        else:
            lm = data.landmark
            for idx, _name in enumerate(self.landmarks):
                if idx >= len(lm):
                    row.extend([np.nan, np.nan, np.nan, 0.0])
                    continue
                p = lm[idx]
                row.extend([float(p.x), float(p.y), float(p.z), float(p.visibility)])

        self.frame_list.append(row)
        self.timestamps.append(float(timestamp))

    def get_frames(self) -> pd.DataFrame:
        df = pd.DataFrame(self.frame_list, columns=self.column_names, index=self.timestamps)
        df.index.name = "time_ms"
        return df

    def to_csv(self, csv_path: str) -> None:
        self.get_frames().to_csv(csv_path)
