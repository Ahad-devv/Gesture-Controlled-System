"""
Load training videos and ELAN annotations.

Finds mp4 + *_annotation.txt pairs under data/, splits train vs validation
(DEFAULT_VAL_STEMS), runs MediaPipe extraction, and attaches per-frame labels.
Used by train.py and scripts/tune_m6_postprocess.py.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from final_project.src.label_mapping import to_exam_label
from final_project.process_videos.helpers.video_to_dataframe import video_to_dataframe


def load_elan_txt(annotation_path: str) -> pd.DataFrame:
    """
    Auto-detect start/end (seconds) and label columns from an ELAN export.
    Returns columns: start, end, label (normalized to exam labels).
    """
    raw = pd.read_csv(annotation_path, sep="\t", header=None, dtype=str)

    def looks_like_seconds(col: pd.Series) -> bool:
        x = pd.to_numeric(col, errors="coerce")
        return x.notna().mean() > 0.8 and (x.dropna() >= 0).all()

    numeric_cols = [i for i in raw.columns if looks_like_seconds(raw[i])]
    if len(numeric_cols) < 2:
        raise ValueError(f"Cannot find start/end second columns in {annotation_path}")

    start_col, end_col = numeric_cols[0], numeric_cols[1]

    label_col = None
    for i in reversed(raw.columns):
        if i in (start_col, end_col):
            continue
        if raw[i].fillna("").str.strip().ne("").any():
            label_col = i
            break

    if label_col is None:
        raise ValueError(f"Cannot find label column in {annotation_path}")

    ann = pd.DataFrame({
        "start": pd.to_numeric(raw[start_col], errors="coerce"),
        "end": pd.to_numeric(raw[end_col], errors="coerce"),
        "label": raw[label_col],
    }).dropna(subset=["start", "end"])

    ann["start"] = pd.to_timedelta(ann["start"], unit="s")
    ann["end"] = pd.to_timedelta(ann["end"], unit="s")
    ann["label"] = ann["label"].astype(str).map(to_exam_label)
    return ann


def create_and_annotate_dataframe_from_video(
    video_path: str,
    annotation_path: str,
    flip_image: bool = True,
):
    """MediaPipe landmarks per frame + ground_truth from ELAN intervals."""
    frames = video_to_dataframe(video_path, flip_image=flip_image)
    frames.index = pd.to_timedelta(frames.index, unit="ms")
    frames.index.name = "time"

    annotations = load_elan_txt(annotation_path)

    frames["ground_truth"] = "idle"
    for _, ann in annotations.iterrows():
        mask = (frames.index >= ann["start"]) & (frames.index <= ann["end"])
        frames.loc[mask, "ground_truth"] = ann["label"]

    frames["ground_truth"] = frames["ground_truth"].astype(str).map(to_exam_label)
    return frames


def infer_video_label(frames: pd.DataFrame) -> str:
    """Dominant non-idle label; otherwise 'unknown'."""
    if "ground_truth" not in frames.columns or len(frames) == 0:
        return "unknown"
    gt = frames["ground_truth"].astype(str).map(to_exam_label)
    non_idle = gt[gt != "idle"]
    if len(non_idle) == 0:
        return "unknown"
    return non_idle.mode().iloc[0]


def load_frames_csv(csv_path: str) -> pd.DataFrame:
    """Load frames CSV (index in milliseconds) and normalize ground_truth labels."""
    df = pd.read_csv(csv_path, index_col=0)
    df.index = pd.to_timedelta(df.index.astype(float), unit="ms")
    df.index.name = "time"
    if "ground_truth" in df.columns:
        df["ground_truth"] = df["ground_truth"].astype(str).map(to_exam_label)
    return df


@dataclass
class VideoSpec:
    video_path: str
    annotation_path: str
    flip_image: bool
    person_id: str


# Validation hold-out stems (fixed split across persons).
MANDATORY_VAL_STEMS = frozenset({
    "shahzaib_rotate_2",       # Rt
    "ahad_swipe_left_2",       # SLt
    "shahzaib_swipe_right_2",  # SRt
    "anu_swipe_right_3",       # SRt
})

PINCH_VAL_STEMS = frozenset({
    "shahzaib_pinch",  # pin
})

DEFAULT_VAL_STEMS = MANDATORY_VAL_STEMS | PINCH_VAL_STEMS

# Some rotate recordings were captured without horizontal flip.
NO_FLIP_STEMS = frozenset({
    "ahad_rotate",
    "shahzaib_rotate",
    "anu_rotate",
})


def annotation_to_video_path(annotation_path: Path) -> Path:
    stem = annotation_path.name
    if stem.endswith("_annotation.txt"):
        video_name = stem[: -len("_annotation.txt")] + ".mp4"
    elif "_annotation" in stem:
        video_name = stem.replace("_annotation", "")
        if not video_name.endswith(".mp4"):
            video_name = video_name.replace(".txt", "") + ".mp4"
    else:
        video_name = stem.replace(".txt", ".mp4")
    return annotation_path.with_name(video_name)


def discover_video_specs(
    data_root: str | os.PathLike,
    person_folders: list[str] | None = None,
    val_stems: frozenset[str] | None = None,
    split: str = "all",
    flip_all: bool | None = True,
) -> list[VideoSpec]:
    """
    Discover (video, annotation) pairs from ELAN txt files under data_root.

    split: 'all' | 'train' | 'val'
    """
    data_root = Path(data_root)
    if person_folders is None:
        person_folders = ["ahad_data", "shahzaib_data", "anujaya_data"]
    if val_stems is None:
        val_stems = DEFAULT_VAL_STEMS

    specs: list[VideoSpec] = []
    for folder in person_folders:
        person_dir = data_root / folder
        if not person_dir.is_dir():
            continue
        person_id = folder.replace("_data", "")
        for ann_path in sorted(person_dir.glob("*_annotation*.txt")):
            if ".ipynb_checkpoints" in str(ann_path):
                continue
            stem = ann_path.stem
            if stem.endswith("_annotation"):
                video_stem = stem[: -len("_annotation")]
            else:
                video_stem = stem.replace("_annotation", "")

            if split == "train" and video_stem in val_stems:
                continue
            if split == "val" and video_stem not in val_stems:
                continue

            video_path = annotation_to_video_path(ann_path)
            if not video_path.exists():
                print(f"[warn] missing video for {ann_path.name} -> expected {video_path.name}")
                continue

            if flip_all is None:
                flip_image = video_stem not in NO_FLIP_STEMS
            else:
                flip_image = bool(flip_all)

            specs.append(
                VideoSpec(
                    str(video_path),
                    str(ann_path),
                    flip_image,
                    person_id,
                )
            )
    return specs


def load_dataset_from_videos(video_specs: list[VideoSpec]) -> list[pd.DataFrame]:
    """Build annotated frame dataframes from video specs."""
    out = []
    for spec in video_specs:
        df = create_and_annotate_dataframe_from_video(
            spec.video_path,
            spec.annotation_path,
            flip_image=spec.flip_image,
        )
        df["person_id"] = spec.person_id
        df["video_label"] = infer_video_label(df)
        out.append(df)
    return out


def load_dataset_from_csv_folder(
    csv_folder: str,
    pattern: str = "*_frames_with_ground_truth.csv",
) -> list[pd.DataFrame]:
    """Load all annotated frames CSVs from a folder."""
    paths = sorted(glob.glob(os.path.join(csv_folder, pattern)))
    if not paths:
        raise FileNotFoundError(f"No CSVs found in {csv_folder} with pattern {pattern}")

    out = []
    for p in paths:
        df = load_frames_csv(p)
        df["video_label"] = infer_video_label(df)
        base = os.path.basename(p)
        df["person_id"] = base.split("_")[0] if "_" in base else "unknown"
        out.append(df)
    return out
