"""
Canonical gesture labels and mappings.

MODEL_LABELS: MLP output classes (idle, Rt, SLt, SRt, pin).
to_exam_label(): normalize ELAN / legacy names.
to_slideshow_command(): map label -> slideshow HTTP command.
"""
from __future__ import annotations

# M2 mandatory labels — used for M6 event scoring only.
MANDATORY_LABELS = ["idle", "Rt", "SLt", "SRt"]

# MLP output classes (mandatory + pinch for live slideshow).
MODEL_LABELS = ["idle", "Rt", "SLt", "SRt", "pin"]

# Backward-compatible alias used by windowing / train / infer.
EXAM_LABELS = MODEL_LABELS

# Map annotation / legacy names to canonical exam labels.
_ALIASES = {
    "idle": "idle",
    "idle_or_other": "idle",
    "other": "idle",
    "none": "idle",
    "rt": "Rt",
    "rotate": "Rt",
    "slt": "SLt",
    "swipe_left": "SLt",
    "left_swipe": "SLt",
    "srt": "SRt",
    "swipe_right": "SRt",
    "right_swipe": "SRt",
    "clockwise": "Rt",
    "rotate_clockwise": "Rt",
    "clk": "Rt",
    "pinch": "pin",
    "pin": "pin",
    "spread": "idle",
    "sp": "idle",
    "up": "idle",
    "sup": "idle",
    "down": "idle",
    "sdown": "idle",
    "point": "idle",
    "flip_the_table": "idle",
    "flip": "idle",
    "flt": "idle",
}

# Slideshow commands consumed by slideshow/static/js/client.js
_SLIDESHOW_COMMANDS = {
    "Rt": "rotate",
    "SLt": "swipe_left",
    "SRt": "swipe_right",
    "pin": "zoom_out",
}


def to_exam_label(label: str) -> str:
    key = str(label).strip().lower().replace(" ", "_")
    return _ALIASES.get(key, "idle")


def to_slideshow_command(exam_label: str) -> str:
    """Map exam labels to slideshow commands consumed by client.js."""
    return _SLIDESHOW_COMMANDS.get(exam_label, "idle")


def is_gesture_label(label: str) -> bool:
    """True for any non-idle gesture label."""
    return label in MODEL_LABELS and label != "idle"
