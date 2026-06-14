from __future__ import annotations


EXAM_LABELS = ["idle", "Rt", "SLt", "SRt"]

# Map legacy/internal labels to exam labels.
_ALIASES = {
    "idle": "idle",
    "idle_or_other": "idle",
    "other": "idle",
    "none": "idle",
    "rt": "Rt",
    "rotate": "Rt",
    "rotate_clockwise": "Rt",
    "slt": "SLt",
    "swipe_left": "SLt",
    "left_swipe": "SLt",
    "srt": "SRt",
    "swipe_right": "SRt",
    "right_swipe": "SRt",
}


def to_exam_label(label: str) -> str:
    key = str(label).strip().lower().replace(" ", "_")
    return _ALIASES.get(key, "idle")


def to_slideshow_command(exam_label: str) -> str:
    """Map exam labels to slideshow commands consumed by client.js."""
    if exam_label == "Rt":
        return "rotate"
    if exam_label == "SLt":
        return "swipe_left"
    if exam_label == "SRt":
        return "swipe_right"
    return "idle"
