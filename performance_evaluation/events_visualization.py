"""
Optional timeline plot: predicted events vs ground truth (M6 debugging).
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from final_project.src.label_mapping import EXAM_LABELS

LEGACY_CATEGORIES = ["idle", "rotate", "swipe_left", "swipe_right"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predicted_events_csv",
        help="CSV file containing a column 'events' with predicted events",
        required=True,
    )
    parser.add_argument(
        "--ground_truth_csv",
        help="CSV file containing a column 'ground_truth'",
        required=True,
    )
    parser.add_argument(
        "--output",
        default="events_visualization.png",
        help="Output image path",
    )
    args = parser.parse_known_args()[0]

    events = pd.read_csv(args.predicted_events_csv)
    ground_truth = pd.read_csv(args.ground_truth_csv)

    labels = (
        set(events["events"].dropna().astype(str))
        | set(ground_truth["ground_truth"].dropna().astype(str))
    )
    if labels & set(EXAM_LABELS):
        categories = EXAM_LABELS
    else:
        categories = LEGACY_CATEGORIES

    prediction_oh = np.eye(len(categories))[
        pd.Categorical(events.events, categories=categories).codes
    ]
    ground_truth_oh = np.eye(len(categories))[
        pd.Categorical(ground_truth.ground_truth, categories=categories).codes
    ]

    px = 1 / plt.rcParams["figure.dpi"]
    fig, ax = plt.subplots(figsize=(10, (prediction_oh.shape[0] + 30) * px))

    ground_truth_oh[prediction_oh > 0] = 2

    ax.imshow(ground_truth_oh[:, 1:], aspect="auto", interpolation="none")
    ax.set_title("events")
    ax.set_yticks(range(0, len(prediction_oh), 100))
    ax.set_xticks(range(len(categories) - 1))
    ax.set_xticklabels(categories[1:])
    ax.xaxis.tick_top()

    fig.tight_layout()
    fig.savefig(args.output)
    plt.show()


if __name__ == "__main__":
    main()
