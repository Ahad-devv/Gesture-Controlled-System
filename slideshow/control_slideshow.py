from __future__ import annotations

"""
Exam entry point for live slideshow control.

Run with:
    python slideshow/control_slideshow.py
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from final_project.src.live_infer import main as run_live_control


if __name__ == "__main__":
    run_live_control()
