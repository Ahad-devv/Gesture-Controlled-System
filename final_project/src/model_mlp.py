# final_project/src/model_mlp.py
"""Thin adapter: re-export mlfw MLPAdapter as MLP for backward compatibility."""
from __future__ import annotations

from mlfw.model import MLPAdapter as MLP

__all__ = ["MLP"]
