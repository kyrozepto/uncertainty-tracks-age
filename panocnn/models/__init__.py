"""Backbone, heads, and the typed model output contract."""

from .model import AgeModel, ModelOutput, build_backbone, build_model

__all__ = ["AgeModel", "ModelOutput", "build_backbone", "build_model"]
