# models/detector_factory.py
from __future__ import annotations

from typing import Any

ARCHITECTURES = ("faster_rcnn", "fcos", "retinanet", "deformable_detr", "yolo26")


def build_detector(
    kind: str, num_classes: int, **kwargs
) -> tuple[object, dict[str, Any]]:
    """Build a detector and its optimizer defaults.

    Args:
        kind: MuSViT size (``musvit_small`` or ``musvit_base``).
        num_classes: Number of classes including background.
        **kwargs: ``architecture`` selects faster_rcnn (the backward-compatible
            default), fcos, retinanet, deformable_detr, or yolo26. Other arguments
            select checkpoint paths, FPN width, input size, and DETR query count.
    """
    kind = kind.lower()
    if kind not in ("musvit_small", "musvit_base"):
        raise ValueError(f"Unknown detector kind: {kind}")

    architecture = kwargs.get("architecture", "faster_rcnn").lower()
    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture: {architecture!r}; expected one of {ARCHITECTURES}"
        )

    fixed_size = kwargs.get("fixed_size", 1024)
    vit_model_path = kwargs.get(
        "vit_small_model_path" if kind == "musvit_small" else "vit_base_model_path"
    )
    model_kwargs = {
        "vit_model_path": vit_model_path,
        "hf_token": kwargs.get("hf_token"),
        "num_classes": num_classes,
        "out_channels": kwargs.get("out_channels", 256),
        "fixed_size": fixed_size,
    }

    if architecture == "faster_rcnn":
        from .musvit_frcnn import build_model_musvit_frcnn

        model = build_model_musvit_frcnn(**model_kwargs)
    elif architecture in ("fcos", "retinanet"):
        from .musvit_dense import build_model_musvit_dense

        model = build_model_musvit_dense(architecture=architecture, **model_kwargs)
    elif architecture == "yolo26":
        from .musvit_yolo import build_model_musvit_yolo26

        model = build_model_musvit_yolo26(
            **model_kwargs,
            epochs=kwargs.get("epochs", 50),
        )
    else:
        from .musvit_detr import build_model_musvit_detr

        model = build_model_musvit_detr(
            **model_kwargs,
            num_queries=kwargs.get("detr_num_queries", 2000),
        )

    defaults = {
        "opt_kind": "adamw",
        "wd": kwargs.get("wd_default", 1e-2),
        "lr_backbone": kwargs.get("lr_backbone_default", 5e-5),
        "lr_head": kwargs.get("lr_head_default", 2.5e-4),
        "backbone_prefix": "backbone.core.vit",
        "fixed_size": fixed_size,
    }
    return model, defaults
