"""Dense FCOS and RetinaNet detectors on the shared MuSViT backbone."""

from __future__ import annotations

import torch
from torchvision.models.detection import FCOS, RetinaNet
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.fcos import FCOSHead
from torchvision.models.detection.retinanet import RetinaNetHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform

from .musvit_backbone import SharedMuSViTBackbone
from .musvit_frcnn import MuSViTBackboneFPN

# Each FPN level can contribute up to topk_candidates before NMS. A 1024px
# MuSViT page has 5376 FPN locations, so do not truncate these to hundreds.
DENSE_DETECTIONS_PER_IMG = 3000
DENSE_TOPK_CANDIDATES = 3000


class _ForegroundLabelMixin:
    """Convert between this project's background=0 and dense 0-based labels."""

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]] | None = None,
    ):
        if targets is not None:
            targets = [{**target, "labels": target["labels"] - 1} for target in targets]
        outputs = super().forward(images, targets)
        if not self.training:
            for detection in outputs:
                detection["labels"] += 1
        return outputs


class MuSViTFCOS(_ForegroundLabelMixin, FCOS):
    pass


class MuSViTRetinaNet(_ForegroundLabelMixin, RetinaNet):
    pass


def _dense_anchor_generator(patch_size: int) -> AnchorGenerator:
    """Use one center-anchored box per location, as expected by FCOS."""
    return AnchorGenerator(
        sizes=((patch_size,), (2 * patch_size,), (4 * patch_size,)),
        aspect_ratios=((1.0,),) * 3,
    )


def _music_retina_anchors(patch_size: int) -> AnchorGenerator:
    """Cover thin symbols as well as square and wide notation objects."""
    aspects = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
    return AnchorGenerator(
        sizes=tuple(
            tuple(patch_size * factor * scale for scale in (1.0, 2.0, 4.0))
            for factor in (1, 2, 4)
        ),
        aspect_ratios=(aspects,) * 3,
    )


def build_model_musvit_dense(
    architecture: str,
    vit_model_path: str,
    hf_token: str | None,
    num_classes: int,
    out_channels: int = 256,
    fixed_size: int = 1024,
):
    """Build a full-page, anchor-free FCOS or anchor-based RetinaNet."""
    core = SharedMuSViTBackbone(vit_model_path, token=hf_token)
    backbone = MuSViTBackboneFPN(core, out_channels=out_channels)
    common = {
        "backbone": backbone,
        "num_classes": num_classes - 1,
        "min_size": fixed_size,
        "max_size": fixed_size,
        "image_mean": [0.0, 0.0, 0.0],
        "image_std": [1.0, 1.0, 1.0],
        "detections_per_img": DENSE_DETECTIONS_PER_IMG,
        "topk_candidates": DENSE_TOPK_CANDIDATES,
    }

    if architecture == "fcos":
        model = MuSViTFCOS(
            **common,
            anchor_generator=_dense_anchor_generator(core.patch_size),
            head=FCOSHead(out_channels, 1, num_classes - 1),
            # The default 0.2 discards too many candidates on this dense task.
            score_thresh=0.05,
            nms_thresh=0.5,
        )
    elif architecture == "retinanet":
        anchors = _music_retina_anchors(core.patch_size)
        model = MuSViTRetinaNet(
            **common,
            anchor_generator=anchors,
            head=RetinaNetHead(
                out_channels,
                anchors.num_anchors_per_location()[0],
                num_classes - 1,
            ),
            score_thresh=0.05,
            nms_thresh=0.5,
        )
    else:
        raise ValueError(f"Unsupported dense architecture: {architecture!r}")

    model.transform = GeneralizedRCNNTransform(
        min_size=fixed_size,
        max_size=fixed_size,
        image_mean=[0.0, 0.0, 0.0],
        image_std=[1.0, 1.0, 1.0],
        size_divisible=32,
        fixed_size=(fixed_size, fixed_size),
    )
    return model
