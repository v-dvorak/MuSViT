"""YOLO26-style dual detection head and loss on the shared MuSViT FPN.

This uses Ultralytics' YOLO26 configuration choices directly: ``reg_max=1``
(direct distances without DFL), paired one-to-many/one-to-one heads, progressive
loss weighting, and small-target-aware task-aligned assignment. The backbone and
FPN remain MuSViT's; this is not the convolutional YOLO26 backbone or PAFPN neck.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from ultralytics.nn.modules import Detect
from ultralytics.utils.loss import E2ELoss

from .musvit_backbone import SharedMuSViTBackbone
from .musvit_frcnn import MuSViTBackboneFPN


class MuSViTYOLO26(nn.Module):
    """Adapt the official YOLO26 detection head to full-page MuSViT features."""

    def __init__(
        self,
        core: SharedMuSViTBackbone,
        num_classes: int,
        out_channels: int = 256,
        fixed_size: int = 1024,
        epochs: int = 50,
        detections_per_img: int = 3000,
    ) -> None:
        super().__init__()
        self.backbone = MuSViTBackboneFPN(core, out_channels)
        stride = core.patch_size
        self.head = Detect(
            nc=num_classes - 1,
            reg_max=1,
            end2end=True,
            ch=[out_channels] * 3,
        )
        self.head.stride = torch.tensor(
            [stride, stride * 2, stride * 4], dtype=torch.float32
        )
        self.head.max_det = detections_per_img
        self.head.end2end = True
        self.score_thresh = 0.05

        # E2ELoss expects these fields from an Ultralytics DetectionModel. A
        # plain list exposes the head without registering its parameters twice.
        self.model = [self.head]
        self.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, epochs=epochs)
        self._criterion: E2ELoss | None = None
        self._criterion_device: torch.device | None = None

        self.transform = GeneralizedRCNNTransform(
            min_size=fixed_size,
            max_size=fixed_size,
            image_mean=[0.0, 0.0, 0.0],
            image_std=[1.0, 1.0, 1.0],
            size_divisible=32,
            fixed_size=(fixed_size, fixed_size),
        )

    @property
    def detections_per_img(self) -> int:
        return self.head.max_det

    @detections_per_img.setter
    def detections_per_img(self, value: int) -> None:
        self.head.max_det = value

    @staticmethod
    def _convert_targets(
        targets: list[dict[str, torch.Tensor]],
        device: torch.device,
        height: int,
        width: int,
    ) -> dict[str, torch.Tensor]:
        """Convert absolute xyxy with background=0 to YOLO normalized xywh."""
        batch_indices = []
        labels = []
        boxes = []
        scale = torch.tensor([width, height, width, height], device=device)
        for index, target in enumerate(targets):
            xyxy = target["boxes"].to(device=device, dtype=scale.dtype)
            count = xyxy.shape[0]
            batch_indices.append(torch.full((count,), index, device=device))
            labels.append(target["labels"].to(device).long() - 1)
            centers = (xyxy[:, :2] + xyxy[:, 2:]) / 2
            sizes = xyxy[:, 2:] - xyxy[:, :2]
            boxes.append(torch.cat((centers, sizes), dim=1) / scale)

        return {
            "batch_idx": torch.cat(batch_indices),
            "cls": torch.cat(labels),
            "bboxes": torch.cat(boxes),
        }

    def update_loss_schedule(self, epoch: int) -> None:
        """Advance Progressive Loss, including after a resumed checkpoint."""
        if self._criterion is None:
            return
        while self._criterion.updates < epoch:
            self._criterion.update()

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]] | None = None,
    ):
        if not images:
            raise ValueError("Expected at least one input image")
        original_sizes = [tuple(image.shape[-2:]) for image in images]
        image_list, resized_targets = self.transform(images, targets)
        features = list(self.backbone(image_list.tensors).values())

        if self.training:
            if resized_targets is None:
                raise ValueError("Targets must be provided during training")
            raw_predictions = self.head(features)
            device = image_list.tensors.device
            # Construct after model.to(device), because Ultralytics caches the
            # device and a projection tensor when the criterion is initialized.
            if self._criterion is None or self._criterion_device != device:
                self._criterion = E2ELoss(self)
                self._criterion_device = device
            batch = self._convert_targets(
                resized_targets,
                device,
                image_list.tensors.shape[-2],
                image_list.tensors.shape[-1],
            )
            loss, _ = self._criterion(raw_predictions, batch)
            # One combined entry preserves the exact progressive o2m/o2o
            # weighting in the existing trainer, which sums dictionary values.
            return {"yolo26_loss": loss.sum()}

        decoded, _ = self.head(features)
        results = []
        for prediction, (height, width) in zip(decoded, original_sizes):
            boxes, scores, labels = prediction.split((4, 1, 1), dim=1)
            keep = scores[:, 0] >= self.score_thresh
            scale = prediction.new_tensor(
                [
                    width / image_list.tensors.shape[-1],
                    height / image_list.tensors.shape[-2],
                    width / image_list.tensors.shape[-1],
                    height / image_list.tensors.shape[-2],
                ]
            )
            results.append(
                {
                    "boxes": boxes[keep] * scale,
                    "scores": scores[keep, 0],
                    "labels": labels[keep, 0].long() + 1,
                }
            )
        return results


def build_model_musvit_yolo26(
    vit_model_path: str,
    hf_token: str | None,
    num_classes: int,
    out_channels: int = 256,
    fixed_size: int = 1024,
    epochs: int = 50,
) -> MuSViTYOLO26:
    core = SharedMuSViTBackbone(vit_model_path, token=hf_token)
    return MuSViTYOLO26(
        core=core,
        num_classes=num_classes,
        out_channels=out_channels,
        fixed_size=fixed_size,
        epochs=epochs,
    )
