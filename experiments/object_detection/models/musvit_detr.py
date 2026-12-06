"""Two-stage Deformable DETR with a pretrained full-page MuSViT encoder."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from transformers import (
    DeformableDetrConfig,
    DeformableDetrForObjectDetection,
    ResNetConfig,
)

from .musvit_backbone import SharedMuSViTBackbone


class MuSViTDetrBackbone(nn.Module):
    """Supply three MuSViT feature levels in the format expected by DETR."""

    def __init__(self, core: SharedMuSViTBackbone, out_channels: int) -> None:
        super().__init__()
        self.core = core
        self.proj = nn.Conv2d(core.hidden_size, out_channels, kernel_size=1)
        self.down2 = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)
        self.down4 = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)
        # Deformable DETR adds a fourth level by downsampling the final one.
        self.intermediate_channel_sizes = [out_channels] * 3

    def forward(
        self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        p3 = self.proj(self.core.forward_features(pixel_values))
        p4 = self.down2(p3)
        features = (p3, p4, self.down4(p4))
        return [
            (
                feature,
                nn.functional.interpolate(
                    pixel_mask[None].float(), size=feature.shape[-2:]
                ).to(torch.bool)[0],
            )
            for feature in features
        ]


class _BackboneReference:
    """Refer to the wrapper's backbone without registering its weights twice."""

    def __init__(self, backbone: MuSViTDetrBackbone) -> None:
        self.backbone = backbone

    def __call__(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor):
        return self.backbone(pixel_values, pixel_mask)


class MuSViTDeformableDETR(nn.Module):
    """Adapt Hugging Face Deformable DETR to the torchvision training interface.

    DETR class indices are zero-based, whereas the dataset reserves zero for
    background. Targets are converted to normalized center-format boxes and
    inference outputs are converted back to absolute ``xyxy`` coordinates.
    """

    def __init__(
        self,
        core: SharedMuSViTBackbone,
        num_classes: int,
        out_channels: int = 256,
        fixed_size: int = 1024,
        num_queries: int = 2000,
        detections_per_img: int = 3000,
    ) -> None:
        super().__init__()
        if num_queries < 1:
            raise ValueError("num_queries must be positive")
        if out_channels % 32 != 0:
            raise ValueError("Deformable DETR out_channels must be divisible by 32")

        self.backbone = MuSViTDetrBackbone(core, out_channels)
        self.detections_per_img = detections_per_img
        self.score_thresh = 0.05
        self.transform = GeneralizedRCNNTransform(
            min_size=fixed_size,
            max_size=fixed_size,
            image_mean=[0.0, 0.0, 0.0],
            image_std=[1.0, 1.0, 1.0],
            size_divisible=32,
            fixed_size=(fixed_size, fixed_size),
        )

        # A stock convolutional module is used only while Hugging Face builds
        # and initializes its transformer. The backbone and its input
        # projections are replaced below. No pretrained generic backbone is
        # loaded, retained, or used for a forward pass by this detector.
        config = DeformableDetrConfig(
            backbone_config=ResNetConfig(out_indices=[2, 3, 4]),
            num_labels=num_classes - 1,
            d_model=out_channels,
            num_queries=num_queries,
            num_feature_levels=4,
            two_stage=True,
            two_stage_num_proposals=num_queries,
            with_box_refine=True,
            auxiliary_loss=True,
        )
        self.detr = DeformableDetrForObjectDetection(config)
        # These were sized from ResNet during construction. Rebuild them for
        # MuSViT before connecting the actual backbone.
        self.detr.model.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=1),
                    nn.GroupNorm(32, out_channels),
                )
                for _ in range(3)
            ]
            + [
                nn.Sequential(
                    nn.Conv2d(
                        out_channels, out_channels, kernel_size=3, stride=2, padding=1
                    ),
                    nn.GroupNorm(32, out_channels),
                )
            ]
        )
        self.detr.model.input_proj.apply(self.detr._init_weights)
        del self.detr.model.backbone
        self.detr.model.backbone = _BackboneReference(self.backbone)

    def _convert_targets(
        self, targets: list[dict[str, torch.Tensor]], height: int, width: int
    ) -> list[dict[str, torch.Tensor]]:
        converted = []
        scale = targets[0]["boxes"].new_tensor([width, height, width, height])
        for target in targets:
            xyxy = target["boxes"].to(scale.device, dtype=scale.dtype)
            centers = (xyxy[:, :2] + xyxy[:, 2:]) / 2
            sizes = xyxy[:, 2:] - xyxy[:, :2]
            converted.append(
                {
                    "class_labels": target["labels"].to(scale.device).long() - 1,
                    "boxes": torch.cat((centers, sizes), dim=1) / scale,
                }
            )
        return converted

    def _postprocess(
        self, outputs, original_sizes: list[tuple[int, int]]
    ) -> list[dict[str, torch.Tensor]]:
        # One foreground prediction per query. Unlike dense heads with NMS,
        # DETR's query count is its actual maximum number of returned objects.
        probabilities = outputs.logits.sigmoid()
        query_scores, query_labels = probabilities.max(dim=-1)
        count = min(self.detections_per_img, query_scores.shape[1])
        scores, query_indices = query_scores.topk(count, dim=1)
        labels = query_labels.gather(1, query_indices) + 1
        boxes = outputs.pred_boxes.gather(
            1, query_indices.unsqueeze(-1).expand(-1, -1, 4)
        )
        centers, sizes = boxes.split(2, dim=-1)
        boxes = torch.cat((centers - sizes / 2, centers + sizes / 2), dim=-1)

        results = []
        for image_scores, image_labels, image_boxes, (height, width) in zip(
            scores, labels, boxes, original_sizes
        ):
            scale = image_boxes.new_tensor([width, height, width, height])
            keep = image_scores >= self.score_thresh
            results.append(
                {
                    "boxes": image_boxes[keep] * scale,
                    "labels": image_labels[keep],
                    "scores": image_scores[keep],
                }
            )
        return results

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]] | None = None,
    ):
        if not images:
            raise ValueError("Expected at least one input image")
        original_sizes = [tuple(image.shape[-2:]) for image in images]
        image_list, resized_targets = self.transform(images, targets)
        pixels = image_list.tensors
        pixel_mask = torch.ones(
            pixels.shape[:1] + pixels.shape[-2:], dtype=torch.long, device=pixels.device
        )

        if self.training:
            if resized_targets is None:
                raise ValueError("Targets must be provided during training")
            labels = self._convert_targets(
                resized_targets,
                image_list.tensors.shape[-2],
                image_list.tensors.shape[-1],
            )
            outputs = self.detr(
                pixel_values=pixels, pixel_mask=pixel_mask, labels=labels
            )
            # Return differentiable, weighted losses only. In particular,
            # cardinality_error is a metric and must not be added to the loss.
            weights = {
                "loss_ce": 1.0,
                "loss_bbox": self.detr.config.bbox_loss_coefficient,
                "loss_giou": self.detr.config.giou_loss_coefficient,
            }
            losses = {}
            for name, value in outputs.loss_dict.items():
                base_name, _, suffix = name.rpartition("_")
                weight_name = base_name if suffix.isdigit() else name
                if weight_name in weights:
                    losses[name] = value * weights[weight_name]
            return losses

        outputs = self.detr(pixel_values=pixels, pixel_mask=pixel_mask)
        return self._postprocess(outputs, original_sizes)


def build_model_musvit_detr(
    vit_model_path: str,
    hf_token: str | None,
    num_classes: int,
    out_channels: int = 256,
    fixed_size: int = 1024,
    num_queries: int = 2000,
) -> MuSViTDeformableDETR:
    core = SharedMuSViTBackbone(vit_model_path, token=hf_token)
    return MuSViTDeformableDETR(
        core=core,
        num_classes=num_classes,
        out_channels=out_channels,
        fixed_size=fixed_size,
        num_queries=num_queries,
    )
