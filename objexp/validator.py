# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from typing import Any

import torch
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy

from .data import build_ignore_dataset


class IgnoreRegionValidator(DetectionValidator):
    """Exclude detections inside ignore regions from YOLO validation metrics."""

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None):
        """Load validation regions when enabled in the dataset YAML."""
        if self.data.get("ignore_regions"):
            return build_ignore_dataset(self.args, self.data, img_path, batch, mode, self.stride)
        return super().build_dataset(img_path, mode, batch)

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        """Filter detections covered by ignore regions before counting false positives.

        Args:
            preds (list[dict[str, torch.Tensor]]): Postprocessed detections per image.
            batch (dict[str, Any]): Batch with regular labels and optional ignore regions.
        """
        regions = batch.get("ignore_regions")
        if regions is not None and len(regions):
            height, width = batch["img"].shape[2:]
            boxes = xywh2xyxy(regions[:, 1:]) * regions.new_tensor((width, height, width, height))
            for index, pred in enumerate(preds):
                image_regions = boxes[regions[:, 0] == index]
                if not len(image_regions) or not len(pred["bboxes"]):
                    continue
                lo, hi = pred["bboxes"].float().chunk(2, dim=1)
                region_lo, region_hi = image_regions[:, None].chunk(2, dim=2)
                overlap = (torch.minimum(region_hi, hi) - torch.maximum(region_lo, lo)).clamp_min_(0).prod(dim=2)
                area = (hi - lo).clamp_min_(0).prod(dim=1)
                covered = (area > 0) & (overlap >= 0.5 * area).any(dim=0)

                # Keep predictions that can match a labeled object, even when they overlap a region.
                target = self._prepare_batch(index, batch)
                same_class = target["cls"][:, None] == self._prepare_pred(pred)["cls"]
                matches = (same_class & (box_iou(target["bboxes"], pred["bboxes"]) >= 0.5)).any(dim=0)
                keep = matches | ~covered
                preds[index] = {key: value[keep] for key, value in pred.items()}
        super().update_metrics(preds, batch)
