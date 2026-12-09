# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from typing import Any

import torch
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import make_anchors


class IgnoreRegionLoss(v8DetectionLoss):
    """Detection loss that skips background penalties inside ignore regions."""

    def get_assigned_targets_and_loss(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any], **assign_kwargs
    ) -> tuple:
        """Calculate detection losses with optional objectness and ignore regions.

        Args:
            preds (dict[str, torch.Tensor]): Raw head outputs with boxes, scores, feats and optional obj logits.
            batch (dict[str, Any]): Batch with image tensors, target annotations and optional ignore regions.
            **assign_kwargs (Any): Extra keyword arguments forwarded to the TaskAlignedAssigner.

        Returns:
            (tuple): Assigned targets, gain-scaled losses, and a dictionary of detached loss items.
        """
        if "obj" not in preds and not len(batch.get("ignore_regions", ())):
            return super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)

        loss = torch.zeros(len(self.loss_names), device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        pred_obj = preds["obj"].permute(0, 2, 1).contiguous() if "obj" in preds else None
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        assign_scores = pred_scores.detach().sigmoid()
        if pred_obj is not None:
            assign_scores *= pred_obj.detach().sigmoid()
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            assign_scores,
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )

        target_scores_sum = target_scores.sum().clamp_(min=1)  # on the device: no host sync

        ignored_background = None
        regions = batch.get("ignore_regions")
        if regions is not None and len(regions):
            centers = (anchor_points.float() * stride_tensor) / imgsz.flip(0)
            lo, hi = xywh2xyxy(regions[:, 1:]).unsqueeze(1).chunk(2, dim=-1)
            inside = ((centers >= lo) & (centers <= hi)).all(dim=-1)
            ignored = torch.zeros_like(fg_mask, dtype=torch.uint8).scatter_reduce_(
                0, regions[:, :1].long().expand_as(inside), inside.byte(), reduce="amax"
            )
            ignored_background = (ignored.bool() & ~fg_mask).unsqueeze(-1)

        cls_target = target_scores.to(dtype)
        if pred_obj is not None:
            cls_target = torch.zeros_like(pred_scores)
            n_gt = gt_labels.shape[1]
            if n_gt:
                target_labels = gt_labels.squeeze(-1).gather(1, target_gt_idx.clamp(0, n_gt - 1).long())
                cls_target.scatter_(-1, target_labels.unsqueeze(-1).long(), 1.0)

        bce_loss = self.bce(pred_scores, cls_target)
        if pred_obj is not None:
            bce_loss *= fg_mask.unsqueeze(-1)
        elif ignored_background is not None:
            bce_loss.masked_fill_(ignored_background, 0)
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        loss[1] = bce_loss.sum() / target_scores_sum

        if pred_obj is not None:
            obj_target = torch.zeros_like(pred_obj)
            obj_target[fg_mask] = (
                bbox_iou(pred_bboxes[fg_mask], (target_bboxes / stride_tensor)[fg_mask], xywh=False, CIoU=True)
                .reshape(-1, 1)
                .detach()
                .clamp(0)
                .to(dtype)
            )
            obj_bce = self.bce(pred_obj, obj_target)
            if ignored_background is not None:
                obj_bce.masked_fill_(ignored_background, 0)
            loss[3] = obj_bce.sum() / target_scores_sum * getattr(self.hyp, "obj", 1.0)

        # Bbox loss: zero on an empty foreground, and pred_distri stays in the graph either way
        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


class ObjectnessLoss(IgnoreRegionLoss):
    """Detection loss with YOLOv5-style objectness and classification targets."""

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        """Args:
        model (torch.nn.Module): Model whose head provides nc, reg_max and stride.
        tal_topk (int): Number of top anchors per ground truth in the TaskAlignedAssigner.
        tal_topk2 (int | None): Optional second-stage top-k selection for one-to-one assignment.
        """
        super().__init__(model, tal_topk, tal_topk2)
        self.loss_names = self.loss_names + ("obj_loss",)
