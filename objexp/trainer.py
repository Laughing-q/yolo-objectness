# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from copy import copy

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import RANK
from ultralytics.utils.torch_utils import unwrap_model

from .data import build_ignore_dataset
from .model import IgnoreRegionModel, ObjDetectModel
from .validator import IgnoreRegionValidator


class IgnoreRegionTrainer(DetectionTrainer):
    """Enable ignore regions for detection datasets that opt in through their YAML."""

    model_class = IgnoreRegionModel

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build a detection dataset with region annotations when enabled."""
        if self.data.get("ignore_regions"):
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            return build_ignore_dataset(self.args, self.data, img_path, batch, mode, stride, rect=mode == "val")
        return super().build_dataset(img_path, mode, batch)

    def get_validator(self):
        """Use the region-aware evaluator for opted-in datasets."""
        if self.data.get("ignore_regions"):
            return IgnoreRegionValidator(
                self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
            )
        return super().get_validator()

    def get_model(self, cfg: str | dict | None = None, weights: torch.nn.Module | None = None, verbose: bool = True):
        """Build a model for the selected loss and transfer matching pretrained weights.

        Args:
            cfg (str | dict | None): Model configuration file path or dictionary.
            weights (torch.nn.Module | None): Pretrained model whose weights are loaded into the new model.
            verbose (bool): Whether to display model information.

        Returns:
            (DetectionModel): Detection model with the selected head and loss.
        """
        if self.model_class is IgnoreRegionModel and not self.data.get("ignore_regions"):
            return super().get_model(cfg, weights, verbose)
        model = self.set_model_names_for_load(
            self.model_class(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        )
        if weights:
            model.load(weights)
        return model


class ObjectnessTrainer(IgnoreRegionTrainer):
    """Build a detection model with the objectness branch."""

    model_class = ObjDetectModel
