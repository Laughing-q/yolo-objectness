# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import get_split_fraction, img2label_paths
from ultralytics.utils import IterableSimpleNamespace, colorstr
from ultralytics.utils.ops import xywh2xyxy


class IgnoreRegionDataset(YOLODataset):
    """Carry optional class-agnostic rectangles through YOLO detection transforms."""

    def get_labels(self) -> list[dict]:
        """Load ordinary labels and read region files once per dataset."""
        labels = super().get_labels()
        self.ignore_regions = {}
        self.has_segments = any(len(label["segments"]) for label in labels)
        files = [label["im_file"] for label in labels]
        sidecars = [Path(filename) for filename in img2label_paths(files, suffix=".ignore")]
        available = {path for folder in {path.parent for path in sidecars} for path in folder.glob("*.ignore")}
        for image, path in zip(files, sidecars):
            if path in available and len(regions := read_ignore_regions(path)):
                self.ignore_regions[image] = regions
        return labels

    def update_labels_info(self, label: dict) -> dict:
        """Attach ignore rectangles before tiling and geometric transforms."""
        if (regions := self.ignore_regions.get(label["im_file"])) is not None:
            label["bboxes"] = np.concatenate((label["bboxes"], regions))
            label["cls"] = np.concatenate((label["cls"], np.full((len(regions), 1), -1, dtype=np.float32)))
            if self.has_segments:
                corners = xywh2xyxy(regions)[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
                label["segments"] = [*label["segments"], *corners]
        return super().update_labels_info(label)

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        """Keep ignored rectangles separate from the assembled ground truth."""
        targets = YOLODataset.collate_fn(batch)
        ignored = targets["cls"].view(-1) == -1
        targets["ignore_regions"] = torch.cat((targets["batch_idx"][ignored, None], targets["bboxes"][ignored]), dim=1)
        keep = ~ignored
        for key in ("cls", "bboxes", "batch_idx"):
            targets[key] = targets[key][keep]
        return targets


def read_ignore_regions(path: Path) -> np.ndarray:
    """Read normalized YOLO rectangles from a region file.

    Args:
        path (Path): File with one cx cy w h rectangle per nonblank line.

    Returns:
        (np.ndarray): Region coordinates with shape (N, 4).
    """
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(len(line) != 4 for line in lines):
        raise ValueError(f"{path}: expected four values per line (cx cy w h)")
    regions = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    if not ((regions >= 0) & (regions <= 1)).all() or not (regions[:, 2:] > 0).all():
        raise ValueError(f"{path}: expected normalized coordinates and positive widths and heights")
    return regions


def build_ignore_dataset(
    cfg: IterableSimpleNamespace,
    data: dict,
    img_path: str | list[str],
    batch: int | None,
    mode: str,
    stride: int,
    rect: bool = False,
) -> IgnoreRegionDataset:
    """Build a detection dataset with the standard YOLO split and augmentation settings.

    Args:
        cfg (IterableSimpleNamespace): Dataset and augmentation settings.
        data (dict): Parsed dataset YAML.
        img_path (str | list[str]): Split image paths.
        batch (int | None): Batch size for rectangular batches.
        mode (str): Dataset mode, with augmentation enabled for train.
        stride (int): Model stride used to align batched image shapes.
        rect (bool): Enable rectangular batches.

    Returns:
        (IgnoreRegionDataset): Detection split with optional region annotations.
    """
    split = "train" if mode == "train" else cfg.split or "val"
    return IgnoreRegionDataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=cfg,
        rect=cfg.rect or rect,
        cache=cfg.cache or None,
        single_cls=cfg.single_cls,
        stride=stride,
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        classes=cfg.classes,
        data=data,
        fraction=1.0 if data.get("complete") else get_split_fraction(cfg.fraction, split),
        tile=cfg.tile,
    )
