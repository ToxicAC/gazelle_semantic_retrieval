# Adapted from: gaze_text_align/datasets/semgaze_gazefollow.py
# Reference: gazelle-main/gazelle/utils.py
"""Mixed SemGaze/GazeFollow dataset for semantic retrieval correction."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Sequence

from PIL import Image
import torch

from gaze_text_align.datasets.gazefollow_text import build_gazelle_transform
from gaze_text_align.utils.common import load_json
from gaze_text_align.utils.env import ensure_repo_paths

ensure_repo_paths()
from gazelle.utils import get_heatmap, horiz_flip, random_bbox_jitter, random_crop  # noqa: E402


class MixedGazeSemanticDataset(torch.utils.data.Dataset):
    """Flat head-level dataset.

    Samples with SemGaze labels carry semantic supervision. Gaze-only samples
    set `has_semantic_label=False` and use only heatmap loss.
    """

    def __init__(
        self,
        image_root: str,
        json_path: str,
        augment: bool = False,
        heatmap_size: int = 64,
    ):
        self.image_root = Path(image_root)
        self.samples = load_json(json_path)
        self.augment = augment
        self.heatmap_size = int(heatmap_size)
        self.transform = build_gazelle_transform()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = copy.deepcopy(self.samples[index])
        image = Image.open(self.image_root / sample["path"]).convert("RGB")

        bbox = list(sample["bbox"])
        width, height = image.size
        if sample.get("gaze_norm"):
            gaze_norm_list = [[float(point[0]), float(point[1])] for point in sample["gaze_norm"]]
            gazex = [point[0] * width for point in gaze_norm_list]
            gazey = [point[1] * height for point in gaze_norm_list]
        else:
            gaze_points = [list(point) for point in sample.get("gaze", [])]
            gazex = [float(point[0]) for point in gaze_points]
            gazey = [float(point[1]) for point in gaze_points]
        inout = int(sample.get("inout", 1))

        if self.augment:
            if torch.rand(()) <= 0.5:
                image, bbox, gazex, gazey = random_crop(image, bbox, gazex, gazey, inout == 1)
            if torch.rand(()) <= 0.5:
                image, bbox, gazex, gazey = horiz_flip(image, bbox, gazex, gazey, inout == 1)
            if torch.rand(()) <= 0.5:
                bbox = random_bbox_jitter(image, bbox)

        width, height = image.size
        image_tensor = self.transform(image)
        bbox_norm = torch.tensor(
            [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height],
            dtype=torch.float32,
        )
        gaze_norm = torch.tensor([[x / width, y / height] for x, y in zip(gazex, gazey)], dtype=torch.float32)
        if gaze_norm.numel() == 0:
            gaze_norm = torch.zeros((0, 2), dtype=torch.float32)

        heat_point = gaze_norm[0] if len(gaze_norm) else torch.tensor([0.5, 0.5], dtype=torch.float32)
        heatmap = get_heatmap(float(heat_point[0]), float(heat_point[1]), self.heatmap_size, self.heatmap_size).float()
        has_semantic = bool(sample.get("has_semantic_label", "semantic_label_id" in sample and int(sample.get("semantic_label_id", -1)) >= 0))

        return {
            "image": image_tensor,
            "image_path": sample["path"],
            "head_bbox": torch.tensor(bbox, dtype=torch.float32),
            "head_bbox_norm": bbox_norm,
            "gaze_heatmap": heatmap,
            "gaze_points_norm": gaze_norm,
            "has_semantic_label": has_semantic,
            "semantic_label": str(sample.get("semantic_label", "")) if has_semantic else "",
            "semantic_label_id": int(sample.get("semantic_label_id", -1)) if has_semantic else -1,
            "semantic_multi_label_ids_eval": list(sample.get("semantic_multi_label_ids_eval", [])) if has_semantic else [],
            "is_other": bool(sample.get("is_other", False)) if has_semantic else False,
            "height": int(height),
            "width": int(width),
            "head_id": int(sample.get("head_id", index)),
        }


def collate_mixed(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Collate flat head samples into Gazelle's grouped one-head-per-image format."""

    return {
        "images": torch.stack([item["image"] for item in batch]),
        "image_paths": [item["image_path"] for item in batch],
        "head_bboxes": [[item["head_bbox_norm"].tolist()] for item in batch],
        "head_bbox_norm": torch.stack([item["head_bbox_norm"] for item in batch]),
        "head_bbox": torch.stack([item["head_bbox"] for item in batch]),
        "gaze_heatmaps": torch.stack([item["gaze_heatmap"] for item in batch]),
        "gaze_points_norm": [item["gaze_points_norm"] for item in batch],
        "gazes_norm_grouped": [[[point.tolist() for point in item["gaze_points_norm"]]] for item in batch],
        "has_semantic_label": torch.tensor([item["has_semantic_label"] for item in batch], dtype=torch.bool),
        "semantic_labels": [item["semantic_label"] for item in batch],
        "semantic_label_ids": torch.tensor([item["semantic_label_id"] for item in batch], dtype=torch.long),
        "semantic_multi_label_ids_eval": [item["semantic_multi_label_ids_eval"] for item in batch],
        "is_other": torch.tensor([item["is_other"] for item in batch], dtype=torch.bool),
        "heights": [item["height"] for item in batch],
        "widths": [item["width"] for item in batch],
        "head_ids": [item["head_id"] for item in batch],
    }
