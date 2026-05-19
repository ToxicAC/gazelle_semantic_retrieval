# Adapted from: gaze_text_align/models/gazelle_text_align.py
# Reference: gazelle-main/gazelle/model.py
"""Thin Gazelle wrapper exposing H_main and F_head."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn

from gaze_text_align.models.gazelle_text_align import GazelleTextAlign


class GazelleWrapper(nn.Module):
    """Reuse Gazelle head prompting and decoder without adding new image encoders."""

    def __init__(
        self,
        model_name: str = "gazelle_dinov2_vitb14",
        freeze_backbone: bool = True,
        head_prompt_mode: str = "early",
        gazelle_ckpt: str | None = None,
    ):
        super().__init__()
        self.model = GazelleTextAlign(
            model_name=model_name,
            freeze_backbone=freeze_backbone,
            freeze_clip=True,
            adapter_type="none",
            head_prompt_mode=head_prompt_mode,
            align_feature="align_head_conditioned_feature",
        )
        self.feature_dim = int(self.model.feature_dim)
        if gazelle_ckpt:
            self.model.load_gazelle_checkpoint(gazelle_ckpt)

    def forward(self, images: torch.Tensor, head_bboxes: Sequence[Sequence[Sequence[float]]]) -> Dict[str, object]:
        outputs = self.model(images=images, head_bboxes=head_bboxes)
        return {
            "heatmap_main": outputs["heatmap"],
            "heatmap_main_tensor": outputs["heatmap_tensor"],
            "f_head": outputs["f_head"],
            "num_people_per_image": outputs["num_people_per_image"],
        }

