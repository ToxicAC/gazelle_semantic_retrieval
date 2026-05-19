"""Heatmap losses for H_main, H_final, S_gt, and S_prior."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapLoss(nn.Module):
    """Simple heatmap loss with BCE or MSE."""

    def __init__(self, loss_type: str = "bce"):
        super().__init__()
        self.loss_type = loss_type

    def forward(self, pred: torch.Tensor, target: torch.Tensor, logits: bool = False) -> torch.Tensor:
        if self.loss_type == "bce":
            if logits:
                return F.binary_cross_entropy_with_logits(pred, target)
            return F.binary_cross_entropy(pred.clamp(1e-6, 1.0 - 1e-6), target)
        if self.loss_type == "mse":
            pred_value = torch.sigmoid(pred) if logits else pred
            return F.mse_loss(pred_value, target)
        raise ValueError(f"Unsupported heatmap loss: {self.loss_type}")

