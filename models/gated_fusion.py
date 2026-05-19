"""Zero-initialized gated heatmap fusion."""

from __future__ import annotations

import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    """Fuse semantic prior into Gazelle heatmap with a learnable scalar gate."""

    def __init__(self, alpha_init: float = 0.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, heatmap_main: torch.Tensor, semantic_prior: torch.Tensor | None) -> torch.Tensor:
        if semantic_prior is None:
            return heatmap_main
        logits = torch.logit(heatmap_main.clamp(1e-5, 1.0 - 1e-5))
        return torch.sigmoid(logits + self.alpha * semantic_prior)

