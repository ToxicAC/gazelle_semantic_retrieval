"""Dense semantic map supervision."""

from __future__ import annotations

from .heatmap_loss import HeatmapLoss


class DenseAlignmentLoss(HeatmapLoss):
    """Alias around HeatmapLoss for GT label dense maps."""

