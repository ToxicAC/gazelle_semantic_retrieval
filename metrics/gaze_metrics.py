# Adapted from: gaze_text_align/utils/eval.py
# Reference: gazelle-main/gazelle/utils.py
"""GazeFollow heatmap metrics and correction diagnostics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from gaze_text_align.utils.eval import evaluate_grouped_heatmaps


def grouped_from_tensor(tensor: torch.Tensor, sigmoid: bool = False):
    if sigmoid:
        tensor = torch.sigmoid(tensor)
    return [[tensor[idx].detach().cpu()] for idx in range(tensor.shape[0])]


def gaze_metrics_from_tensors(
    main: torch.Tensor,
    final: torch.Tensor,
    gaze_groups: Sequence,
    heights: Sequence[int],
    widths: Sequence[int],
) -> dict[str, float]:
    main_m = evaluate_grouped_heatmaps(grouped_from_tensor(main), gaze_groups, heights, widths)
    final_m = evaluate_grouped_heatmaps(grouped_from_tensor(final), gaze_groups, heights, widths)
    return {
        "AUC_main": main_m["AUC"],
        "MinL2_main": main_m["Min L2"],
        "AvgL2_main": main_m["Avg L2"],
        "AUC_final": final_m["AUC"],
        "MinL2_final": final_m["Min L2"],
        "AvgL2_final": final_m["Avg L2"],
        "delta_MinL2_final_vs_main": final_m["Min L2"] - main_m["Min L2"],
        "delta_AvgL2_final_vs_main": final_m["Avg L2"] - main_m["Avg L2"],
    }


def heatmap_l2_one(heatmap: torch.Tensor, gaze_points_norm: torch.Tensor) -> tuple[float, float]:
    flat = heatmap.detach().cpu().flatten()
    idx = int(flat.argmax().item())
    h, w = heatmap.shape[-2:]
    pred = np.array([(idx % w + 0.5) / w, (idx // w + 0.5) / h])
    points = gaze_points_norm.detach().cpu().numpy()
    if len(points) == 0:
        return float("nan"), float("nan")
    dists = np.linalg.norm(points - pred[None, :], axis=1)
    return float(dists.mean()), float(dists.min())


def correction_diagnostics(
    main: torch.Tensor,
    final: torch.Tensor,
    gaze_points_norm: Sequence[torch.Tensor],
) -> dict[str, float]:
    improvements = []
    for idx, points in enumerate(gaze_points_norm):
        _, main_min = heatmap_l2_one(main[idx], points)
        _, final_min = heatmap_l2_one(final[idx], points)
        if not np.isnan(main_min) and not np.isnan(final_min):
            improvements.append(main_min - final_min)
    if not improvements:
        return {
            "percent_final_better_than_main": float("nan"),
            "percent_final_worse_than_main": float("nan"),
            "mean_L2_improvement": float("nan"),
            "median_L2_improvement": float("nan"),
        }
    values = np.array(improvements)
    return {
        "percent_final_better_than_main": float((values > 0).mean()),
        "percent_final_worse_than_main": float((values < 0).mean()),
        "mean_L2_improvement": float(values.mean()),
        "median_L2_improvement": float(np.median(values)),
    }

