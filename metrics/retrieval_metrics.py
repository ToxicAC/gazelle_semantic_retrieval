"""Semantic retrieval metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def retrieval_metrics(
    scores: torch.Tensor,
    label_ids: torch.Tensor,
    multi_label_ids_eval: Sequence[Sequence[int]],
    has_semantic_label: torch.Tensor,
    ks: Sequence[int] = (1, 5, 20),
) -> dict[str, float]:
    mask = (has_semantic_label & (label_ids >= 0)).detach().cpu()
    if not bool(mask.any()):
        metrics = {f"Recall@{k}": float("nan") for k in ks}
        metrics.update({f"MultiRecall@{k}": float("nan") for k in ks})
        metrics.update(
            {
                "GT_label_rank_mean": float("nan"),
                "GT_label_rank_median": float("nan"),
                "retrieval_confidence_mean": float("nan"),
            }
        )
        return metrics

    scores_cpu = scores.detach().cpu()
    labels_cpu = label_ids.detach().cpu()
    metrics = {}
    ranks = []
    confidences = []
    sorted_ids = scores_cpu.argsort(dim=1, descending=True)
    probs = torch.softmax(scores_cpu, dim=1)

    valid_indices = [i for i, keep in enumerate(mask.tolist()) if keep]
    for k in ks:
        recall = []
        multi_recall = []
        for i in valid_indices:
            top = sorted_ids[i, : min(k, sorted_ids.shape[1])].tolist()
            label = int(labels_cpu[i].item())
            recall.append(label in top)
            acceptable = set(int(x) for x in multi_label_ids_eval[i]) or {label}
            multi_recall.append(bool(acceptable.intersection(top)))
        metrics[f"Recall@{k}"] = float(np.mean(recall)) if recall else float("nan")
        metrics[f"MultiRecall@{k}"] = float(np.mean(multi_recall)) if multi_recall else float("nan")

    for i in valid_indices:
        label = int(labels_cpu[i].item())
        pos = (sorted_ids[i] == label).nonzero(as_tuple=False)
        if len(pos):
            ranks.append(int(pos[0, 0].item()) + 1)
            confidences.append(float(probs[i, label].item()))
    metrics["GT_label_rank_mean"] = float(np.mean(ranks)) if ranks else float("nan")
    metrics["GT_label_rank_median"] = float(np.median(ranks)) if ranks else float("nan")
    metrics["retrieval_confidence_mean"] = float(np.mean(confidences)) if confidences else float("nan")
    return metrics
