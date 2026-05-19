"""Retrieval loss for semantic label candidates."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RetrievalLoss(nn.Module):
    """Cross-entropy over full retrieval scores.

    The evaluation helpers handle multi-label matching; training uses the
    primary SemGaze label as the positive class.
    """

    def forward(
        self,
        retrieval_scores: torch.Tensor,
        semantic_label_ids: torch.Tensor,
        has_semantic_label: torch.Tensor,
    ) -> torch.Tensor:
        mask = has_semantic_label & (semantic_label_ids >= 0)
        if not bool(mask.any()):
            return retrieval_scores.new_tensor(0.0)
        return F.cross_entropy(retrieval_scores[mask], semantic_label_ids[mask])

