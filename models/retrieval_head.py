# Adapted from: talk2gaze_dense/models/dense_alignment.py
# Reference: Talk2DINO-main/src/model.py
"""Two-stage heatmap-guided semantic retrieval head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def resize_heatmap(heatmap: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(heatmap.unsqueeze(1), size=size, mode="bilinear", align_corners=False).squeeze(1)


def heatmap_weighted_pool(feature: torch.Tensor, heatmap: torch.Tensor) -> torch.Tensor:
    weights = resize_heatmap(heatmap, feature.shape[-2:])
    weights = F.softmax(weights.flatten(start_dim=1), dim=1).view_as(weights)
    return (feature * weights.unsqueeze(1)).sum(dim=(-2, -1))


class TextToGazeAdapter(nn.Module):
    """Map label embeddings into Gazelle feature/query space."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(embeddings.float()), dim=1)


class RetrievalHead(nn.Module):
    """Global retrieval followed by dense overlap scoring."""

    def __init__(self, feature_dim: int, query_dim: int):
        super().__init__()
        self.pixel_proj = nn.Conv2d(feature_dim, query_dim, kernel_size=1)
        self.pool_proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, query_dim),
        )

    def project_pixels(self, f_head: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.pixel_proj(f_head), dim=1)

    def dense_maps_for_queries(self, f_head: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        pixels = self.project_pixels(f_head)
        return torch.einsum("bkd,bdhw->bkhw", F.normalize(queries, dim=-1), pixels)

    def gt_label_map(self, f_head: torch.Tensor, label_queries: torch.Tensor, label_ids: torch.Tensor) -> torch.Tensor:
        query = label_queries[label_ids].unsqueeze(1)
        return self.dense_maps_for_queries(f_head, query).squeeze(1)

    def retrieve(
        self,
        f_head: torch.Tensor,
        heatmap_main: torch.Tensor,
        label_queries: torch.Tensor,
        top_k: int = 20,
        temperature: float = 1.0,
        force_label_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_gaze = heatmap_weighted_pool(f_head, heatmap_main)
        z_query = F.normalize(self.pool_proj(z_gaze), dim=1)
        retrieval_scores = z_query @ label_queries.t()

        top_k = min(int(top_k), label_queries.shape[0])
        _, topk_ids = torch.topk(retrieval_scores, k=top_k, dim=1)
        if force_label_ids is not None:
            forced = force_label_ids.view(-1, 1)
            merged_rows = []
            for row in torch.cat([forced, topk_ids], dim=1):
                seen = set()
                values = []
                for value in row.tolist():
                    value = int(value)
                    if value < 0:
                        continue
                    if value not in seen:
                        seen.add(value)
                        values.append(value)
                    if len(values) == top_k:
                        break
                while len(values) < top_k:
                    values.append(0)
                merged_rows.append(torch.tensor(values, dtype=topk_ids.dtype, device=topk_ids.device))
            topk_ids = torch.stack(merged_rows, dim=0)

        candidate_queries = label_queries[topk_ids]
        dense_low = self.dense_maps_for_queries(f_head, candidate_queries)
        prior_weights = F.softmax(resize_heatmap(heatmap_main, dense_low.shape[-2:]).flatten(start_dim=1), dim=1)
        dense_scores = (dense_low.flatten(start_dim=2) * prior_weights.unsqueeze(1)).sum(dim=2)
        weights = F.softmax(dense_scores / float(temperature), dim=1)
        prior_low = (dense_low * weights[:, :, None, None]).sum(dim=1)
        semantic_prior = F.interpolate(
            prior_low.unsqueeze(1),
            size=heatmap_main.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        dense_maps = F.interpolate(
            dense_low,
            size=heatmap_main.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return {
            "retrieval_scores": retrieval_scores,
            "topk_label_ids": topk_ids,
            "topk_dense_scores": dense_scores,
            "topk_weights": weights,
            "topk_label_maps": dense_maps,
            "semantic_prior": semantic_prior,
        }
