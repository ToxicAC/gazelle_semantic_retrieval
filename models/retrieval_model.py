# Adapted from: talk2gaze_dense/models/talk2gaze_model.py
# Reference: gaze_text_align/models/gazelle_text_align.py
"""Gazelle-guided semantic retrieval correction model."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaze_text_align.utils.env import ensure_repo_paths

from .gated_fusion import GatedFusion
from .gazelle_wrapper import GazelleWrapper
from .retrieval_head import RetrievalHead, TextToGazeAdapter
from .semantic_query_bank import SemanticQueryBank

ensure_repo_paths()
import gazelle.utils as gazelle_utils  # noqa: E402


class GazelleSemanticRetrievalModel(nn.Module):
    """Gazelle predicts where; semantic retrieval proposes object-aware correction."""

    def __init__(
        self,
        vocab: str,
        clip_text_embeddings: str,
        backbone: str = "gazelle_dinov2_vitb14",
        freeze_backbone: bool = True,
        head_prompt_mode: str = "early",
        gazelle_ckpt: str | None = None,
        embedding_type: str = "clip",
        top_k: int = 20,
        retrieval_temperature: float = 1.0,
        alpha_init: float = 0.0,
    ):
        super().__init__()
        self.gazelle = GazelleWrapper(backbone, freeze_backbone, head_prompt_mode, gazelle_ckpt)
        self.query_bank = SemanticQueryBank(vocab, clip_text_embeddings, embedding_type)
        self.adapter = TextToGazeAdapter(self.query_bank.embedding_dim, self.gazelle.feature_dim)
        self.retrieval_head = RetrievalHead(self.gazelle.feature_dim, self.gazelle.feature_dim)
        self.fusion = GatedFusion(alpha_init)
        self.top_k = int(top_k)
        self.retrieval_temperature = float(retrieval_temperature)

    @property
    def gate_alpha(self) -> torch.Tensor:
        return self.fusion.alpha

    def label_queries(self) -> torch.Tensor:
        return self.adapter(self.query_bank())

    def forward(
        self,
        images: torch.Tensor,
        head_bboxes: Sequence[Sequence[Sequence[float]]],
        semantic_label_ids: torch.Tensor | None = None,
        force_gt_in_candidates: bool = False,
        oracle_label_correction: bool = False,
    ) -> Dict[str, object]:
        base = self.gazelle(images, head_bboxes)
        h_main = base["heatmap_main_tensor"]
        f_head = base["f_head"]
        label_queries = self.label_queries()

        valid_label_ids = None
        if semantic_label_ids is not None:
            valid_label_ids = semantic_label_ids

        retrieval = self.retrieval_head.retrieve(
            f_head=f_head,
            heatmap_main=h_main,
            label_queries=label_queries,
            top_k=self.top_k,
            temperature=self.retrieval_temperature,
            force_label_ids=valid_label_ids if force_gt_in_candidates else None,
        )
        semantic_prior = retrieval["semantic_prior"]

        gt_label_map = None
        if semantic_label_ids is not None:
            safe_ids = semantic_label_ids.clamp(min=0)
            gt_low = self.retrieval_head.gt_label_map(f_head, label_queries, safe_ids)
            gt_label_map = F.interpolate(
                gt_low.unsqueeze(1),
                size=h_main.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

        prior_for_fusion = gt_label_map if oracle_label_correction else semantic_prior
        h_final = self.fusion(h_main, prior_for_fusion)

        num_people = base["num_people_per_image"]
        return {
            "heatmap_main": base["heatmap_main"],
            "heatmap_main_tensor": h_main,
            "heatmap_final": gazelle_utils.split_tensors(h_final, num_people),
            "heatmap_final_tensor": h_final,
            "f_head": f_head,
            "semantic_prior": gazelle_utils.split_tensors(semantic_prior, num_people),
            "semantic_prior_tensor": semantic_prior,
            "retrieval_scores": retrieval["retrieval_scores"],
            "topk_label_ids": retrieval["topk_label_ids"],
            "topk_dense_scores": retrieval["topk_dense_scores"],
            "topk_weights": retrieval["topk_weights"],
            "topk_label_maps": retrieval["topk_label_maps"],
            "gt_label_map": gazelle_utils.split_tensors(gt_label_map, num_people) if gt_label_map is not None else None,
            "gt_label_map_tensor": gt_label_map,
            "gate_alpha": self.gate_alpha.detach(),
            "num_people_per_image": num_people,
        }

    def label_name(self, label_id: int) -> str:
        return self.query_bank.label_name(label_id)
