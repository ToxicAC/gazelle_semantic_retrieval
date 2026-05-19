# Adapted from: talk2gaze_dense/models/clip_text_bank.py
# Reference: Talk2DINO-main/src/model.py
"""Semantic vocabulary query bank."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaze_text_align.utils.common import load_json


class SemanticQueryBank(nn.Module):
    """Load CLIP semantic label embeddings and expose ablation variants."""

    templates = [
        "the queried person is looking at a {label}",
        "a gaze target of {label}",
        "the attended object is {label}",
        "the object being looked at is {label}",
    ]

    def __init__(
        self,
        vocab_path: str,
        clip_text_embeddings: str,
        embedding_type: str = "clip",
    ):
        super().__init__()
        vocab = load_json(vocab_path)
        self.id_to_label = {int(idx): label for idx, label in vocab["id_to_label"].items()}
        self.other_id = vocab.get("other_id")
        payload = torch.load(clip_text_embeddings, map_location="cpu")
        embeddings = F.normalize(payload["text_embeddings"].float(), dim=1)
        self.embedding_dim = int(embeddings.shape[1])
        self.num_classes = int(embeddings.shape[0])
        self.embedding_type = embedding_type

        if embedding_type == "clip":
            self.register_buffer("embeddings", embeddings)
            self.learnable_embeddings = None
        elif embedding_type == "random":
            generator = torch.Generator(device="cpu")
            generator.manual_seed(2026)
            random_embeddings = torch.randn(embeddings.shape, generator=generator, dtype=embeddings.dtype)
            self.register_buffer("embeddings", F.normalize(random_embeddings, dim=1))
            self.learnable_embeddings = None
        elif embedding_type == "learnable":
            self.learnable_embeddings = nn.Embedding(self.num_classes, self.embedding_dim)
            with torch.no_grad():
                self.learnable_embeddings.weight.copy_(embeddings)
            self.embeddings = None
        else:
            raise ValueError(f"Unsupported embedding_type: {embedding_type}")

    def forward(self) -> torch.Tensor:
        if self.embedding_type == "learnable":
            return F.normalize(self.learnable_embeddings.weight, dim=1)
        return F.normalize(self.embeddings, dim=1)

    def label_name(self, label_id: int) -> str:
        return self.id_to_label.get(int(label_id), str(int(label_id)))
