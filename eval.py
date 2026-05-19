"""Evaluate Gazelle semantic retrieval correction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.utils.common import ensure_dir, load_yaml, save_json
from gaze_text_align.utils.eval import evaluate_grouped_heatmaps

from gazelle_semantic_retrieval.data.mixed_dataset import MixedGazeSemanticDataset, collate_mixed
from gazelle_semantic_retrieval.metrics.gaze_metrics import correction_diagnostics, grouped_from_tensor
from gazelle_semantic_retrieval.metrics.retrieval_metrics import retrieval_metrics
from gazelle_semantic_retrieval.models.retrieval_model import GazelleSemanticRetrievalModel


DEFAULTS = {
    "mode": "heatmap_guided_retrieval",
    "dataset_root": "/mnt/hdd/Dataset/gaze/gazefollow_extended",
    "train_json": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/train_mixed_retrieval_preprocessed.json",
    "val_json": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/val_semgaze_preprocessed.json",
    "test_json": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/test_semgaze_preprocessed.json",
    "vocab": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/vocabulary_semgaze.json",
    "clip_text_embeddings": "/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/clip_semantic_text_embeddings.pt",
    "backbone": "gazelle_dinov2_vitb14",
    "freeze_backbone": True,
    "head_prompt_mode": "early",
    "gazelle_ckpt": None,
    "embedding_type": "clip",
    "top_k": 20,
    "retrieval_temperature": 1.0,
    "alpha_init": 0.0,
    "batch_size": 32,
    "num_workers": 8,
    "lr": 1e-4,
    "lr_gazelle": 1e-4,
    "lr_retrieval": 1e-3,
    "use_param_groups": True,
    "debug_force_gt_in_topk": False,
    "allow_semantic_only_fallback": False,
    "eval_max_batches": -1,
    "output_dir": "./experiments_retrieval/debug",
}


def load_config(config_path: str | None, overrides: dict | None = None) -> Dict[str, object]:
    config = DEFAULTS.copy()
    if config_path:
        loaded = load_yaml(config_path) or {}
        if not isinstance(loaded, dict):
            raise TypeError(f"Config must parse to a dict: {config_path}")
        config.update(loaded)
    if overrides:
        for key, value in overrides.items():
            if value not in {None, ""}:
                config[key] = value
    return config


def build_model(config: Dict[str, object], device: torch.device) -> GazelleSemanticRetrievalModel:
    model = GazelleSemanticRetrievalModel(
        vocab=str(config["vocab"]),
        clip_text_embeddings=str(config["clip_text_embeddings"]),
        backbone=str(config.get("backbone", "gazelle_dinov2_vitb14")),
        freeze_backbone=bool(config.get("freeze_backbone", True)),
        head_prompt_mode=str(config.get("head_prompt_mode", "early")),
        gazelle_ckpt=str(config["gazelle_ckpt"]) if config.get("gazelle_ckpt") else None,
        embedding_type=str(config.get("embedding_type", "clip")),
        top_k=int(config.get("top_k", 20)),
        retrieval_temperature=float(config.get("retrieval_temperature", 1.0)),
        alpha_init=float(config.get("alpha_init", 0.0)),
    )
    return model.to(device)


def load_checkpoint(model: torch.nn.Module, checkpoint: str) -> dict:
    payload = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(payload.get("model", payload), strict=True)
    return payload if isinstance(payload, dict) else {}


def make_loader(config: Dict[str, object], json_path: str, shuffle: bool = False) -> DataLoader:
    dataset = MixedGazeSemanticDataset(str(config["dataset_root"]), json_path, augment=False)
    return DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 32)),
        shuffle=shuffle,
        num_workers=int(config.get("num_workers", 8)),
        collate_fn=collate_mixed,
    )


@torch.no_grad()
def evaluate_model(
    model: GazelleSemanticRetrievalModel,
    loader: DataLoader,
    device: torch.device,
    config: Dict[str, object],
    max_batches: int = -1,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    model.eval()
    mode = str(config.get("mode", "heatmap_guided_retrieval"))
    oracle = mode == "oracle_label_correction" or bool(config.get("oracle", False))

    main_grouped: List = []
    final_grouped: List = []
    prior_grouped: List = []
    gt_grouped: List = []
    gaze_groups: List = []
    heights: List[int] = []
    widths: List[int] = []
    all_scores = []
    all_labels = []
    all_masks = []
    all_multi = []
    all_main_tensor = []
    all_final_tensor = []
    all_points = []
    predictions = []

    for batch_idx, batch in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        images = batch["images"].to(device)
        label_ids = batch["semantic_label_ids"].to(device)
        has_sem = batch["has_semantic_label"].to(device)
        outputs = model(
            images=images,
            head_bboxes=batch["head_bboxes"],
            semantic_label_ids=label_ids,
            force_gt_in_candidates=False,
            oracle_label_correction=oracle,
        )

        main_grouped.extend(outputs["heatmap_main"])
        final_grouped.extend(outputs["heatmap_final"])
        prior_grouped.extend(grouped_from_tensor(outputs["semantic_prior_tensor"], sigmoid=True))
        if outputs.get("gt_label_map_tensor") is not None:
            gt_grouped.extend(grouped_from_tensor(outputs["gt_label_map_tensor"], sigmoid=True))
        gaze_groups.extend(batch["gazes_norm_grouped"])
        heights.extend(batch["heights"])
        widths.extend(batch["widths"])
        all_scores.append(outputs["retrieval_scores"].detach().cpu())
        all_labels.append(batch["semantic_label_ids"].detach().cpu())
        all_masks.append(batch["has_semantic_label"].detach().cpu())
        all_multi.extend(batch["semantic_multi_label_ids_eval"])
        all_main_tensor.append(outputs["heatmap_main_tensor"].detach().cpu())
        all_final_tensor.append(outputs["heatmap_final_tensor"].detach().cpu())
        all_points.extend(batch["gaze_points_norm"])

        topk_scores = outputs["topk_dense_scores"].detach().cpu()
        topk_ids = outputs["topk_label_ids"].detach().cpu()
        sorted_rank = outputs["retrieval_scores"].detach().cpu().argsort(dim=1, descending=True)
        for i, path in enumerate(batch["image_paths"]):
            gt_id = int(batch["semantic_label_ids"][i].item())
            rank_pos = (sorted_rank[i] == gt_id).nonzero(as_tuple=False) if gt_id >= 0 else []
            predictions.append(
                {
                    "image_path": path,
                    "gt_label": batch["semantic_labels"][i],
                    "gt_label_id": gt_id,
                    "gt_label_rank": int(rank_pos[0, 0].item()) + 1 if len(rank_pos) else None,
                    "topk_label_ids": [int(x) for x in topk_ids[i].tolist()],
                    "topk_label_names": [model.label_name(int(x)) for x in topk_ids[i].tolist()],
                    "topk_scores": [float(x) for x in topk_scores[i].tolist()],
                    "gate_alpha": float(model.gate_alpha.detach().cpu().item()),
                }
            )

    main_metrics = evaluate_grouped_heatmaps(main_grouped, gaze_groups, heights, widths)
    final_metrics = evaluate_grouped_heatmaps(final_grouped, gaze_groups, heights, widths)
    metrics = {
        "AUC_main": main_metrics["AUC"],
        "MinL2_main": main_metrics["Min L2"],
        "AvgL2_main": main_metrics["Avg L2"],
        "AUC_final": final_metrics["AUC"],
        "MinL2_final": final_metrics["Min L2"],
        "AvgL2_final": final_metrics["Avg L2"],
        "delta_MinL2_final_vs_main": final_metrics["Min L2"] - main_metrics["Min L2"],
        "delta_AvgL2_final_vs_main": final_metrics["Avg L2"] - main_metrics["Avg L2"],
        "gate_alpha": float(model.gate_alpha.detach().cpu().item()),
        "ORACLE_LABEL_CORRECTION": bool(oracle),
    }

    if gt_grouped:
        gt_metrics = evaluate_grouped_heatmaps(gt_grouped, gaze_groups, heights, widths)
        metrics.update({"S_gt_AUC": gt_metrics["AUC"], "S_gt_MinL2": gt_metrics["Min L2"], "S_gt_AvgL2": gt_metrics["Avg L2"]})
    else:
        metrics.update({"S_gt_AUC": float("nan"), "S_gt_MinL2": float("nan"), "S_gt_AvgL2": float("nan")})

    prior_metrics = evaluate_grouped_heatmaps(prior_grouped, gaze_groups, heights, widths)
    metrics.update({"S_prior_AUC": prior_metrics["AUC"], "S_prior_MinL2": prior_metrics["Min L2"], "S_prior_AvgL2": prior_metrics["Avg L2"]})

    if all_scores:
        metrics.update(retrieval_metrics(torch.cat(all_scores), torch.cat(all_labels), all_multi, torch.cat(all_masks)))
        metrics.update(correction_diagnostics(torch.cat(all_main_tensor), torch.cat(all_final_tensor), all_points))
    return metrics, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-json", type=str, default="")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--eval-max-batches", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, {"test_json": args.test_json, "output_dir": args.output_dir, "eval_max_batches": args.eval_max_batches})
    output_dir = ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)
    load_checkpoint(model, args.checkpoint)
    loader = make_loader(config, str(config["test_json"]))
    metrics, predictions = evaluate_model(model, loader, device, config, int(config.get("eval_max_batches", -1)))
    save_json(metrics, output_dir / "metrics.json")
    save_json({"predictions": predictions}, output_dir / "predictions.json")
    print(f"AUC_final={metrics['AUC_final']:.4f} MinL2_final={metrics['MinL2_final']:.4f} oracle={metrics['ORACLE_LABEL_CORRECTION']}")


if __name__ == "__main__":
    main()
