"""Train Gazelle semantic retrieval correction."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.utils.common import append_csv_row, ensure_dir, load_yaml, save_json, save_yaml

from gazelle_semantic_retrieval.data.mixed_dataset import MixedGazeSemanticDataset, collate_mixed
from gazelle_semantic_retrieval.eval import DEFAULTS, build_model, evaluate_model, make_loader
from gazelle_semantic_retrieval.losses.dense_alignment_loss import DenseAlignmentLoss
from gazelle_semantic_retrieval.losses.heatmap_loss import HeatmapLoss
from gazelle_semantic_retrieval.losses.retrieval_loss import RetrievalLoss


FIELDS = [
    "epoch",
    "loss",
    "loss_main",
    "loss_final",
    "loss_retrieval",
    "loss_dense",
    "AUC_main",
    "MinL2_main",
    "AvgL2_main",
    "AUC_final",
    "MinL2_final",
    "AvgL2_final",
    "Recall@1",
    "Recall@5",
    "Recall@20",
    "gate_alpha",
    "ORACLE_LABEL_CORRECTION",
    "best_epoch",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def load_config(path: str) -> Dict[str, object]:
    config = DEFAULTS.copy()
    loaded = load_yaml(path) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Config must parse to dict: {path}")
    config.update(loaded)
    return config


def mean(values: List[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def masked_heatmap_loss(loss_fn: HeatmapLoss, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, logits: bool = False) -> torch.Tensor:
    if not bool(mask.any()):
        return pred.new_tensor(0.0)
    return loss_fn(pred[mask], target[mask], logits=logits)


def build_optimizer(model: torch.nn.Module, config: Dict[str, object]) -> torch.optim.Optimizer:
    """Use conservative LR for Gazelle decoder and faster LR for retrieval modules."""

    if bool(config.get("use_param_groups", True)):
        gazelle_params = []
        retrieval_params = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("gazelle."):
                gazelle_params.append(parameter)
            else:
                retrieval_params.append(parameter)
        groups = []
        if gazelle_params:
            groups.append({"params": gazelle_params, "lr": float(config.get("lr_gazelle", 1e-4))})
        if retrieval_params:
            groups.append({"params": retrieval_params, "lr": float(config.get("lr_retrieval", 1e-3))})
        return torch.optim.Adam(groups)
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(config.get("lr", 1e-4)))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = ensure_dir(config["output_dir"])
    ckpt_dir = ensure_dir(output_dir / "checkpoints")
    save_yaml(config, output_dir / "config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)
    optimizer = build_optimizer(model, config)
    heatmap_loss = HeatmapLoss(str(config.get("heatmap_loss", "bce")))
    dense_loss = DenseAlignmentLoss(str(config.get("heatmap_loss", "bce")))
    retrieval_loss = RetrievalLoss()

    train_json = str(config.get("train_json"))
    if not Path(train_json).exists():
        if bool(config.get("allow_semantic_only_fallback", False)):
            fallback = Path(str(config["dataset_root"])) / "semgaze_txt" / "train_semgaze_preprocessed.json"
            print(f"WARNING mixed train json missing, using semantic-only train json: {fallback}")
            train_json = str(fallback)
        else:
            raise FileNotFoundError(
                f"train_json does not exist: {train_json}. "
                "Build the mixed split first, or set allow_semantic_only_fallback=true for debugging only."
            )
    train_loader = DataLoader(
        MixedGazeSemanticDataset(str(config["dataset_root"]), train_json, augment=bool(config.get("augment_train", True))),
        batch_size=int(config.get("batch_size", 32)),
        shuffle=True,
        num_workers=int(config.get("num_workers", 8)),
        collate_fn=collate_mixed,
    )
    val_loader = make_loader(config, str(config["val_json"]))

    mode = str(config.get("mode", "heatmap_guided_retrieval"))
    oracle = mode == "oracle_label_correction" or bool(config.get("oracle", False))
    debug_force_gt_in_topk = bool(config.get("debug_force_gt_in_topk", False))
    if debug_force_gt_in_topk:
        print("WARNING debug_force_gt_in_topk=true: GT labels will be forced into retrieval top-K candidates.")
    best_value = None
    best_epoch = -1

    for epoch in range(1, int(config.get("epochs", 1)) + 1):
        model.train()
        loss_values: List[float] = []
        main_values: List[float] = []
        final_values: List[float] = []
        retr_values: List[float] = []
        dense_values: List[float] = []
        progress = tqdm(train_loader, leave=False)
        for step, batch in enumerate(progress, start=1):
            if int(config.get("train_max_batches", -1)) > 0 and step > int(config.get("train_max_batches", -1)):
                break
            images = batch["images"].to(device)
            gt = batch["gaze_heatmaps"].to(device)
            label_ids = batch["semantic_label_ids"].to(device)
            has_sem = batch["has_semantic_label"].to(device)
            outputs = model(
                images=images,
                head_bboxes=batch["head_bboxes"],
                semantic_label_ids=label_ids,
                force_gt_in_candidates=debug_force_gt_in_topk,
                oracle_label_correction=oracle,
            )
            loss_main = heatmap_loss(outputs["heatmap_main_tensor"], gt)
            loss_final = masked_heatmap_loss(heatmap_loss, outputs["heatmap_final_tensor"], gt, has_sem)
            loss_retr = retrieval_loss(outputs["retrieval_scores"], label_ids, has_sem)
            if outputs.get("gt_label_map_tensor") is not None and bool(has_sem.any()):
                loss_dense_all = masked_heatmap_loss(dense_loss, outputs["gt_label_map_tensor"], gt, has_sem, logits=True)
            else:
                loss_dense_all = gt.new_tensor(0.0)

            if mode == "baseline_debug":
                loss = loss_main
            elif oracle:
                loss = loss_final + float(config.get("lambda_main", 1.0)) * loss_main + float(config.get("lambda_dense", 0.1)) * loss_dense_all
            else:
                loss = (
                    float(config.get("lambda_main", 1.0)) * loss_main
                    + float(config.get("lambda_final", 1.0)) * loss_final
                    + float(config.get("lambda_retrieval", 0.1)) * loss_retr
                    + float(config.get("lambda_dense", 0.1)) * loss_dense_all
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_values.append(float(loss.item()))
            main_values.append(float(loss_main.item()))
            final_values.append(float(loss_final.item()))
            retr_values.append(float(loss_retr.item()))
            dense_values.append(float(loss_dense_all.item()))
            progress.set_postfix_str(f"loss={loss.item():.4f} alpha={model.gate_alpha.item():.4f}")

        metrics, _ = evaluate_model(model, val_loader, device, config, int(config.get("eval_max_batches", -1)))
        row = {
            "epoch": epoch,
            "loss": mean(loss_values),
            "loss_main": mean(main_values),
            "loss_final": mean(final_values),
            "loss_retrieval": mean(retr_values),
            "loss_dense": mean(dense_values),
            **metrics,
            "best_epoch": best_epoch,
        }
        metric_name = str(config.get("best_metric", "MinL2_final"))
        current = float(row.get(metric_name, float("nan")))
        improved = False
        if not math.isnan(current):
            if best_value is None:
                improved = True
            elif str(config.get("best_mode", "min")) == "min" and current < best_value:
                improved = True
            elif str(config.get("best_mode", "min")) == "max" and current > best_value:
                improved = True
        if improved:
            best_value = current
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, ckpt_dir / "best.pt")
            save_json(row, output_dir / "best_metrics.json")
        row["best_epoch"] = best_epoch
        append_csv_row(output_dir / "epoch_log.csv", FIELDS, {field: row.get(field) for field in FIELDS})
        save_json(row, output_dir / "metrics.json")
        torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, ckpt_dir / "latest.pt")
        print(f"epoch={epoch} AUC_final={row['AUC_final']:.4f} MinL2_final={row['MinL2_final']:.4f} Recall@5={row.get('Recall@5', float('nan')):.4f} oracle={row['ORACLE_LABEL_CORRECTION']}")


if __name__ == "__main__":
    main()
