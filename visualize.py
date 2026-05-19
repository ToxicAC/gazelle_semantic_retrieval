# Adapted from: gaze_text_align/utils/visualization.py
# Reference: gazelle-main/gazelle/utils.py
"""Visualize semantic retrieval correction maps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gaze_text_align.datasets.gazefollow_text import build_gazelle_transform
from gaze_text_align.utils.common import ensure_dir
from gaze_text_align.utils.env import ensure_repo_paths

from gazelle_semantic_retrieval.data.mixed_dataset import MixedGazeSemanticDataset, collate_mixed
from gazelle_semantic_retrieval.eval import build_model, load_checkpoint, load_config
from gazelle_semantic_retrieval.metrics.gaze_metrics import heatmap_l2_one

ensure_repo_paths()
from gazelle.utils import visualize_heatmap  # noqa: E402


def _to_pil_image(image_tensor: torch.Tensor) -> Image.Image:
    image = image_tensor.detach().cpu().clone()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = (image * std + mean).clamp(0, 1)
    return Image.fromarray((image.permute(1, 2, 0).numpy() * 255).astype(np.uint8))


def peak_xy(heatmap: torch.Tensor, width: int, height: int) -> tuple[float, float]:
    idx = int(heatmap.detach().cpu().flatten().argmax().item())
    h, w = heatmap.shape[-2:]
    return ((idx % w + 0.5) / w * width, (idx // w + 0.5) / h * height)


def draw_points(image: Image.Image, points, color: str) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for x, y in points:
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color, outline=color)
    return out


def draw_label(image: Image.Image, lines: Sequence[str]) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    width = max(160, max(len(line) for line in lines) * 8)
    height = 18 + len(lines) * 16
    draw.rectangle([4, 4, width + 10, height], fill=(0, 0, 0, 190))
    for idx, line in enumerate(lines):
        draw.text((9, 9 + idx * 16), line, fill="white")
    return out


def save_panel(
    image_tensor: torch.Tensor,
    bbox_norm: Sequence[float],
    gt_points_norm: torch.Tensor,
    maps: list[tuple[str, torch.Tensor]],
    output_path: Path,
    lines: Sequence[str],
) -> None:
    image = _to_pil_image(image_tensor)
    width, height = image.size
    gt_points = [(float(p[0]) * width, float(p[1]) * height) for p in gt_points_norm]
    panels = []
    for name, heatmap in maps:
        overlay = visualize_heatmap(image, heatmap.detach().cpu(), bbox_norm)
        overlay = draw_points(overlay, gt_points, "red")
        overlay = draw_points(overlay, [peak_xy(heatmap, width, height)], "yellow")
        panels.append(draw_label(overlay, [name, *lines]))
    merged = Image.new("RGBA", (panels[0].width * len(panels), panels[0].height))
    for idx, panel in enumerate(panels):
        merged.paste(panel, (idx * panel.width, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.convert("RGB").save(output_path)


def parse_bboxes(text: str) -> list[list[int]]:
    boxes = []
    for item in text.split(";"):
        if item.strip():
            coords = [int(v) for v in item.split(",")]
            if len(coords) != 4:
                raise ValueError("head bbox must be xmin,ymin,xmax,ymax")
            boxes.append(coords)
    return boxes


def run_single_image(config_path: str, checkpoint: str, image_path: str, head_bboxes: str, output_dir: str) -> None:
    config = load_config(config_path)
    output_dir = ensure_dir(output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)
    load_checkpoint(model, checkpoint)
    model.eval()
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    boxes = parse_bboxes(head_bboxes)
    bboxes_norm = [[[x1 / width, y1 / height, x2 / width, y2 / height] for x1, y1, x2, y2 in boxes]]
    image_tensor = build_gazelle_transform()(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor, bboxes_norm)
    summaries = []
    for idx, bbox in enumerate(bboxes_norm[0]):
        h_main = outputs["heatmap_main"][0][idx].detach().cpu()
        h_final = outputs["heatmap_final"][0][idx].detach().cpu()
        prior = torch.sigmoid(outputs["semantic_prior"][0][idx].detach().cpu())
        top_ids = outputs["topk_label_ids"][idx].detach().cpu().tolist()
        save_panel(
            image_tensor[0].detach().cpu(),
            bbox,
            torch.zeros((0, 2)),
            [("H_main", h_main), ("S_prior", prior), ("H_final", h_final)],
            output_dir / f"head_{idx:02d}.jpg",
            [", ".join(model.label_name(i) for i in top_ids[:3]), f"alpha={model.gate_alpha.item():.3f}"],
        )
        summaries.append({"head_id": idx, "topk_label_ids": top_ids, "topk_label_names": [model.label_name(i) for i in top_ids], "gate_alpha": float(model.gate_alpha.detach().cpu())})
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summaries, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-json", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, {"test_json": args.test_json})
    output_dir = ensure_dir(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, device)
    load_checkpoint(model, args.checkpoint)
    model.eval()
    loader = DataLoader(
        MixedGazeSemanticDataset(str(config["dataset_root"]), args.test_json, augment=False),
        batch_size=1,
        shuffle=False,
        collate_fn=collate_mixed,
    )
    summaries = []
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if idx >= args.num_samples:
                break
            outputs = model(batch["images"].to(device), batch["head_bboxes"], batch["semantic_label_ids"].to(device))
            h_main = outputs["heatmap_main_tensor"][0].detach().cpu()
            h_final = outputs["heatmap_final_tensor"][0].detach().cpu()
            prior = torch.sigmoid(outputs["semantic_prior_tensor"][0].detach().cpu())
            gt_map = torch.sigmoid(outputs["gt_label_map_tensor"][0].detach().cpu())
            top_ids = outputs["topk_label_ids"][0].detach().cpu().tolist()
            top_scores = outputs["topk_dense_scores"][0].detach().cpu().tolist()
            top_maps = [(f"S_{model.label_name(label_id)}", torch.sigmoid(outputs["topk_label_maps"][0, j].detach().cpu())) for j, label_id in enumerate(top_ids[:5])]
            maps = [("H_main", h_main), ("S_gt", gt_map), *top_maps, ("S_prior", prior), ("H_final", h_final)]
            points = batch["gaze_points_norm"][0]
            _, main_l2 = heatmap_l2_one(h_main, points)
            _, final_l2 = heatmap_l2_one(h_final, points)
            sorted_ids = outputs["retrieval_scores"][0].detach().cpu().argsort(descending=True)
            gt_id = int(batch["semantic_label_ids"][0].item())
            rank_pos = (sorted_ids == gt_id).nonzero(as_tuple=False)
            gt_rank = int(rank_pos[0, 0].item()) + 1 if len(rank_pos) else None
            save_panel(
                batch["images"][0],
                batch["head_bbox_norm"][0].tolist(),
                points,
                maps,
                output_dir / f"sample_{idx:03d}.jpg",
                [f"gt={batch['semantic_labels'][0]}", f"rank={gt_rank}", f"alpha={model.gate_alpha.item():.3f}"],
            )
            summaries.append(
                {
                    "image_path": batch["image_paths"][0],
                    "topk_label_ids": top_ids,
                    "topk_label_names": [model.label_name(i) for i in top_ids],
                    "topk_scores": [float(x) for x in top_scores],
                    "gt_label": batch["semantic_labels"][0],
                    "gt_label_rank": gt_rank,
                    "main_pred": peak_xy(h_main, batch["widths"][0], batch["heights"][0]),
                    "final_pred": peak_xy(h_final, batch["widths"][0], batch["heights"][0]),
                    "main_l2": main_l2,
                    "final_l2": final_l2,
                    "gate_alpha": float(model.gate_alpha.detach().cpu()),
                }
            )
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summaries, handle, indent=2)
    print(f"saved {len(summaries)} visualizations to {output_dir}")


if __name__ == "__main__":
    main()
