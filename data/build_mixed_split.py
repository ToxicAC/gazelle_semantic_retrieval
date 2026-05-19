# Reference: semgaze_data/gazefollow/train_annotations_new.txt
# Reference: gazelle-main/data_prep/preprocess_gazefollow.py
"""Build mixed train split: SemGaze train plus gaze-only GazeFollow remainder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def load_json(path: str | Path):
    with Path(path).open("r") as handle:
        return json.load(handle)


def save_json(data, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)


def sample_key(sample: dict) -> tuple[str, int]:
    return str(sample["path"]), int(sample.get("head_id", -1))


def parse_raw_train_line(line: str, dataset_root: Path) -> dict | None:
    parts = line.strip().split(",")
    if len(parts) < 15:
        return None
    path = parts[0]
    head_id = int(float(parts[1]))
    inout = int(float(parts[14]))
    if inout == -1:
        return None
    image_path = dataset_root / path
    if not image_path.exists():
        return None
    with Image.open(image_path) as image:
        width, height = image.size
    body_x, body_y, body_w, body_h = [float(v) for v in parts[2:6]]
    eye_x_norm, eye_y_norm = float(parts[6]), float(parts[7])
    gaze_x_norm, gaze_y_norm = float(parts[8]), float(parts[9])
    bbox = [float(v) for v in parts[10:14]]
    body_bbox = [body_x * width, body_y * height, body_w * width, body_h * height]
    eye = [eye_x_norm * width, eye_y_norm * height]
    gaze = [[gaze_x_norm * width, gaze_y_norm * height]]
    return {
        "path": path,
        "width": width,
        "height": height,
        "head_id": head_id,
        "bbox": bbox,
        "bbox_norm": [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height],
        "body_bbox": body_bbox,
        "body_bbox_norm": [body_x, body_y, body_w, body_h],
        "eye": eye,
        "eye_norm": [eye_x_norm, eye_y_norm],
        "gaze": gaze,
        "gaze_norm": [[gaze_x_norm, gaze_y_norm]],
        "inout": inout,
        "has_semantic_label": False,
        "semantic_label": "",
        "semantic_label_id": -1,
        "semantic_multi_label_ids_eval": [],
        "is_other": False,
        "semantic_source": "gazefollow_train_unlabeled",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--semgaze-json-dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    json_dir = Path(args.semgaze_json_dir)
    train_sem = load_json(json_dir / "train_semgaze_preprocessed.json")
    val_sem = load_json(json_dir / "val_semgaze_preprocessed.json")
    train_keys = {sample_key(sample) for sample in train_sem}
    val_keys = {sample_key(sample) for sample in val_sem}
    used = train_keys | val_keys

    gaze_only = []
    raw_train_valid_count = 0
    with (dataset_root / "train_annotations_release.txt").open("r") as handle:
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) < 15:
                continue
            path = parts[0]
            head_id = int(float(parts[1]))
            inout = int(float(parts[14]))
            if inout == -1:
                continue
            raw_train_valid_count += 1
            # Avoid opening images for samples that SemGaze train/val already uses.
            if (path, head_id) in used:
                continue
            sample = parse_raw_train_line(line, dataset_root)
            if sample is None:
                continue
            gaze_only.append(sample)

    gaze_only_keys = {sample_key(sample) for sample in gaze_only}
    overlap = gaze_only_keys & used
    if overlap:
        raise RuntimeError(f"gaze_only overlaps SemGaze train/val by {len(overlap)} samples")

    for sample in train_sem:
        sample["has_semantic_label"] = True
    mixed = train_sem + gaze_only
    save_json(mixed, args.output)
    print(f"semgaze_train={len(train_sem)}")
    print(f"semgaze_val={len(val_sem)}")
    print(f"raw_train_valid={raw_train_valid_count}")
    print(f"gaze_only={len(gaze_only)}")
    print(f"mixed={len(mixed)}")
    print("overlap_gaze_only_semgaze=0")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
