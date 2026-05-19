"""Check dataset and semantic retrieval artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def load_json(path: Path):
    with path.open("r") as handle:
        return json.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--semgaze-json-dir", type=str, required=True)
    parser.add_argument("--vocab", type=str, required=True)
    parser.add_argument("--clip-text-embeddings", type=str, required=True)
    parser.add_argument("--mixed-train-json", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root)
    json_dir = Path(args.semgaze_json_dir)
    for path in [root / "train_annotations_release.txt", json_dir / "train_semgaze_preprocessed.json", json_dir / "val_semgaze_preprocessed.json", json_dir / "test_semgaze_preprocessed.json", Path(args.vocab), Path(args.clip_text_embeddings)]:
        if not path.exists():
            raise FileNotFoundError(path)
    train = load_json(json_dir / "train_semgaze_preprocessed.json")
    val = load_json(json_dir / "val_semgaze_preprocessed.json")
    test = load_json(json_dir / "test_semgaze_preprocessed.json")
    vocab = load_json(Path(args.vocab))
    emb = torch.load(args.clip_text_embeddings, map_location="cpu")["text_embeddings"]
    print(f"semgaze_train={len(train)} semgaze_val={len(val)} semgaze_test={len(test)}")
    print(f"vocab_classes={len(vocab.get('id_to_label', {}))} other_id={vocab.get('other_id')}")
    print(f"clip_text_embeddings={tuple(emb.shape)}")
    print(f"test_gaze_annotations_minmax={min(len(s.get('gaze_norm', [])) for s in test)}-{max(len(s.get('gaze_norm', [])) for s in test)}")
    if args.mixed_train_json:
        mixed_path = Path(args.mixed_train_json)
        if not mixed_path.exists():
            raise FileNotFoundError(mixed_path)
        mixed = load_json(mixed_path)
        semantic_count = sum(
            1
            for sample in mixed
            if bool(sample.get("has_semantic_label", int(sample.get("semantic_label_id", -1)) >= 0))
        )
        gaze_only_count = len(mixed) - semantic_count
        print(f"mixed_train_count={len(mixed)}")
        print(f"semantic_count={semantic_count}")
        print(f"gaze_only_count={gaze_only_count}")


if __name__ == "__main__":
    main()
