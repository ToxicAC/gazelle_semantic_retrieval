"""Inspect top-K retrieval labels for a few samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--num", type=int, default=10)
    args = parser.parse_args()
    payload = json.load(open(args.predictions))
    predictions = payload.get("predictions", payload)
    for item in predictions[: args.num]:
        print(item.get("image_path"), "gt=", item.get("gt_label"), "rank=", item.get("gt_label_rank"))
        print("topk=", list(zip(item.get("topk_label_names", []), item.get("topk_scores", [])))[:10])


if __name__ == "__main__":
    main()

