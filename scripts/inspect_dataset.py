"""Inspect a mixed retrieval JSON file."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=str, required=True)
    args = parser.parse_args()
    with Path(args.json).open("r") as handle:
        data = json.load(handle)
    has_sem = [bool(s.get("has_semantic_label", int(s.get("semantic_label_id", -1)) >= 0)) for s in data]
    counts = Counter(s.get("semantic_label", "") for s in data if bool(s.get("has_semantic_label", int(s.get("semantic_label_id", -1)) >= 0)))
    gaze_counts = [len(s.get("gaze_norm", [])) for s in data]
    print(f"num_samples={len(data)} semantic={sum(has_sem)} gaze_only={len(data)-sum(has_sem)}")
    print(f"gaze_annotations_min={min(gaze_counts) if gaze_counts else 0} max={max(gaze_counts) if gaze_counts else 0}")
    print(f"top_labels={counts.most_common(20)}")


if __name__ == "__main__":
    main()

