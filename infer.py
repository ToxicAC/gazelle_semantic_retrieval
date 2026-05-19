"""Single-image inference wrapper for retrieval correction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from gazelle_semantic_retrieval.visualize import run_single_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--head-bboxes", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()
    run_single_image(args.config, args.checkpoint, args.image, args.head_bboxes, args.output_dir)


if __name__ == "__main__":
    main()
