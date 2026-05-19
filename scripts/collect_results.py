"""Collect retrieval experiment metrics into CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = [
    "experiment",
    "AUC_main",
    "MinL2_main",
    "AvgL2_main",
    "AUC_final",
    "MinL2_final",
    "AvgL2_final",
    "delta_MinL2_final_vs_main",
    "delta_AvgL2_final_vs_main",
    "Recall@1",
    "Recall@5",
    "Recall@20",
    "MultiRecall@1",
    "MultiRecall@5",
    "GT_label_rank_mean",
    "gate_alpha",
    "ORACLE_LABEL_CORRECTION",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments-dir", type=str, required=True)
    parser.add_argument("--output-csv", type=str, required=True)
    args = parser.parse_args()
    rows = []
    for exp_dir in sorted(Path(args.experiments_dir).glob("*")):
        metrics_path = exp_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.load(open(metrics_path))
        row = {"experiment": exp_dir.name}
        row.update({field: metrics.get(field) for field in FIELDS if field != "experiment"})
        rows.append(row)
    with Path(args.output_csv).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
