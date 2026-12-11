"""Evaluate tracker CSV boxes against independently annotated ground truth."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_boxes(path: Path) -> dict[int, tuple[float, float, float, float]]:
    with path.open(newline="", encoding="utf-8") as file:
        return {
            int(row["frame"]): tuple(float(row[key]) for key in ("x", "y", "width", "height"))
            for row in csv.DictReader(file)
        }


def iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    intersection_width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    intersection_height = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = intersection_width * intersection_height
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True,
                        help="one or more run_video.py prediction CSV files")
    args = parser.parse_args()
    ground_truth = load_boxes(args.ground_truth)
    if not ground_truth:
        parser.error("ground-truth file contains no boxes")

    for prediction_path in args.predictions:
        predictions = load_boxes(prediction_path)
        common_frames = sorted(ground_truth.keys() & predictions.keys())
        if not common_frames:
            print(f"{prediction_path}: no shared frame numbers")
            continue
        scores = [iou(ground_truth[frame], predictions[frame]) for frame in common_frames]
        mean_iou = sum(scores) / len(scores)
        success = sum(score >= 0.5 for score in scores) / len(scores)
        print(f"{prediction_path}: frames={len(scores)}, mean_IoU={mean_iou:.4f}, success@0.5={success:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
