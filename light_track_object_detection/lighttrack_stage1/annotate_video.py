"""Create sparse ground-truth boxes for single-object tracking evaluation."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/test4_ground_truth.csv"))
    parser.add_argument("--every", type=int, default=10, help="annotate every Nth frame; include final frame")
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be positive")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        parser.error(f"cannot open video: {args.video}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_ids = list(range(0, total, args.every))
    if total and frame_ids[-1] != total - 1:
        frame_ids.append(total - 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "x", "y", "width", "height"))
        for frame_id in frame_ids:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                print(f"Skipping undecodable frame {frame_id}")
                continue
            cv2.putText(frame, f"Ground truth: frame {frame_id}/{total - 1} (cancel to skip)",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            x, y, width, height = (int(value) for value in cv2.selectROI(
                "Annotate target box", frame, showCrosshair=True, fromCenter=False
            ))
            if width > 0 and height > 0:
                writer.writerow((frame_id, x, y, width, height))
            else:
                print(f"Skipped frame {frame_id}")
    capture.release()
    cv2.destroyAllWindows()
    print(f"Ground-truth boxes saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
