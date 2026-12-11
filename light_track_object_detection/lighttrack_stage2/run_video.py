"""Run the experimental MobileNetV3-Small ROI tracker on a video."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from mobilenet_tracker import MobileNetV3SmallTracker


ROOT = Path(__file__).resolve().parent


def parse_bbox(value: str) -> tuple[int, int, int, int]:
    try:
        coords = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("bbox must be x,y,width,height integers") from exc
    if len(coords) != 4 or coords[2] <= 0 or coords[3] <= 0:
        raise argparse.ArgumentTypeError("bbox must be x,y,width,height with positive size")
    return coords


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track one object with OpenCV CSRT motion and MobileNetV3-Small appearance verification."
    )
    parser.add_argument("--video", type=Path, required=True, help="input video file")
    parser.add_argument("--bbox", type=parse_bbox, help="initial x,y,width,height; omit to draw an ROI")
    parser.add_argument("--embedding-checkpoint", type=Path,
                        help="optional trained checkpoint from training_with_car_tracking_dataset")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2, help="CPU inference threads")
    parser.add_argument("--min-confidence", type=float, default=0.50,
                        help="MobileNet cosine-similarity floor; below it tracking stops (default: 0.50)")
    parser.add_argument("--max-frames", type=int, help="optional frame limit for smoke tests")
    parser.add_argument("--output-csv", type=Path, default=ROOT / "outputs" / "mobilenet_predictions.csv")
    parser.add_argument("--output-video", type=Path, help="optional annotated video output")
    parser.add_argument("--no-display", action="store_true", help="disable preview; requires --bbox")
    return parser


def select_bbox(frame: np.ndarray, provided: tuple[int, int, int, int] | None, no_display: bool) -> tuple[int, int, int, int]:
    if provided is not None:
        return provided
    if no_display:
        raise ValueError("--no-display requires --bbox x,y,width,height")
    selected = cv2.selectROI("Select target, then press ENTER", frame, showCrosshair=True)
    cv2.destroyWindow("Select target, then press ENTER")
    bbox = tuple(int(value) for value in selected)
    if bbox[2] <= 0 or bbox[3] <= 0:
        raise ValueError("No valid ROI selected")
    return bbox


def validate_bbox(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
    x, y, width, height = bbox
    frame_h, frame_w = frame.shape[:2]
    if x < 0 or y < 0 or x + width > frame_w or y + height > frame_h:
        raise ValueError("Selected ROI lies outside the video frame")


def main() -> int:
    args = build_parser().parse_args()
    if not args.video.is_file():
        raise SystemExit(f"Video not found: {args.video}")
    if args.threads < 1:
        raise SystemExit("--threads must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        raise SystemExit("--max-frames must be positive")
    if not 0.0 <= args.min_confidence <= 1.0:
        raise SystemExit("--min-confidence must be between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable; use --device cpu")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.embedding_checkpoint is not None and not args.embedding_checkpoint.is_file():
        raise SystemExit(f"Embedding checkpoint not found: {args.embedding_checkpoint}")
    model_description = "trained MobileNetV3-Small verifier" if args.embedding_checkpoint else "ImageNet-pretrained MobileNetV3-Small verifier"
    print(f"Loading CSRT motion tracker and {model_description}...")
    tracker = MobileNetV3SmallTracker(
        device=device,
        min_confidence=args.min_confidence,
        embedding_checkpoint=args.embedding_checkpoint,
    )

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise SystemExit("Could not read the first video frame")

    try:
        bbox = select_bbox(frame, args.bbox, args.no_display)
        validate_bbox(frame, bbox)
        tracker.initialize(frame, bbox)
    except (ValueError, RuntimeError) as exc:
        capture.release()
        raise SystemExit(str(exc)) from exc

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    if args.output_video:
        args.output_video.parent.mkdir(parents=True, exist_ok=True)
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(args.output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            raise SystemExit(f"Could not create output video: {args.output_video}")

    window_name = "MobileNetV3-Small | q quit | r reselect"
    if not args.no_display:
        scale = min(1.0, 960 / frame.shape[1], 680 / frame.shape[0])
        preview_size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, *preview_size)
    else:
        scale = 1.0
        preview_size = (frame.shape[1], frame.shape[0])

    processed = 0
    lost_frames = 0
    inference_seconds = 0.0
    frame_index = 0
    csv_file = args.output_csv.open("w", newline="", encoding="utf-8")
    rows = csv.writer(csv_file)
    rows.writerow(("frame", "x", "y", "width", "height", "confidence", "status"))

    try:
        while True:
            if frame_index == 0:
                current_bbox = bbox
                confidence = 1.0
                tracking = True
            else:
                start = time.perf_counter()
                result = tracker.update(frame)
                inference_seconds += time.perf_counter() - start
                processed += 1
                current_bbox, confidence, tracking = result.bbox, result.confidence, result.tracking
                if not tracking:
                    lost_frames += 1

            status = "TRACKING" if tracking else "LOST - press r to reselect"
            rows.writerow((frame_index, *current_bbox, f"{confidence:.6f}", status))
            x, y, width, height = current_bbox
            annotated = frame.copy()
            color = (40, 220, 40) if tracking else (0, 0, 255)
            cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
            cv2.putText(annotated, f"CSRT + MobileNetV3-Small | {status} | cosine={confidence:.3f}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
            if writer:
                writer.write(annotated)
            if not args.no_display:
                preview = cv2.resize(annotated, preview_size) if scale < 1.0 else annotated
                cv2.imshow(window_name, preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    try:
                        bbox = select_bbox(frame, None, False)
                        validate_bbox(frame, bbox)
                        tracker.initialize(frame, bbox)
                    except ValueError as exc:
                        print(f"ROI selection skipped: {exc}")
                    else:
                        x, y, width, height = bbox
                        current_bbox = bbox
                        cv2.rectangle(annotated, (x, y), (x + width, y + height), (255, 180, 0), 2)

            frame_index += 1
            if args.max_frames is not None and frame_index >= args.max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break
    finally:
        csv_file.close()
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    measured_fps = processed / inference_seconds if inference_seconds else 0.0
    print(f"Frames processed: {frame_index}/{frame_count or 'unknown'}; lost frames: {lost_frames}")
    print(f"Tracker update speed: {measured_fps:.2f} FPS (inference only)")
    print(f"Predictions: {args.output_csv}")
    if args.output_video:
        print(f"Annotated video: {args.output_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
