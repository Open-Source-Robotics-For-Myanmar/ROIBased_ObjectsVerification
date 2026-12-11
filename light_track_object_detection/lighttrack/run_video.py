"""Run the official LightTrack-Mobile single-object tracker on a video."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from easydict import EasyDict


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
DEFAULT_CHECKPOINT = UPSTREAM / "snapshot" / "LightTrackM" / "LightTrackM.pth"
ARCHITECTURE = "back_04502514044521042540+cls_211000022+reg_100000111_ops_32"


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
        description="Track one user-selected object with the official LightTrack-Mobile checkpoint."
    )
    parser.add_argument("--video", type=Path, required=True, help="input video file")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--bbox", type=parse_bbox, help="initial x,y,width,height; omit to draw an ROI")
    parser.add_argument("--dataset-config", default="VOT2019", help="LightTrack test-config key")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2, help="CPU inference threads")
    parser.add_argument("--max-frames", type=int, help="optional frame limit for smoke tests")
    parser.add_argument("--output-csv", type=Path, default=ROOT / "outputs" / "predictions.csv")
    parser.add_argument("--output-video", type=Path, help="optional annotated video output")
    parser.add_argument("--no-display", action="store_true", help="disable preview window; requires --bbox")
    parser.add_argument("--window-influence", type=float, help="override tracker window influence")
    parser.add_argument("--penalty-k", type=float, help="override tracker scale/aspect penalty")
    parser.add_argument("--lr", type=float, help="override tracker box update rate")
    return parser


def select_initial_bbox(frame: np.ndarray, args: argparse.Namespace) -> tuple[int, int, int, int]:
    if args.bbox is not None:
        return args.bbox
    if args.no_display:
        raise ValueError("--no-display requires an initial --bbox x,y,width,height")
    selected = cv2.selectROI("Select target, then press ENTER", frame, showCrosshair=True)
    cv2.destroyWindow("Select target, then press ENTER")
    bbox = tuple(int(value) for value in selected)
    if bbox[2] <= 0 or bbox[3] <= 0:
        raise ValueError("No valid ROI selected")
    return bbox


def main() -> int:
    args = build_parser().parse_args()
    if not args.video.is_file():
        raise SystemExit(f"Video not found: {args.video}")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    if args.max_frames is not None and args.max_frames < 1:
        raise SystemExit("--max-frames must be positive")
    if args.threads < 1:
        raise SystemExit("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable; use --device cpu")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    sys.path.insert(0, str(UPSTREAM))
    from lib.models.models import LightTrackM_Subnet
    from lib.tracker.lighttrack import Lighttrack
    from lib.utils.utils import load_pretrain, cxy_wh_2_rect

    model = LightTrackM_Subnet(ARCHITECTURE, stride=16).to(device)
    model = load_pretrain(model, str(args.checkpoint), print_unuse=False)
    model.eval()

    info = EasyDict(arch="LightTrackM_Subnet", dataset=args.dataset_config, epoch_test=False, stride=16)
    tracker = Lighttrack(info, even=0)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frame_limit = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first_bgr = capture.read()
    if not ok:
        capture.release()
        raise SystemExit("Could not read the first video frame")

    bbox = select_initial_bbox(first_bgr, args)
    x, y, width, height = bbox
    if x < 0 or y < 0 or x + width > first_bgr.shape[1] or y + height > first_bgr.shape[0]:
        capture.release()
        raise SystemExit("Initial bbox lies outside the first frame")

    initial_pos = np.array([x + width / 2.0, y + height / 2.0], dtype=np.float32)
    initial_size = np.array([width, height], dtype=np.float32)
    first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        state = tracker.init(first_rgb, initial_pos, initial_size, model)
    for key in ("window_influence", "penalty_k", "lr"):
        value = getattr(args, key)
        if value is not None:
            setattr(state["p"], key, value)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    if args.output_video:
        args.output_video.parent.mkdir(parents=True, exist_ok=True)
        height_px, width_px = first_bgr.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.output_video), fourcc, source_fps, (width_px, height_px))
        if not writer.isOpened():
            capture.release()
            raise SystemExit(f"Could not create output video: {args.output_video}")
    else:
        writer = None

    window_name = "LightTrack — q quit | r reselect"
    if not args.no_display:
        preview_scale = min(1.0, 960 / first_bgr.shape[1], 680 / first_bgr.shape[0])
        preview_size = (
            max(1, round(first_bgr.shape[1] * preview_scale)),
            max(1, round(first_bgr.shape[0] * preview_scale)),
        )
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, *preview_size)

    elapsed = 0.0
    processed = 0
    frame_index = 0
    current_bgr = first_bgr
    csv_file = args.output_csv.open("w", newline="", encoding="utf-8")
    rows = csv.writer(csv_file)
    rows.writerow(("frame", "x", "y", "width", "height", "confidence"))

    try:
        while True:
            if frame_index == 0:
                current_bbox = bbox
                confidence = 1.0
            else:
                frame_rgb = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2RGB)
                start = time.perf_counter()
                with torch.inference_mode():
                    state = tracker.track(state, frame_rgb)
                elapsed += time.perf_counter() - start
                processed += 1
                current_bbox = tuple(int(round(value)) for value in cxy_wh_2_rect(state["target_pos"], state["target_sz"]))
                confidence = float(np.max(state.get("cls_score", np.array([np.nan]))))

            rows.writerow((frame_index, *current_bbox, f"{confidence:.6f}"))
            x, y, w, h = current_bbox
            annotated = current_bgr.copy()
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (40, 220, 40), 2)
            fps = processed / elapsed if elapsed > 0 else 0.0
            cv2.putText(annotated, f"LightTrack-Mobile  {fps:.1f} FPS  score={confidence:.2f}",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            if writer:
                writer.write(annotated)
            if not args.no_display:
                preview = cv2.resize(annotated, preview_size) if preview_scale < 1.0 else annotated
                cv2.imshow(window_name, preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    new_bbox = select_initial_bbox(current_bgr, args)
                    x, y, w, h = new_bbox
                    pos = np.array([x + w / 2.0, y + h / 2.0], dtype=np.float32)
                    size = np.array([w, h], dtype=np.float32)
                    with torch.inference_mode():
                        state = tracker.init(cv2.cvtColor(current_bgr, cv2.COLOR_BGR2RGB), pos, size, model)
                    for key_name in ("window_influence", "penalty_k", "lr"):
                        value = getattr(args, key_name)
                        if value is not None:
                            setattr(state["p"], key_name, value)

            frame_index += 1
            if args.max_frames is not None and frame_index >= args.max_frames:
                break
            ok, current_bgr = capture.read()
            if not ok:
                break
    finally:
        csv_file.close()
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    measured_fps = processed / elapsed if elapsed > 0 else 0.0
    print(f"Frames processed: {frame_index}/{frame_limit or 'unknown'}")
    print(f"Tracker inference speed: {measured_fps:.2f} FPS ({elapsed / max(processed, 1) * 1000:.1f} ms/frame)")
    print(f"Predictions: {args.output_csv}")
    if args.output_video:
        print(f"Annotated video: {args.output_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
