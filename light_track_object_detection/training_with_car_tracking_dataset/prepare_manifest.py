"""Convert LaSOT and BDD100K tracking annotations to a common CSV manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
COLUMNS = ("image", "x", "y", "width", "height", "track_id", "video_id", "frame_index", "category")


def normalized_category(value: str) -> str:
    return value.strip().lower().replace(" ", "_")


def read_binary_labels(path: Path, expected_count: int) -> list[int] | None:
    if not path.exists():
        return None
    values = [int(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(values) != expected_count:
        raise ValueError(f"{path} has {len(values)} labels but expected {expected_count}")
    return values


def lasot_rows(root: Path, allowed_categories: set[str], minimum_track_frames: int,
               frame_stride: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for groundtruth in sorted(root.glob("**/groundtruth.txt")):
        sequence_dir = groundtruth.parent
        image_dir = sequence_dir / "img"
        images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES) if image_dir.is_dir() else []
        if not images:
            continue
        boxes = [line.strip().split(",") for line in groundtruth.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(images) != len(boxes):
            raise ValueError(f"Frame/box count mismatch in {sequence_dir}: {len(images)} images vs {len(boxes)} boxes")
        category = normalized_category(sequence_dir.parent.name)
        if allowed_categories and category not in allowed_categories:
            continue
        absent = read_binary_labels(sequence_dir / "absent.label", len(images))
        out_of_view = read_binary_labels(sequence_dir / "out_of_view.label", len(images))
        sequence_rows: list[dict[str, Any]] = []
        video_id = f"lasot:{sequence_dir.parent.name}/{sequence_dir.name}"
        for frame_index, (image_path, parts) in enumerate(zip(images, boxes)):
            if frame_index % frame_stride:
                continue
            if len(parts) != 4:
                raise ValueError(f"Expected x,y,width,height in {groundtruth}, line {frame_index + 1}")
            if (absent and absent[frame_index]) or (out_of_view and out_of_view[frame_index]):
                continue
            x, y, width, height = (float(part) for part in parts)
            if width <= 1 or height <= 1:
                continue
            sequence_rows.append({
                "image": str(image_path.resolve()), "x": x, "y": y,
                "width": width, "height": height, "track_id": video_id,
                "video_id": video_id, "frame_index": frame_index, "category": category,
            })
        if len(sequence_rows) >= minimum_track_frames:
            rows.extend(sequence_rows)
    return rows


def bdd_image_path(images_root: Path, video_name: str, frame_index: int, pattern: str) -> Path:
    relative = pattern.format(video=video_name, frame=frame_index)
    return images_root / relative


def bdd_rows(
    labels_path: Path,
    images_root: Path,
    allowed_categories: set[str],
    minimum_track_frames: int,
    frame_pattern: str,
    frame_stride: int,
) -> list[dict[str, Any]]:
    videos = json.loads(labels_path.read_text(encoding="utf-8"))
    if not isinstance(videos, list):
        raise ValueError("BDD tracking JSON must contain a list of videos")
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for video in videos:
        video_name = str(video.get("name") or video.get("videoName") or "")
        if not video_name:
            continue
        video_id = f"bdd:{video_name}"
        for frame in video.get("frames", []):
            frame_index = int(frame.get("frameIndex", frame.get("frame_index", -1)))
            if frame_index < 0 or frame_index % frame_stride:
                continue
            image_path = bdd_image_path(images_root, video_name, frame_index, frame_pattern)
            for obj in frame.get("objects", []):
                category = normalized_category(str(obj.get("category", "")))
                if allowed_categories and category not in allowed_categories:
                    continue
                track_number = obj.get("id", obj.get("track_id"))
                box = obj.get("box2d", obj.get("bbox"))
                if track_number is None or not isinstance(box, dict):
                    continue
                try:
                    x1 = float(box.get("x1", box.get("x")))
                    y1 = float(box.get("y1", box.get("y")))
                    x2 = float(box.get("x2", x1 + float(box.get("width", 0))))
                    y2 = float(box.get("y2", y1 + float(box.get("height", 0))))
                except (TypeError, ValueError):
                    continue
                width, height = x2 - x1, y2 - y1
                if width <= 1 or height <= 1 or not image_path.is_file():
                    continue
                track_id = f"{video_id}:{track_number}"
                row = {
                    "image": str(image_path.resolve()), "x": x1, "y": y1,
                    "width": width, "height": height, "track_id": track_id,
                    "video_id": video_id, "frame_index": frame_index, "category": category,
                }
                rows.append(row)
                counts[track_id] = counts.get(track_id, 0) + 1
    return [row for row in rows if counts[row["track_id"]] >= minimum_track_frames]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lasot-root", type=Path, help="LaSOT train root containing category/sequence folders")
    parser.add_argument("--bdd-labels", type=Path, help="BDD100K MOT train JSON annotation file")
    parser.add_argument("--bdd-images-root", type=Path, help="extracted BDD MOT frames root")
    parser.add_argument("--bdd-frame-pattern", default="{video}/{frame:06d}.jpg",
                        help="relative image format; fields: {video}, {frame}")
    parser.add_argument("--categories", nargs="+", default=["car", "truck", "bus"],
                        help="object categories to retain (default: car truck bus)")
    parser.add_argument("--min-track-frames", type=int, default=8)
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="retain every Nth annotated frame to limit manifest size (default: 1)")
    parser.add_argument("--output", type=Path, default=Path("data/manifest.csv"))
    args = parser.parse_args()
    if args.min_track_frames < 2 or args.frame_stride < 1:
        parser.error("--min-track-frames must be >=2 and --frame-stride must be >=1")
    if not args.lasot_root and not args.bdd_labels:
        parser.error("provide --lasot-root and/or --bdd-labels")
    if args.bdd_labels and not args.bdd_images_root:
        parser.error("--bdd-labels requires --bdd-images-root")

    categories = {normalized_category(name) for name in args.categories}
    rows: list[dict[str, Any]] = []
    if args.lasot_root:
        if not args.lasot_root.is_dir():
            parser.error(f"LaSOT root not found: {args.lasot_root}")
        rows.extend(lasot_rows(args.lasot_root, categories, args.min_track_frames, args.frame_stride))
    if args.bdd_labels:
        if not args.bdd_labels.is_file() or not args.bdd_images_root.is_dir():
            parser.error("BDD annotation file and image root must exist")
        rows.extend(bdd_rows(args.bdd_labels, args.bdd_images_root, categories, args.min_track_frames,
                             args.bdd_frame_pattern, args.frame_stride))
    if not rows:
        parser.error("no eligible car tracks found; check dataset paths, categories, and frame naming")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Manifest rows: {len(rows)}")
    print(f"Unique tracks: {len({row['track_id'] for row in rows})}")
    print(f"Videos: {len({row['video_id'] for row in rows})}")
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
