"""Train a MobileNetV3-Small identity embedding from annotated car tracks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from embedding_model import MobileNetV3SmallEmbedding


IMAGE_SIZE = 160
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def load_tracks(manifest: Path) -> dict[str, list[dict[str, Any]]]:
    tracks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with manifest.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"image", "x", "y", "width", "height", "track_id", "video_id", "frame_index"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain columns: {', '.join(sorted(required))}")
        for row in reader:
            record = {
                "image": Path(row["image"]),
                "bbox": tuple(float(row[key]) for key in ("x", "y", "width", "height")),
                "track_id": row["track_id"],
                "video_id": row["video_id"],
                "frame_index": int(row["frame_index"]),
            }
            if record["bbox"][2] > 1 and record["bbox"][3] > 1:
                tracks[record["track_id"]].append(record)
    for records in tracks.values():
        records.sort(key=lambda item: item["frame_index"])
    return {key: values for key, values in tracks.items() if len(values) >= 2}


def video_split(video_id: str, validation_percent: int) -> str:
    digest = hashlib.sha256(video_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], byteorder="big") % 100
    return "validation" if bucket < validation_percent else "train"


def crop_record(record: dict[str, Any], rng: random.Random, augment: bool) -> torch.Tensor:
    image = cv2.imread(str(record["image"]), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read dataset image: {record['image']}")
    image_h, image_w = image.shape[:2]
    x, y, width, height = record["bbox"]
    center_x, center_y = x + width / 2.0, y + height / 2.0
    scale = 1.35
    if augment:
        scale *= rng.uniform(0.90, 1.15)
        center_x += rng.uniform(-0.08, 0.08) * width
        center_y += rng.uniform(-0.08, 0.08) * height
    crop_w, crop_h = max(2, int(width * scale)), max(2, int(height * scale))
    left, top = int(round(center_x - crop_w / 2)), int(round(center_y - crop_h / 2))
    right, bottom = left + crop_w, top + crop_h
    pad_left, pad_top = max(0, -left), max(0, -top)
    pad_right, pad_bottom = max(0, right - image_w), max(0, bottom - image_h)
    if pad_left or pad_top or pad_right or pad_bottom:
        image = cv2.copyMakeBorder(image, pad_top, pad_bottom, pad_left, pad_right,
                                   cv2.BORDER_REPLICATE)
        left += pad_left
        right += pad_left
        top += pad_top
        bottom += pad_top
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError(f"Invalid crop from {record['image']} and bbox {record['bbox']}")
    crop = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if augment:
        brightness = rng.uniform(0.8, 1.2)
        contrast = rng.uniform(0.8, 1.2)
        crop = np.clip((crop - 0.5) * contrast + 0.5, 0.0, 1.0) * brightness
        crop = np.clip(crop, 0.0, 1.0)
        if rng.random() < 0.5:
            crop = np.ascontiguousarray(crop[:, ::-1])
    crop = (crop - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1), dtype=np.float32))


class TripletTrackDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, tracks: dict[str, list[dict[str, Any]]], steps: int, seed: int, augment: bool) -> None:
        self.tracks = tracks
        self.track_ids = sorted(tracks)
        self.steps = steps
        self.seed = seed
        self.augment = augment
        if len(self.track_ids) < 2:
            raise ValueError("Triplet training needs at least two distinct tracks in each split")

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = random.Random(self.seed + index)
        anchor_track_id = rng.choice(self.track_ids)
        anchor_track = self.tracks[anchor_track_id]
        anchor_index, positive_index = rng.sample(range(len(anchor_track)), 2)
        negative_track_id = rng.choice([track_id for track_id in self.track_ids if track_id != anchor_track_id])
        negative_track = self.tracks[negative_track_id]
        negative_index = rng.randrange(len(negative_track))
        return (
            crop_record(anchor_track[anchor_index], rng, self.augment),
            crop_record(anchor_track[positive_index], rng, self.augment),
            crop_record(negative_track[negative_index], rng, self.augment),
        )


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.inference_mode():
        for anchor, positive, negative in loader:
            anchor = anchor.to(device)
            positive = positive.to(device)
            negative = negative.to(device)
            emb_anchor, emb_positive, emb_negative = model(anchor), model(positive), model(negative)
            loss = criterion(emb_anchor, emb_positive, emb_negative)
            d_pos = torch.linalg.vector_norm(emb_anchor - emb_positive, dim=1)
            d_neg = torch.linalg.vector_norm(emb_anchor - emb_negative, dim=1)
            total_loss += float(loss.item()) * anchor.shape[0]
            correct += int((d_pos < d_neg).sum().item())
            total += anchor.shape[0]
    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/mobilenetv3_small_car_embedding.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--validation-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--validation-percent", type=int, default=20)
    parser.add_argument("--max-tracks-per-split", type=int, help="small subset for pipeline smoke tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}; run prepare_manifest.py first")
    if min(args.epochs, args.steps_per_epoch, args.validation_steps, args.batch_size,
           args.embedding_dim, args.threads) < 1:
        parser.error("epochs, steps, batch size, embedding dimension and threads must be positive")
    if not 1 <= args.validation_percent <= 40:
        parser.error("--validation-percent must be between 1 and 40")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; use --device cpu")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    all_tracks = load_tracks(args.manifest)
    train_tracks: dict[str, list[dict[str, Any]]] = {}
    validation_tracks: dict[str, list[dict[str, Any]]] = {}
    for track_id, records in sorted(all_tracks.items()):
        destination = train_tracks if video_split(records[0]["video_id"], args.validation_percent) == "train" else validation_tracks
        destination[track_id] = records
    if args.max_tracks_per_split:
        train_tracks = dict(list(train_tracks.items())[:args.max_tracks_per_split])
        validation_tracks = dict(list(validation_tracks.items())[:args.max_tracks_per_split])
    if len(train_tracks) < 2 or len(validation_tracks) < 2:
        parser.error("Need at least two tracks in both video-disjoint train and validation splits")

    train_dataset = TripletTrackDataset(train_tracks, args.steps_per_epoch, args.seed, augment=True)
    validation_dataset = TripletTrackDataset(validation_tracks, args.validation_steps, args.seed + 1, augment=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device(args.device)
    model = MobileNetV3SmallEmbedding(args.embedding_dim, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.TripletMarginLoss(margin=args.margin, p=2)
    best_validation_accuracy = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Tracks: train={len(train_tracks)}, validation={len(validation_tracks)}")
    print(f"Training on {device}; MobileNetV3-Small starts from ImageNet weights")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for anchor, positive, negative in train_loader:
            batch_size = anchor.shape[0]
            images = torch.cat((anchor, positive, negative), dim=0).to(device)
            embeddings = model(images)
            emb_anchor, emb_positive, emb_negative = embeddings.split(batch_size, dim=0)
            loss = criterion(emb_anchor, emb_positive, emb_negative)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * batch_size
            seen += batch_size
        validation_loss, retrieval_accuracy = evaluate(model, validation_loader, criterion, device)
        train_loss = running_loss / max(seen, 1)
        print(f"epoch {epoch}/{args.epochs}: train_triplet_loss={train_loss:.4f} "
              f"val_triplet_loss={validation_loss:.4f} val_pair_accuracy={retrieval_accuracy:.3f}")
        if retrieval_accuracy > best_validation_accuracy:
            best_validation_accuracy = retrieval_accuracy
            torch.save({
                "model_state_dict": model.state_dict(),
                "embedding_dim": args.embedding_dim,
                "image_size": IMAGE_SIZE,
                "mean": MEAN.tolist(),
                "std": STD.tolist(),
                "epoch": epoch,
                "validation_pair_accuracy": retrieval_accuracy,
                "validation_triplet_loss": validation_loss,
                "training_args": vars(args) | {"manifest": str(args.manifest), "output": str(args.output)},
            }, args.output)
            print(f"saved best checkpoint: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
