"""Experimental MobileNetV3-Small appearance tracker for one selected object."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


@dataclass
class TrackResult:
    bbox: tuple[int, int, int, int]
    confidence: float
    tracking: bool


class MobileNetV3SmallTracker:
    """Use CSRT for motion and MobileNetV3-Small to verify target appearance.

    The pretrained MobileNet is an appearance verifier, not a trained tracker.
    CSRT proposes a moving box; the initial MobileNet feature rejects obvious
    identity drift and latches the tracker as lost rather than switching targets.
    """

    def __init__(
        self,
        device: torch.device,
        min_confidence: float = 0.50,
        embedding_checkpoint: Path | None = None,
        input_size: int = 160,
        batch_size: int = 12,
    ) -> None:
        self.device = device
        self.min_confidence = min_confidence
        self.input_size = input_size
        self.batch_size = batch_size

        self.embedding_model: torch.nn.Module | None = None
        if embedding_checkpoint is not None:
            training_dir = Path(__file__).resolve().parents[1] / "training_with_car_tracking_dataset"
            sys.path.insert(0, str(training_dir))
            from embedding_model import MobileNetV3SmallEmbedding

            checkpoint = torch.load(embedding_checkpoint, map_location=device, weights_only=True)
            input_size = int(checkpoint.get("image_size", input_size))
            model = MobileNetV3SmallEmbedding(
                embedding_dim=int(checkpoint["embedding_dim"]), pretrained=False
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            self.embedding_model = model.to(device).eval()
            self.features = None
            self.pool = None
        else:
            network = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
            self.features = network.features.to(device).eval()
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        self.bbox: tuple[float, float, float, float] | None = None
        self.anchor: torch.Tensor | None = None
        self.motion_tracker: cv2.Tracker | None = None
        self.lost = False
        self.last_confidence = 1.0

    def _crop(self, frame: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
        x, y, width, height = bbox
        left, top = int(np.floor(x)), int(np.floor(y))
        right, bottom = int(np.ceil(x + width)), int(np.ceil(y + height))
        frame_h, frame_w = frame.shape[:2]
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(frame_w, right), min(frame_h, bottom)
        if x1 <= x0 or y1 <= y0:
            return np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        crop = frame[y0:y1, x0:x1]
        pad_left, pad_top = max(0, -left), max(0, -top)
        pad_right, pad_bottom = max(0, right - frame_w), max(0, bottom - frame_h)
        if pad_left or pad_top or pad_right or pad_bottom:
            crop = cv2.copyMakeBorder(
                crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
            )
        interpolation = cv2.INTER_AREA if crop.shape[0] > self.input_size else cv2.INTER_LINEAR
        return cv2.resize(crop, (self.input_size, self.input_size), interpolation=interpolation)

    def _encode(self, crops: list[np.ndarray]) -> torch.Tensor:
        vectors: list[torch.Tensor] = []
        for start in range(0, len(crops), self.batch_size):
            rgb_crops = [cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in crops[start : start + self.batch_size]]
            batch = np.stack(rgb_crops)
            tensor = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
            tensor = (tensor - self.mean) / self.std
            with torch.inference_mode():
                if self.embedding_model is not None:
                    vectors.append(self.embedding_model(tensor))
                else:
                    assert self.features is not None and self.pool is not None
                    maps = self.features(tensor)
                    pooled = self.pool(maps).flatten(1)
                    vectors.append(F.normalize(pooled, dim=1))
        return torch.cat(vectors, dim=0)

    def initialize(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
        x, y, width, height = bbox
        if width <= 0 or height <= 0:
            raise ValueError("Initial ROI width and height must be positive")
        self.bbox = (float(x), float(y), float(width), float(height))
        self.anchor = self._encode([self._crop(frame, self.bbox)])[0]
        self.motion_tracker = self._create_csrt()
        initialized = self.motion_tracker.init(frame, tuple(int(value) for value in bbox))
        if initialized is False:
            raise RuntimeError("OpenCV CSRT could not initialize with the selected ROI")
        self.lost = False
        self.last_confidence = 1.0

    def update(self, frame: np.ndarray) -> TrackResult:
        if self.bbox is None or self.anchor is None or self.motion_tracker is None:
            raise RuntimeError("Call initialize() before update()")
        if self.lost:
            return TrackResult(self._integer_bbox(self.bbox), self.last_confidence, False)

        ok, proposed = self.motion_tracker.update(frame)
        if not ok:
            self.lost = True
            self.last_confidence = 0.0
            return TrackResult(self._integer_bbox(self.bbox), 0.0, False)

        proposed_bbox = tuple(float(value) for value in proposed)
        frame_h, frame_w = frame.shape[:2]
        px, py, pw, ph = proposed_bbox
        if pw < 2 or ph < 2 or px >= frame_w or py >= frame_h or px + pw <= 0 or py + ph <= 0:
            self.lost = True
            self.last_confidence = 0.0
            return TrackResult(self._integer_bbox(self.bbox), 0.0, False)

        candidate_feature = self._encode([self._crop(frame, proposed_bbox)])[0]
        confidence = float(torch.dot(candidate_feature, self.anchor).item())

        if confidence < self.min_confidence:
            self.lost = True
            self.last_confidence = confidence
            return TrackResult(self._integer_bbox(self.bbox), confidence, False)

        self.bbox = proposed_bbox
        self.lost = False
        self.last_confidence = confidence
        return TrackResult(self._integer_bbox(self.bbox), confidence, True)

    @staticmethod
    def _create_csrt() -> cv2.Tracker:
        factory = getattr(cv2, "TrackerCSRT_create", None)
        if factory is None and hasattr(cv2, "legacy"):
            factory = getattr(cv2.legacy, "TrackerCSRT_create", None)
        if factory is None:
            raise RuntimeError("CSRT is unavailable; install opencv-contrib-python")
        return factory()

    @staticmethod
    def _integer_bbox(bbox: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        x, y, width, height = bbox
        return tuple(int(round(value)) for value in (x, y, width, height))
