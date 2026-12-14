from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Any
import json
import os

from .annotation_validation import validate_coco, CATEGORIES

@dataclass
class ModelState:
    status: str  # ready | not_trained | unavailable
    trained: bool
    detail: Optional[str] = None
    model_version: str = 'ceramic-defect-detector-v1'
    classes: list[str] = None
    experimental_candidate_available: bool = False

    def __post_init__(self):
        if self.classes is None:
            self.classes = CATEGORIES.copy()


class DetectorPort(Protocol):
    def model_state(self) -> ModelState: ...
    def detect_frame(self, frame_bgr) -> list[dict]: ...  # returns dicts with category, score, bbox


def candidate_is_eligible_for_preview(metadata: dict, allow_unvalidated_candidate: bool) -> bool:
    if not allow_unvalidated_candidate:
        return False
    metrics = metadata.get('validation_metrics')
    if metadata.get('validated') is not False:
        return False
    if metadata.get('candidate_mode') == 'training_only' and metrics is None:
        return True
    return isinstance(metrics, dict) and metrics.get('passed') is False


class FileDetectorAdapter:
    def __init__(
        self,
        model_path: Path,
        annotations_path: Path,
        data_dir: Path,
        model_version: str,
        score_threshold: float,
        allow_unvalidated_candidate: bool = False,
    ):
        self.model_path = model_path
        self.annotations_path = annotations_path
        self.data_dir = data_dir
        self.model_version = model_version
        self.score_threshold = score_threshold
        self.allow_unvalidated_candidate = allow_unvalidated_candidate
        self._model = None
        self._device = None
        self._load_error: Optional[str] = None
        self._loaded = False

    def latest_candidate_path(self) -> Path | None:
        candidates = self.model_path.parent.glob(
            f"{self.model_path.stem}.candidate-*{self.model_path.suffix}"
        )
        return max(candidates, key=lambda path: path.name, default=None)

    def model_state(self) -> ModelState:
        # If no checkpoint, report not_trained (even if annotations exist) - training not performed
        if not self.model_path.exists():
            candidate_available = self.latest_candidate_path() is not None
            ann = validate_coco(self.annotations_path, self.data_dir)
            if not ann.ok:
                return ModelState(
                    'not_trained',
                    False,
                    detail='No checkpoint found and annotations are missing/insufficient: ' + '; '.join(ann.errors[:2]),
                    model_version=self.model_version,
                    experimental_candidate_available=candidate_available,
                )
            return ModelState(
                'not_trained',
                False,
                detail='No trained checkpoint found. Annotations exist but detector has not been trained/validated.',
                model_version=self.model_version,
                experimental_candidate_available=candidate_available,
            )
        # checkpoint exists: try load
        try:
            self._ensure_loaded()
            return ModelState('ready', True, detail=None, model_version=self.model_version)
        except Exception as e:
            return ModelState(
                'unavailable',
                False,
                detail=f'Checkpoint could not be loaded: {type(e).__name__}',
                model_version=self.model_version,
                experimental_candidate_available=self.latest_candidate_path() is not None,
            )

    def _ensure_loaded(self):
        if self._loaded:
            return
        if self._load_error:
            raise RuntimeError(self._load_error)
        try:
            import torch
            from torchvision.models.detection import fasterrcnn_resnet50_fpn
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        except Exception as e:
            self._load_error = f'ML dependencies unavailable: {e}'
            raise RuntimeError(self._load_error)
        try:
            ckpt = torch.load(self.model_path, map_location='cpu')
            # expect metadata
            meta = ckpt.get('metadata', {}) if isinstance(ckpt, dict) else {}
            classes = meta.get('classes', CATEGORIES)
            if list(classes) != list(CATEGORIES):
                raise ValueError('Checkpoint classes do not match approved classes')
            metrics = meta.get('validation_metrics')
            validated = (
                meta.get('validated') is True
                and isinstance(metrics, dict)
                and metrics.get('passed') is True
            )
            if not validated:
                if not candidate_is_eligible_for_preview(meta, self.allow_unvalidated_candidate):
                    raise ValueError('Checkpoint has no passing held-out validation report')
            num_classes = len(CATEGORIES) + 1
            model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=num_classes)
            state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
            model.load_state_dict(state)
            model.eval()
            self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(self._device)
            self._model = model
            self._loaded = True
        except Exception as e:
            self._load_error = str(e)
            raise

    def detect_frame(self, frame_bgr) -> list[dict]:
        self._ensure_loaded()
        import torch
        import cv2
        import numpy as np
        # BGR to RGB tensor 0-1
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(self._device)
        with torch.inference_mode():
            outputs = self._model([tensor])[0]
        results = []
        boxes = outputs.get('boxes', []).detach().cpu().tolist()
        labels = outputs.get('labels', []).detach().cpu().tolist()
        scores = outputs.get('scores', []).detach().cpu().tolist()
        # label 0 is background; 1..7 map to CATEGORIES
        for box, label, score in zip(boxes, labels, scores):
            if score < self.score_threshold:
                continue
            idx = int(label) - 1
            if idx < 0 or idx >= len(CATEGORIES):
                continue
            x1,y1,x2,y2 = box
            # normalize and clamp
            x_min = max(0.0, min(1.0, float(x1) / w))
            y_min = max(0.0, min(1.0, float(y1) / h))
            x_max = max(0.0, min(1.0, float(x2) / w))
            y_max = max(0.0, min(1.0, float(y2) / h))
            if x_max <= x_min or y_max <= y_min:
                continue
            results.append({
                'category': CATEGORIES[idx],
                'score': float(score),
                'bbox': {'x_min': x_min,'y_min': y_min,'x_max': x_max,'y_max': y_max}
            })
        return results
