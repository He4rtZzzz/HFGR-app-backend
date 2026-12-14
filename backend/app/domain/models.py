from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional

CATEGORIES = [
    "crack",
    "surface_bubbles",
    "discoloration",
    "glazing_defect",
    "missing_paint",
    "deformation",
    "broken_piece",
]

class ClipKind(str, Enum):
    good = "good"
    defective = "defective"

class ReviewStatus(str, Enum):
    pending = "pending"
    reviewed = "reviewed"

class HumanDecision(str, Enum):
    defect_confirmed = "defect_confirmed"
    not_confirmed = "not_confirmed"

class ModelStatus(str, Enum):
    ready = "ready"
    not_trained = "not_trained"
    unavailable = "unavailable"

@dataclass
class BBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

@dataclass
class Detection:
    track_id: str
    category: str
    score: float
    bbox: BBox
    captured_at_ms: int

@dataclass
class TrackFinding:
    track_id: str
    predicted_category: str
    model_score: float
    captured_at_ms: int
    bbox: BBox
    evidence_path: Optional[str] = None
