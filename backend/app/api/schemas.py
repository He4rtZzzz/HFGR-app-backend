from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Literal, Optional, Any

Category = Literal['crack','surface_bubbles','discoloration','glazing_defect','missing_paint','deformation','broken_piece']
ClipKind = Literal['good','defective']

class HealthResponse(BaseModel):
    status: Literal['ok']
    database: Literal['ok']

class ModelStatusResponse(BaseModel):
    status: Literal['ready','not_trained','unavailable']
    task: Literal['object_detection'] = 'object_detection'
    model_version: str
    classes: list[Category]
    annotation_format: Literal['coco'] = 'coco'
    trained: bool
    detail: Optional[str] = None
    experimental_candidate_available: bool = False

class VideoClip(BaseModel):
    kind: ClipKind
    filename: str
    content_url: str

class VideosResponse(BaseModel):
    clips: list[VideoClip]

class BBoxModel(BaseModel):
    x_min: float = Field(ge=0, le=1)
    y_min: float = Field(ge=0, le=1)
    x_max: float = Field(ge=0, le=1)
    y_max: float = Field(ge=0, le=1)

class FrameDetection(BaseModel):
    track_id: str
    category: Category
    score: float = Field(ge=0, le=1)
    bbox: BBoxModel

class FrameResult(BaseModel):
    captured_at_ms: int = Field(ge=0)
    detections: list[FrameDetection]

class TrackResult(BaseModel):
    id: str
    track_id: str
    predicted_category: Category
    model_score: float = Field(ge=0, le=1)
    captured_at_ms: int = Field(ge=0)
    bbox: BBoxModel
    review_status: Literal['pending','reviewed']
    human_decision: Optional[Literal['defect_confirmed','not_confirmed']] = None
    human_category: Optional[Category] = None
    evidence_url: str

class ClipResult(BaseModel):
    kind: ClipKind
    status: Literal['no_findings','control_detections','findings']
    duration_ms: int = Field(ge=0)
    frames: list[FrameResult]
    tracks: list[TrackResult]

class SimulationRunResponse(BaseModel):
    status: Literal['completed']
    run_id: str
    clips: list[ClipResult]

class ExperimentalPreviewClip(BaseModel):
    kind: ClipKind
    duration_ms: int = Field(ge=0)
    frames: list[FrameResult]
    detection_count: int = Field(ge=0)
    findings_saved: int = Field(ge=0)

class ExperimentalPreviewResponse(BaseModel):
    mode: Literal['experimental'] = 'experimental'
    validated: Literal[False] = False
    persisted: bool = False
    candidate_filename: str
    sample_interval_ms: int = Field(gt=0)
    warning: str
    clips: list[ExperimentalPreviewClip]

class FindingOut(BaseModel):
    id: str
    run_id: str
    clip_kind: Literal['defective']
    track_id: str
    captured_at_ms: int
    predicted_category: Category
    model_score: float
    bbox: BBoxModel
    model_version: str
    evidence_url: str
    review_status: Literal['pending','reviewed']
    human_decision: Optional[Literal['defect_confirmed','not_confirmed']] = None
    human_category: Optional[Category] = None
    reviewed_at: Optional[str] = None

class FindingsListResponse(BaseModel):
    items: list[FindingOut]
    total: int

class ReviewRequest(BaseModel):
    human_decision: Literal['defect_confirmed','not_confirmed']
    human_category: Optional[Category] = None
