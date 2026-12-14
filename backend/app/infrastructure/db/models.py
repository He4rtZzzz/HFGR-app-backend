from __future__ import annotations
import uuid
from datetime import datetime, timezone
from sqlalchemy import String, Float, Integer, DateTime, Enum as SAEnum, JSON
from sqlalchemy.orm import Mapped, mapped_column
from .base import Base

CATEGORIES = (
    "crack","surface_bubbles","discoloration","glazing_defect","missing_paint","deformation","broken_piece"
)
HUMAN_DECISIONS = ("defect_confirmed","not_confirmed")
REVIEW_STATUSES = ("pending","reviewed")
CLIP_KINDS = ("good","defective")

class Finding(Base):
    __tablename__ = "findings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    run_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    clip_kind: Mapped[str] = mapped_column(SAEnum(*CLIP_KINDS, name="clip_kind"), nullable=False, default="defective")
    track_id: Mapped[str] = mapped_column(String(100), nullable=False)
    captured_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    captured_at_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_category: Mapped[str] = mapped_column(SAEnum(*CATEGORIES, name="predicted_category"), nullable=False)
    model_score: Mapped[float] = mapped_column(Float, nullable=False)
    bbox: Mapped[dict] = mapped_column(JSON, nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    evidence_path: Mapped[str] = mapped_column(String(500), nullable=False)
    review_status: Mapped[str] = mapped_column(SAEnum(*REVIEW_STATUSES, name="review_status"), nullable=False, default="pending", index=True)
    human_decision: Mapped[str | None] = mapped_column(SAEnum(*HUMAN_DECISIONS, name="human_decision"), nullable=True)
    human_category: Mapped[str | None] = mapped_column(SAEnum(*CATEGORIES, name="human_category"), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        # sqlite will enforce via app-level checks too; constraints via migration
    )
