from __future__ import annotations
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import select, desc
from sqlalchemy.orm import Session
from .models import Finding, CATEGORIES, HUMAN_DECISIONS

class FindingRepository:
    def __init__(self, db: Session):
        self.db = db

    def list(self, review_status: str | None = None, predicted_category: str | None = None) -> list[Finding]:
        stmt = select(Finding).order_by(desc(Finding.captured_at_utc), desc(Finding.captured_at_ms))
        if review_status:
            stmt = stmt.where(Finding.review_status == review_status)
        if predicted_category:
            stmt = stmt.where(Finding.predicted_category == predicted_category)
        return list(self.db.execute(stmt).scalars().all())

    def get(self, finding_id: str) -> Finding | None:
        return self.db.get(Finding, finding_id)

    def create_for_track(self, *, finding_id: str, run_id: str, track_id: str, captured_at_ms: int, predicted_category: str, model_score: float, bbox: dict, model_version: str, evidence_path: str) -> Finding:
        # enforce domain rules
        if predicted_category not in CATEGORIES:
            raise ValueError("invalid predicted_category")
        if not (0.0 <= bbox.get('x_min', -1) <= 1.0 and 0.0 <= bbox.get('y_min', -1) <= 1.0 and 0.0 <= bbox.get('x_max', -1) <= 1.0 and 0.0 <= bbox.get('y_max', -1) <= 1.0):
            raise ValueError("invalid bbox")
        if bbox['x_min'] >= bbox['x_max'] or bbox['y_min'] >= bbox['y_max']:
            raise ValueError("invalid bbox")
        finding = Finding(
            id=finding_id,
            run_id=run_id,
            clip_kind='defective',
            track_id=track_id,
            captured_at_ms=captured_at_ms,
            predicted_category=predicted_category,
            model_score=model_score,
            bbox=bbox,
            model_version=model_version,
            evidence_path=evidence_path,
            review_status='pending',
        )
        self.db.add(finding)
        self.db.flush()
        return finding

    def apply_review(self, finding: Finding, *, human_decision: str, human_category: str | None) -> Finding:
        if human_decision not in HUMAN_DECISIONS:
            raise ValueError("invalid human_decision")
        if human_decision == 'defect_confirmed':
            if human_category not in CATEGORIES:
                raise ValueError("human_category required for defect_confirmed")
        else:
            if human_category is not None:
                raise ValueError("human_category must be null for not_confirmed")
        finding.human_decision = human_decision
        finding.human_category = human_category
        finding.review_status = 'reviewed'
        finding.reviewed_at = datetime.now(timezone.utc)
        self.db.add(finding)
        self.db.commit()
        self.db.refresh(finding)
        return finding
