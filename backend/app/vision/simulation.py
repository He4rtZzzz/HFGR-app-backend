from __future__ import annotations
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

from ..infrastructure.db.repository import FindingRepository
from .video_service import get_clip
from .tracker import SimpleTracker

@dataclass
class ClipAnalysis:
    kind: str
    status: str
    duration_ms: int
    frames: list[dict]
    tracks: list[dict]


def _ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def _save_evidence(frame_bgr, evidence_dir: Path, finding_id: str) -> str:
    import cv2
    _ensure_dir(evidence_dir)
    filename = f"{finding_id}.jpg"
    out = evidence_dir / filename
    ok = cv2.imwrite(str(out), frame_bgr)
    if not ok:
        raise RuntimeError('Could not save evidence image')
    # store relative path from data dir
    return filename


def analyze_clip(
    kind: str,
    data_dir: Path,
    detector,
    frame_stride_ms: int,
    score_threshold: float,
    run_id: str,
    repo: FindingRepository | None,
    evidence_dir: Path,
    model_version: str,
    persist_defective: bool = True,
) -> ClipAnalysis:
    import cv2
    clip = get_clip(data_dir, kind)
    cap = cv2.VideoCapture(str(clip.path))
    if not cap.isOpened():
        raise ValueError('invalid_video')
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration_ms = int((frame_count / fps) * 1000) if fps > 0 else 0
    if frame_count <= 0 or fps <= 0:
        # try to read one frame
        ok, _ = cap.read()
        cap.release()
        if not ok:
            raise ValueError('invalid_video')
        # reopen
        cap = cv2.VideoCapture(str(clip.path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration_ms = int((frame_count / fps) * 1000) if fps > 0 and frame_count > 0 else 0

    tracker = SimpleTracker(iou_threshold=0.3, max_gap_ms=max(1500, frame_stride_ms * 3))
    frames_out: list[dict] = []
    next_sample_ms = 0
    last_ms = -1
    sampled = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            pos_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            # Some codecs return 0; fallback
            if pos_ms == 0 and sampled > 0:
                pos_ms = int((sampled * frame_stride_ms))
            if pos_ms < next_sample_ms and sampled > 0:
                continue
            if pos_ms == last_ms:
                continue
            last_ms = pos_ms
            detections = detector.detect_frame(frame)
            # filter by score threshold just in case adapter didn't
            detections = [d for d in detections if float(d.get('score', 0)) >= score_threshold]
            tracked = tracker.update(detections, frame, pos_ms)
            frames_out.append({
                'captured_at_ms': pos_ms,
                'detections': [
                    {
                        'track_id': t['track_id'],
                        'category': t['category'],
                        'score': round(float(t['score']), 4),
                        'bbox': {k: round(float(v), 6) for k, v in t['bbox'].items()},
                    } for t in tracked
                ]
            })
            sampled += 1
            next_sample_ms = pos_ms + frame_stride_ms
    finally:
        cap.release()

    if sampled == 0:
        raise ValueError('invalid_video')

    # finalize
    tracks = tracker.finalized_tracks()
    persisted_tracks: list[dict] = []

    if kind == 'good':
        # Never persist. But return detections.
        any_det = any(len(f['detections']) > 0 for f in frames_out)
        status = 'control_detections' if any_det else 'no_findings'
        return ClipAnalysis(kind=kind, status=status, duration_ms=duration_ms, frames=frames_out, tracks=[])

    if not persist_defective:
        any_det = any(len(frame['detections']) > 0 for frame in frames_out)
        status = 'findings' if any_det else 'no_findings'
        return ClipAnalysis(kind=kind, status=status, duration_ms=duration_ms, frames=frames_out, tracks=[])

    # defective
    for tr in tracks:
        if tr.best_score < score_threshold:
            continue
        if repo is None:
            raise RuntimeError('repository required for defective clip persistence')
        finding_id = str(uuid.uuid4())
        evidence_name = _save_evidence(tr.best_frame_bgr, evidence_dir, finding_id)
        evidence_rel = f"evidence/{evidence_name}"  # relative to data dir
        finding = repo.create_for_track(
            run_id=run_id,
            track_id=tr.track_id,
            captured_at_ms=int(tr.best_ms),
            predicted_category=tr.category,
            model_score=float(tr.best_score),
            bbox={k: float(v) for k, v in tr.best_bbox.items()},
            model_version=model_version,
            evidence_path=evidence_rel,
        )
        # If we created with generated id in DB different than ours, use DB id; but repo generates id.
        # adjust evidence file name to DB id for consistency
        # rename file
        db_id = finding.id
        if db_id != finding_id:
            old = evidence_dir / evidence_name
            new_name = f"{db_id}.jpg"
            new = evidence_dir / new_name
            if old.exists():
                old.replace(new)
            finding.evidence_path = f"evidence/{new_name}"
            repo.db.add(finding)
            repo.db.commit()
            repo.db.refresh(finding)
        persisted_tracks.append({
            'id': finding.id,
            'track_id': finding.track_id,
            'predicted_category': finding.predicted_category,
            'model_score': round(float(finding.model_score), 4),
            'captured_at_ms': finding.captured_at_ms,
            'bbox': {k: round(float(v), 6) for k, v in finding.bbox.items()},
            'review_status': finding.review_status,
            'human_decision': finding.human_decision,
            'human_category': finding.human_category,
            'evidence_url': f"/api/v1/findings/{finding.id}/evidence",
        })

    status = 'findings' if persisted_tracks else 'no_findings'
    return ClipAnalysis(kind=kind, status=status, duration_ms=duration_ms, frames=frames_out, tracks=persisted_tracks)
