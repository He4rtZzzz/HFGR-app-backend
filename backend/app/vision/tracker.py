from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class TrackState:
    track_id: str
    category: str
    last_bbox: dict
    last_ms: int
    best_score: float
    best_frame_bgr: any
    best_bbox: dict
    best_ms: int
    frame_count: int = 0


def iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a['x_min'], a['y_min'], a['x_max'], a['y_max']
    bx1, by1, bx2, by2 = b['x_min'], b['y_min'], b['x_max'], b['y_max']
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2-ax1) * max(0.0, ay2-ay1)
    area_b = max(0.0, bx2-bx1) * max(0.0, by2-by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class SimpleTracker:
    """Associates same-category detections across frames for a single-piece clip."""

    def __init__(self, iou_threshold: float = 0.3, max_gap_ms: int = 1500):
        self.iou_threshold = iou_threshold
        self.max_gap_ms = max_gap_ms
        self._next = 1
        self._active: Dict[str, TrackState] = {}

    def _new_id(self) -> str:
        tid = f"track-{self._next}"
        self._next += 1
        return tid

    def update(self, detections: list[dict], frame_bgr, captured_at_ms: int) -> list[dict]:
        # detections: dicts with category, score, bbox
        used_tracks = set()
        outputs = []
        for det in detections:
            best_track = None
            best_iou = 0.0
            for tid, tr in self._active.items():
                if tid in used_tracks:
                    continue
                if tr.category != det['category']:
                    continue
                if captured_at_ms - tr.last_ms > self.max_gap_ms:
                    continue
                score_iou = iou(tr.last_bbox, det['bbox'])
                if score_iou > best_iou:
                    best_iou = score_iou
                    best_track = tr
            if best_track and best_iou >= self.iou_threshold:
                tr = best_track
            else:
                tr = TrackState(
                    track_id=self._new_id(),
                    category=det['category'],
                    last_bbox=det['bbox'],
                    last_ms=captured_at_ms,
                    best_score=det['score'],
                    best_frame_bgr=frame_bgr.copy(),
                    best_bbox=det['bbox'],
                    best_ms=captured_at_ms,
                )
                self._active[tr.track_id] = tr
            tr.last_bbox = det['bbox']
            tr.last_ms = captured_at_ms
            tr.frame_count += 1
            if det['score'] >= tr.best_score:
                tr.best_score = det['score']
                tr.best_frame_bgr = frame_bgr.copy()
                tr.best_bbox = det['bbox']
                tr.best_ms = captured_at_ms
            used_tracks.add(tr.track_id)
            outputs.append({
                'track_id': tr.track_id,
                'category': det['category'],
                'score': det['score'],
                'bbox': det['bbox'],
                'captured_at_ms': captured_at_ms,
            })
        # expire old tracks
        for tid in [tid for tid, tr in self._active.items() if captured_at_ms - tr.last_ms > self.max_gap_ms and tid not in used_tracks]:
            # keep them; they may be finalized later
            pass
        return outputs

    def finalized_tracks(self) -> list[TrackState]:
        # For single short clip, all active tracks at end are finalized
        return list(self._active.values())
