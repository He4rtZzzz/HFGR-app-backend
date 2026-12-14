from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import mimetypes

VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}

@dataclass
class ClipInfo:
    kind: str
    filename: str
    path: Path
    content_url: str


def get_clip(data_dir: Path, kind: str) -> ClipInfo:
    if kind not in ('good','defective'):
        raise FileNotFoundError('invalid kind')
    folder = data_dir / 'videos' / kind
    if not folder.exists():
        raise LookupError('video_not_found')
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    if len(files) == 0:
        raise LookupError('video_not_found')
    if len(files) > 1:
        raise RuntimeError('videos_not_configured')
    p = files[0]
    return ClipInfo(kind=kind, filename=p.name, path=p, content_url=f"/api/v1/simulations/videos/{kind}/content")


def list_clips(data_dir: Path) -> list[ClipInfo]:
    # enforce exact one per folder and fixed order
    return [get_clip(data_dir, 'good'), get_clip(data_dir, 'defective')]


def media_type_for(path: Path) -> str:
    mt, _ = mimetypes.guess_type(path.name)
    return mt or 'application/octet-stream'
