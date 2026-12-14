"""Extract reviewable frames from the local good/defective clips without overwriting files."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.vision.video_service import get_clip


def extract_clip_frames(data_dir: Path, kind: str, interval_ms: int) -> list[Path]:
    import cv2

    clip = get_clip(data_dir, kind)
    output_dir = data_dir / "frames" / kind
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(clip.path))
    if not cap.isOpened():
        raise ValueError(f"Could not open {kind} video: {clip.filename}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if fps <= 0:
        cap.release()
        raise ValueError(f"Video has invalid FPS: {clip.filename}")

    extracted: list[Path] = []
    next_sample_ms = 0
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms <= 0 and frame_index > 0:
                timestamp_ms = round(frame_index * 1000 / fps)
            frame_index += 1
            if timestamp_ms < next_sample_ms:
                continue

            target = output_dir / f"{clip.path.stem}_{timestamp_ms:08d}ms.jpg"
            next_sample_ms = timestamp_ms + interval_ms
            if target.exists():
                continue
            if not cv2.imwrite(str(target), frame):
                raise RuntimeError(f"Could not write extracted frame: {target.name}")
            extracted.append(target)
    finally:
        cap.release()

    if frame_index == 0:
        raise ValueError(f"Video has no readable frames: {clip.filename}")
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "backend" / "data")
    parser.add_argument("--interval-ms", type=int, default=250)
    args = parser.parse_args()
    if args.interval_ms <= 0:
        parser.error("--interval-ms must be greater than zero")

    for kind in ("good", "defective"):
        paths = extract_clip_frames(args.data_dir, kind, args.interval_ms)
        print(f"{kind}: {len(paths)} new frame(s) in {args.data_dir / 'frames' / kind}")


if __name__ == "__main__":
    main()
