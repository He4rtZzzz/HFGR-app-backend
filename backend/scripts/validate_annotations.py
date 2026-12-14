"""Validate COCO annotations for the ceramic defect detector.

Usage:
  backend/.venv/Scripts/python.exe backend/scripts/validate_annotations.py --data-dir backend/data
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.app.vision.annotation_validation import validate_coco


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='backend/data')
    parser.add_argument('--annotations', default=None)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    ann = Path(args.annotations) if args.annotations else data_dir / 'annotations' / 'instances.json'
    result = validate_coco(ann, data_dir)
    print(json.dumps({
        'ok': result.ok,
        'errors': result.errors,
        'warnings': result.warnings,
        'image_count': result.image_count,
        'annotation_count': result.annotation_count,
        'categories_present': result.categories_present,
    }, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result.ok else 1)

if __name__ == '__main__':
    main()
