from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CATEGORIES = ["crack","surface_bubbles","discoloration","glazing_defect","missing_paint","deformation","broken_piece"]
CAT_IDS = {1:"crack",2:"surface_bubbles",3:"discoloration",4:"glazing_defect",5:"missing_paint",6:"deformation",7:"broken_piece"}

@dataclass
class AnnotationValidation:
    ok: bool
    errors: list[str]
    warnings: list[str]
    image_count: int
    annotation_count: int
    categories_present: list[str]


def validate_coco(path: Path, data_dir: Path) -> AnnotationValidation:
    errors: list[str] = []
    warnings: list[str] = []
    if not path.exists():
        return AnnotationValidation(False, [f"Annotations file not found: {path.name}"], [], 0, 0, [])
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return AnnotationValidation(False, ["Annotations file is not valid JSON"], [], 0, 0, [])
    for key in ('images','annotations','categories'):
        if key not in data or not isinstance(data[key], list):
            errors.append(f"Missing or invalid '{key}' list")
    if errors:
        return AnnotationValidation(False, errors, warnings, 0, 0, [])
    cats = {c.get('id'): c.get('name') for c in data['categories']}
    if cats != CAT_IDS:
        errors.append("Categories must match the 7 approved COCO categories with stable IDs 1-7")
    images = {img.get('id'): img for img in data['images']}
    seen_names = set()
    for img in data['images']:
        for field in ('id','file_name','width','height'):
            if field not in img:
                errors.append(f"Image missing field '{field}'")
                break
        fn = img.get('file_name')
        if isinstance(fn, str):
            if fn in seen_names:
                errors.append(f"Duplicate image file_name: {fn}")
            seen_names.add(fn)
            img_path = (data_dir / fn) if not Path(fn).is_absolute() else Path(fn)
            # allow relative to data_dir or backend/data
            if not img_path.exists():
                alt = data_dir / 'images' / fn
                if not alt.exists() and not (data_dir.parent / fn).exists():
                    # don't hard fail on missing file here? better warn; but training would fail
                    warnings.append(f"Image file referenced but not found on disk: {fn}")
        if not isinstance(img.get('width'), int) or not isinstance(img.get('height'), int) or img.get('width',0) <= 0 or img.get('height',0) <= 0:
            errors.append("Image width/height must be positive integers")
    ann_count = 0
    categories_present = set()
    for ann in data['annotations']:
        for field in ('id','image_id','category_id','bbox'):
            if field not in ann:
                errors.append("Annotation missing required field")
                break
        if ann.get('iscrowd', 0) not in (0, False):
            errors.append("Only iscrowd=0 annotations are supported")
        image = images.get(ann.get('image_id'))
        if not image:
            errors.append("Annotation references unknown image_id")
            continue
        cat_name = cats.get(ann.get('category_id'))
        if cat_name not in CATEGORIES:
            errors.append("Annotation references unknown category_id")
            continue
        bbox = ann.get('bbox')
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int,float)) for v in bbox)):
            errors.append("Annotation bbox must be [x,y,width,height]")
            continue
        x,y,w,h = bbox
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            errors.append("Annotation bbox has invalid dimensions")
            continue
        if x + w > image['width'] + 1e-3 or y + h > image['height'] + 1e-3:
            errors.append("Annotation bbox exceeds image bounds")
            continue
        categories_present.add(cat_name)
        ann_count += 1
    missing = [c for c in CATEGORIES if c not in categories_present]
    if missing:
        errors.append(f"Coverage incomplete; missing categories: {', '.join(missing)}")
    # basic count sanity
    defective_images = [img for img in data['images'] if 'defective' in str(img.get('file_name','')).lower()]
    if len(defective_images) < 7:
        warnings.append("Dataset is very small; not enough evidence for operational validation")
    return AnnotationValidation(len(errors) == 0, errors, warnings, len(data['images']), ann_count, sorted(categories_present))
