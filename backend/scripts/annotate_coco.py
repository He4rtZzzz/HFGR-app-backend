"""Locally annotate defect bounding boxes and save a COCO dataset."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.vision.annotation_validation import CATEGORIES, CAT_IDS

CATEGORY_LABELS = {
    "crack": "Grieta",
    "surface_bubbles": "Burbujas superficiales",
    "discoloration": "Decoloracion",
    "glazing_defect": "Defecto de esmaltado",
    "missing_paint": "Falta de pintura",
    "deformation": "Deformacion visible",
    "broken_piece": "Pieza rota",
}
ID_TO_CATEGORY = {value: key for key, value in CAT_IDS.items()}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_input_dir(data_dir: Path, input_dir: Path) -> Path:
    data_root = data_dir.resolve()
    resolved = input_dir.resolve() if input_dir.is_absolute() else (data_root / input_dir).resolve()
    if resolved == data_root or not resolved.is_relative_to(data_root):
        raise ValueError("The input directory must be a child directory of --data-dir.")
    return resolved


def discover_images(
    data_dir: Path,
    video_only: bool = False,
    video_interval_ms: int | None = None,
    video_stems: set[str] | None = None,
    unreviewed_only: bool = False,
    reviewed_file_names: set[str] | None = None,
    input_dir: Path | None = None,
) -> list[Path]:
    data_root = data_dir.resolve()
    if input_dir is not None and (video_only or video_interval_ms is not None or video_stems is not None):
        raise ValueError("--input-dir cannot be combined with video frame filters.")
    found = []
    reviewed = reviewed_file_names or set()
    roots = (
        [resolve_input_dir(data_root, input_dir)]
        if input_dir is not None
        else [data_root / source for source in (("frames",) if video_only else ("images", "frames"))]
    )
    for root in roots:
        if root.exists():
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                file_name = path.relative_to(data_root).as_posix()
                if unreviewed_only and file_name in reviewed:
                    continue
                if video_interval_ms is not None:
                    match = re.search(r"_(\d+)ms$", path.stem)
                    if match is None:
                        raise ValueError(f"Could not read the frame timestamp: {path.name}")
                    if int(match.group(1)) % video_interval_ms != 0:
                        continue
                if video_stems is not None:
                    match = re.fullmatch(r"(.+)_\d+ms", path.stem)
                    if match is None or match.group(1) not in video_stems:
                        continue
                found.append(path)
    return sorted(found, key=lambda path: path.relative_to(data_dir).as_posix().lower())


def group_id_for(data_dir: Path, image_path: Path, input_dir: Path | None = None) -> str:
    data_root = data_dir.resolve()
    image_path = image_path.resolve()
    relative = image_path.relative_to(data_root)
    if relative.parts[0] == "frames" and len(relative.parts) > 1:
        return f"video:{relative.parts[1]}"
    if input_dir is not None:
        group_root = resolve_input_dir(data_root, input_dir)
        group_parts = image_path.relative_to(group_root).parts
        group_name = group_parts[0]
        return f"image:{group_root.relative_to(data_root).as_posix()}:{group_name}"
    return f"image:{relative.as_posix()}"


def add_box(
    document: dict,
    image_record: dict,
    category: str,
    bbox_xywh: list[float],
) -> None:
    x, y, width, height = bbox_xywh
    if category not in CATEGORIES or width <= 0 or height <= 0:
        raise ValueError("A box needs an approved category and positive dimensions")
    image_id = image_record["id"]
    next_id = max((item["id"] for item in document["annotations"]), default=0) + 1
    document["annotations"].append({
        "id": next_id,
        "image_id": image_id,
        "category_id": next(key for key, value in CAT_IDS.items() if value == category),
        "bbox": [round(float(x), 2), round(float(y), 2), round(float(width), 2), round(float(height), 2)],
        "area": round(float(width * height), 2),
        "iscrowd": 0,
    })


def create_document() -> dict:
    return {
        "info": {"description": "Locally reviewed ceramic defect boxes"},
        "images": [],
        "annotations": [],
        "categories": [{"id": key, "name": value, "supercategory": "defect"} for key, value in CAT_IDS.items()],
    }


def load_document(path: Path) -> dict:
    if not path.exists():
        return create_document()
    document = json.loads(path.read_text(encoding="utf-8"))
    if not all(isinstance(document.get(key), list) for key in ("images", "annotations", "categories")):
        raise ValueError(f"Existing annotation file is not a COCO document: {path}")
    if {item.get("id"): item.get("name") for item in document["categories"]} != CAT_IDS:
        raise ValueError("Existing annotations use a different category map; choose another output file")
    return document


def atomic_save(document: dict, output_path: Path, backup_existing: bool = True) -> Path | None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = None
    if output_path.exists() and backup_existing:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup_path = output_path.with_name(f"{output_path.stem}.backup-{stamp}{output_path.suffix}")
        shutil.copy2(output_path, backup_path)
    temporary_path = output_path.with_name(f"{output_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return backup_path


class AnnotationApp:
    def __init__(
        self,
        data_dir: Path,
        output_path: Path,
        video_only: bool = False,
        video_interval_ms: int | None = None,
        video_stems: set[str] | None = None,
        unreviewed_only: bool = False,
        input_dir: Path | None = None,
    ):
        import tkinter as tk
        from tkinter import messagebox, ttk

        import cv2

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.cv2 = cv2
        self.data_dir = data_dir.resolve()
        self.output_path = output_path
        self.input_dir = resolve_input_dir(self.data_dir, input_dir) if input_dir is not None else None
        self.document = load_document(output_path)
        self.image_records = {item["file_name"]: item for item in self.document["images"]}
        self.paths = discover_images(
            self.data_dir,
            video_only=video_only,
            video_interval_ms=video_interval_ms,
            video_stems=video_stems,
            unreviewed_only=unreviewed_only,
            reviewed_file_names=set(self.image_records),
            input_dir=self.input_dir,
        )
        self.position = 0
        self.scale = 1.0
        self.image_width = 0
        self.image_height = 0
        self.photo = None
        self.drag_start = None
        self.preview_box = None
        self.boxes_by_file: dict[str, list[dict]] = {}
        self.backup_made = not output_path.exists()
        self._load_existing_boxes()

        self.root = tk.Tk()
        self.root.title("Anotacion local COCO - defectos de ceramica")
        self.root.geometry("1180x850")
        self.category_var = tk.StringVar(value=CATEGORY_LABELS[CATEGORIES[0]])
        self.status_var = tk.StringVar()
        self._build_ui()
        if not self.paths:
            messagebox.showerror("Sin imagenes", "No hay imagenes en backend/data/images o backend/data/frames.")
            self.root.destroy()
            return
        self.show_image()

    def _load_existing_boxes(self) -> None:
        records = {record["id"]: record for record in self.document["images"]}
        for annotation in self.document["annotations"]:
            record = records.get(annotation.get("image_id"))
            category = ID_TO_CATEGORY.get(annotation.get("category_id"))
            bbox = annotation.get("bbox")
            if not record or category is None or not isinstance(bbox, list) or len(bbox) != 4:
                continue
            self.boxes_by_file.setdefault(record["file_name"], []).append({
                "category": category,
                "bbox": [float(value) for value in bbox],
            })

    def _build_ui(self) -> None:
        tk, ttk = self.tk, self.ttk
        toolbar = ttk.Frame(self.root, padding=10)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Defecto:").pack(side="left")
        category_box = ttk.Combobox(
            toolbar,
            textvariable=self.category_var,
            values=[CATEGORY_LABELS[item] for item in CATEGORIES],
            state="readonly",
            width=28,
        )
        category_box.pack(side="left", padx=8)
        ttk.Button(toolbar, text="Anterior", command=self.previous_image).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Siguiente", command=self.next_image).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Eliminar ultima caja", command=self.remove_last_box).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Marcar revisada y guardar", command=self.save_current).pack(side="right", padx=4)

        self.canvas = tk.Canvas(self.root, background="#252a2d", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.canvas.bind("<ButtonPress-1>", self.start_box)
        self.canvas.bind("<B1-Motion>", self.drag_box)
        self.canvas.bind("<ButtonRelease-1>", self.finish_box)
        ttk.Label(self.root, textvariable=self.status_var, padding=10).pack(fill="x")
        ttk.Label(
            self.root,
            text="Dibuja todas las cajas de esta imagen y pulsa «Marcar revisada y guardar» una vez antes de cambiar de imagen. Las imagenes buenas se guardan revisadas sin cajas.",
            padding=(10, 0, 10, 10),
        ).pack(fill="x")

    def _file_name(self) -> str:
        return self.paths[self.position].relative_to(self.data_dir).as_posix()

    def show_image(self) -> None:
        path = self.paths[self.position]
        frame = self.cv2.imread(str(path))
        if frame is None:
            self.messagebox.showerror("Imagen invalida", f"No se pudo leer {path.name}")
            return
        self.image_height, self.image_width = frame.shape[:2]
        max_width, max_height = 1140, 700
        self.scale = min(max_width / self.image_width, max_height / self.image_height, 1.0)
        shown_width = max(1, round(self.image_width * self.scale))
        shown_height = max(1, round(self.image_height * self.scale))
        if self.scale != 1.0:
            frame = self.cv2.resize(frame, (shown_width, shown_height), interpolation=self.cv2.INTER_AREA)
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        ok, encoded = self.cv2.imencode(".png", rgb)
        if not ok:
            self.messagebox.showerror("Error", f"No se pudo preparar {path.name} para anotacion")
            return
        self.photo = self.tk.PhotoImage(data=base64.b64encode(encoded).decode("ascii"))
        self.canvas.delete("all")
        self.canvas.configure(width=shown_width, height=shown_height, scrollregion=(0, 0, shown_width, shown_height))
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw", tags="source")
        self._draw_boxes()
        reviewed = "revisada" if self._file_name() in self.image_records else "pendiente"
        count = len(self.boxes_by_file.get(self._file_name(), []))
        self.status_var.set(f"{self.position + 1}/{len(self.paths)}  |  {self._file_name()}  |  {reviewed}  |  {count} caja(s)")

    def _draw_boxes(self) -> None:
        for index, box in enumerate(self.boxes_by_file.get(self._file_name(), [])):
            x, y, width, height = box["bbox"]
            x1, y1 = x * self.scale, y * self.scale
            x2, y2 = (x + width) * self.scale, (y + height) * self.scale
            color = "#ef665e"
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3, tags="annotation")
            self.canvas.create_text(
                x1 + 4,
                max(10, y1 - 4),
                text=f"{index + 1}. {CATEGORY_LABELS[box['category']]}",
                fill="white",
                anchor="sw",
                tags="annotation",
            )

    def start_box(self, event) -> None:
        self.drag_start = (self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        self.preview_box = self.canvas.create_rectangle(*self.drag_start, *self.drag_start, outline="#ffcc55", width=2)

    def drag_box(self, event) -> None:
        if self.drag_start and self.preview_box:
            self.canvas.coords(
                self.preview_box,
                self.drag_start[0],
                self.drag_start[1],
                self.canvas.canvasx(event.x),
                self.canvas.canvasy(event.y),
            )

    def finish_box(self, event) -> None:
        if not self.drag_start:
            return
        x1, y1 = self.drag_start
        x2, y2 = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        if self.preview_box:
            self.canvas.delete(self.preview_box)
        self.preview_box = None
        self.drag_start = None
        max_x = self.image_width * self.scale
        max_y = self.image_height * self.scale
        x1, x2 = min(max(x1, 0.0), max_x), min(max(x2, 0.0), max_x)
        y1, y2 = min(max(y1, 0.0), max_y), min(max(y2, 0.0), max_y)
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if right - left < 4 or bottom - top < 4:
            return
        label = self.category_var.get()
        category = next(key for key, value in CATEGORY_LABELS.items() if value == label)
        self.boxes_by_file.setdefault(self._file_name(), []).append({
            "category": category,
            "bbox": [left / self.scale, top / self.scale, (right - left) / self.scale, (bottom - top) / self.scale],
        })
        self.show_image()

    def remove_last_box(self) -> None:
        boxes = self.boxes_by_file.get(self._file_name(), [])
        if boxes:
            boxes.pop()
            self.show_image()

    def previous_image(self) -> None:
        self.position = max(0, self.position - 1)
        self.show_image()

    def next_image(self) -> None:
        self.position = min(len(self.paths) - 1, self.position + 1)
        self.show_image()

    def save_current(self) -> None:
        path = self.paths[self.position]
        file_name = self._file_name()
        image_id = self.image_records.get(file_name, {}).get("id")
        if image_id is None:
            image_id = max((record["id"] for record in self.document["images"]), default=0) + 1
            image_record = {
                "id": image_id,
                "file_name": file_name,
                "width": self.image_width,
                "height": self.image_height,
                "group_id": group_id_for(self.data_dir, path, self.input_dir),
            }
            self.document["images"].append(image_record)
            self.image_records[file_name] = image_record
        else:
            image_record = self.image_records[file_name]

        self.document["annotations"] = [
            item for item in self.document["annotations"] if item.get("image_id") != image_id
        ]
        for box in self.boxes_by_file.get(file_name, []):
            add_box(self.document, image_record, box["category"], box["bbox"])
        backup = atomic_save(self.document, self.output_path, backup_existing=not self.backup_made)
        self.backup_made = self.backup_made or backup is not None
        self.show_image()
        message = f"Anotaciones guardadas: {len(self.document['images'])} imagen(es), {len(self.document['annotations'])} caja(s)."
        if backup:
            message += f" Respaldo previo: {backup.name}"
        self.status_var.set(message)

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "backend" / "data")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--video-only", action="store_true")
    parser.add_argument("--video-interval-ms", type=int, default=None)
    parser.add_argument("--video-stem", action="append", default=None, help="Include only frames extracted from this video stem; may be repeated.")
    parser.add_argument("--unreviewed-only", action="store_true")
    parser.add_argument("--input-dir", type=Path, default=None, help="Scan only this subdirectory of --data-dir.")
    args = parser.parse_args()
    if args.video_interval_ms is not None and args.video_interval_ms <= 0:
        parser.error("--video-interval-ms must be greater than zero")
    if args.input_dir is not None and (args.video_only or args.video_interval_ms is not None or args.video_stem is not None):
        parser.error("--input-dir cannot be combined with video frame filters")
    if args.video_stem is not None and not args.video_only:
        parser.error("--video-stem requires --video-only")
    if args.unreviewed_only and not (args.video_only or args.input_dir is not None):
        parser.error("--unreviewed-only requires --video-only or --input-dir")
    input_dir = None
    if args.input_dir is not None:
        try:
            input_dir = resolve_input_dir(args.data_dir, args.input_dir)
        except ValueError as error:
            parser.error(str(error))
        if not input_dir.is_dir():
            parser.error(f"--input-dir does not exist: {args.input_dir}")
    output = args.output or args.data_dir / "annotations" / "instances.json"
    AnnotationApp(
        args.data_dir,
        output,
        video_only=args.video_only,
        video_interval_ms=args.video_interval_ms,
        video_stems=set(args.video_stem) if args.video_stem is not None else None,
        unreviewed_only=args.unreviewed_only,
        input_dir=input_dir,
    ).run()


if __name__ == "__main__":
    main()
