"""Train and hold out a local Faster R-CNN ceramic-defect detector."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.vision.annotation_validation import CAT_IDS, CATEGORIES, validate_coco


def stratified_group_split(
    images: list[dict],
    annotations: list[dict],
    validation_fraction: float,
    seed: int,
) -> tuple[set[int], set[int]]:
    """Split by source group so adjacent frames cannot leak between train and validation."""
    image_by_id = {int(image["id"]): image for image in images}
    image_categories: dict[int, set[int]] = defaultdict(set)
    for annotation in annotations:
        image_id = int(annotation["image_id"])
        if image_id in image_by_id:
            image_categories[image_id].add(int(annotation["category_id"]))

    group_by_image = {
        image_id: str(image.get("group_id") or image.get("file_name") or image_id)
        for image_id, image in image_by_id.items()
    }
    categories_by_group: dict[str, set[int]] = defaultdict(set)
    images_by_group: dict[str, set[int]] = defaultdict(set)
    for image_id, group_id in group_by_image.items():
        images_by_group[group_id].add(image_id)
        categories_by_group[group_id].update(image_categories[image_id])

    groups = sorted(images_by_group)
    if len(groups) < 2:
        raise ValueError("At least two independent source groups are required for held-out validation.")

    class_groups = {
        category_id: {group for group in groups if category_id in categories_by_group[group]}
        for category_id in CAT_IDS
    }
    insufficient = [CAT_IDS[category_id] for category_id, source_groups in class_groups.items() if len(source_groups) < 2]
    if insufficient:
        raise ValueError(
            "Each defect category must appear in at least two independent source groups "
            f"(not adjacent frames). Need more labeled examples for: {', '.join(insufficient)}."
        )

    start_count = max(1, math.ceil(len(groups) * validation_fraction))
    rng = random.Random(seed)
    for validation_count in range(start_count, len(groups)):
        for _ in range(1500):
            validation_groups = set(rng.sample(groups, validation_count))
            training_groups = set(groups) - validation_groups
            if all(
                source_groups.intersection(validation_groups)
                and source_groups.intersection(training_groups)
                for source_groups in class_groups.values()
            ):
                validation_ids = {
                    image_id
                    for group in validation_groups
                    for image_id in images_by_group[group]
                }
                training_ids = set(image_by_id) - validation_ids
                return training_ids, validation_ids
    raise ValueError("Could not build a leakage-free split containing all seven categories in both sets.")


def video_temporal_split(
    images: list[dict],
    annotations: list[dict],
    cutoff_ms: int,
) -> tuple[set[int], set[int]]:
    """Split the fixed good/defective clips by time instead of mixing unrelated photos."""
    expected_groups = {"video:good", "video:defective"}
    image_by_id = {int(image["id"]): image for image in images}
    groups = {str(image.get("group_id", "")) for image in images}
    if groups != expected_groups:
        raise ValueError("Video-only training requires frames from both video:good and video:defective.")

    training_ids: set[int] = set()
    validation_ids: set[int] = set()
    for image in images:
        match = re.search(r"_(\d+)ms$", Path(str(image["file_name"])).stem)
        if match is None:
            raise ValueError(f"Could not read the frame timestamp: {image['file_name']}")
        image_id = int(image["id"])
        if int(match.group(1)) < cutoff_ms:
            training_ids.add(image_id)
        else:
            validation_ids.add(image_id)

    if not training_ids or not validation_ids:
        raise ValueError("The video time cutoff must leave frames in both training and validation.")
    for group in expected_groups:
        group_ids = {
            image_id
            for image_id, image in image_by_id.items()
            if str(image.get("group_id", "")) == group
        }
        if not group_ids.intersection(training_ids) or not group_ids.intersection(validation_ids):
            raise ValueError(f"The video time cutoff must split frames from {group} into both sets.")

    training_categories = {
        int(annotation["category_id"])
        for annotation in annotations
        if int(annotation["image_id"]) in training_ids
    }
    validation_categories = {
        int(annotation["category_id"])
        for annotation in annotations
        if int(annotation["image_id"]) in validation_ids
    }
    missing = [
        CAT_IDS[category_id]
        for category_id in CAT_IDS
        if category_id not in training_categories or category_id not in validation_categories
    ]
    if missing:
        raise ValueError(
            "Each defect category must appear before and after the video time cutoff; "
            f"missing from one split: {', '.join(missing)}."
        )
    return training_ids, validation_ids


def box_iou(left: list[float], right: list[float]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = area_left + area_right - intersection
    return intersection / union if union else 0.0


def calculate_detection_metrics(
    ground_truth: list[dict],
    predictions: list[dict],
    categories: dict[int, str] = CAT_IDS,
    score_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> dict[str, dict[str, float | int]]:
    """Calculate per-class one-to-one precision/recall at a fixed IoU threshold."""
    results = {}
    for category_id, category_name in categories.items():
        truth_by_image: dict[int, list[list[float]]] = defaultdict(list)
        for item in ground_truth:
            if int(item["category_id"]) == category_id:
                x, y, width, height = (float(value) for value in item["bbox"])
                truth_by_image[int(item["image_id"])].append([x, y, x + width, y + height])

        candidates = [
            item for item in predictions
            if int(item["category_id"]) == category_id and float(item["score"]) >= score_threshold
        ]
        candidates.sort(key=lambda item: float(item["score"]), reverse=True)
        matched: dict[int, set[int]] = defaultdict(set)
        true_positives = 0
        false_positives = 0
        for prediction in candidates:
            image_id = int(prediction["image_id"])
            box = [float(value) for value in prediction["bbox"]]
            possible = truth_by_image.get(image_id, [])
            best_index = -1
            best_iou = 0.0
            for index, truth in enumerate(possible):
                overlap = box_iou(box, truth)
                if index not in matched[image_id] and overlap > best_iou:
                    best_index = index
                    best_iou = overlap
            if best_index >= 0 and best_iou >= iou_threshold:
                matched[image_id].add(best_index)
                true_positives += 1
            else:
                false_positives += 1

        ground_truth_count = sum(len(boxes) for boxes in truth_by_image.values())
        precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
        recall = true_positives / ground_truth_count if ground_truth_count else 0.0
        results[category_name] = {
            "ground_truth": ground_truth_count,
            "predictions": len(candidates),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }
    return results


class CocoDataset:
    def __init__(self, data_dir: Path, images: list[dict], annotations: list[dict]):
        self.data_dir = data_dir
        self.images = images
        self.annotations_by_image: dict[int, list[dict]] = defaultdict(list)
        for annotation in annotations:
            self.annotations_by_image[int(annotation["image_id"])].append(annotation)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        import cv2
        import torch

        record = self.images[index]
        image_path = (self.data_dir / record["file_name"]).resolve()
        if not image_path.is_relative_to(self.data_dir.resolve()):
            raise ValueError(f"Image path escapes the dataset directory: {record['file_name']}")
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Could not read annotated image: {record['file_name']}")
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1)

        boxes = []
        labels = []
        areas = []
        crowds = []
        for annotation in self.annotations_by_image.get(int(record["id"]), []):
            x, y, width, height = (float(value) for value in annotation["bbox"])
            boxes.append([x, y, x + width, y + height])
            labels.append(int(annotation["category_id"]))
            areas.append(width * height)
            crowds.append(int(annotation.get("iscrowd", 0)))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([int(record["id"])]),
            "area": torch.tensor(areas, dtype=torch.float32),
            "iscrowd": torch.tensor(crowds, dtype=torch.int64),
        }
        return image_tensor, target


def collate_batch(batch):
    return tuple(zip(*batch))


def evaluate_model(model, loader, device, score_threshold: float) -> dict[str, dict[str, float | int]]:
    import torch

    ground_truth = []
    predictions = []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            device_images = [
                image.to(device, non_blocking=device.type == "cuda").float().div_(255)
                for image in images
            ]
            outputs = model(device_images)
            for target, output in zip(targets, outputs):
                image_id = int(target["image_id"].item())
                for box, category_id in zip(target["boxes"].tolist(), target["labels"].tolist()):
                    x1, y1, x2, y2 = box
                    ground_truth.append({
                        "image_id": image_id,
                        "category_id": int(category_id),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                    })
                for box, category_id, score in zip(
                    output["boxes"].cpu().tolist(),
                    output["labels"].cpu().tolist(),
                    output["scores"].cpu().tolist(),
                ):
                    if float(score) < score_threshold:
                        continue
                    predictions.append({
                        "image_id": image_id,
                        "category_id": int(category_id),
                        "bbox": box,
                        "score": float(score),
                    })
    return calculate_detection_metrics(ground_truth, predictions, score_threshold=score_threshold)


def save_checkpoint(torch, output_path: Path, model, metadata: dict, overwrite: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Checkpoint already exists; use --overwrite to replace it: {output_path}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    temporary_path = output_path.with_name(f"{output_path.name}.{stamp}.tmp")
    try:
        torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, temporary_path)
        if output_path.exists():
            backup = output_path.with_name(f"{output_path.stem}.backup-{stamp}{output_path.suffix}")
            shutil.copy2(output_path, backup)
            print(f"Previous checkpoint preserved at: {backup}")
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "backend" / "data")
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "backend" / "data" / "models" / "detector.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--training-scope", choices=("video", "all"), default="video")
    parser.add_argument(
        "--experimental-no-validation",
        action="store_true",
        help="Fit all selected annotated images and save an experimental candidate without validation metrics.",
    )
    parser.add_argument("--video-validation-cutoff-ms", type=int, default=5000)
    parser.add_argument("--initialization", choices=("coco", "scratch"), default="coco")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--evaluation-score-threshold", type=float, default=0.5)
    parser.add_argument("--min-precision", type=float, default=0.5)
    parser.add_argument("--min-recall", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.lr is not None and args.lr <= 0):
        parser.error("--epochs and --batch-size must be positive, and --lr must be greater than zero")
    if args.video_validation_cutoff_ms < 1:
        parser.error("--video-validation-cutoff-ms must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between zero and one")
    if any(not 0 <= value <= 1 for value in (args.evaluation_score_threshold, args.min_precision, args.min_recall)):
        parser.error("score and metric thresholds must be between zero and one")
    if args.output.exists() and not args.overwrite and not args.experimental_no_validation:
        parser.error(f"Checkpoint already exists; use --overwrite to replace it: {args.output}")

    annotations_path = args.annotations or args.data_dir / "annotations" / "instances.json"
    validation = validate_coco(annotations_path, args.data_dir)
    print(json.dumps({"annotation_validation": validation.__dict__}, ensure_ascii=False, indent=2))
    if not validation.ok:
        print("BLOCKED: correct the COCO errors before training; no checkpoint was created.", file=sys.stderr)
        raise SystemExit(2)

    document = json.loads(annotations_path.read_text(encoding="utf-8"))
    if args.training_scope == "video":
        image_records = [
            image for image in document["images"]
            if str(image.get("group_id", "")).startswith("video:")
        ]
        video_image_ids = {int(image["id"]) for image in image_records}
        annotations = [
            annotation for annotation in document["annotations"]
            if int(annotation["image_id"]) in video_image_ids
        ]
    else:
        image_records = document["images"]
        annotations = document["annotations"]

    if args.experimental_no_validation:
        train_ids = {int(image["id"]) for image in image_records}
        validation_ids: set[int] = set()
        if not train_ids:
            print("BLOCKED: no images are available for experimental training.", file=sys.stderr)
            raise SystemExit(3)
    else:
        try:
            if args.training_scope == "video":
                train_ids, validation_ids = video_temporal_split(
                    image_records,
                    annotations,
                    args.video_validation_cutoff_ms,
                )
            else:
                train_ids, validation_ids = stratified_group_split(
                    image_records,
                    annotations,
                    args.validation_fraction,
                    args.seed,
                )
        except ValueError as error:
            print(f"BLOCKED: {error}", file=sys.stderr)
            raise SystemExit(3)

    try:
        import torch
        from torch.utils.data import DataLoader, Subset
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    except Exception as error:
        print(f"BLOCKED: install backend/requirements-ml.txt in the local backend environment: {error}", file=sys.stderr)
        raise SystemExit(4)

    dataset = CocoDataset(args.data_dir, image_records, annotations)
    train_indices = [index for index, image in enumerate(image_records) if int(image["id"]) in train_ids]
    validation_indices = [index for index, image in enumerate(image_records) if int(image["id"]) in validation_ids]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    learning_rate = args.lr if args.lr is not None else (0.0001 if args.initialization == "coco" else 0.0005)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        generator=generator,
        pin_memory=use_amp,
    )
    validation_loader = None
    if not args.experimental_no_validation:
        validation_loader = DataLoader(
            Subset(dataset, validation_indices),
            batch_size=1,
            shuffle=False,
            collate_fn=collate_batch,
            pin_memory=use_amp,
        )

    torch.manual_seed(args.seed)
    pretrained_weights = (
        FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        if args.initialization == "coco"
        else None
    )
    model = fasterrcnn_resnet50_fpn(weights=pretrained_weights, weights_backbone=None)
    input_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(input_features, len(CATEGORIES) + 1)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(
        f"initialization={args.initialization} learning_rate={learning_rate} "
        f"device={device.type} mixed_precision={use_amp} "
        f"training_scope={args.training_scope}"
    )

    for epoch in range(args.epochs):
        model.train()
        total_loss = torch.zeros((), device=device)
        batches = 0
        for images, targets in train_loader:
            images = [
                image.to(device, non_blocking=use_amp).float().div_(255)
                for image in images
            ]
            targets = [
                {key: value.to(device, non_blocking=use_amp) for key, value in target.items()}
                for target in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    losses = model(images, targets)
                    loss = sum(losses.values())
            else:
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total_loss.add_(loss.detach())
            batches += 1
        if batches == 0:
            raise RuntimeError("Training split is empty")
        print(f"epoch {epoch + 1}/{args.epochs} loss={(total_loss / batches).item():.4f}")

    if args.experimental_no_validation:
        metrics = None
        passed = False
        report = None
    else:
        metrics = evaluate_model(model, validation_loader, device, args.evaluation_score_threshold)
        passed = all(
            result["precision"] >= args.min_precision and result["recall"] >= args.min_recall
            for result in metrics.values()
        )
        report = {
            "validation_groups": len({str(image.get("group_id") or image["file_name"]) for image in image_records if int(image["id"]) in validation_ids}),
            "training_images": len(train_ids),
            "validation_images": len(validation_ids),
            "training_scope": args.training_scope,
            "validation_strategy": "temporal_video" if args.training_scope == "video" else "source_groups",
            "score_threshold": args.evaluation_score_threshold,
            "iou_threshold": 0.5,
            "minimum_precision": args.min_precision,
            "minimum_recall": args.min_recall,
            "per_category": metrics,
            "passed": passed,
        }
    print(json.dumps({"validation_metrics": report}, ensure_ascii=False, indent=2))

    metadata = {
        "task": "object_detection",
        "classes": CATEGORIES,
        "validated": passed,
        "validation_metrics": report,
        "training_images": len(train_ids),
        "validation_images": len(validation_ids),
        "model_version": args.output.stem,
        "training_scope": args.training_scope,
        "candidate_mode": "training_only" if args.experimental_no_validation else None,
        "initialization": args.initialization,
        "pretrained_weights": pretrained_weights.name if pretrained_weights else None,
        "learning_rate": learning_rate,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "mixed_precision": use_amp,
    }
    if args.experimental_no_validation:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        candidate = args.output.with_name(f"{args.output.stem}.candidate-{stamp}{args.output.suffix}")
        save_checkpoint(torch, candidate, model, metadata, overwrite=False)
        print(
            "EXPERIMENTAL ONLY: trained on all selected images; no holdout or validation metrics. "
            f"Production checkpoint was not changed. Candidate saved: {candidate}"
        )
        return
    if not passed:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        candidate = args.output.with_name(f"{args.output.stem}.candidate-{stamp}{args.output.suffix}")
        save_checkpoint(torch, candidate, model, metadata, overwrite=False)
        print(f"BLOCKED: per-category validation did not pass. Candidate saved, but inference remains disabled: {candidate}", file=sys.stderr)
        raise SystemExit(5)

    save_checkpoint(torch, args.output, model, metadata, overwrite=args.overwrite)
    print(f"Validated detector saved: {args.output}")


if __name__ == "__main__":
    main()
