from pathlib import Path

import pytest

from backend.app.vision.annotation_validation import CAT_IDS
from backend.scripts.annotate_coco import add_box, create_document, discover_images, group_id_for
from backend.scripts.extract_video_frames import extract_clip_frames
from backend.scripts.train_detector import (
    CocoDataset,
    calculate_detection_metrics,
    save_checkpoint,
    stratified_group_split,
    video_temporal_split,
)


def _annotations_for_all_categories(image_ids):
    return [
        {"image_id": image_id, "category_id": category_id, "bbox": [1, 1, 4, 4]}
        for image_id in image_ids
        for category_id in CAT_IDS
    ]


def test_group_split_keeps_all_seven_categories_in_both_sets():
    images = [
        {"id": image_id, "file_name": f"images/piece-{image_id}.jpg", "group_id": f"piece-{image_id}"}
        for image_id in range(1, 5)
    ]

    training_ids, validation_ids = stratified_group_split(
        images,
        _annotations_for_all_categories([1, 2, 3, 4]),
        validation_fraction=0.25,
        seed=7,
    )

    assert training_ids.isdisjoint(validation_ids)
    assert training_ids | validation_ids == {1, 2, 3, 4}
    assert training_ids and validation_ids


def test_group_split_rejects_category_seen_in_only_one_independent_group():
    images = [
        {"id": image_id, "file_name": f"images/piece-{image_id}.jpg", "group_id": f"piece-{image_id}"}
        for image_id in range(1, 4)
    ]
    annotations = _annotations_for_all_categories([1, 2, 3])
    annotations = [item for item in annotations if item["category_id"] != 7 or item["image_id"] != 2]
    annotations = [item for item in annotations if item["category_id"] != 7 or item["image_id"] != 3]

    with pytest.raises(ValueError, match="two independent source groups"):
        stratified_group_split(images, annotations, validation_fraction=0.25, seed=7)


def test_video_temporal_split_holds_out_later_frames_from_both_clips():
    images = [
        {"id": 1, "file_name": "frames/defective/clip_00002750ms.jpg", "group_id": "video:defective"},
        {"id": 2, "file_name": "frames/defective/clip_00006500ms.jpg", "group_id": "video:defective"},
        {"id": 3, "file_name": "frames/good/clip_00002750ms.jpg", "group_id": "video:good"},
        {"id": 4, "file_name": "frames/good/clip_00006500ms.jpg", "group_id": "video:good"},
    ]

    training_ids, validation_ids = video_temporal_split(
        images,
        _annotations_for_all_categories([1, 2]),
        cutoff_ms=5000,
    )

    assert training_ids == {1, 3}
    assert validation_ids == {2, 4}


def test_detection_metrics_count_duplicate_box_as_false_positive():
    ground_truth = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 10, 10]}]
    predictions = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.8},
    ]

    metrics = calculate_detection_metrics(ground_truth, predictions, categories={1: "crack"})

    assert metrics["crack"]["precision"] == 0.5
    assert metrics["crack"]["recall"] == 1.0


def test_annotation_box_exports_coco_xywh_and_category_id():
    document = create_document()
    image = {"id": 1, "file_name": "images/defective/piece.jpg", "width": 100, "height": 80}
    document["images"].append(image)

    add_box(document, image, "missing_paint", [10, 12, 20, 18])

    assert document["annotations"] == [{
        "id": 1,
        "image_id": 1,
        "category_id": 5,
        "bbox": [10.0, 12.0, 20.0, 18.0],
        "area": 360.0,
        "iscrowd": 0,
    }]


def test_video_annotation_queue_filters_to_unreviewed_one_second_frames(tmp_path):
    frame_dir = tmp_path / "frames" / "defective"
    frame_dir.mkdir(parents=True)
    names = [
        "clip_00000000ms.jpg",
        "clip_00000250ms.jpg",
        "clip_00001000ms.jpg",
        "clip_00002000ms.jpg",
    ]
    for name in names:
        (frame_dir / name).write_bytes(b"frame")
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "reference.jpg").write_bytes(b"reference")

    pending = discover_images(
        tmp_path,
        video_only=True,
        video_interval_ms=1000,
        unreviewed_only=True,
        reviewed_file_names={"frames/defective/clip_00000000ms.jpg"},
    )

    assert [path.name for path in pending] == ["clip_00001000ms.jpg", "clip_00002000ms.jpg"]


def test_video_annotation_queue_can_isolate_selected_video_stems(tmp_path):
    frame_dir = tmp_path / "frames" / "defective"
    frame_dir.mkdir(parents=True)
    names = [
        "old_clip_00001000ms.jpg",
        "new_clip_00001000ms.jpg",
        "new_clip_00001250ms.jpg",
        "newer_clip_00002000ms.jpg",
    ]
    for name in names:
        (frame_dir / name).write_bytes(b"frame")

    pending = discover_images(
        tmp_path,
        video_only=True,
        video_interval_ms=1000,
        video_stems={"new_clip"},
        unreviewed_only=True,
    )

    assert [path.name for path in pending] == ["new_clip_00001000ms.jpg"]


def test_session_annotation_input_scans_only_new_images_and_groups_by_piece(tmp_path):
    session_dir = tmp_path / "session-input"
    piece_one = session_dir / "piece-001"
    piece_two = session_dir / "piece-002"
    piece_one.mkdir(parents=True)
    piece_two.mkdir(parents=True)
    first_view = piece_one / "front.jpg"
    second_view = piece_one / "side.jpg"
    other_piece = piece_two / "front.jpg"
    for path in (first_view, second_view, other_piece):
        path.write_bytes(b"image")

    legacy_image = tmp_path / "images" / "defective" / "old.jpg"
    legacy_image.parent.mkdir(parents=True)
    legacy_image.write_bytes(b"old")
    old_frame = tmp_path / "frames" / "defective" / "clip_00001000ms.jpg"
    old_frame.parent.mkdir(parents=True)
    old_frame.write_bytes(b"old frame")

    pending = discover_images(
        tmp_path,
        input_dir=Path("session-input"),
        unreviewed_only=True,
        reviewed_file_names={"session-input/piece-001/front.jpg"},
    )

    assert [path.relative_to(tmp_path).as_posix() for path in pending] == [
        "session-input/piece-001/side.jpg",
        "session-input/piece-002/front.jpg",
    ]
    assert group_id_for(tmp_path, first_view, Path("session-input")) == group_id_for(
        tmp_path, second_view, Path("session-input")
    )
    assert group_id_for(tmp_path, first_view, Path("session-input")) != group_id_for(
        tmp_path, other_piece, Path("session-input")
    )


def test_session_annotation_input_rejects_directory_outside_data_root(tmp_path):
    with pytest.raises(ValueError, match="child directory"):
        discover_images(tmp_path, input_dir=tmp_path.parent)


def test_coco_dataset_keeps_rgb_pixels_as_uint8_until_device_transfer(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    image_path = tmp_path / "images" / "defective" / "piece.png"
    image_path.parent.mkdir(parents=True)
    bgr = np.zeros((8, 10, 3), dtype=np.uint8)
    bgr[:] = (10, 20, 30)
    assert cv2.imwrite(str(image_path), bgr)

    dataset = CocoDataset(
        tmp_path,
        [{"id": 1, "file_name": "images/defective/piece.png"}],
        [{"image_id": 1, "category_id": 1, "bbox": [2, 3, 4, 2]}],
    )

    image, target = dataset[0]

    assert image.dtype == torch.uint8
    assert image.shape == (3, 8, 10)
    assert image[:, 0, 0].tolist() == [30, 20, 10]
    assert target["boxes"].tolist() == [[2.0, 3.0, 6.0, 5.0]]


def test_video_frame_extraction_is_repeatable_without_overwriting(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    video_path = tmp_path / "videos" / "good" / "sample.mp4"
    video_path.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        4,
        (32, 32),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 encoder is unavailable")
    for frame_index in range(8):
        writer.write(np.full((32, 32, 3), frame_index * 20, dtype=np.uint8))
    writer.release()

    extracted = extract_clip_frames(tmp_path, "good", interval_ms=500)
    assert extracted
    initial_bytes = {path.name: path.read_bytes() for path in extracted}

    assert extract_clip_frames(tmp_path, "good", interval_ms=500) == []
    assert {path.name: path.read_bytes() for path in extracted} == initial_bytes


def test_checkpoint_overwrite_preserves_the_previous_model(tmp_path):
    class FakeTorch:
        @staticmethod
        def save(value, path):
            Path(path).write_text(value["metadata"]["version"], encoding="utf-8")

    class FakeModel:
        @staticmethod
        def state_dict():
            return {}

    output = tmp_path / "detector.pt"
    output.write_text("previous", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_checkpoint(FakeTorch, output, FakeModel(), {"version": "new"}, overwrite=False)

    save_checkpoint(FakeTorch, output, FakeModel(), {"version": "new"}, overwrite=True)

    backups = list(tmp_path.glob("detector.backup-*.pt"))
    assert output.read_text(encoding="utf-8") == "new"
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "previous"
