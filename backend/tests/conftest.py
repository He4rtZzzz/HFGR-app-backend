from __future__ import annotations
import json
import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.config import settings


class FakeDetector:
    def __init__(self, state_status='not_trained', trained=False, detail='No trained checkpoint found.', model_version='test-model'):
        self._state_status = state_status
        self._trained = trained
        self._detail = detail
        self._model_version = model_version
        self.frames = []  # list of detections per call

    def model_state(self):
        from backend.app.vision.detector import ModelState
        return ModelState(status=self._state_status, trained=self._trained, detail=self._detail, model_version=self._model_version)

    def detect_frame(self, frame_bgr):
        # Return pre-programmed detections by call count
        if not hasattr(self, '_i'):
            self._i = 0
        i = self._i
        self._i += 1
        if i < len(self.frames):
            return self.frames[i]
        return []


def make_app(tmp_path: Path, detector=None):
    data_dir = tmp_path / 'data'
    (data_dir / 'videos' / 'good').mkdir(parents=True)
    (data_dir / 'videos' / 'defective').mkdir(parents=True)
    (data_dir / 'images' / 'good').mkdir(parents=True)
    (data_dir / 'images' / 'defective').mkdir(parents=True)
    (data_dir / 'annotations').mkdir(parents=True)
    (data_dir / 'models').mkdir(parents=True)
    (data_dir / 'evidence').mkdir(parents=True)
    # tiny fake videos? We'll create minimal mp4-like files? OpenCV cannot read empty files.
    # Instead we'll create actual small video files using cv2 if available; else skip video-content tests.
    db_path = data_dir / 'test.sqlite3'
    os.environ['DATABASE_URL'] = f"sqlite:///{db_path.as_posix()}"
    os.environ['DATA_DIR'] = str(data_dir)
    os.environ['ANNOTATIONS_PATH'] = str(data_dir / 'annotations' / 'instances.json')
    os.environ['MODEL_PATH'] = str(data_dir / 'models' / 'detector.pt')
    os.environ['MODEL_VERSION'] = 'test-model'
    os.environ['CORS_ORIGINS'] = 'http://127.0.0.1:5173'
    os.environ['FRAME_STRIDE_MS'] = '100'
    os.environ['SCORE_THRESHOLD'] = '0.5'
    # reload settings by creating app which reads global settings; settings was already instantiated.
    # We'll patch settings directly.
    settings.database_url = f"sqlite:///{db_path.as_posix()}"
    settings.data_dir = str(data_dir)
    settings.annotations_path = str(data_dir / 'annotations' / 'instances.json')
    settings.model_path = str(data_dir / 'models' / 'detector.pt')
    settings.model_version = 'test-model'
    settings.frame_stride_ms = 100
    settings.score_threshold = 0.5
    app = create_app()
    if detector is not None:
        app.state.detector = detector
    return app, data_dir


def write_dummy_video(path: Path, frames=10, width=64, height=64, fps=10):
    import cv2
    import numpy as np
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (i * 10 % 255, 50, 100)
        out.write(frame)
    out.release()
