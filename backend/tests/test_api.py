from pathlib import Path
import json
import os
import pytest
from types import SimpleNamespace

# Skip tests requiring cv2 when not installed.
cv2 = pytest.importorskip('cv2', reason='opencv-python-headless not installed in this environment')

from fastapi.testclient import TestClient
from conftest import make_app, FakeDetector, write_dummy_video
from backend.app.api import routes


def test_model_status_reports_candidate_without_activating_it(tmp_path):
    app, data_dir = make_app(tmp_path)
    candidate = data_dir / 'models' / 'detector.candidate-test.pt'
    candidate.write_bytes(b'candidate')

    response = TestClient(app).get('/api/v1/model/status')

    assert response.status_code == 200
    assert response.json()['status'] == 'not_trained'
    assert response.json()['trained'] is False
    assert response.json()['experimental_candidate_available'] is True


def test_health_ok(tmp_path):
    app, data_dir = make_app(tmp_path)
    client = TestClient(app)
    r = client.get('/api/v1/health')
    assert r.status_code == 200
    assert r.json() == {'status': 'ok', 'database': 'ok'}


def test_model_status_not_trained_when_no_checkpoint(tmp_path):
    app, data_dir = make_app(tmp_path)
    client = TestClient(app)
    r = client.get('/api/v1/model/status')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'not_trained'
    assert body['trained'] is False
    assert body['task'] == 'object_detection'
    assert body['annotation_format'] == 'coco'
    assert len(body['classes']) == 7


def test_videos_not_found(tmp_path):
    app, data_dir = make_app(tmp_path)
    client = TestClient(app)
    r = client.get('/api/v1/simulations/videos')
    assert r.status_code == 404
    assert r.json()['code'] == 'video_not_found'


def test_videos_not_configured_when_multiple(tmp_path):
    app, data_dir = make_app(tmp_path)
    # create two videos in good
    write_dummy_video(data_dir / 'videos' / 'good' / 'a.mp4')
    write_dummy_video(data_dir / 'videos' / 'good' / 'b.mp4')
    write_dummy_video(data_dir / 'videos' / 'defective' / 'c.mp4')
    client = TestClient(app)
    r = client.get('/api/v1/simulations/videos')
    assert r.status_code == 409
    assert r.json()['code'] == 'videos_not_configured'


def test_videos_list_order(tmp_path):
    app, data_dir = make_app(tmp_path)
    write_dummy_video(data_dir / 'videos' / 'good' / 'good.mp4')
    write_dummy_video(data_dir / 'videos' / 'defective' / 'bad.mp4')
    client = TestClient(app)
    r = client.get('/api/v1/simulations/videos')
    assert r.status_code == 200
    clips = r.json()['clips']
    assert [c['kind'] for c in clips] == ['good', 'defective']


def test_run_returns_503_when_not_trained(tmp_path):
    app, data_dir = make_app(tmp_path)
    write_dummy_video(data_dir / 'videos' / 'good' / 'good.mp4')
    write_dummy_video(data_dir / 'videos' / 'defective' / 'bad.mp4')
    client = TestClient(app)
    r = client.post('/api/v1/simulations/run')
    assert r.status_code == 503
    assert r.json()['code'] == 'model_not_trained'


def test_candidate_preview_is_not_persisted_and_does_not_unblock_simulation(tmp_path):
    production_detector = FakeDetector()
    app, data_dir = make_app(tmp_path, detector=production_detector)
    write_dummy_video(data_dir / 'videos' / 'good' / 'good.mp4', frames=3)
    write_dummy_video(data_dir / 'videos' / 'defective' / 'bad.mp4', frames=3)

    preview_detector = FakeDetector(state_status='ready', trained=True, detail=None)
    preview_detector.frames = [[{
        'category': 'crack',
        'score': 0.9,
        'bbox': {'x_min': 0.1, 'y_min': 0.1, 'x_max': 0.2, 'y_max': 0.2},
    }]]
    candidate_path = data_dir / 'models' / 'detector.candidate-test.pt'
    app.dependency_overrides[routes.get_experimental_detector] = lambda: (preview_detector, candidate_path)
    client = TestClient(app)

    preview = client.post('/api/v1/simulations/preview-candidate')
    assert preview.status_code == 200
    body = preview.json()
    assert body['mode'] == 'experimental'
    assert body['validated'] is False
    assert body['persisted'] is False
    assert body['candidate_filename'] == candidate_path.name
    assert body['sample_interval_ms'] == 2000
    assert len(body['clips'][0]['frames']) == 1
    assert body['clips'][0]['detection_count'] > 0

    findings = client.get('/api/v1/findings')
    assert findings.status_code == 200
    assert findings.json()['total'] == 0
    assert list((data_dir / 'evidence').iterdir()) == []

    normal_run = client.post('/api/v1/simulations/run')
    assert normal_run.status_code == 503
    assert normal_run.json()['code'] == 'model_not_trained'


def test_candidate_can_save_defective_findings_without_enabling_normal_simulation(tmp_path):
    app, data_dir = make_app(tmp_path, detector=FakeDetector())
    write_dummy_video(data_dir / 'videos' / 'good' / 'good.mp4', frames=3)
    write_dummy_video(data_dir / 'videos' / 'defective' / 'bad.mp4', frames=3)
    candidate = FakeDetector()
    detection = {'category': 'crack', 'score': 0.9, 'bbox': {'x_min': 0.1, 'y_min': 0.1, 'x_max': 0.2, 'y_max': 0.2}}
    candidate.frames = [[detection], [detection]]
    candidate_path = data_dir / 'models' / 'detector.candidate-test.pt'
    app.dependency_overrides[routes.get_experimental_detector] = lambda: (candidate, candidate_path)
    client = TestClient(app)

    response = client.post('/api/v1/simulations/preview-candidate?save_findings=true')
    assert response.status_code == 200
    body = response.json()
    assert body['validated'] is False
    assert body['persisted'] is True
    assert [clip['findings_saved'] for clip in body['clips']] == [0, 1]
    assert body['clips'][0]['detection_count'] == 1
    findings = client.get('/api/v1/findings').json()
    assert findings['total'] == 1
    finding = findings['items'][0]
    assert finding['clip_kind'] == 'defective'
    assert finding['review_status'] == 'pending'
    assert finding['model_version'].endswith('-experimental:detector.candidate-test.pt')
    assert client.get(finding['evidence_url']).status_code == 200
    review = client.patch(f"/api/v1/findings/{finding['id']}/review", json={
        'human_decision': 'defect_confirmed', 'human_category': 'crack',
    })
    assert review.status_code == 200
    assert review.json()['human_decision'] == 'defect_confirmed'
    assert client.post('/api/v1/simulations/run').status_code == 503


def test_candidate_save_rolls_back_findings_and_evidence_on_failure(tmp_path, monkeypatch):
    app, data_dir = make_app(tmp_path, detector=FakeDetector())
    write_dummy_video(data_dir / 'videos' / 'good' / 'good.mp4', frames=3)
    write_dummy_video(data_dir / 'videos' / 'defective' / 'bad.mp4', frames=3)
    candidate = FakeDetector()
    candidate.frames = [[], [
        {'category': 'crack', 'score': 0.9, 'bbox': {'x_min': 0.1, 'y_min': 0.1, 'x_max': 0.2, 'y_max': 0.2}},
        {'category': 'crack', 'score': 0.9, 'bbox': {'x_min': 0.6, 'y_min': 0.6, 'x_max': 0.8, 'y_max': 0.8}},
    ]]
    app.dependency_overrides[routes.get_experimental_detector] = lambda: (candidate, data_dir / 'models' / 'detector.candidate-test.pt')
    original = routes.FindingRepository.create_for_track
    calls = 0

    def fail_second(self, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('simulated database failure')
        return original(self, **kwargs)

    monkeypatch.setattr(routes.FindingRepository, 'create_for_track', fail_second)
    client = TestClient(app)
    response = client.post('/api/v1/simulations/preview-candidate?save_findings=true')
    assert response.status_code == 500
    assert client.get('/api/v1/findings').json()['total'] == 0
    assert list((data_dir / 'evidence').iterdir()) == []


def test_experimental_detector_cache_reuses_adapter_and_refreshes_new_checkpoint(tmp_path, monkeypatch):
    production_detector = FakeDetector()
    app, data_dir = make_app(tmp_path, detector=production_detector)
    candidate_path = data_dir / 'models' / 'detector.candidate-cache.pt'
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_path.write_bytes(b'candidate')
    production_detector.latest_candidate_path = lambda: candidate_path

    created = []

    class CachedAdapter:
        def __init__(self, **kwargs):
            created.append(self)

    monkeypatch.setattr(routes, 'FileDetectorAdapter', CachedAdapter)
    request = SimpleNamespace(app=SimpleNamespace(state=app.state))

    first, _ = routes.get_experimental_detector(request)
    second, _ = routes.get_experimental_detector(request)
    assert first is second
    assert len(created) == 1

    candidate_path.write_bytes(b'updated candidate')
    refreshed, _ = routes.get_experimental_detector(request)
    assert refreshed is not first
    assert len(created) == 2


def test_run_good_control_detections_not_persisted(tmp_path):
    detector = FakeDetector(state_status='ready', trained=True, detail=None)
    # provide detections for first few frames of good clip, then none
    detector.frames = [
        [{'category': 'crack', 'score': 0.9, 'bbox': {'x_min':0.1,'y_min':0.1,'x_max':0.2,'y_max':0.2}}],
        [],
        [],
        [],
        [],
        # defective clip frames
        [{'category': 'crack', 'score': 0.95, 'bbox': {'x_min':0.1,'y_min':0.1,'x_max':0.2,'y_max':0.2}}],
        [{'category': 'crack', 'score': 0.96, 'bbox': {'x_min':0.11,'y_min':0.1,'x_max':0.21,'y_max':0.2}}],
        [],
        [],
        [],
    ]
    app, data_dir = make_app(tmp_path, detector=detector)
    write_dummy_video(data_dir / 'videos' / 'good' / 'good.mp4', frames=5)
    write_dummy_video(data_dir / 'videos' / 'defective' / 'bad.mp4', frames=5)
    client = TestClient(app)
    r = client.post('/api/v1/simulations/run')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'completed'
    assert body['clips'][0]['kind'] == 'good'
    assert body['clips'][0]['status'] == 'control_detections'
    # good must not persist tracks
    assert body['clips'][0]['tracks'] == []
    # but should include frame detections
    assert any(len(f['detections']) > 0 for f in body['clips'][0]['frames'])

    assert body['clips'][1]['kind'] == 'defective'
    assert body['clips'][1]['status'] == 'findings'
    assert len(body['clips'][1]['tracks']) == 1
    track = body['clips'][1]['tracks'][0]
    assert track['predicted_category'] == 'crack'
    assert track['review_status'] == 'pending'

    # findings list should only contain defective track
    r2 = client.get('/api/v1/findings')
    assert r2.status_code == 200
    items = r2.json()['items']
    assert len(items) == 1
    assert items[0]['clip_kind'] == 'defective'

    # evidence exists
    ev = client.get(items[0]['evidence_url'])
    assert ev.status_code == 200
    assert ev.headers['content-type'].startswith('image/')


def test_review_flow(tmp_path):
    detector = FakeDetector(state_status='ready', trained=True, detail=None)
    detector.frames = [
        [],[],[],[],[],
        [{'category': 'missing_paint', 'score': 0.8, 'bbox': {'x_min':0.2,'y_min':0.2,'x_max':0.4,'y_max':0.4}}],
        [],[],[],[],
    ]
    app, data_dir = make_app(tmp_path, detector=detector)
    write_dummy_video(data_dir / 'videos' / 'good' / 'good.mp4', frames=5)
    write_dummy_video(data_dir / 'videos' / 'defective' / 'bad.mp4', frames=5)
    client = TestClient(app)
    run = client.post('/api/v1/simulations/run')
    assert run.status_code == 200
    finding_id = run.json()['clips'][1]['tracks'][0]['id']

    # confirm with corrected category
    r = client.patch(f'/api/v1/findings/{finding_id}/review', json={'human_decision':'defect_confirmed','human_category':'crack'})
    assert r.status_code == 200
    body = r.json()
    assert body['review_status'] == 'reviewed'
    assert body['human_decision'] == 'defect_confirmed'
    assert body['human_category'] == 'crack'
    # predicted category preserved
    assert body['predicted_category'] == 'missing_paint'

    # can update review to not_confirmed and finding persists
    r2 = client.patch(f'/api/v1/findings/{finding_id}/review', json={'human_decision':'not_confirmed'})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2['human_decision'] == 'not_confirmed'
    assert body2['human_category'] is None
    assert body2['review_status'] == 'reviewed'

    # still present
    r3 = client.get('/api/v1/findings')
    assert r3.json()['total'] == 1


def test_review_validation(tmp_path):
    detector = FakeDetector(state_status='ready', trained=True, detail=None)
    detector.frames = [[],[],[],[],[], [{'category': 'crack', 'score': 0.8, 'bbox': {'x_min':0.2,'y_min':0.2,'x_max':0.4,'y_max':0.4}}],[],[],[],[]]
    app, data_dir = make_app(tmp_path, detector=detector)
    write_dummy_video(data_dir / 'videos' / 'good' / 'good.mp4', frames=5)
    write_dummy_video(data_dir / 'videos' / 'defective' / 'bad.mp4', frames=5)
    client = TestClient(app)
    run = client.post('/api/v1/simulations/run')
    finding_id = run.json()['clips'][1]['tracks'][0]['id']

    r = client.patch(f'/api/v1/findings/{finding_id}/review', json={'human_decision':'defect_confirmed'})
    assert r.status_code == 422
    r = client.patch(f'/api/v1/findings/{finding_id}/review', json={'human_decision':'not_confirmed','human_category':'crack'})
    assert r.status_code == 422
