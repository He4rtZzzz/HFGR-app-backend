from __future__ import annotations
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session

from ..config import settings
from ..api.schemas import ModelStatusResponse, VideosResponse, VideoClip, SimulationRunResponse, ExperimentalPreviewResponse, ExperimentalPreviewClip, ClipResult, FrameResult, FrameDetection, TrackResult, BBoxModel, FindingsListResponse, FindingOut, ReviewRequest
from ..infrastructure.db.repository import FindingRepository
from ..vision.video_service import list_clips, get_clip, media_type_for
from ..vision.detector import FileDetectorAdapter
from ..vision.simulation import analyze_clip

router = APIRouter()

# singletons created in app.state; dependency getters below

def get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def get_detector(request: Request) -> FileDetectorAdapter:
    return request.app.state.detector


def get_experimental_detector(request: Request) -> tuple[FileDetectorAdapter, Path]:
    production_detector: FileDetectorAdapter = request.app.state.detector
    candidate_path = production_detector.latest_candidate_path()
    if candidate_path is None:
        raise HTTPException(status_code=404, detail={'code': 'candidate_not_found', 'message': 'No experimental candidate checkpoint is available'})
    candidate_stat = candidate_path.stat()
    cache_key = (str(candidate_path.resolve()), candidate_stat.st_mtime_ns, candidate_stat.st_size)
    cached = getattr(request.app.state, 'experimental_candidate_cache', None)
    if cached is not None and cached[0] == cache_key:
        return cached[1], candidate_path
    detector = FileDetectorAdapter(
        model_path=candidate_path,
        annotations_path=Path(settings.annotations_path),
        data_dir=Path(settings.data_dir),
        model_version=f'{settings.model_version}-experimental',
        score_threshold=settings.score_threshold,
        allow_unvalidated_candidate=True,
    )
    request.app.state.experimental_candidate_cache = (cache_key, detector)
    return detector, candidate_path


def get_repo(db: Session = Depends(get_db)) -> FindingRepository:
    return FindingRepository(db)


@router.get('/health')
def health(request: Request):
    # check DB
    try:
        db = request.app.state.session_factory()
        try:
            db.execute(__import__('sqlalchemy').text('SELECT 1'))
        finally:
            db.close()
    except Exception:
        raise HTTPException(status_code=503, detail={'code': 'db_unavailable', 'message': 'Database unavailable'})
    return {'status': 'ok', 'database': 'ok'}


@router.get('/model/status', response_model=ModelStatusResponse)
def model_status(detector: FileDetectorAdapter = Depends(get_detector)):
    state = detector.model_state()
    return ModelStatusResponse(
        status=state.status,
        task='object_detection',
        model_version=state.model_version,
        classes=state.classes,
        annotation_format='coco',
        trained=state.trained,
        detail=state.detail,
        experimental_candidate_available=state.experimental_candidate_available,
    )


@router.get('/simulations/videos', response_model=VideosResponse)
def simulation_videos():
    try:
        clips = list_clips(Path(settings.data_dir))
    except LookupError:
        raise HTTPException(status_code=404, detail={'code': 'video_not_found', 'message': 'A required video clip was not found'})
    except RuntimeError:
        raise HTTPException(status_code=409, detail={'code': 'videos_not_configured', 'message': 'Each video folder must contain exactly one supported video'})
    return VideosResponse(clips=[VideoClip(kind=c.kind, filename=c.filename, content_url=c.content_url) for c in clips])


@router.get('/simulations/videos/{kind}/content')
def simulation_video_content(kind: str, request: Request):
    try:
        clip = get_clip(Path(settings.data_dir), kind)
    except LookupError:
        raise HTTPException(status_code=404, detail={'code': 'video_not_found', 'message': 'Video clip not found'})
    except RuntimeError:
        raise HTTPException(status_code=409, detail={'code': 'videos_not_configured', 'message': 'Video folder must contain exactly one supported video'})
    # basic content validation
    if clip.path.suffix.lower() not in {'.mp4','.mov','.avi','.mkv','.webm'}:
        raise HTTPException(status_code=415, detail={'code': 'unsupported_video', 'message': 'Unsupported video format'})
    return FileResponse(str(clip.path), media_type=media_type_for(clip.path), filename=clip.filename)


@router.post('/simulations/run', response_model=SimulationRunResponse)
def run_simulation(detector: FileDetectorAdapter = Depends(get_detector), repo: FindingRepository = Depends(get_repo)):
    # verify clips configured first
    try:
        clips = list_clips(Path(settings.data_dir))
    except LookupError:
        raise HTTPException(status_code=404, detail={'code': 'video_not_found', 'message': 'A required video clip was not found'})
    except RuntimeError:
        raise HTTPException(status_code=409, detail={'code': 'videos_not_configured', 'message': 'Each video folder must contain exactly one supported video'})

    state = detector.model_state()
    if state.status == 'not_trained':
        raise HTTPException(status_code=503, detail={'code': 'model_not_trained', 'message': state.detail or 'Model is not trained'})
    if state.status != 'ready':
        raise HTTPException(status_code=503, detail={'code': 'model_unavailable', 'message': state.detail or 'Model is unavailable'})

    run_id = str(uuid.uuid4())
    evidence_dir = Path(settings.data_dir) / 'evidence'
    results = []
    try:
        # enforce fixed order good then defective
        for kind in ['good', 'defective']:
            analysis = analyze_clip(
                kind=kind,
                data_dir=Path(settings.data_dir),
                detector=detector,
                frame_stride_ms=settings.frame_stride_ms,
                score_threshold=settings.score_threshold,
                run_id=run_id,
                repo=repo if kind == 'defective' else None,
                evidence_dir=evidence_dir,
                model_version=state.model_version,
            )
            results.append(ClipResult(
                kind=analysis.kind,
                status=analysis.status,
                duration_ms=analysis.duration_ms,
                frames=[FrameResult(captured_at_ms=f['captured_at_ms'], detections=[FrameDetection(**d) for d in f['detections']]) for f in analysis.frames],
                tracks=[TrackResult(**t) for t in analysis.tracks],
            ))
    except HTTPException:
        raise
    except ValueError as e:
        if str(e) == 'invalid_video':
            raise HTTPException(status_code=422, detail={'code': 'invalid_video', 'message': 'Video is invalid or has no processable frames'})
        raise HTTPException(status_code=422, detail={'code': 'invalid_video', 'message': 'Video could not be processed'})
    except RuntimeError:
        raise HTTPException(status_code=500, detail={'code': 'internal_error', 'message': 'Simulation failed'})
    except Exception:
        raise HTTPException(status_code=500, detail={'code': 'internal_error', 'message': 'Simulation failed'})

    return SimulationRunResponse(status='completed', run_id=run_id, clips=results)


@router.post('/simulations/preview-candidate', response_model=ExperimentalPreviewResponse)
def preview_candidate(
    save_findings: bool = False,
    candidate: tuple[FileDetectorAdapter, Path] = Depends(get_experimental_detector),
    repo: FindingRepository = Depends(get_repo),
):
    candidate_detector, candidate_path = candidate
    try:
        list_clips(Path(settings.data_dir))
    except LookupError:
        raise HTTPException(status_code=404, detail={'code': 'video_not_found', 'message': 'A required video clip was not found'})
    except RuntimeError:
        raise HTTPException(status_code=409, detail={'code': 'videos_not_configured', 'message': 'Each video folder must contain exactly one supported video'})

    run_id = str(uuid.uuid4())
    results = []
    preview_frame_stride_ms = max(settings.frame_stride_ms, 2000)
    try:
        for kind in ['good', 'defective']:
            analysis = analyze_clip(
                kind=kind,
                data_dir=Path(settings.data_dir),
                detector=candidate_detector,
                frame_stride_ms=preview_frame_stride_ms,
                score_threshold=settings.score_threshold,
                run_id=run_id,
                repo=repo if save_findings and kind == 'defective' else None,
                evidence_dir=Path(settings.data_dir) / 'evidence',
                model_version=f'{settings.model_version}-experimental:{candidate_path.name}',
                persist_defective=save_findings,
            )
            frames = [
                FrameResult(
                    captured_at_ms=frame['captured_at_ms'],
                    detections=[FrameDetection(**detection) for detection in frame['detections']],
                )
                for frame in analysis.frames
            ]
            results.append(ExperimentalPreviewClip(
                kind=analysis.kind,
                duration_ms=analysis.duration_ms,
                frames=frames,
                detection_count=sum(len(frame.detections) for frame in frames),
                findings_saved=len(analysis.tracks),
            ))
    except ValueError as error:
        if str(error) == 'invalid_video':
            raise HTTPException(status_code=422, detail={'code': 'invalid_video', 'message': 'Video is invalid or has no processable frames'})
        raise HTTPException(status_code=500, detail={'code': 'experimental_preview_failed', 'message': 'Candidate checkpoint could not be loaded or used for inference'})
    except RuntimeError:
        raise HTTPException(status_code=500, detail={'code': 'experimental_preview_failed', 'message': 'Candidate inference failed'})
    except Exception:
        raise HTTPException(status_code=500, detail={'code': 'experimental_preview_failed', 'message': 'Experimental preview failed due to an internal error'})

    return ExperimentalPreviewResponse(
        persisted=save_findings,
        candidate_filename=candidate_path.name,
        sample_interval_ms=preview_frame_stride_ms,
        warning=(
            'Predicciones experimentales; requieren revisión humana. '
            + ('Los hallazgos del clip defectuoso se guardaron para revisión humana.' if save_findings
               else 'No se guardaron hallazgos ni evidencias.')
        ),
        clips=results,
    )


def _finding_to_out(f) -> FindingOut:
    return FindingOut(
        id=f.id,
        run_id=f.run_id,
        clip_kind=f.clip_kind,
        track_id=f.track_id,
        captured_at_ms=f.captured_at_ms,
        predicted_category=f.predicted_category,
        model_score=f.model_score,
        bbox=BBoxModel(**f.bbox),
        model_version=f.model_version,
        evidence_url=f"/api/v1/findings/{f.id}/evidence",
        review_status=f.review_status,
        human_decision=f.human_decision,
        human_category=f.human_category,
        reviewed_at=f.reviewed_at.isoformat() if f.reviewed_at else None,
    )


@router.get('/findings', response_model=FindingsListResponse)
def list_findings(review_status: str | None = None, predicted_category: str | None = None, repo: FindingRepository = Depends(get_repo)):
    if review_status and review_status not in ('pending','reviewed'):
        raise HTTPException(status_code=422, detail={'code': 'validation_error', 'message': 'Invalid review_status'})
    if predicted_category and predicted_category not in ['crack','surface_bubbles','discoloration','glazing_defect','missing_paint','deformation','broken_piece']:
        raise HTTPException(status_code=422, detail={'code': 'validation_error', 'message': 'Invalid predicted_category'})
    items = repo.list(review_status=review_status, predicted_category=predicted_category)
    return FindingsListResponse(items=[_finding_to_out(i) for i in items], total=len(items))


@router.get('/findings/{finding_id}', response_model=FindingOut)
def get_finding(finding_id: str, repo: FindingRepository = Depends(get_repo)):
    f = repo.get(finding_id)
    if not f:
        raise HTTPException(status_code=404, detail={'code': 'not_found', 'message': 'Finding not found'})
    return _finding_to_out(f)


@router.get('/findings/{finding_id}/evidence')
def get_finding_evidence(finding_id: str, repo: FindingRepository = Depends(get_repo)):
    f = repo.get(finding_id)
    if not f:
        raise HTTPException(status_code=404, detail={'code': 'not_found', 'message': 'Finding not found'})
    # evidence path is relative to data dir
    data_dir = Path(settings.data_dir)
    path = (data_dir / f.evidence_path).resolve()
    data_dir_resolved = data_dir.resolve()
    if not str(path).startswith(str(data_dir_resolved)):
        raise HTTPException(status_code=404, detail={'code': 'not_found', 'message': 'Evidence not found'})
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail={'code': 'not_found', 'message': 'Evidence not found'})
    return FileResponse(str(path), media_type=media_type_for(path))


@router.patch('/findings/{finding_id}/review', response_model=FindingOut)
def review_finding(finding_id: str, payload: ReviewRequest, repo: FindingRepository = Depends(get_repo)):
    f = repo.get(finding_id)
    if not f:
        raise HTTPException(status_code=404, detail={'code': 'not_found', 'message': 'Finding not found'})
    # validation rules
    if payload.human_decision == 'defect_confirmed':
        if payload.human_category is None:
            raise HTTPException(status_code=422, detail={'code': 'validation_error', 'message': 'human_category is required when defect is confirmed'})
    else:
        if payload.human_category is not None:
            raise HTTPException(status_code=422, detail={'code': 'validation_error', 'message': 'human_category must be null when not confirmed'})
    try:
        f = repo.apply_review(f, human_decision=payload.human_decision, human_category=payload.human_category)
    except ValueError:
        raise HTTPException(status_code=422, detail={'code': 'validation_error', 'message': 'Invalid review payload'})
    return _finding_to_out(f)
