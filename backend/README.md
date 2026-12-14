# Ceramic Inspection Backend (local)

Local FastAPI backend for the ceramic inspection prototype.

## Important status
- **Production inference requires a validated checkpoint.** Local annotations, videos, and model candidates are ignored by Git and may not exist in a fresh clone; inspect them before using any data-dependent command.
- Without a validated checkpoint, the API reports `not_trained` from `GET /api/v1/model/status`.
- `POST /api/v1/simulations/run` returns `503 model_not_trained` until a validated checkpoint exists.
- If an explicitly approved experimental candidate is present, `POST /api/v1/simulations/preview-candidate` tests it without persisting by default. The explicit `?save_findings=true` option saves defective-clip findings and evidence for human review, marked experimental; it does not enable normal simulation.
- No fake detections, fake metrics, or fake training results are generated.
- The folder names `images/good` and `images/defective` only label whole images; they do not supply defect boxes or categories.

## Approved stack
- Python 3.13 (local venv)
- FastAPI + Uvicorn
- SQLite + SQLAlchemy + Alembic
- PyTorch/torchvision (detector adapter; training command scaffolded)
- OpenCV (video frame sampling)

## Setup (Windows PowerShell)
```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env  # optional; defaults work for local use
```

## Run API
```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Tests
```powershell
$env:PYTHONPATH='.'; .\backend\.venv\Scripts\python.exe -m pytest -q backend\tests
```

## Local training prerequisites and workflow

Install the optional training dependencies only when preparing to train:

```powershell
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-ml.txt
```

For the tested NVIDIA GPU setup on Windows, install the CUDA 12.8 wheels:

```powershell
.\backend\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" "torchvision==0.26.0+cu128"
.\backend\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The training script automatically uses mixed precision on CUDA and full precision on CPU. The tested RTX 3050 setup uses `--batch-size 1` to stay within its 4 GB of VRAM.

Extract frames without overwriting existing files:

```powershell
.\backend\.venv\Scripts\python.exe backend\scripts\extract_video_frames.py --data-dir backend\data
```

Run the local Tk annotation tool in a focused mode: it shows only video frames sampled every second that have not yet been reviewed. Draw boxes only for clear visible defects; save good frames as reviewed with no boxes. Existing annotations stay in the COCO file:

```powershell
.\backend\.venv\Scripts\python.exe backend\scripts\annotate_coco.py --data-dir backend\data --video-only --video-interval-ms 1000 --unreviewed-only
```

For a replacement video, keep its annotations separate from frames left by older clips. Pass the stem of each current clip with `--video-stem` and write to a new COCO file; repeat the option to include both control and defective clips:

```powershell
.\backend\.venv\Scripts\python.exe backend\scripts\annotate_coco.py --data-dir backend\data --output backend\data\annotations\instances.video.json --video-only --video-stem <good-video-stem> --video-stem <defective-video-stem> --video-interval-ms 1000 --unreviewed-only
```

Replace each placeholder with the corresponding filename without its extension. This prevents old defective-video frames from entering the new annotation session.

The video-specific training mode uses a temporal holdout for the available clips. For a validated model, each category must have enough independent examples on both sides of the split; do not invent boxes for ambiguous defects. A holdout within the same clips does not establish generalization to new pieces.

To add new still photos without scanning older images, put them in subfolders by physical piece under `backend\data\session-input\`. Multiple views of one piece belong in the same subfolder. Annotate only that folder into the isolated session COCO file:

```powershell
New-Item -ItemType Directory -Force backend\data\session-input
.\backend\.venv\Scripts\python.exe backend\scripts\annotate_coco.py --data-dir backend\data --input-dir session-input --output backend\data\annotations\instances.session-only.json --unreviewed-only
```

When training this mixed video/photo set, pass the isolated file explicitly and use `--training-scope all`; the default `video` scope excludes still photos. Every category must occur in at least two independent source groups for held-out validation:

```powershell
.\backend\.venv\Scripts\python.exe backend\scripts\validate_annotations.py --data-dir backend\data --annotations backend\data\annotations\instances.session-only.json
.\backend\.venv\Scripts\python.exe backend\scripts\train_detector.py --data-dir backend\data --annotations backend\data\annotations\instances.session-only.json --training-scope all
```

Validate the annotations:

```powershell
.\backend\.venv\Scripts\python.exe backend\scripts\validate_annotations.py --data-dir backend\data
```

Train and validate locally:

```powershell
.\backend\.venv\Scripts\python.exe backend\scripts\train_detector.py --data-dir backend\data --output backend\data\models\detector.pt
```

The default batch size is 1 to fit the tested RTX 3050 with 4 GB VRAM. By default, training uses only the extracted frames from the project's good and defective clips, with a temporal holdout at 5 seconds. Static reference photos are preserved but ignored in this video-specific mode. Use `--training-scope all` to restore the source-group split across all annotated images; that mode tests generalization to new source groups. By default, training fine-tunes the official Torchvision COCO Faster R-CNN weights, downloaded once into the local Torch cache. Project images are never uploaded, and training/inference remain local. Use `--initialization scratch` for a no-download run from random weights. The production checkpoint is created only when per-category precision and recall are both at least 0.50 on the selected holdout. A failing run writes a separate candidate checkpoint; the API will not load it for inference.

Only with the owner's explicit approval, if real boxes cover all seven categories but the current clips cannot provide an independent validation split, train an experimental training-only candidate without more annotations:

```powershell
.\backend\.venv\Scripts\python.exe backend\scripts\train_detector.py --data-dir backend\data --annotations backend\data\annotations\instances.video.json --training-scope video --experimental-no-validation --epochs 20
```

This fits all selected images, reports no evaluation metrics, and saves only a timestamped candidate; it never replaces `detector.pt`. Use it in experimental inspection, with human review. It does not unlock normal simulation.

The experimental preview samples no more often than once every two seconds and reports the actual interval. Inference uses CUDA when available (CPU otherwise); the loaded candidate adapter is reused until its checkpoint changes.

## Data safety
- `backend/data/` is local and ignored by git.
- The backend never deletes videos, images, DB, evidence, or model weights.
- The `good` clip is analyzed as control only: detections may be returned for overlay/QA but are never persisted as findings/evidence.
- Only `defective` clip tracks create persisted findings/evidence.
