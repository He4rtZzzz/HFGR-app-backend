from __future__ import annotations
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from .config import settings
from .api.errors import install_exception_handlers
from .api.routes import router
from .infrastructure.db.session import make_session_factory
from .infrastructure.db.base import Base
from .vision.detector import FileDetectorAdapter


def create_app() -> FastAPI:
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / 'evidence').mkdir(parents=True, exist_ok=True)

    engine, session_factory = make_session_factory(settings.database_url)
    Base.metadata.create_all(bind=engine)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title='Ceramic Inspection Local API',
        version='0.1.0',
        openapi_url='/api/v1/openapi.json',
        docs_url='/docs',
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=['GET','POST','PATCH','OPTIONS'],
        allow_headers=['*'],
    )

    install_exception_handlers(app)

    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.detector = FileDetectorAdapter(
        model_path=Path(settings.model_path),
        annotations_path=Path(settings.annotations_path),
        data_dir=data_dir,
        model_version=settings.model_version,
        score_threshold=settings.score_threshold,
    )

    app.include_router(router, prefix=settings.api_base_path)

    return app

app = create_app()
