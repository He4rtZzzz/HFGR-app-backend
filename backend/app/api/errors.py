from __future__ import annotations
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
import uuid

def _request_id(request: Request) -> str:
    return request.headers.get('x-request-id') or str(uuid.uuid4())

def error_payload(code: str, message: str, request_id: str):
    return {"code": code, "message": message, "request_id": request_id}

def install_exception_handlers(app):
    @app.exception_handler(StarletteHTTPException)
    async def http_exc_handler(request: Request, exc: StarletteHTTPException):
        rid = _request_id(request)
        detail = exc.detail
        if isinstance(detail, dict) and 'code' in detail and 'message' in detail:
            payload = error_payload(detail['code'], detail['message'], rid)
        else:
            code = {
                404: 'not_found',
                409: 'conflict',
                415: 'unsupported_media_type',
                422: 'validation_error',
                503: 'service_unavailable',
                500: 'internal_error',
            }.get(exc.status_code, 'http_error')
            payload = error_payload(code, str(detail) if detail else 'Request failed', rid)
        return JSONResponse(status_code=exc.status_code, content=payload)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        rid = _request_id(request)
        return JSONResponse(status_code=422, content=error_payload('validation_error', 'Invalid request', rid))

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        rid = _request_id(request)
        # do not leak details
        return JSONResponse(status_code=500, content=error_payload('internal_error', 'Internal server error', rid))
