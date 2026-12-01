"""Upload endpoints. Files are private to the signed-in user, held in memory, and dropped on sign-out or expiry.

    POST   /uploads        multipart form field "file" (.pdf, .txt, .md)
    GET    /uploads        the caller's files and the limits
    DELETE /uploads/{id}   remove one file (idempotent)

A semaphore lets only one file be parsed and embedded at a time (it is CPU work), and uploads are rate limited
per user. Content validation lives in buddy.uploads; this module only maps its errors to HTTP.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile

from api.auth import User, get_current_user
from api.schemas import UploadedFileOut, UploadListOut
from buddy.config import Settings
from buddy.observability import hash_user
from buddy.uploads import UploadError

log = logging.getLogger("buddy.api.uploads")
MULTIPART_OVERHEAD = 256 * 1024


def upload_body_limit(settings: Settings) -> int:
    return settings.upload_max_mb * 1024 * 1024 + MULTIPART_OVERHEAD


def build_uploads_router(settings: Settings) -> APIRouter:
    router = APIRouter()

    def store_or_503(request: Request):
        orch = request.app.state.orchestrator
        store = getattr(orch, "uploads", None) if orch is not None else None
        if store is None:
            raise HTTPException(503, "File uploads are not available right now.")
        return store

    def out(f) -> UploadedFileOut:
        return UploadedFileOut(id=f.id, name=f.name, size_bytes=f.size_bytes, pages=f.pages, chunks=f.chunks, warnings=f.warnings)

    @router.get("/uploads", response_model=UploadListOut)
    def list_uploads(request: Request, user: User = Depends(get_current_user)):
        store = store_or_503(request)
        return UploadListOut(
            files=[out(f) for f in store.list_files(user.id)],
            max_files=settings.upload_max_files,
            max_mb=settings.upload_max_mb,
            ttl_minutes=settings.upload_ttl_minutes,
        )

    @router.post("/uploads", response_model=UploadedFileOut, status_code=201)
    def upload(request: Request, file: UploadFile = File(...), user: User = Depends(get_current_user)):
        store = store_or_503(request)
        if not request.app.state.upload_limiter.allow(user.id):
            raise HTTPException(429, "Too many uploads. Please wait a bit and try again.", headers={"Retry-After": "300"})
        max_bytes = settings.upload_max_mb * 1024 * 1024
        data = file.file.read(max_bytes + 1)  # never read more than the limit (+1 to detect an oversize file)
        if len(data) > max_bytes:
            raise HTTPException(413, f"The file is too large (limit {settings.upload_max_mb} MB).")

        slots = request.app.state.upload_slots  # one parse+embed at a time: it is CPU-heavy
        if not slots.acquire(timeout=settings.queue_timeout_seconds):
            raise HTTPException(503, "The server is busy processing another upload. Try again in a moment.", headers={"Retry-After": "5"})
        try:
            info = store.add_file(user.id, file.filename or "", data)
        except UploadError as e:
            log.info("upload rejected: status=%s user=%s", e.status, hash_user(user.id))
            raise HTTPException(e.status, str(e))
        finally:
            slots.release()
        log.info("upload ok: user=%s pages=%s chunks=%s", hash_user(user.id), info.pages, info.chunks)
        return out(info)

    @router.delete("/uploads/{file_id}", status_code=204)
    def delete_upload(file_id: str, request: Request, user: User = Depends(get_current_user)):
        store_or_503(request).delete_file(user.id, file_id)  # idempotent
        return Response(status_code=204)

    return router
