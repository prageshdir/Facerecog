"""
Recognition Router
Single-frame recognition, history, live WebSocket stream, and video upload.
"""

import json
import logging
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

import cv2
import numpy as np
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    UploadFile,
    File,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models.person import Person
from app.models.recognition import RecognitionLog, RecognitionType
from app.schemas.recognition import (
    LiveRecognitionRequest,
    RecognitionLogResponse,
    RecognitionResult,
    VideoUploadResponse,
)
from app.utils.auth import get_current_user, verify_token
from app.utils.preprocessing import decode_base64_image

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/recognition", tags=["Recognition"])

# In-memory training task status store (replace with Redis/Celery in production)
_video_tasks: dict = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _load_person_embeddings(db: AsyncSession):
    """Load all persons with embeddings from the database."""
    result = await db.execute(select(Person).where(Person.status == "active"))
    persons = result.scalars().all()
    face_embs = []
    gait_embs = []
    for p in persons:
        base = {
            "person_id": str(p.id),
            "person_name": p.name,
            "employee_id": p.employee_id,
        }
        if p.face_embedding:
            face_embs.append({**base, "embedding": p.face_embedding})
        if p.gait_embedding:
            gait_embs.append({**base, "embedding": p.gait_embedding})
    return face_embs, gait_embs


async def _save_recognition_log(
    db: AsyncSession,
    person_id,
    recognition_type: str,
    face_conf: float,
    gait_conf: float,
    fusion_conf: float,
    is_identified: bool,
    camera_id: Optional[str],
    processing_time_ms: int,
) -> RecognitionLog:
    log = RecognitionLog(
        person_id=person_id,
        recognition_type=RecognitionType(recognition_type),
        face_confidence=face_conf,
        gait_confidence=gait_conf,
        fusion_confidence=fusion_conf,
        is_identified=is_identified,
        camera_id=camera_id,
        processing_time_ms=processing_time_ms,
    )
    db.add(log)
    await db.flush()
    await db.refresh(log)
    return log


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/frame", response_model=List[RecognitionResult])
async def recognize_frame(
    request: LiveRecognitionRequest,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> Any:
    """Process a single base64-encoded frame and return recognition results."""
    start_ms = time.perf_counter() * 1000

    try:
        frame = decode_base64_image(request.frame_base64)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"Invalid image: {e}")

    face_embs, gait_embs = await _load_person_embeddings(db)

    from app.services.face_recognition_service import FaceRecognitionService
    from app.services.fusion_service import FusionService

    face_svc = FaceRecognitionService(model_dir=settings.MODEL_DIR, threshold=settings.FACE_RECOGNITION_THRESHOLD)
    fusion_svc = FusionService(face_weight=settings.FUSION_WEIGHT_FACE, gait_weight=settings.FUSION_WEIGHT_GAIT)

    results: List[RecognitionResult] = []

    if request.include_face:
        face_results = face_svc.process_frame(frame, face_embs)
        for fr in face_results:
            gait_result = {"gait_confidence": 0.0, "person_id": fr.get("person_id"), "person_name": fr.get("person_name")}
            fused = fusion_svc.weighted_fusion(fr, gait_result) if request.include_gait else fr
            elapsed = int(time.perf_counter() * 1000 - start_ms)
            bbox = fr.get("bbox")

            log = await _save_recognition_log(
                db,
                person_id=fused.get("person_id"),
                recognition_type=request.recognition_type,
                face_conf=fr.get("face_confidence", 0.0),
                gait_conf=0.0,
                fusion_conf=fused.get("fusion_score", fr.get("face_confidence", 0.0)),
                is_identified=fused.get("is_identified", fr.get("is_identified", False)),
                camera_id=request.camera_id,
                processing_time_ms=elapsed,
            )

            results.append(
                RecognitionResult(
                    person_id=fused.get("person_id"),
                    person_name=fused.get("person_name"),
                    employee_id=fused.get("employee_id"),
                    face_confidence=fr.get("face_confidence", 0.0),
                    gait_confidence=0.0,
                    fusion_confidence=fused.get("fusion_score", fr.get("face_confidence", 0.0)),
                    is_identified=fused.get("is_identified", False),
                    recognition_type=request.recognition_type,
                    bounding_box=bbox,
                    timestamp=datetime.now(timezone.utc),
                    camera_id=request.camera_id,
                )
            )

    return results


@router.get("/history", response_model=List[RecognitionLogResponse])
async def get_recognition_history(
    skip: int = 0,
    limit: int = 100,
    camera_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> Any:
    """Return paginated recognition history."""
    query = select(RecognitionLog)
    if camera_id:
        query = query.where(RecognitionLog.camera_id == camera_id)
    query = query.order_by(RecognitionLog.timestamp.desc()).offset(skip).limit(limit)
    result = await db.execute(query)
    logs = result.scalars().all()
    return [RecognitionLogResponse.model_validate(log) for log in logs]


@router.get("/history/{person_id}", response_model=List[RecognitionLogResponse])
async def get_person_recognition_history(
    person_id: str,
    skip: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> Any:
    """Return recognition history for a specific person."""
    query = (
        select(RecognitionLog)
        .where(RecognitionLog.person_id == person_id)
        .order_by(RecognitionLog.timestamp.desc())
        .offset(skip)
        .limit(limit)
    )
    result = await db.execute(query)
    logs = result.scalars().all()
    return [RecognitionLogResponse.model_validate(log) for log in logs]


@router.websocket("/live")
async def live_recognition_ws(websocket: WebSocket, token: Optional[str] = None):
    """
    WebSocket endpoint for real-time frame recognition.

    Protocol:
      Client → Server: JSON { "frame_base64": "...", "camera_id": "...", "recognition_type": "..." }
      Server → Client: JSON recognition results array
    """
    # Authenticate via query param token
    token_param = websocket.query_params.get("token")
    if token_param:
        token_data = verify_token(token_param)
        if token_data is None:
            await websocket.close(code=4001, reason="Invalid token")
            return
    # If no token provided, allow unauthenticated for development (restrict in prod)

    await websocket.accept()
    logger.info(f"WebSocket live recognition connected: {websocket.client}")

    from app.services.face_recognition_service import FaceRecognitionService
    from app.services.fusion_service import FusionService
    from app.database import AsyncSessionLocal

    face_svc = FaceRecognitionService(model_dir=settings.MODEL_DIR, threshold=settings.FACE_RECOGNITION_THRESHOLD)
    fusion_svc = FusionService(face_weight=settings.FUSION_WEIGHT_FACE, gait_weight=settings.FUSION_WEIGHT_GAIT)

    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw)

            frame_b64 = payload.get("frame_base64", "")
            camera_id = payload.get("camera_id", "default")
            rec_type = payload.get("recognition_type", "face")

            try:
                frame = decode_base64_image(frame_b64)
            except Exception:
                await websocket.send_json({"error": "Invalid frame data"})
                continue

            start_ms = time.perf_counter() * 1000

            async with AsyncSessionLocal() as db:
                face_embs, _ = await _load_person_embeddings(db)

            face_results = face_svc.process_frame(frame, face_embs)
            elapsed = int(time.perf_counter() * 1000 - start_ms)

            response_items = []
            for fr in face_results:
                response_items.append(
                    {
                        "person_id": str(fr.get("person_id")) if fr.get("person_id") else None,
                        "person_name": fr.get("person_name"),
                        "face_confidence": round(fr.get("face_confidence", 0.0), 4),
                        "is_identified": fr.get("is_identified", False),
                        "bbox": fr.get("bbox"),
                        "processing_time_ms": elapsed,
                        "camera_id": camera_id,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                )

            await websocket.send_json({"results": response_items, "frame_time_ms": elapsed})

    except WebSocketDisconnect:
        logger.info(f"WebSocket live recognition disconnected: {websocket.client}")
    except Exception as e:
        logger.error(f"WebSocket live recognition error: {e}")
        try:
            await websocket.close(code=1011, reason=str(e))
        except Exception:
            pass


@router.post("/upload-video", response_model=VideoUploadResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    camera_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> Any:
    """Upload a video file and process it for recognition in the background."""
    task_id = str(uuid.uuid4())
    _video_tasks[task_id] = {"status": "queued", "progress": 0, "total_frames": 0}

    # Save video to temp file
    contents = await video.read()
    tmp_dir = os.path.join(settings.UPLOAD_DIR, "videos")
    os.makedirs(tmp_dir, exist_ok=True)
    video_path = os.path.join(tmp_dir, f"{task_id}.mp4")

    with open(video_path, "wb") as f:
        f.write(contents)

    # Count frames
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    _video_tasks[task_id]["total_frames"] = total_frames

    background_tasks.add_task(_process_video_task, task_id, video_path, camera_id)

    return VideoUploadResponse(
        task_id=task_id,
        status="queued",
        message="Video queued for processing",
        total_frames=total_frames,
    )


async def _process_video_task(task_id: str, video_path: str, camera_id: Optional[str]):
    """Background task: process every 5th frame of the video for recognition."""
    from app.services.face_recognition_service import FaceRecognitionService
    from app.database import AsyncSessionLocal

    _video_tasks[task_id]["status"] = "processing"

    face_svc = FaceRecognitionService(model_dir=settings.MODEL_DIR, threshold=settings.FACE_RECOGNITION_THRESHOLD)

    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    processed = 0

    async with AsyncSessionLocal() as db:
        face_embs, _ = await _load_person_embeddings(db)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % 5 != 0:
                continue

            face_svc.process_frame(frame, face_embs)
            processed += 1
            _video_tasks[task_id]["progress"] = processed

        _video_tasks[task_id]["status"] = "completed"
        _video_tasks[task_id]["processed_frames"] = processed
    except Exception as e:
        logger.error(f"Video processing error for task {task_id}: {e}")
        _video_tasks[task_id]["status"] = "failed"
        _video_tasks[task_id]["error"] = str(e)
    finally:
        cap.release()
        try:
            os.unlink(video_path)
        except OSError:
            pass
