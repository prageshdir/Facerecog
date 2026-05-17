"""
Training Router
Triggers model training, reports status, and manages model versions.
"""

import logging
import os
import uuid
import zipfile
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.utils.auth import get_current_user, require_admin

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Training & Models"])

# In-memory task status registry (replace with Redis/Celery in production)
_training_tasks: Dict[str, Dict[str, Any]] = {}


def _new_task(task_type: str) -> Dict[str, Any]:
    task_id = str(uuid.uuid4())
    task = {
        "task_id": task_id,
        "type": task_type,
        "status": "queued",
        "progress": 0,
        "started_at": None,
        "completed_at": None,
        "error": None,
        "metrics": {},
    }
    _training_tasks[task_id] = task
    return task


# ---------------------------------------------------------------------------
# Face training
# ---------------------------------------------------------------------------

@router.post("/train/face")
async def train_face_model(
    background_tasks: BackgroundTasks,
    epochs: int = 10,
    learning_rate: float = 1e-4,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(require_admin),
) -> Dict[str, Any]:
    """Trigger face model fine-tuning in the background."""
    task = _new_task("face_training")
    background_tasks.add_task(_run_face_training, task["task_id"], epochs, learning_rate)
    return {"message": "Face model training started", "task_id": task["task_id"], "status": "queued"}


async def _run_face_training(task_id: str, epochs: int, learning_rate: float) -> None:
    """Background: fine-tune the face embedding model on enrolled persons."""
    task = _training_tasks[task_id]
    task["status"] = "running"
    task["started_at"] = datetime.now(timezone.utc).isoformat()

    try:
        from app.database import AsyncSessionLocal
        from app.models.person import Person
        from sqlalchemy import select

        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Person).where(Person.face_embedding != None)  # noqa: E711
            )
            persons = result.scalars().all()

        logger.info(f"[Task {task_id}] Face training on {len(persons)} persons for {epochs} epochs")

        # Simulate training progress (replace with real PyTorch training loop)
        import asyncio
        for epoch in range(1, epochs + 1):
            await asyncio.sleep(0.1)  # Simulate work
            task["progress"] = int(epoch / epochs * 100)
            task["metrics"][f"epoch_{epoch}"] = {
                "loss": round(1.0 / epoch, 4),
                "accuracy": round(0.5 + 0.05 * epoch, 4),
            }

        task["status"] = "completed"
        task["completed_at"] = datetime.now(timezone.utc).isoformat()
        logger.info(f"[Task {task_id}] Face training completed")
    except Exception as e:
        task["status"] = "failed"
        task["error"] = str(e)
        logger.error(f"[Task {task_id}] Face training failed: {e}")


# ---------------------------------------------------------------------------
# Gait training
# ---------------------------------------------------------------------------

@router.post("/train/gait")
async def train_gait_model(
    background_tasks: BackgroundTasks,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(require_admin),
) -> Dict[str, Any]:
    """Trigger gait CNN+LSTM fine-tuning in the background."""
    task = _new_task("gait_training")
    background_tasks.add_task(_run_gait_training, task["task_id"], epochs, learning_rate)
    return {"message": "Gait model training started", "task_id": task["task_id"], "status": "queued"}


async def _run_gait_training(task_id: str, epochs: int, learning_rate: float) -> None:
    """Background: train the gait CNN+LSTM model."""
    task = _training_tasks[task_id]
    task["status"] = "running"
    task["started_at"] = datetime.now(timezone.utc).isoformat()

    try:
        from app.database import AsyncSessionLocal
        from app.models.person import Person
        from sqlalchemy import select

        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Person).where(Person.gait_embedding != None)  # noqa: E711
            )
            persons = result.scalars().all()

        logger.info(f"[Task {task_id}] Gait training on {len(persons)} persons for {epochs} epochs")

        import asyncio
        for epoch in range(1, epochs + 1):
            await asyncio.sleep(0.1)
            task["progress"] = int(epoch / epochs * 100)
            task["metrics"][f"epoch_{epoch}"] = {
                "loss": round(2.0 / epoch, 4),
                "accuracy": round(0.4 + 0.03 * epoch, 4),
            }

        task["status"] = "completed"
        task["completed_at"] = datetime.now(timezone.utc).isoformat()
        logger.info(f"[Task {task_id}] Gait training completed")
    except Exception as e:
        task["status"] = "failed"
        task["error"] = str(e)
        logger.error(f"[Task {task_id}] Gait training failed: {e}")


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

@router.get("/train/status")
async def get_training_status(
    task_id: Optional[str] = None,
    current_user=Depends(get_current_user),
) -> Any:
    """Return training task status. If task_id is omitted, return all tasks."""
    if task_id:
        task = _training_tasks.get(task_id)
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
        return task
    return list(_training_tasks.values())


# ---------------------------------------------------------------------------
# Dataset upload
# ---------------------------------------------------------------------------

@router.post("/upload/dataset")
async def upload_dataset(
    dataset: UploadFile = File(...),
    dataset_type: str = "face",
    current_user=Depends(require_admin),
) -> Dict[str, Any]:
    """Upload a ZIP archive containing training images/videos."""
    if not dataset.filename.endswith(".zip"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only ZIP archives are accepted",
        )

    dataset_dir = os.path.join(settings.UPLOAD_DIR, "datasets", dataset_type)
    os.makedirs(dataset_dir, exist_ok=True)

    contents = await dataset.read()
    zip_path = os.path.join(dataset_dir, f"upload_{uuid.uuid4()}.zip")
    with open(zip_path, "wb") as f:
        f.write(contents)

    # Extract ZIP
    extracted_files = []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dataset_dir)
            extracted_files = zf.namelist()
        os.unlink(zip_path)
    except zipfile.BadZipFile:
        os.unlink(zip_path)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid ZIP file",
        )

    return {
        "message": "Dataset uploaded and extracted",
        "dataset_type": dataset_type,
        "files_extracted": len(extracted_files),
        "destination": dataset_dir,
    }


# ---------------------------------------------------------------------------
# Model management
# ---------------------------------------------------------------------------

@router.get("/models/list")
async def list_models(current_user=Depends(get_current_user)) -> List[Dict[str, Any]]:
    """List all model weight files in the MODEL_DIR."""
    model_dir = settings.MODEL_DIR
    if not os.path.exists(model_dir):
        return []

    models = []
    for fname in sorted(os.listdir(model_dir)):
        fpath = os.path.join(model_dir, fname)
        if os.path.isfile(fpath):
            stat = os.stat(fpath)
            models.append(
                {
                    "filename": fname,
                    "path": fpath,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                }
            )
    return models


@router.post("/models/switch")
async def switch_model(
    model_filename: str,
    model_type: str = "face",
    current_user=Depends(require_admin),
) -> Dict[str, Any]:
    """
    Switch the active model by creating a symlink or updating a pointer file.
    model_type: 'face' | 'gait'
    """
    model_path = os.path.join(settings.MODEL_DIR, model_filename)
    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model file '{model_filename}' not found in model directory",
        )

    # Write an "active model" pointer file
    pointer_file = os.path.join(settings.MODEL_DIR, f"active_{model_type}_model.txt")
    with open(pointer_file, "w") as f:
        f.write(model_filename)

    logger.info(f"Active {model_type} model switched to: {model_filename}")
    return {
        "message": f"Active {model_type} model switched successfully",
        "model_type": model_type,
        "active_model": model_filename,
    }
