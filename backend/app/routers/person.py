"""
Person Router
CRUD operations for registered persons plus face/gait enrollment.
"""

import os
import uuid
import logging
from typing import Any, List, Optional

import aiofiles
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.config import settings
from app.database import get_db
from app.models.person import Person
from app.models.user import User
from app.schemas.person import PersonCreate, PersonResponse, PersonUpdate, PersonWithEmbeddings
from app.utils.auth import get_current_user, require_operator
from app.utils.preprocessing import decode_base64_image, normalize_image, resize_frame

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/person", tags=["Persons"])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _save_uploaded_photo(file: UploadFile, person_id: str) -> str:
    """Save an uploaded photo and return its relative path."""
    upload_dir = os.path.join(settings.UPLOAD_DIR, "photos")
    os.makedirs(upload_dir, exist_ok=True)
    ext = os.path.splitext(file.filename)[1] if file.filename else ".jpg"
    filename = f"{person_id}{ext}"
    file_path = os.path.join(upload_dir, filename)
    async with aiofiles.open(file_path, "wb") as f:
        content = await file.read()
        await f.write(content)
    return file_path


def _get_face_service():
    from app.services.face_recognition_service import FaceRecognitionService
    return FaceRecognitionService(model_dir=settings.MODEL_DIR)


def _get_gait_service():
    from app.services.gait_recognition_service import GaitRecognitionService
    return GaitRecognitionService(model_dir=settings.MODEL_DIR)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/add", response_model=PersonResponse, status_code=status.HTTP_201_CREATED)
async def add_person(
    name: str = Form(...),
    employee_id: Optional[str] = Form(None),
    department: Optional[str] = Form(None),
    role: Optional[str] = Form(None),
    status_val: str = Form("active"),
    photo: Optional[UploadFile] = File(None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_operator),
) -> Any:
    """Add a new person to the system (with optional face photo upload)."""
    # Check employee_id uniqueness
    if employee_id:
        result = await db.execute(select(Person).where(Person.employee_id == employee_id))
        if result.scalar_one_or_none():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Employee ID already exists",
            )

    person_id = str(uuid.uuid4())
    photo_path: Optional[str] = None

    if photo:
        try:
            photo_path = await _save_uploaded_photo(photo, person_id)
        except Exception as e:
            logger.error(f"Photo upload failed: {e}")

    person = Person(
        id=person_id,
        name=name,
        employee_id=employee_id,
        department=department,
        role=role,
        status=status_val,
        photo_path=photo_path,
        created_by=current_user.id,
    )
    db.add(person)
    await db.flush()
    await db.refresh(person)

    # Extract face embedding from photo if provided
    if photo_path and os.path.exists(photo_path):
        try:
            import cv2
            frame = cv2.imread(photo_path)
            if frame is not None:
                svc = _get_face_service()
                faces = svc.detect_faces(frame)
                if faces:
                    emb = svc.extract_embedding(faces[0]["face_crop"])
                    person.face_embedding = emb.tolist()
                    await db.flush()
        except Exception as e:
            logger.warning(f"Auto face embedding failed for person {person_id}: {e}")

    return PersonResponse.from_orm_with_flags(person)


@router.get("/list", response_model=List[PersonResponse])
async def list_persons(
    skip: int = 0,
    limit: int = 100,
    status_filter: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Any:
    """Return a paginated list of persons."""
    query = select(Person)
    if status_filter:
        query = query.where(Person.status == status_filter)
    query = query.order_by(Person.created_at.desc()).offset(skip).limit(limit)
    result = await db.execute(query)
    persons = result.scalars().all()
    return [PersonResponse.from_orm_with_flags(p) for p in persons]


@router.get("/{person_id}", response_model=PersonResponse)
async def get_person(
    person_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Any:
    """Get a single person by ID."""
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")
    return PersonResponse.from_orm_with_flags(person)


@router.put("/{person_id}", response_model=PersonResponse)
async def update_person(
    person_id: str,
    person_update: PersonUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_operator),
) -> Any:
    """Update a person's metadata."""
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")

    if person_update.name is not None:
        person.name = person_update.name
    if person_update.employee_id is not None:
        # Check uniqueness
        dup = await db.execute(
            select(Person).where(
                Person.employee_id == person_update.employee_id,
                Person.id != person_id,
            )
        )
        if dup.scalar_one_or_none():
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Employee ID already in use")
        person.employee_id = person_update.employee_id
    if person_update.department is not None:
        person.department = person_update.department
    if person_update.role is not None:
        person.role = person_update.role
    if person_update.status is not None:
        person.status = person_update.status

    await db.flush()
    await db.refresh(person)
    return PersonResponse.from_orm_with_flags(person)


@router.delete("/{person_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_person(
    person_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_operator),
) -> None:
    """Delete a person and all associated data."""
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")
    await db.delete(person)


@router.post("/{person_id}/add-face")
async def add_face_embedding(
    person_id: str,
    photo: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_operator),
) -> dict:
    """Enroll a face image for the person and store the extracted embedding."""
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")

    try:
        contents = await photo.read()
        import numpy as np
        import cv2
        np_arr = np.frombuffer(contents, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Could not decode image")

        svc = _get_face_service()
        faces = svc.detect_faces(frame)
        if not faces:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No face detected in the uploaded image",
            )

        emb = svc.extract_embedding(faces[0]["face_crop"])
        person.face_embedding = emb.tolist()

        # Update photo if we don't have one
        if not person.photo_path:
            photo_path = await _save_uploaded_photo(photo, person_id)
            person.photo_path = photo_path

        await db.flush()
        return {"message": "Face embedding enrolled successfully", "person_id": person_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Face enrollment error: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/{person_id}/add-gait")
async def add_gait_embedding(
    person_id: str,
    video: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_operator),
) -> dict:
    """Extract and store a gait embedding from an uploaded video clip."""
    result = await db.execute(select(Person).where(Person.id == person_id))
    person = result.scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Person not found")

    try:
        import tempfile, cv2
        contents = await video.read()
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        frames = []
        while len(frames) < 60:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        os.unlink(tmp_path)

        if len(frames) < 10:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Video too short; at least 10 frames required",
            )

        svc = _get_gait_service()
        sequence = svc.extract_gait_sequence(frames)
        emb = svc.extract_gait_embedding(sequence)
        person.gait_embedding = emb.tolist()
        await db.flush()

        return {"message": "Gait embedding enrolled successfully", "person_id": person_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Gait enrollment error: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
