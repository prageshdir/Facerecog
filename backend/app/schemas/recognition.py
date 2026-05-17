from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime
from uuid import UUID


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class RecognitionResult(BaseModel):
    person_id: Optional[UUID] = None
    person_name: Optional[str] = None
    employee_id: Optional[str] = None
    face_confidence: float = 0.0
    gait_confidence: float = 0.0
    fusion_confidence: float = 0.0
    is_identified: bool = False
    recognition_type: str = "fusion"
    bounding_box: Optional[BoundingBox] = None
    timestamp: Optional[datetime] = None
    camera_id: Optional[str] = None


class FusionResult(BaseModel):
    person_id: Optional[UUID] = None
    person_name: Optional[str] = None
    employee_id: Optional[str] = None
    face_confidence: float = 0.0
    gait_confidence: float = 0.0
    fusion_score: float = 0.0
    is_identified: bool = False
    fusion_method: str = "weighted"
    face_bbox: Optional[BoundingBox] = None
    gait_bbox: Optional[BoundingBox] = None
    timestamp: Optional[datetime] = None


class RecognitionLogResponse(BaseModel):
    id: UUID
    person_id: Optional[UUID] = None
    person_name: Optional[str] = None
    recognition_type: str
    face_confidence: float
    gait_confidence: float
    fusion_confidence: float
    is_identified: bool
    camera_id: Optional[str] = None
    frame_path: Optional[str] = None
    timestamp: datetime
    processing_time_ms: Optional[int] = None

    model_config = {"from_attributes": True}


class LiveRecognitionRequest(BaseModel):
    frame_base64: str
    camera_id: Optional[str] = "default"
    recognition_type: str = "fusion"
    include_face: bool = True
    include_gait: bool = True
    frame_sequence: Optional[List[str]] = None  # List of base64 frames for gait


class VideoUploadResponse(BaseModel):
    task_id: str
    status: str
    message: str
    total_frames: Optional[int] = None


class RecognitionSummary(BaseModel):
    total_recognitions: int
    identified_count: int
    unknown_count: int
    avg_face_confidence: float
    avg_gait_confidence: float
    avg_fusion_confidence: float
    avg_processing_time_ms: float
