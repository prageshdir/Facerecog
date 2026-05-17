"""Pydantic schemas for training jobs."""
from datetime import datetime
from typing import Optional, Dict, Any
from uuid import UUID

from pydantic import BaseModel, Field


class TrainFaceRequest(BaseModel):
    epochs: int = Field(default=50, ge=1, le=500)
    batch_size: int = Field(default=32, ge=1, le=256)
    learning_rate: float = Field(default=0.001, gt=0, lt=1.0)
    embedding_dim: int = Field(default=512, ge=128, le=2048)
    dataset_path: Optional[str] = None


class TrainGaitRequest(BaseModel):
    epochs: int = Field(default=50, ge=1, le=500)
    batch_size: int = Field(default=16, ge=1, le=128)
    learning_rate: float = Field(default=0.001, gt=0, lt=1.0)
    seq_len: int = Field(default=30, ge=10, le=120)
    dataset_path: Optional[str] = None


class TrainingJobResponse(BaseModel):
    id: UUID
    job_type: str
    status: str
    config: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, Any]] = None
    logs: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


class TrainingStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: Optional[int] = None
    message: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
