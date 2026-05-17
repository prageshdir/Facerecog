from pydantic import BaseModel
from typing import Optional
from datetime import datetime
from uuid import UUID


class AlertCreate(BaseModel):
    alert_type: str
    severity: str
    description: Optional[str] = None
    recognition_log_id: Optional[UUID] = None
    camera_id: Optional[str] = None

    model_config = {"from_attributes": True}


class AlertUpdate(BaseModel):
    is_resolved: Optional[bool] = None
    description: Optional[str] = None
    severity: Optional[str] = None


class AlertResponse(BaseModel):
    id: UUID
    alert_type: str
    severity: str
    description: Optional[str] = None
    recognition_log_id: Optional[UUID] = None
    camera_id: Optional[str] = None
    is_resolved: bool
    resolved_by: Optional[UUID] = None
    created_at: datetime
    resolved_at: Optional[datetime] = None

    model_config = {"from_attributes": True}
