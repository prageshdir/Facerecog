from pydantic import BaseModel, field_validator
from typing import Optional, List, Any
from datetime import datetime
from uuid import UUID


class PersonCreate(BaseModel):
    name: str
    employee_id: Optional[str] = None
    department: Optional[str] = None
    role: Optional[str] = None
    status: str = "active"

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        if len(v.strip()) < 2:
            raise ValueError("Name must be at least 2 characters long")
        return v.strip()

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str) -> str:
        allowed = {"active", "inactive", "unknown"}
        if v not in allowed:
            raise ValueError(f"Status must be one of: {', '.join(allowed)}")
        return v


class PersonUpdate(BaseModel):
    name: Optional[str] = None
    employee_id: Optional[str] = None
    department: Optional[str] = None
    role: Optional[str] = None
    status: Optional[str] = None

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            allowed = {"active", "inactive", "unknown"}
            if v not in allowed:
                raise ValueError(f"Status must be one of: {', '.join(allowed)}")
        return v


class PersonResponse(BaseModel):
    id: UUID
    name: str
    employee_id: Optional[str] = None
    department: Optional[str] = None
    role: Optional[str] = None
    status: str
    photo_path: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    created_by: Optional[UUID] = None
    has_face_embedding: bool = False
    has_gait_embedding: bool = False

    model_config = {"from_attributes": True}

    @classmethod
    def from_orm_with_flags(cls, person) -> "PersonResponse":
        data = {
            "id": person.id,
            "name": person.name,
            "employee_id": person.employee_id,
            "department": person.department,
            "role": person.role,
            "status": person.status,
            "photo_path": person.photo_path,
            "created_at": person.created_at,
            "updated_at": person.updated_at,
            "created_by": person.created_by,
            "has_face_embedding": person.face_embedding is not None,
            "has_gait_embedding": person.gait_embedding is not None,
        }
        return cls(**data)


class PersonWithEmbeddings(PersonResponse):
    face_embedding: Optional[List[float]] = None
    gait_embedding: Optional[List[float]] = None

    model_config = {"from_attributes": True}
