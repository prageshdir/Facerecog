import uuid
from datetime import datetime
from sqlalchemy import Column, String, DateTime, Enum as SAEnum, ForeignKey, Text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
import enum

from app.database import Base


class PersonStatus(str, enum.Enum):
    active = "active"
    inactive = "inactive"
    unknown = "unknown"


class Person(Base):
    __tablename__ = "persons"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    name = Column(String(255), nullable=False, index=True)
    employee_id = Column(String(100), unique=True, nullable=True, index=True)
    department = Column(String(255), nullable=True)
    role = Column(String(255), nullable=True)
    status = Column(SAEnum(PersonStatus), nullable=False, default=PersonStatus.active)

    # Embeddings stored as JSON arrays
    face_embedding = Column(JSONB, nullable=True)
    gait_embedding = Column(JSONB, nullable=True)

    photo_path = Column(String(500), nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    created_by = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True)

    # Relationships
    creator = relationship("User", foreign_keys=[created_by])
    recognition_logs = relationship("RecognitionLog", back_populates="person", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Person id={self.id} name={self.name} employee_id={self.employee_id}>"
