import uuid
from sqlalchemy import Column, String, Float, Boolean, DateTime, Enum as SAEnum, ForeignKey, Integer
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
import enum

from app.database import Base


class RecognitionType(str, enum.Enum):
    face = "face"
    gait = "gait"
    fusion = "fusion"


class RecognitionLog(Base):
    __tablename__ = "recognition_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    person_id = Column(
        UUID(as_uuid=True),
        ForeignKey("persons.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    recognition_type = Column(SAEnum(RecognitionType), nullable=False, default=RecognitionType.fusion)
    face_confidence = Column(Float, nullable=True, default=0.0)
    gait_confidence = Column(Float, nullable=True, default=0.0)
    fusion_confidence = Column(Float, nullable=True, default=0.0)
    is_identified = Column(Boolean, default=False, nullable=False)
    camera_id = Column(String(100), nullable=True, index=True)
    frame_path = Column(String(500), nullable=True)
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False, index=True)
    processing_time_ms = Column(Integer, nullable=True)

    # Relationships
    person = relationship("Person", back_populates="recognition_logs")
    alerts = relationship("Alert", back_populates="recognition_log", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<RecognitionLog id={self.id} person_id={self.person_id} type={self.recognition_type}>"
