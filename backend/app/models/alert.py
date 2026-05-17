import uuid
from sqlalchemy import Column, String, Boolean, DateTime, Enum as SAEnum, ForeignKey, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
import enum

from app.database import Base


class AlertType(str, enum.Enum):
    unknown_person = "unknown_person"
    intrusion = "intrusion"
    suspicious = "suspicious"


class AlertSeverity(str, enum.Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    alert_type = Column(SAEnum(AlertType), nullable=False, default=AlertType.unknown_person)
    severity = Column(SAEnum(AlertSeverity), nullable=False, default=AlertSeverity.medium)
    description = Column(Text, nullable=True)

    recognition_log_id = Column(
        UUID(as_uuid=True),
        ForeignKey("recognition_logs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    camera_id = Column(String(100), nullable=True, index=True)
    is_resolved = Column(Boolean, default=False, nullable=False, index=True)
    resolved_by = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False, index=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    # Relationships
    recognition_log = relationship("RecognitionLog", back_populates="alerts")
    resolver = relationship("User", foreign_keys=[resolved_by])

    def __repr__(self):
        return f"<Alert id={self.id} type={self.alert_type} severity={self.severity} resolved={self.is_resolved}>"
