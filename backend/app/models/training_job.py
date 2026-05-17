"""Training job model for tracking AI training progress."""
import uuid
from sqlalchemy import Column, String, DateTime, Text, JSON, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database import Base


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_type = Column(String(20), nullable=False)  # face | gait | fusion
    status = Column(String(20), nullable=False, default="pending")
    started_by = Column(UUID(as_uuid=True), ForeignKey("users.id"))
    dataset_path = Column(String(500))
    model_output_path = Column(String(500))
    config = Column(JSON)
    metrics = Column(JSON)
    logs = Column(Text)
    started_at = Column(DateTime(timezone=True))
    completed_at = Column(DateTime(timezone=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    user = relationship("User", foreign_keys=[started_by])
