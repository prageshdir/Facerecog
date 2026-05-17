"""Camera configuration model."""
from sqlalchemy import Column, String, Boolean, JSON, DateTime
from sqlalchemy.sql import func

from app.database import Base


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(String(50), primary_key=True)
    name = Column(String(100), nullable=False)
    location = Column(String(200))
    stream_url = Column(String(500))
    is_active = Column(Boolean, default=True, nullable=False)
    config = Column(JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
