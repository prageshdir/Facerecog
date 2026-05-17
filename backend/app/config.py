from pydantic_settings import BaseSettings
from pydantic import field_validator
from typing import List
import json


class Settings(BaseSettings):
    # Database
    DATABASE_URL: str = "postgresql+asyncpg://postgres:password@localhost:5432/facerecog_db"

    # JWT
    SECRET_KEY: str = "change-this-secret-key-in-production-minimum-32-chars"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Recognition thresholds
    FACE_RECOGNITION_THRESHOLD: float = 0.6
    GAIT_RECOGNITION_THRESHOLD: float = 0.7

    # Fusion weights
    FUSION_WEIGHT_FACE: float = 0.6
    FUSION_WEIGHT_GAIT: float = 0.4

    # File system
    UPLOAD_DIR: str = "uploads"
    MODEL_DIR: str = "models"
    MAX_FILE_SIZE: int = 10485760  # 10 MB

    # CORS
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:5173"]

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # Debug
    DEBUG: bool = False

    # CUDA
    CUDA_VISIBLE_DEVICES: str = "0"

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                return [origin.strip() for origin in v.split(",")]
        return v

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
