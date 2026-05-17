from app.schemas.user import UserCreate, UserLogin, UserResponse, UserUpdate, Token, TokenData
from app.schemas.person import PersonCreate, PersonUpdate, PersonResponse, PersonWithEmbeddings
from app.schemas.recognition import (
    RecognitionResult,
    RecognitionLogResponse,
    FusionResult,
    LiveRecognitionRequest,
    VideoUploadResponse,
    RecognitionSummary,
    BoundingBox,
)
from app.schemas.alert import AlertCreate, AlertResponse, AlertUpdate

__all__ = [
    "UserCreate",
    "UserLogin",
    "UserResponse",
    "UserUpdate",
    "Token",
    "TokenData",
    "PersonCreate",
    "PersonUpdate",
    "PersonResponse",
    "PersonWithEmbeddings",
    "RecognitionResult",
    "RecognitionLogResponse",
    "FusionResult",
    "LiveRecognitionRequest",
    "VideoUploadResponse",
    "RecognitionSummary",
    "BoundingBox",
    "AlertCreate",
    "AlertResponse",
    "AlertUpdate",
]
