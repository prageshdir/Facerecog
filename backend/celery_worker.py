"""Celery worker configuration for background AI training tasks."""
from celery import Celery
import os

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "facerecog_tasks",
    broker=REDIS_URL,
    backend=REDIS_URL,
    include=["app.tasks.training_tasks"]
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    result_expires=86400,  # 24 hours
    worker_prefetch_multiplier=1,
    task_routes={
        "app.tasks.training_tasks.train_face_model": {"queue": "training"},
        "app.tasks.training_tasks.train_gait_model": {"queue": "training"},
    }
)
