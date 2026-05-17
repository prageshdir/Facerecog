"""Background Celery tasks for AI model training."""
import os
import json
import logging
from datetime import datetime
from typing import Optional

from celery_worker import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="app.tasks.training_tasks.train_face_model")
def train_face_model(
    self,
    job_id: str,
    data_dir: str,
    output_dir: str,
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    embedding_dim: int = 512,
):
    """Celery task to train the face recognition model."""
    import subprocess
    import sys

    try:
        self.update_state(state="PROGRESS", meta={"status": "starting", "progress": 0, "job_id": job_id})
        logger.info(f"Starting face model training job {job_id}")

        os.makedirs(output_dir, exist_ok=True)

        cmd = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "../../../training/train_face.py"),
            "--data-dir", data_dir,
            "--output-dir", output_dir,
            "--epochs", str(epochs),
            "--batch-size", str(batch_size),
            "--lr", str(learning_rate),
            "--embedding-dim", str(embedding_dim),
            "--job-id", job_id,
        ]

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        logs = []
        for line in iter(process.stdout.readline, ""):
            line = line.strip()
            if line:
                logs.append(line)
                logger.info(f"[Training] {line}")
                # Parse progress from log line
                if "Epoch" in line and "/" in line:
                    try:
                        parts = line.split("/")
                        current = int(parts[0].split()[-1])
                        total = int(parts[1].split()[0])
                        progress = int((current / total) * 100)
                        self.update_state(
                            state="PROGRESS",
                            meta={"status": "training", "progress": progress, "log": line, "job_id": job_id}
                        )
                    except (ValueError, IndexError):
                        pass

        process.wait()

        if process.returncode != 0:
            raise RuntimeError(f"Training process exited with code {process.returncode}")

        result = {
            "status": "completed",
            "job_id": job_id,
            "output_dir": output_dir,
            "completed_at": datetime.utcnow().isoformat(),
            "logs": "\n".join(logs[-50:]),  # Keep last 50 lines
        }
        logger.info(f"Face training job {job_id} completed successfully")
        return result

    except Exception as e:
        logger.error(f"Face training job {job_id} failed: {e}")
        self.update_state(
            state="FAILURE",
            meta={"status": "failed", "error": str(e), "job_id": job_id}
        )
        raise


@celery_app.task(bind=True, name="app.tasks.training_tasks.train_gait_model")
def train_gait_model(
    self,
    job_id: str,
    data_dir: str,
    output_dir: str,
    epochs: int = 50,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    seq_len: int = 30,
):
    """Celery task to train the gait recognition model."""
    import subprocess
    import sys

    try:
        self.update_state(state="PROGRESS", meta={"status": "starting", "progress": 0, "job_id": job_id})
        logger.info(f"Starting gait model training job {job_id}")

        os.makedirs(output_dir, exist_ok=True)

        cmd = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "../../../training/train_gait.py"),
            "--data-dir", data_dir,
            "--output-dir", output_dir,
            "--epochs", str(epochs),
            "--batch-size", str(batch_size),
            "--lr", str(learning_rate),
            "--seq-len", str(seq_len),
            "--job-id", job_id,
        ]

        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )

        logs = []
        for line in iter(process.stdout.readline, ""):
            line = line.strip()
            if line:
                logs.append(line)
                if "Epoch" in line and "/" in line:
                    try:
                        parts = line.split("/")
                        current = int(parts[0].split()[-1])
                        total = int(parts[1].split()[0])
                        progress = int((current / total) * 100)
                        self.update_state(
                            state="PROGRESS",
                            meta={"status": "training", "progress": progress, "log": line, "job_id": job_id}
                        )
                    except (ValueError, IndexError):
                        pass

        process.wait()
        if process.returncode != 0:
            raise RuntimeError(f"Training process exited with code {process.returncode}")

        return {
            "status": "completed",
            "job_id": job_id,
            "output_dir": output_dir,
            "completed_at": datetime.utcnow().isoformat(),
            "logs": "\n".join(logs[-50:]),
        }

    except Exception as e:
        logger.error(f"Gait training job {job_id} failed: {e}")
        self.update_state(
            state="FAILURE",
            meta={"status": "failed", "error": str(e), "job_id": job_id}
        )
        raise
