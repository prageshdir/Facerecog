"""
Analytics Router
Provides aggregated statistics for the dashboard.
"""

import csv
import io
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select, and_, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.person import Person
from app.models.recognition import RecognitionLog
from app.models.alert import Alert
from app.utils.auth import get_current_user
from app.utils.metrics import calculate_accuracy, calculate_far, calculate_frr

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/overview")
async def get_overview(
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> Dict[str, Any]:
    """High-level statistics for the dashboard overview card."""
    # Total persons
    total_persons_result = await db.execute(select(func.count(Person.id)))
    total_persons = total_persons_result.scalar() or 0

    # Total recognitions
    total_rec_result = await db.execute(select(func.count(RecognitionLog.id)))
    total_recognitions = total_rec_result.scalar() or 0

    # Identified vs unknown
    identified_result = await db.execute(
        select(func.count(RecognitionLog.id)).where(RecognitionLog.is_identified == True)  # noqa: E712
    )
    identified_count = identified_result.scalar() or 0
    unknown_count = total_recognitions - identified_count

    # Average confidences
    avg_result = await db.execute(
        select(
            func.avg(RecognitionLog.face_confidence),
            func.avg(RecognitionLog.gait_confidence),
            func.avg(RecognitionLog.fusion_confidence),
        )
    )
    avg_row = avg_result.first()
    avg_face = round(float(avg_row[0] or 0), 4)
    avg_gait = round(float(avg_row[1] or 0), 4)
    avg_fusion = round(float(avg_row[2] or 0), 4)

    # Simple accuracy approximation
    tp = identified_count
    fn = unknown_count
    fp = 0  # not tracked separately here
    tn = 0
    accuracy = calculate_accuracy(tp, tn, fp, fn) if total_recognitions > 0 else 0.0
    far = calculate_far(fp, tn)
    frr = calculate_frr(fn, tp)

    # Active alerts
    active_alerts_result = await db.execute(
        select(func.count(Alert.id)).where(Alert.is_resolved == False)  # noqa: E712
    )
    active_alerts = active_alerts_result.scalar() or 0

    return {
        "total_persons": total_persons,
        "total_recognitions": total_recognitions,
        "identified_count": identified_count,
        "unknown_count": unknown_count,
        "accuracy": round(accuracy, 4),
        "far": round(far, 4),
        "frr": round(frr, 4),
        "avg_face_confidence": avg_face,
        "avg_gait_confidence": avg_gait,
        "avg_fusion_confidence": avg_fusion,
        "active_alerts": active_alerts,
    }


@router.get("/daily")
async def get_daily_stats(
    days: int = 30,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """Recognition counts per day for the last N days."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    result = await db.execute(
        select(
            func.date_trunc("day", RecognitionLog.timestamp).label("day"),
            func.count(RecognitionLog.id).label("total"),
            func.sum(
                func.cast(RecognitionLog.is_identified, type_=func.count(RecognitionLog.id).type)
            ).label("identified"),
        )
        .where(RecognitionLog.timestamp >= since)
        .group_by(text("day"))
        .order_by(text("day"))
    )
    rows = result.all()
    return [
        {
            "date": row.day.date().isoformat() if row.day else None,
            "total": row.total or 0,
            "identified": int(row.identified or 0),
            "unknown": (row.total or 0) - int(row.identified or 0),
        }
        for row in rows
    ]


@router.get("/hourly")
async def get_hourly_stats(
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """Recognition counts per hour for the last 24 hours."""
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    result = await db.execute(
        select(
            func.date_trunc("hour", RecognitionLog.timestamp).label("hour"),
            func.count(RecognitionLog.id).label("total"),
        )
        .where(RecognitionLog.timestamp >= since)
        .group_by(text("hour"))
        .order_by(text("hour"))
    )
    rows = result.all()
    return [
        {
            "hour": row.hour.isoformat() if row.hour else None,
            "total": row.total or 0,
        }
        for row in rows
    ]


@router.get("/accuracy-over-time")
async def get_accuracy_over_time(
    days: int = 30,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """Daily accuracy measurements over the last N days."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    result = await db.execute(
        select(
            func.date_trunc("day", RecognitionLog.timestamp).label("day"),
            func.count(RecognitionLog.id).label("total"),
            func.avg(RecognitionLog.fusion_confidence).label("avg_confidence"),
        )
        .where(RecognitionLog.timestamp >= since)
        .group_by(text("day"))
        .order_by(text("day"))
    )
    rows = result.all()
    return [
        {
            "date": row.day.date().isoformat() if row.day else None,
            "total": row.total or 0,
            "avg_confidence": round(float(row.avg_confidence or 0), 4),
        }
        for row in rows
    ]


@router.get("/top-persons")
async def get_top_persons(
    limit: int = 10,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """Most frequently recognised persons."""
    result = await db.execute(
        select(
            RecognitionLog.person_id,
            func.count(RecognitionLog.id).label("count"),
            func.avg(RecognitionLog.fusion_confidence).label("avg_confidence"),
        )
        .where(RecognitionLog.person_id != None)  # noqa: E711
        .group_by(RecognitionLog.person_id)
        .order_by(func.count(RecognitionLog.id).desc())
        .limit(limit)
    )
    rows = result.all()

    top_persons = []
    for row in rows:
        person_result = await db.execute(select(Person).where(Person.id == row.person_id))
        person = person_result.scalar_one_or_none()
        top_persons.append(
            {
                "person_id": str(row.person_id),
                "person_name": person.name if person else "Unknown",
                "employee_id": person.employee_id if person else None,
                "recognition_count": row.count or 0,
                "avg_confidence": round(float(row.avg_confidence or 0), 4),
            }
        )
    return top_persons


@router.get("/camera-stats")
async def get_camera_stats(
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> List[Dict[str, Any]]:
    """Per-camera recognition statistics."""
    result = await db.execute(
        select(
            RecognitionLog.camera_id,
            func.count(RecognitionLog.id).label("total"),
            func.sum(
                func.cast(RecognitionLog.is_identified, type_=func.count(RecognitionLog.id).type)
            ).label("identified"),
            func.avg(RecognitionLog.fusion_confidence).label("avg_confidence"),
            func.avg(RecognitionLog.processing_time_ms).label("avg_processing_ms"),
        )
        .group_by(RecognitionLog.camera_id)
        .order_by(func.count(RecognitionLog.id).desc())
    )
    rows = result.all()
    return [
        {
            "camera_id": row.camera_id or "unknown",
            "total_recognitions": row.total or 0,
            "identified_count": int(row.identified or 0),
            "unknown_count": (row.total or 0) - int(row.identified or 0),
            "avg_confidence": round(float(row.avg_confidence or 0), 4),
            "avg_processing_ms": round(float(row.avg_processing_ms or 0), 1),
        }
        for row in rows
    ]


@router.get("/export-csv")
async def export_csv(
    days: int = 30,
    db: AsyncSession = Depends(get_db),
    current_user=Depends(get_current_user),
) -> StreamingResponse:
    """Export recognition logs as a CSV file."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    result = await db.execute(
        select(RecognitionLog)
        .where(RecognitionLog.timestamp >= since)
        .order_by(RecognitionLog.timestamp.desc())
        .limit(10000)
    )
    logs = result.scalars().all()

    # Build CSV in memory
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "id",
            "person_id",
            "recognition_type",
            "face_confidence",
            "gait_confidence",
            "fusion_confidence",
            "is_identified",
            "camera_id",
            "timestamp",
            "processing_time_ms",
        ]
    )
    for log in logs:
        writer.writerow(
            [
                str(log.id),
                str(log.person_id) if log.person_id else "",
                log.recognition_type,
                log.face_confidence,
                log.gait_confidence,
                log.fusion_confidence,
                log.is_identified,
                log.camera_id or "",
                log.timestamp.isoformat() if log.timestamp else "",
                log.processing_time_ms or "",
            ]
        )

    output.seek(0)
    filename = f"recognition_export_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )
