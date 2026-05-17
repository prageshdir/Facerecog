"""
Alert Service
Manages security alerts triggered by recognition events.
"""

import logging
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_

from app.models.alert import Alert, AlertType, AlertSeverity

logger = logging.getLogger(__name__)

# Module-level reference to the WebSocket manager (set by main.py at startup)
_ws_manager = None


def set_websocket_manager(manager) -> None:
    """Inject the WebSocket connection manager."""
    global _ws_manager
    _ws_manager = manager


class AlertService:
    """Service for creating, querying, and resolving security alerts."""

    # ------------------------------------------------------------------
    # CRUD operations
    # ------------------------------------------------------------------

    @staticmethod
    async def create_alert(
        db: AsyncSession,
        recognition_log_id: Optional[UUID],
        alert_type: str,
        severity: str,
        description: Optional[str] = None,
        camera_id: Optional[str] = None,
    ) -> Alert:
        """
        Create a new alert record in the database and broadcast via WebSocket.
        """
        alert = Alert(
            alert_type=AlertType(alert_type),
            severity=AlertSeverity(severity),
            description=description,
            recognition_log_id=recognition_log_id,
            camera_id=camera_id,
            is_resolved=False,
        )
        db.add(alert)
        await db.flush()
        await db.refresh(alert)

        logger.info(f"Alert created: id={alert.id} type={alert_type} severity={severity}")

        # Broadcast via WebSocket (non-blocking)
        try:
            alert_payload = {
                "event": "new_alert",
                "data": {
                    "id": str(alert.id),
                    "alert_type": alert_type,
                    "severity": severity,
                    "description": description,
                    "camera_id": camera_id,
                    "recognition_log_id": str(recognition_log_id) if recognition_log_id else None,
                    "is_resolved": False,
                    "created_at": alert.created_at.isoformat() if alert.created_at else None,
                },
            }
            await AlertService.send_websocket_alert(alert_payload)
        except Exception as e:
            logger.warning(f"Failed to broadcast alert via WebSocket: {e}")

        return alert

    @staticmethod
    def check_unknown_person(fusion_result: Dict[str, Any], threshold: float = 0.4) -> bool:
        """
        Return True if the fusion result score is below threshold, indicating an unknown person.
        """
        fusion_score = fusion_result.get("fusion_score", 0.0)
        is_identified = fusion_result.get("is_identified", False)
        return not is_identified or fusion_score < threshold

    @staticmethod
    def check_intrusion_zone(bbox: Dict[str, Any], zones: List[Dict[str, Any]]) -> bool:
        """
        Check if a bounding box overlaps with any defined restricted zone.

        Parameters
        ----------
        bbox  : dict with keys x, y, width, height
        zones : list of zone dicts, each with x, y, width, height

        Returns
        -------
        bool – True if bbox overlaps with any zone
        """
        bx = bbox.get("x", 0)
        by = bbox.get("y", 0)
        bw = bbox.get("width", 0)
        bh = bbox.get("height", 0)
        bx2, by2 = bx + bw, by + bh

        for zone in zones:
            zx = zone.get("x", 0)
            zy = zone.get("y", 0)
            zw = zone.get("width", 0)
            zh = zone.get("height", 0)
            zx2, zy2 = zx + zw, zy + zh

            # Overlap check (AABB)
            overlap_x = bx < zx2 and bx2 > zx
            overlap_y = by < zy2 and by2 > zy
            if overlap_x and overlap_y:
                return True

        return False

    @staticmethod
    async def get_active_alerts(db: AsyncSession) -> List[Alert]:
        """Return all unresolved alerts ordered by creation time descending."""
        result = await db.execute(
            select(Alert)
            .where(Alert.is_resolved == False)  # noqa: E712
            .order_by(Alert.created_at.desc())
        )
        return list(result.scalars().all())

    @staticmethod
    async def get_all_alerts(
        db: AsyncSession,
        skip: int = 0,
        limit: int = 100,
    ) -> List[Alert]:
        """Return paginated alerts ordered by creation time descending."""
        result = await db.execute(
            select(Alert).order_by(Alert.created_at.desc()).offset(skip).limit(limit)
        )
        return list(result.scalars().all())

    @staticmethod
    async def resolve_alert(db: AsyncSession, alert_id: UUID, user_id: UUID) -> Optional[Alert]:
        """
        Mark an alert as resolved.

        Returns the updated Alert or None if not found.
        """
        result = await db.execute(select(Alert).where(Alert.id == alert_id))
        alert = result.scalar_one_or_none()

        if alert is None:
            return None

        alert.is_resolved = True
        alert.resolved_by = user_id
        alert.resolved_at = datetime.now(timezone.utc)
        await db.flush()
        await db.refresh(alert)

        logger.info(f"Alert resolved: id={alert_id} by user={user_id}")

        # Broadcast resolution
        try:
            await AlertService.send_websocket_alert(
                {
                    "event": "alert_resolved",
                    "data": {
                        "id": str(alert_id),
                        "resolved_by": str(user_id),
                        "resolved_at": alert.resolved_at.isoformat(),
                    },
                }
            )
        except Exception as e:
            logger.warning(f"Failed to broadcast alert resolution: {e}")

        return alert

    @staticmethod
    async def delete_alert(db: AsyncSession, alert_id: UUID) -> bool:
        """Delete an alert. Returns True if found and deleted, False otherwise."""
        result = await db.execute(select(Alert).where(Alert.id == alert_id))
        alert = result.scalar_one_or_none()
        if alert is None:
            return False
        await db.delete(alert)
        await db.flush()
        return True

    # ------------------------------------------------------------------
    # WebSocket broadcast
    # ------------------------------------------------------------------

    @staticmethod
    async def send_websocket_alert(alert: dict) -> None:
        """Broadcast an alert payload to all connected WebSocket clients."""
        if _ws_manager is not None:
            try:
                import json
                await _ws_manager.broadcast(json.dumps(alert))
            except Exception as e:
                logger.error(f"WebSocket broadcast error: {e}")
        else:
            logger.debug("WebSocket manager not initialised; skipping broadcast")
