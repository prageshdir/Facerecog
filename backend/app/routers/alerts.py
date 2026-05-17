"""
Alerts Router
CRUD operations and WebSocket stream for security alerts.
"""

import json
import logging
from typing import Any, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.database import get_db
from app.models.alert import Alert
from app.models.user import User
from app.schemas.alert import AlertCreate, AlertResponse, AlertUpdate
from app.services.alert_service import AlertService
from app.utils.auth import get_current_user, require_operator, verify_token

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/alerts", tags=["Alerts"])


@router.get("", response_model=List[AlertResponse])
async def get_all_alerts(
    skip: int = 0,
    limit: int = 100,
    severity: Optional[str] = None,
    alert_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Any:
    """Return paginated list of all alerts."""
    query = select(Alert).order_by(Alert.created_at.desc())
    if severity:
        query = query.where(Alert.severity == severity)
    if alert_type:
        query = query.where(Alert.alert_type == alert_type)
    query = query.offset(skip).limit(limit)
    result = await db.execute(query)
    alerts = result.scalars().all()
    return [AlertResponse.model_validate(a) for a in alerts]


@router.get("/active", response_model=List[AlertResponse])
async def get_active_alerts(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Any:
    """Return all currently unresolved alerts."""
    alerts = await AlertService.get_active_alerts(db)
    return [AlertResponse.model_validate(a) for a in alerts]


@router.put("/{alert_id}/resolve", response_model=AlertResponse)
async def resolve_alert(
    alert_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_operator),
) -> Any:
    """Mark an alert as resolved."""
    alert = await AlertService.resolve_alert(db, alert_id, current_user.id)
    if alert is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found")
    return AlertResponse.model_validate(alert)


@router.delete("/{alert_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_alert(
    alert_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_operator),
) -> None:
    """Delete an alert permanently."""
    deleted = await AlertService.delete_alert(db, alert_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found")


@router.websocket("/stream")
async def alerts_stream(websocket: WebSocket):
    """
    WebSocket stream that pushes new alerts and resolutions to connected clients.

    Connect with: ws://host/alerts/stream?token=<jwt>
    """
    token_param = websocket.query_params.get("token")
    if token_param:
        token_data = verify_token(token_param)
        if token_data is None:
            await websocket.close(code=4001, reason="Invalid token")
            return

    # Register with the global connection manager
    try:
        from app.main import connection_manager
        await connection_manager.connect(websocket)
    except ImportError:
        await websocket.accept()

    logger.info(f"Alert WebSocket connected: {websocket.client}")

    try:
        while True:
            # Keep connection alive; server pushes via broadcast
            data = await websocket.receive_text()
            # Handle ping/pong from client
            try:
                msg = json.loads(data)
                if msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
            except (json.JSONDecodeError, Exception):
                pass
    except WebSocketDisconnect:
        logger.info(f"Alert WebSocket disconnected: {websocket.client}")
        try:
            from app.main import connection_manager
            connection_manager.disconnect(websocket)
        except ImportError:
            pass
    except Exception as e:
        logger.error(f"Alert WebSocket error: {e}")
        try:
            from app.main import connection_manager
            connection_manager.disconnect(websocket)
        except ImportError:
            pass
