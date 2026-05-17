"""
WebSocket Connection Manager
Manages all active WebSocket connections and supports broadcasting messages.
Supports topic-based routing (general, recognition, alerts) and training job subscriptions.
"""

import asyncio
import json
import logging
from typing import Dict, List, Optional

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manages WebSocket connections with topic-based broadcasting."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.recognition_connections: List[WebSocket] = []
        self.alert_connections: List[WebSocket] = []
        self.training_connections: Dict[str, List[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, topic: str = "general") -> None:
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        self.active_connections.append(websocket)
        if topic == "recognition":
            self.recognition_connections.append(websocket)
        elif topic == "alerts":
            self.alert_connections.append(websocket)
        logger.info(
            f"WebSocket connected: topic={topic}, client={websocket.client}, "
            f"total={len(self.active_connections)}"
        )

    def disconnect(self, websocket: WebSocket) -> None:
        """Unregister a WebSocket connection from all topic lists."""
        for conn_list in [
            self.active_connections,
            self.recognition_connections,
            self.alert_connections,
        ]:
            if websocket in conn_list:
                conn_list.remove(websocket)
        # Remove from training job subscriptions
        for job_id, connections in list(self.training_connections.items()):
            if websocket in connections:
                connections.remove(websocket)
        logger.info(
            f"WebSocket disconnected: client={websocket.client}, "
            f"remaining={len(self.active_connections)}"
        )

    async def send_personal_message(self, message: str, websocket: WebSocket) -> None:
        """Send a raw text message to a single connection."""
        try:
            await websocket.send_text(message)
        except Exception as e:
            logger.warning(f"Failed to send personal message to {websocket.client}: {e}")
            self.disconnect(websocket)

    async def broadcast(self, message: str, topic: str = "general") -> None:
        """
        Broadcast a raw text message to all connections on the given topic.

        topic: 'general' | 'recognition' | 'alerts'
        """
        if topic == "recognition":
            targets = self.recognition_connections.copy()
        elif topic == "alerts":
            targets = self.alert_connections.copy()
        else:
            targets = self.active_connections.copy()

        if not targets:
            return

        dead: List[WebSocket] = []
        results = await asyncio.gather(
            *[ws.send_text(message) for ws in targets],
            return_exceptions=True,
        )
        for ws, result in zip(targets, results):
            if isinstance(result, Exception):
                logger.warning(f"Broadcast error for {ws.client}: {result}")
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    async def broadcast_json(self, data: dict, topic: str = "general") -> None:
        """Broadcast a JSON-serialisable dict to all connections on the given topic."""
        await self.broadcast(json.dumps(data), topic=topic)

    async def broadcast_recognition(self, recognition_data: dict) -> None:
        """Broadcast a recognition event to recognition-topic subscribers."""
        await self.broadcast_json({"type": "recognition", "data": recognition_data}, topic="recognition")

    async def broadcast_alert(self, alert_data: dict) -> None:
        """Broadcast an alert event to alerts-topic subscribers AND the general channel."""
        payload = json.dumps({"type": "alert", "data": alert_data})
        await self.broadcast(payload, topic="alerts")
        await self.broadcast(payload, topic="general")

    async def broadcast_training_progress(self, job_id: str, progress_data: dict) -> None:
        """Broadcast training progress to clients subscribed to a specific job."""
        connections = self.training_connections.get(job_id, [])
        if not connections:
            return
        payload = json.dumps(
            {"type": "training_progress", "job_id": job_id, "data": progress_data}
        )
        dead: List[WebSocket] = []
        results = await asyncio.gather(
            *[ws.send_text(payload) for ws in connections],
            return_exceptions=True,
        )
        for ws, result in zip(connections, results):
            if isinstance(result, Exception):
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    def subscribe_training(self, job_id: str, websocket: WebSocket) -> None:
        """Subscribe a WebSocket connection to training progress updates for job_id."""
        if job_id not in self.training_connections:
            self.training_connections[job_id] = []
        self.training_connections[job_id].append(websocket)

    @property
    def connection_count(self) -> int:
        """Return the total number of active connections."""
        return len(self.active_connections)


# Module-level singleton used by main.py and routers
ws_manager = ConnectionManager()
