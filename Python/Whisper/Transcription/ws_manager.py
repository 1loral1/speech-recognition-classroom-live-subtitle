import asyncio
import logging

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manages active WebSocket clients and thread-safe text broadcasting."""

    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []
        self._event_loop: asyncio.AbstractEventLoop | None = None

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._event_loop = loop

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(
            "WebSocket client connected (active: %d)", len(self.active_connections)
        )

    def disconnect(self, websocket: WebSocket) -> None:
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            logger.info(
                "WebSocket client disconnected (active: %d)",
                len(self.active_connections),
            )

    async def send_personal_message(
        self, message: str, websocket: WebSocket
    ) -> None:
        await websocket.send_text(message)

    async def broadcast(self, message: str) -> None:
        if not self.active_connections:
            logger.debug("Broadcast skipped: no active WebSocket clients")
            return

        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception as exc:
                logger.warning("WebSocket send error: %s", exc)
                self.disconnect(connection)

    def broadcast_threadsafe(self, message: str) -> None:
        """Schedule a broadcast from a background thread."""
        logger.info("[TRANSCRIPT] %s", message)
        if self._event_loop is None:
            logger.warning("Broadcast skipped: event loop is not initialized")
            return
        asyncio.run_coroutine_threadsafe(self.broadcast(message), self._event_loop)
