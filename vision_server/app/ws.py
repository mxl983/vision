from __future__ import annotations

import asyncio
import json
from fastapi import WebSocket


class VisionWebSocketHub:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        message = json.dumps(payload)
        async with self._lock:
            for client in self._clients:
                try:
                    await client.send_text(message)
                except Exception:
                    dead.append(client)
            for client in dead:
                self._clients.discard(client)

    async def count(self) -> int:
        async with self._lock:
            return len(self._clients)
