from __future__ import annotations

from dataclasses import dataclass, field
import asyncio
import time
from typing import Optional

import numpy as np

from .config import settings
from .schemas import DepthSummary, VisionUpdate


@dataclass
class PipelineMetrics:
    frames_in: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    read_failures: int = 0
    last_latency_ms: float = 0.0
    last_frame_ts: float = 0.0


@dataclass
class SharedState:
    status: str = "idle"
    seq: int = 0
    latest_update: VisionUpdate = field(
        default_factory=lambda: VisionUpdate(
            ts=time.time(),
            seq=0,
            status="idle",
            latency_ms=0.0,
            pipeline_fps=0.0,
            depth=DepthSummary(),
            objects=[],
            detect_mode=settings.vision_detect_mode,
            depth_stack="unknown",
            depth_stack_label="",
        )
    )
    metrics: PipelineMetrics = field(default_factory=PipelineMetrics)
    started_at: float = field(default_factory=time.time)
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    frame_queue: Optional[asyncio.Queue] = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    latest_depth_jpeg: Optional[bytes] = None
    latest_depth_ts: float = 0.0
    # Low-latency debug: latest camera BGR from ingest (full frame rate), vision panel from inference.
    debug_raw_bgr: Optional[np.ndarray] = None
    debug_vision_bgr: Optional[np.ndarray] = None

    async def set_status(self, status: str) -> None:
        async with self.lock:
            self.status = status

    async def get_status(self) -> str:
        async with self.lock:
            return self.status

    async def publish_update(self, update: VisionUpdate) -> None:
        async with self.lock:
            self.seq = update.seq
            self.latest_update = update
            self.metrics.last_latency_ms = update.latency_ms

    async def heartbeat(self, depth_perception: Optional[dict[str, str]] = None) -> VisionUpdate:
        p = depth_perception or {}
        async with self.lock:
            self.seq += 1
            heartbeat = VisionUpdate(
                ts=time.time(),
                seq=self.seq,
                status=self.status if self.status in {"idle", "recovering"} else "idle",
                latency_ms=self.metrics.last_latency_ms,
                pipeline_fps=0.0,
                depth=DepthSummary(),
                objects=[],
                detect_mode=settings.vision_detect_mode,
                depth_stack=str(p.get("depth_stack", "unknown")),
                depth_stack_label=str(p.get("depth_stack_label", "")),
            )
            self.latest_update = heartbeat
            return heartbeat

    async def snapshot(self) -> VisionUpdate:
        async with self.lock:
            return self.latest_update

    async def publish_depth_preview(self, jpeg_bytes: Optional[bytes]) -> None:
        async with self.lock:
            self.latest_depth_jpeg = jpeg_bytes
            self.latest_depth_ts = time.time()

    async def get_latest_depth_jpeg(self) -> Optional[bytes]:
        async with self.lock:
            return self.latest_depth_jpeg

    async def clear_depth_preview(self) -> None:
        async with self.lock:
            self.latest_depth_jpeg = None
            self.latest_depth_ts = 0.0

    async def set_debug_raw_bgr(self, frame_bgr: np.ndarray) -> None:
        async with self.lock:
            self.debug_raw_bgr = np.ascontiguousarray(frame_bgr)

    async def get_debug_raw_bgr(self) -> Optional[np.ndarray]:
        async with self.lock:
            return None if self.debug_raw_bgr is None else self.debug_raw_bgr.copy()

    async def set_debug_vision_bgr(self, panel_bgr: Optional[np.ndarray]) -> None:
        async with self.lock:
            self.debug_vision_bgr = None if panel_bgr is None else np.ascontiguousarray(panel_bgr)

    async def get_debug_vision_bgr(self) -> Optional[np.ndarray]:
        async with self.lock:
            return None if self.debug_vision_bgr is None else self.debug_vision_bgr.copy()

    async def clear_debug_visuals(self) -> None:
        async with self.lock:
            self.debug_raw_bgr = None
            self.debug_vision_bgr = None

    async def snapshot_debug_bundle(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray], VisionUpdate]:
        """One lock: consistent raw, vision panel, and telemetry for debug MJPEG."""
        async with self.lock:
            raw = None if self.debug_raw_bgr is None else self.debug_raw_bgr.copy()
            vis = None if self.debug_vision_bgr is None else self.debug_vision_bgr.copy()
            payload = self.latest_update.model_dump()
        return raw, vis, VisionUpdate(**payload)
