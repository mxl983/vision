from __future__ import annotations

import asyncio
import logging
import time
import cv2

from .config import settings
from .state import SharedState
from .whep import connect_whep_video_track

logger = logging.getLogger(__name__)


class FrameIngestWorker:
    def __init__(self, shared_state: SharedState) -> None:
        self.state = shared_state
        self._last_enqueued_monotonic = 0.0

    async def run(self) -> None:
        if settings.input_mode == "whep":
            await self._run_whep()
            return
        await self._run_rtsp()

    async def _enqueue(self, frame) -> None:
        cap = settings.vision_ingest_max_fps
        if cap > 0:
            now_m = time.monotonic()
            period = 1.0 / cap
            if self._last_enqueued_monotonic > 0.0 and (now_m - self._last_enqueued_monotonic) < period:
                self.state.metrics.frames_dropped += 1
                return
            self._last_enqueued_monotonic = now_m

        self.state.metrics.frames_in += 1
        self.state.metrics.last_frame_ts = time.time()
        try:
            await self.state.set_debug_raw_bgr(frame)
        except Exception:
            logger.exception("debug raw frame publish failed")
        queue = self.state.frame_queue
        if queue is None:
            return
        if queue.full():
            try:
                queue.get_nowait()
                self.state.metrics.frames_dropped += 1
            except asyncio.QueueEmpty:
                pass
        await queue.put((time.time(), frame))

    async def _run_rtsp(self) -> None:
        reconnect_delay = settings.reconnect_min_seconds

        while not self.state.stop_event.is_set():
            await self.state.set_status("recovering")
            cap = cv2.VideoCapture(settings.rtsp_url, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                self.state.metrics.read_failures += 1
                await self.state.set_status("idle")
                logger.warning("Stream unavailable, retrying in %.2fs", reconnect_delay)
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(settings.reconnect_max_seconds, reconnect_delay * 1.7)
                continue

            reconnect_delay = settings.reconnect_min_seconds
            await self.state.set_status("active")
            logger.info("Connected to stream: %s", settings.rtsp_url)

            try:
                while not self.state.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        self.state.metrics.read_failures += 1
                        await self.state.set_status("idle")
                        logger.warning("Frame read failed; reconnecting")
                        break

                    await self._enqueue(frame)
            finally:
                cap.release()

    async def _run_whep(self) -> None:
        """
        WebRTC: recv() must run as fast as frames arrive. Sleeping between recv()
        fills aiortc's decoded-frame queue and causes multi-second lag.

        Optional VISION_INGEST_MAX_FPS drops frames *after* recv (no sleep on recv);
        prefer capping the camera if you need to save uplink bandwidth.
        """
        reconnect_delay = settings.reconnect_min_seconds

        while not self.state.stop_event.is_set():
            await self.state.set_status("recovering")
            conn = None
            try:
                conn = await connect_whep_video_track()
                reconnect_delay = settings.reconnect_min_seconds
                await self.state.set_status("active")
                if settings.vision_ingest_max_fps > 0:
                    logger.info(
                        "WHEP ingest: full-rate recv; enqueue capped at %.1f FPS (extras dropped)",
                        settings.vision_ingest_max_fps,
                    )
                else:
                    logger.info("WHEP ingest: full-rate recv (no ingest FPS cap)")
                while not self.state.stop_event.is_set():
                    frame = await conn.track.recv()
                    np_frame = frame.to_ndarray(format="bgr24")
                    await self._enqueue(np_frame)
            except Exception as exc:
                self.state.metrics.read_failures += 1
                await self.state.set_status("idle")
                logger.warning("WHEP read/connect failed (%s); retry in %.2fs", exc, reconnect_delay)
                await asyncio.sleep(reconnect_delay)
                reconnect_delay = min(settings.reconnect_max_seconds, reconnect_delay * 1.7)
            finally:
                if conn is not None:
                    await conn.peer.close()
