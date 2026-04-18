from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

import cv2
import numpy as np

from .config import settings
from .postprocess import depth_from_intensity, summarize_depth
from .schemas import VisionUpdate

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Video Depth Anything streaming only."""

    def __init__(self, depth_estimator: Optional[Any] = None) -> None:
        self._depth_estimator = depth_estimator
        self._neural_failed = False
        self._last_process_time = time.time()
        self._smoothed_fps = 0.0

    def _predict_depth(self, frame: np.ndarray, gray: np.ndarray, frame_w: int, frame_h: int) -> np.ndarray:
        if self._depth_estimator is None or self._neural_failed:
            return depth_from_intensity(gray)
        try:
            depth_map = self._depth_estimator.predict(frame)
            if depth_map.shape[0] != frame_h or depth_map.shape[1] != frame_w:
                depth_map = cv2.resize(depth_map, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
            return depth_map
        except Exception as exc:
            logger.error("Video depth inference failed; using brightness fallback: %s", exc)
            self._neural_failed = True
            return depth_from_intensity(gray)

    def perception_snapshot(self) -> dict[str, str]:
        if self._depth_estimator is None:
            return {
                "depth_stack": "heuristic_fallback",
                "depth_stack_label": "Video Depth Anything not configured (missing paths / checkpoint)",
            }
        if self._neural_failed:
            return {
                "depth_stack": "heuristic_fallback",
                "depth_stack_label": "Video Depth Anything unavailable — brightness heuristic",
            }
        ck = os.path.basename(settings.vision_video_depth_checkpoint or "checkpoint.pth")
        enc = settings.vision_video_encoder
        return {
            "depth_stack": "neural_video",
            "depth_stack_label": f"Video Depth Anything (streaming): {ck} ({enc})"[:120],
        }

    def depth_health(self) -> dict:
        est = self._depth_estimator
        snap = self.perception_snapshot()
        vda_ok = snap["depth_stack"] == "neural_video"
        return {
            "depth_backend": "neural_video",
            "depth_stack": snap["depth_stack"],
            "depth_stack_label": snap["depth_stack_label"],
            "video_depth_streaming_active": vda_ok,
            "neural_failed": self._neural_failed,
            "model_id": settings.vision_video_depth_checkpoint or None,
            "video_depth_root": settings.vision_video_depth_root,
            "video_depth_checkpoint": settings.vision_video_depth_checkpoint,
            "video_depth_encoder": settings.vision_video_encoder,
            "model_status": getattr(est, "status", None) if est else None,
            "model_last_error": getattr(est, "last_error", None) if est else None,
            "detect_mode": settings.vision_detect_mode,
        }

    def warmup_depth(self) -> bool:
        if self._depth_estimator is None:
            return True
        ok = self._depth_estimator.warmup()
        if not ok:
            self._neural_failed = True
        return ok

    def process(self, frame: np.ndarray, seq: int, status: str) -> tuple[VisionUpdate, np.ndarray]:
        start = time.perf_counter()
        frame_h, frame_w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        depth_map = self._predict_depth(frame, gray, frame_w, frame_h)
        depth_summary = summarize_depth(depth_map)

        now = time.time()
        dt = max(0.001, now - self._last_process_time)
        fps = 1.0 / dt
        self._smoothed_fps = (self._smoothed_fps * 0.8) + (fps * 0.2) if self._smoothed_fps else fps
        self._last_process_time = now

        latency_ms = (time.perf_counter() - start) * 1000.0
        update = VisionUpdate(
            ts=now,
            seq=seq,
            status="active" if status == "active" else status,
            latency_ms=latency_ms,
            pipeline_fps=self._smoothed_fps,
            depth=depth_summary,
            objects=[],
            detect_mode=settings.vision_detect_mode,
            **self.perception_snapshot(),
        )
        return update, depth_map
