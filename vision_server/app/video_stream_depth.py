"""
Video Depth Anything — **streaming** inference (ByteDance, CVPR 2025).

Uses the upstream `VideoDepthAnything.infer_video_depth_one` API, which keeps temporal
attention caches so each step only runs a single-frame forward while still exploiting
motion over time (flat poster vs real depth, etc.). See upstream `run_streaming.py`.

Upstream Python is **vendored** in-repo at `vision/third_party/Video-Depth-Anything`
(`VISION_VIDEO_DEPTH_ROOT` defaults there locally; Docker bakes it to `/vda`).
Checkpoint: `vision_server/models/metric_video_depth_anything_vitb.pth` (default `/models/...` in Docker).

Configure paths with `VISION_VIDEO_DEPTH_ROOT`, `VISION_VIDEO_DEPTH_CHECKPOINT`, encoder/size envs
(see `app.config`).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _postprocess_metric_depth(raw: np.ndarray) -> np.ndarray:
    out = np.nan_to_num(raw.astype(np.float32), nan=10.0, posinf=50.0, neginf=0.05)
    return np.clip(out, 0.05, 50.0)


def _postprocess_relative_depth(raw: np.ndarray, median_scale_m: float = 2.0) -> np.ndarray:
    """Map inverse-depth style output to ~meter range for ordering (uncalibrated)."""
    r = raw.astype(np.float32)
    lo, hi = float(np.percentile(r, 2.0)), float(np.percentile(r, 98.0))
    u = (r - lo) / max(hi - lo, 1e-6)
    u = np.clip(u, 0.0, 1.0)
    near_m, far_m = 0.35, 12.0
    meters = far_m - u * (far_m - near_m)
    med = float(np.median(meters))
    if med > 1e-6:
        meters = meters * (max(0.1, median_scale_m) / med)
    return np.clip(np.nan_to_num(meters, nan=2.0), 0.05, 40.0)


class VideoStreamDepthEstimator:
    """Thin wrapper around upstream streaming Video Depth Anything."""

    def __init__(
        self,
        vda_root: str,
        checkpoint_path: str,
        encoder: str,
        use_metric: bool,
        input_size: int,
        infer_w: int,
        infer_h: int,
        device: str,
        cuda_fp16: bool,
    ) -> None:
        self.vda_root = os.path.abspath(vda_root.strip())
        self.checkpoint_path = os.path.abspath(checkpoint_path.strip())
        self.encoder = encoder
        self.use_metric = use_metric
        self.input_size = int(input_size)
        self.infer_w = max(0, int(infer_w))
        self.infer_h = max(0, int(infer_h))
        self.device = device
        self.cuda_fp16 = cuda_fp16
        self._torch_device = None
        self._model = None
        self.status: str = "idle"
        self.last_error: Optional[str] = None

    def _resolve_device(self):
        import torch

        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _fp32_for_infer(self) -> bool:
        if self._torch_device is None:
            return True
        if self._torch_device.type == "cpu":
            return True
        return not self.cuda_fp16

    def load(self) -> None:
        if self._model is not None:
            return
        import torch

        self.status = "loading"
        self.last_error = None
        if not os.path.isdir(self.vda_root):
            raise FileNotFoundError(f"VISION_VIDEO_DEPTH_ROOT is not a directory: {self.vda_root}")
        if self.vda_root not in sys.path:
            sys.path.insert(0, self.vda_root)

        try:
            from video_depth_anything.video_depth_stream import (  # type: ignore
                VideoDepthAnything,
            )
        except ImportError as exc:
            raise ImportError(
                "Cannot import Video Depth Anything. Clone "
                "https://github.com/DepthAnything/Video-Depth-Anything and set "
                "VISION_VIDEO_DEPTH_ROOT to that directory, then install its requirements.txt"
            ) from exc

        model_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        }
        if self.encoder not in model_configs:
            raise ValueError(f"Unsupported VISION_VIDEO_DEPTH_ENCODER={self.encoder!r} (use vits|vitb|vitl)")
        if not os.path.isfile(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self._torch_device = self._resolve_device()
        try:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu")
        self._model = VideoDepthAnything(**model_configs[self.encoder])
        self._model.load_state_dict(ckpt, strict=True)
        self._model = self._model.to(self._torch_device).eval()
        self.status = "ready"
        logger.info(
            "Video Depth Anything (streaming) ready on %s encoder=%s metric=%s ckpt=%s",
            self._torch_device,
            self.encoder,
            self.use_metric,
            os.path.basename(self.checkpoint_path),
        )

    def reset_stream(self) -> None:
        """New camera session / resolution — rebuild internal temporal caches."""
        self._model = None
        self.status = "idle"

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self._model is None:
            self.load()

        h0, w0 = frame_bgr.shape[:2]
        if self.infer_w > 0 and self.infer_h > 0:
            small = cv2.resize(
                frame_bgr, (self.infer_w, self.infer_h), interpolation=cv2.INTER_AREA
            )
        else:
            small = frame_bgr

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        dev = str(self._torch_device)
        raw = self._model.infer_video_depth_one(
            rgb,
            input_size=self.input_size,
            device=dev,
            fp32=self._fp32_for_infer(),
        )
        meters = (
            _postprocess_metric_depth(raw)
            if self.use_metric
            else _postprocess_relative_depth(raw)
        )
        if meters.shape[0] != h0 or meters.shape[1] != w0:
            meters = cv2.resize(meters, (w0, h0), interpolation=cv2.INTER_LINEAR)
        return meters.astype(np.float32)

    def warmup(self, width: int = 640, height: int = 360) -> bool:
        w = self.infer_w if self.infer_w > 0 else width
        h = self.infer_h if self.infer_h > 0 else height
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        try:
            self.reset_stream()
            _ = self.predict(dummy)
            _ = self.predict(dummy)
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.status = "failed"
            logger.exception("Video depth warmup failed: %s", exc)
            return False
