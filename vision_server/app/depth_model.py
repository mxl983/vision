"""Build the vendored Video Depth Anything streaming estimator."""

from __future__ import annotations

import logging
import os
from .config import settings

logger = logging.getLogger(__name__)


def build_depth_estimator():
    from .video_stream_depth import VideoStreamDepthEstimator

    root = settings.vision_video_depth_root.strip()
    ckpt = settings.vision_video_depth_checkpoint.strip()
    if not root or not ckpt:
        logger.error("VISION_VIDEO_DEPTH_ROOT and VISION_VIDEO_DEPTH_CHECKPOINT must be set")
        return None
    if not os.path.isdir(root):
        logger.error("VISION_VIDEO_DEPTH_ROOT is not a directory: %s", root)
        return None
    if not os.path.isfile(ckpt):
        logger.error("VISION_VIDEO_DEPTH_CHECKPOINT not found: %s", ckpt)
        return None
    enc = settings.vision_video_encoder
    if enc not in ("vits", "vitb", "vitl"):
        logger.error("VISION_VIDEO_DEPTH_ENCODER must be vits, vitb, or vitl (got %s)", enc)
        return None
    return VideoStreamDepthEstimator(
        vda_root=root,
        checkpoint_path=ckpt,
        encoder=enc,
        use_metric=settings.vision_video_metric,
        input_size=settings.vision_video_input_size,
        infer_w=settings.vision_video_infer_w,
        infer_h=settings.vision_video_infer_h,
        device=settings.vision_depth_device,
        cuda_fp16=settings.vision_depth_cuda_fp16,
    )
