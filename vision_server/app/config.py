from pydantic import BaseModel
import os


def _vision_project_root() -> str:
    """`vision/` directory (parent of `vision_server/`)."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _default_video_depth_root() -> str:
    p = os.path.join(_vision_project_root(), "third_party", "Video-Depth-Anything")
    if os.path.isdir(os.path.join(p, "video_depth_anything")):
        return p
    return ""


def _default_video_depth_checkpoint() -> str:
    p = os.path.join(_vision_project_root(), "vision_server", "models", "metric_video_depth_anything_vitb.pth")
    return p if os.path.isfile(p) else ""


class Settings(BaseModel):
    app_host: str = os.getenv("VISION_APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("VISION_APP_PORT", "8010"))
    input_mode: str = os.getenv("VISION_INPUT_MODE", "whep").lower()
    rtsp_url: str = os.getenv("VISION_RTSP_URL", "rtsp://127.0.0.1:8554/cam")
    whep_url: str = os.getenv("VISION_WHEP_URL", "https://rover.tail9d0237.ts.net:8889/cam/whep")
    whep_insecure_tls: bool = os.getenv("VISION_WHEP_INSECURE_TLS", "true").lower() == "true"

    ws_push_hz: float = float(os.getenv("VISION_WS_PUSH_HZ", "15"))
    target_fps: float = float(os.getenv("VISION_TARGET_FPS", "12"))
    max_queue_size: int = int(os.getenv("VISION_MAX_QUEUE_SIZE", "2"))
    log_every_n_updates: int = int(os.getenv("VISION_LOG_EVERY_N_UPDATES", "15"))

    reconnect_min_seconds: float = float(os.getenv("VISION_RECONNECT_MIN_SECONDS", "0.5"))
    reconnect_max_seconds: float = float(os.getenv("VISION_RECONNECT_MAX_SECONDS", "5"))

    inference_timeout_ms: int = int(os.getenv("VISION_INFERENCE_TIMEOUT_MS", "90"))
    log_level: str = os.getenv("VISION_LOG_LEVEL", "INFO")
    verbose_aiortc_h264: bool = os.getenv("VISION_VERBOSE_AIORTC_H264", "false").lower() == "true"

    depth_debug_enabled: bool = os.getenv("VISION_DEPTH_DEBUG", "true").lower() == "true"
    depth_debug_jpeg_quality: int = int(os.getenv("VISION_DEPTH_DEBUG_JPEG_QUALITY", "82"))
    depth_debug_max_width: int = int(os.getenv("VISION_DEPTH_DEBUG_MAX_WIDTH", "640"))
    depth_debug_mjpeg_fps: float = float(os.getenv("VISION_DEPTH_DEBUG_MJPEG_FPS", "30"))
    depth_debug_split: bool = os.getenv("VISION_DEPTH_DEBUG_SPLIT", "true").lower() == "true"
    depth_debug_display_mode: str = os.getenv("VISION_DEPTH_DEBUG_DISPLAY_MODE", "fixed").lower()

    vision_depth_device: str = os.getenv("VISION_DEPTH_DEVICE", "auto")
    vision_depth_visual_max_m: float = float(os.getenv("VISION_DEPTH_VISUAL_MAX_M", "12"))
    vision_depth_cuda_fp16: bool = os.getenv("VISION_DEPTH_CUDA_FP16", "true").lower() == "true"

    vision_video_depth_root: str = os.getenv("VISION_VIDEO_DEPTH_ROOT") or _default_video_depth_root()
    vision_video_depth_checkpoint: str = (
        os.getenv("VISION_VIDEO_DEPTH_CHECKPOINT") or _default_video_depth_checkpoint()
    )
    vision_video_encoder: str = os.getenv("VISION_VIDEO_DEPTH_ENCODER", "vitb").lower()
    vision_video_metric: bool = os.getenv("VISION_VIDEO_DEPTH_METRIC", "true").lower() == "true"
    vision_video_input_size: int = int(os.getenv("VISION_VIDEO_DEPTH_INPUT_SIZE", "518"))
    vision_video_infer_w: int = int(os.getenv("VISION_VIDEO_INFER_W", "640"))
    vision_video_infer_h: int = int(os.getenv("VISION_VIDEO_INFER_H", "360"))

    vision_ingest_max_fps: float = float(os.getenv("VISION_INGEST_MAX_FPS", "0"))

    vision_detect_mode: str = "none"


settings = Settings()
