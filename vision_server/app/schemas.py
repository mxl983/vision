from typing import Literal
from pydantic import BaseModel, Field


class DepthSummary(BaseModel):
    nearest_m: float = 0.0
    center_m: float = 0.0
    left_clearance_m: float = 0.0
    right_clearance_m: float = 0.0


class VisionObject(BaseModel):
    cls: str
    conf: float = Field(ge=0.0, le=1.0)
    bbox_norm: list[float] = Field(min_length=4, max_length=4)
    depth_m: float = Field(ge=0.0)
    bearing_deg: float


class VisionUpdate(BaseModel):
    type: Literal["VISION_UPDATE"] = "VISION_UPDATE"
    ts: float
    seq: int
    status: Literal["active", "idle", "recovering"]
    latency_ms: float
    pipeline_fps: float
    depth: DepthSummary
    objects: list[VisionObject]
    # legacy: always "none" (no bbox pipeline)
    detect_mode: str = ""
    # Effective monocular depth stack (debug dashboard + WS clients).
    depth_stack: str = "unknown"
    depth_stack_label: str = ""
