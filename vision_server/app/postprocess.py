from __future__ import annotations

import cv2
import numpy as np

from .schemas import DepthSummary


def depth_map_to_metric_gray_u8(depth_map: np.ndarray, d_min: float = 0.05, d_max: float = 12.0) -> np.ndarray:
    """Meters -> grayscale (brighter = closer), log-scaled for near-range separation."""
    d = np.clip(depth_map.astype(np.float32), d_min, d_max)
    log_lo = float(np.log(d_min))
    log_hi = float(np.log(d_max))
    span = log_hi - log_lo
    if span < 1e-9:
        return np.full(d.shape, 128, dtype=np.uint8)
    t = (log_hi - np.log(d)) / span
    return (np.clip(t, 0.0, 1.0) * 255.0).astype(np.uint8)


def depth_map_to_perceived_gray_u8(depth_map: np.ndarray) -> np.ndarray:
    """Pseudo-depth 0.25–5 m (fallback / heuristic display)."""
    d = np.clip(depth_map.astype(np.float32), 0.25, 5.0)
    t = (5.0 - d) / (5.0 - 0.25)
    return (np.clip(t, 0.0, 1.0) * 255.0).astype(np.uint8)


def depth_map_to_relative_display_u8(depth_map: np.ndarray) -> np.ndarray:
    """Local depth relief for debug (percentile-stretched)."""
    d = np.clip(depth_map.astype(np.float32), 0.05, 30.0)
    h, w = d.shape[:2]
    k = int(round(min(h, w) * 0.09))
    k = max(5, k | 1)
    k = min(k, 51)
    local = cv2.GaussianBlur(d, (k, k), 0)
    rel = local - d
    lo = float(np.percentile(rel, 4.0))
    hi = float(np.percentile(rel, 96.0))
    if hi <= lo:
        hi = lo + 1e-6
    return (np.clip((rel - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def depth_from_intensity(gray: np.ndarray) -> np.ndarray:
    norm = gray.astype(np.float32) / 255.0
    pseudo_depth = 5.0 - (norm * 4.75)
    return np.clip(pseudo_depth, 0.25, 5.0)


def summarize_depth(depth_map: np.ndarray) -> DepthSummary:
    h, w = depth_map.shape
    left = depth_map[:, : w // 3]
    center = depth_map[:, w // 3 : 2 * w // 3]
    right = depth_map[:, 2 * w // 3 :]
    nearest = float(np.percentile(depth_map, 5))
    return DepthSummary(
        nearest_m=nearest,
        center_m=float(np.median(center)),
        left_clearance_m=float(np.percentile(left, 30)),
        right_clearance_m=float(np.percentile(right, 30)),
    )
