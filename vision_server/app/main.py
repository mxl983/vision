from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from .config import settings
from .depth_model import build_depth_estimator
from .ingest import FrameIngestWorker
from .inference import InferenceEngine
from .postprocess import (
    depth_map_to_metric_gray_u8,
    depth_map_to_perceived_gray_u8,
    depth_map_to_relative_display_u8,
)
from .schemas import VisionUpdate
from .state import SharedState
from .ws import VisionWebSocketHub

logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s :: %(message)s")
if not settings.verbose_aiortc_h264:
    # PyAV frequently warns on incomplete NAL assembly at startup; set VISION_VERBOSE_AIORTC_H264=true to see all.
    logging.getLogger("aiortc.codecs.h264").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

shared_state = SharedState(frame_queue=asyncio.Queue(maxsize=settings.max_queue_size))
ws_hub = VisionWebSocketHub()
_depth_estimator = build_depth_estimator()
inference_engine = InferenceEngine(depth_estimator=_depth_estimator)

_DEBUG_NO_CACHE = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

# Set from lifespan: inference waits so depth warmup never races the first predict().
_depth_warmup_done: asyncio.Event | None = None


def _build_vision_result_panel(
    depth_map: np.ndarray, frame_bgr: np.ndarray, update: VisionUpdate
) -> np.ndarray:
    """Right panel: depth visualization (no bbox overlays)."""
    model_depth_ok = inference_engine._depth_estimator is not None and not inference_engine._neural_failed

    mode = settings.depth_debug_display_mode if settings.depth_debug_display_mode in (
        "fixed",
        "relative",
    ) else "fixed"
    neural_ok = model_depth_ok
    if mode == "fixed":
        if neural_ok:
            gray_u8 = depth_map_to_metric_gray_u8(
                depth_map, 0.05, float(settings.vision_depth_visual_max_m)
            )
            mode_tag = f"fixed metric ~0-{settings.vision_depth_visual_max_m:.0f}m"
        else:
            gray_u8 = depth_map_to_perceived_gray_u8(depth_map)
            mode_tag = "fixed fallback 0.25-5m"
    else:
        gray_u8 = depth_map_to_relative_display_u8(depth_map)
        mode_tag = (
            "relative edge-relief (not abs. depth)"
            if neural_ok
            else "relative edge-relief (fallback)"
        )
    h, w = frame_bgr.shape[:2]
    if gray_u8.shape[:2] != (h, w):
        gray_u8 = cv2.resize(gray_u8, (w, h), interpolation=cv2.INTER_AREA)
    panel = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)

    ts = float(max(0.55, min(1.35, min(w, h) / 620.0)))
    tb = 2 if ts >= 1.0 else 1
    stats = f"nearest {update.depth.nearest_m:.2f}m  center {update.depth.center_m:.2f}m  |  {mode_tag}"
    cv2.putText(
        panel,
        stats[:70],
        (8, int(h - 22 * ts)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52 * ts,
        (255, 255, 255),
        tb,
        cv2.LINE_AA,
    )
    if neural_ok:
        hint = "Video Depth Anything (temporal) ~m — not tape-measure calibrated"
    else:
        hint = "brightness fallback (model off or failed)"
    cv2.putText(
        panel,
        hint[:78],
        (8, int(h - 8 * ts)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42 * ts,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return panel


def _finalize_debug_chrome(vis: np.ndarray, update: VisionUpdate, split_x: int | None) -> np.ndarray:
    """Draw HUD after optional downscale so text stays readable at JPEG output resolution."""
    h, w = vis.shape[:2]
    hc = h
    fs = float(max(0.55, min(1.05, w / 720.0)))
    thick = 2 if fs >= 0.75 else 1
    if split_x is not None:
        cv2.putText(
            vis,
            "camera (live ingest)",
            (8, hc - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62 * fs,
            (180, 255, 200),
            thick,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            "depth (inference)",
            (split_x + 8, hc - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58 * fs,
            (180, 210, 255),
            thick,
            cv2.LINE_AA,
        )
    bar_h = int(round(54 * max(1.0, fs)))
    bar_h = min(bar_h, max(48, h // 4))
    cv2.rectangle(vis, (0, 0), (w, bar_h), (20, 20, 20), -1)
    msg = (
        f"seq={update.seq}  nearest={update.depth.nearest_m:.2f}m  "
        f"fps={update.pipeline_fps:.1f}"
    )
    y1 = int(26 * fs)
    cv2.putText(
        vis,
        msg[:120],
        (8, y1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68 * fs,
        (245, 245, 245),
        thick,
        cv2.LINE_AA,
    )
    sub = (update.depth_stack_label or update.depth_stack or "").strip()
    if sub:
        y2 = min(bar_h - 8, int(48 * fs))
        cv2.putText(
            vis,
            sub[:102],
            (8, y2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52 * fs,
            (160, 220, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


_WAITING_DEBUG_JPEG: bytes | None = None


def _waiting_debug_jpeg_bytes() -> bytes:
    """MJPEG must yield JPEG chunks or browsers show a blank <img>; use until ingest fills debug buffers."""
    global _WAITING_DEBUG_JPEG
    if _WAITING_DEBUG_JPEG is not None:
        return _WAITING_DEBUG_JPEG
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:] = (28, 24, 24)
    cv2.putText(
        img,
        "Waiting for camera + depth frames...",
        (28, 168),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (210, 210, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "Check WHEP/RTSP ingest and /health status",
        (36, 212),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (160, 165, 185),
        1,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok or buf is None:
        return b""
    _WAITING_DEBUG_JPEG = buf.tobytes()
    return _WAITING_DEBUG_JPEG


def _encode_debug_bundle_jpeg(
    raw_bgr: np.ndarray | None, vision_bgr: np.ndarray | None, update: VisionUpdate
) -> bytes | None:
    """MJPEG/snapshot: LHS from latest ingest, RHS from last inference (decoupled for latency)."""
    if not settings.depth_debug_enabled:
        return None
    if raw_bgr is None and vision_bgr is None:
        return None
    split = settings.depth_debug_split
    split_x: int | None = None
    if split and raw_bgr is not None and vision_bgr is not None:
        h0, w0 = raw_bgr.shape[:2]
        right = vision_bgr
        if right.shape[:2] != (h0, w0):
            right = cv2.resize(right, (w0, h0), interpolation=cv2.INTER_AREA)
        vis = np.hstack([raw_bgr, right])
        split_x = w0
    elif vision_bgr is not None:
        vis = vision_bgr.copy()
    elif raw_bgr is not None:
        vis = raw_bgr.copy()
    else:
        return None

    # Resize composite first, then draw chrome — otherwise HUD is shrunk with the image and becomes illegible.
    hh, ww = vis.shape[:2]
    max_w = int(settings.depth_debug_max_width)
    if max_w > 0 and ww > max_w:
        scale = max_w / float(ww)
        nh = max(1, int(hh * scale))
        if split_x is not None:
            split_x = max(1, min(max_w - 2, int(round(split_x * scale))))
        vis = cv2.resize(vis, (max_w, nh), interpolation=cv2.INTER_AREA)
    vis = _finalize_debug_chrome(vis, update, split_x)
    ok, buf = cv2.imencode(
        ".jpg",
        vis,
        [cv2.IMWRITE_JPEG_QUALITY, int(settings.depth_debug_jpeg_quality)],
    )
    if not ok or buf is None:
        return None
    return buf.tobytes()


async def inference_loop() -> None:
    global _depth_warmup_done
    if _depth_warmup_done is not None:
        await _depth_warmup_done.wait()
    while not shared_state.stop_event.is_set():
        try:
            frame_ts, frame = await asyncio.wait_for(shared_state.frame_queue.get(), timeout=0.25)
        except asyncio.TimeoutError:
            status = await shared_state.get_status()
            if status in {"idle", "recovering"}:
                await shared_state.heartbeat(inference_engine.perception_snapshot())
                if settings.depth_debug_enabled:
                    await shared_state.clear_debug_visuals()
                    await shared_state.publish_depth_preview(None)
            continue

        # Drop any older frames waiting in the queue so inference tracks live video.
        q = shared_state.frame_queue
        if q is not None:
            while True:
                try:
                    frame_ts, frame = q.get_nowait()
                except asyncio.QueueEmpty:
                    break

        seq = shared_state.seq + 1
        status = await shared_state.get_status()
        update, depth_map = await asyncio.to_thread(
            inference_engine.process, frame, seq, status
        )
        update.latency_ms = max(update.latency_ms, (time.time() - frame_ts) * 1000.0)
        shared_state.metrics.frames_processed += 1
        await shared_state.publish_update(update)
        if settings.depth_debug_enabled:
            vision_panel = _build_vision_result_panel(depth_map, frame, update)
            await shared_state.set_debug_vision_bgr(vision_panel)
        if update.seq % max(1, settings.log_every_n_updates) == 0:
            logger.info(
                "VISION_UPDATE seq=%s status=%s latency_ms=%.1f fps=%.1f nearest_m=%.2f",
                update.seq,
                update.status,
                update.latency_ms,
                update.pipeline_fps,
                update.depth.nearest_m,
            )


async def broadcast_loop() -> None:
    period = 1.0 / max(1.0, settings.ws_push_hz)
    while not shared_state.stop_event.is_set():
        snap = await shared_state.snapshot()
        await ws_hub.broadcast(snap.model_dump())
        await asyncio.sleep(period)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Warm up Video Depth Anything in the background so HTTP serves before the model is ready."""
    global _depth_warmup_done
    _depth_warmup_done = asyncio.Event()

    async def _depth_warmup_bg() -> None:
        assert _depth_warmup_done is not None
        try:
            if _depth_estimator is not None:
                logger.info(
                    "Video Depth Anything (streaming): loading checkpoint "
                    "(VISION_VIDEO_DEPTH_ROOT / VISION_VIDEO_DEPTH_CHECKPOINT)..."
                )
                ok = await asyncio.to_thread(inference_engine.warmup_depth)
                if not ok:
                    logger.warning("Video depth failed to load; using brightness fallback until restart.")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Depth warmup task crashed")
        finally:
            _depth_warmup_done.set()

    warmup_task = asyncio.create_task(_depth_warmup_bg(), name="depth-warmup")

    ingest = FrameIngestWorker(shared_state)
    tasks = [
        asyncio.create_task(ingest.run(), name="ingest-loop"),
        asyncio.create_task(inference_loop(), name="inference-loop"),
        asyncio.create_task(broadcast_loop(), name="broadcast-loop"),
    ]
    try:
        yield
    finally:
        shared_state.stop_event.set()
        warmup_task.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(warmup_task, *tasks, return_exceptions=True)
        _depth_warmup_done = None


app = FastAPI(title="video-depth-vision", version="0.1.0", lifespan=lifespan)


@app.get("/")
async def root() -> dict:
    """Tiny handler so a browser hit on :8010/ always gets JSON (use http:// not https://)."""
    return {
        "service": "video-depth-vision",
        "health": "/health",
        "debug": "/debug",
        "websocket": "/ws/vision",
        "hint": "Use http://127.0.0.1:8010/ — HTTPS on this port will not work.",
    }


@app.get("/health")
async def health() -> dict:
    status = await shared_state.get_status()
    upd = await shared_state.snapshot()
    warmup_ready = (
        _depth_warmup_done.is_set()
        if _depth_warmup_done is not None
        else True
    )
    return {
        "ok": True,
        "depth_warmup_ready": warmup_ready,
        "status": status,
        "queue_size": shared_state.frame_queue.qsize(),
        "frames_in": shared_state.metrics.frames_in,
        "frames_processed": shared_state.metrics.frames_processed,
        "read_failures": shared_state.metrics.read_failures,
        # Smoothed FPS of the depth path (same as WS VISION_UPDATE.pipeline_fps).
        "depth_pipeline_fps": upd.pipeline_fps,
        "depth_pipeline_latency_ms": upd.latency_ms,
        "vision_seq": upd.seq,
        **inference_engine.depth_health(),
    }


@app.get("/metrics")
async def metrics() -> dict:
    uptime = time.time() - shared_state.started_at
    return {
        "uptime_s": uptime,
        "frames_in": shared_state.metrics.frames_in,
        "frames_processed": shared_state.metrics.frames_processed,
        "frames_dropped": shared_state.metrics.frames_dropped,
        "read_failures": shared_state.metrics.read_failures,
        "last_latency_ms": shared_state.metrics.last_latency_ms,
        "last_frame_ts": shared_state.metrics.last_frame_ts,
    }


@app.get("/debug/depth.jpg")
async def debug_depth_jpeg() -> Response:
    if not settings.depth_debug_enabled:
        return Response(status_code=404, content=b"depth debug disabled", headers=_DEBUG_NO_CACHE)
    raw, vision, upd = await shared_state.snapshot_debug_bundle()
    data = _encode_debug_bundle_jpeg(raw, vision, upd) or _waiting_debug_jpeg_bytes()
    if not data:
        return Response(status_code=503, content=b"no debug frame yet", headers=_DEBUG_NO_CACHE)
    return Response(content=data, media_type="image/jpeg", headers=_DEBUG_NO_CACHE)


async def _mjpeg_depth_stream():
    period = 1.0 / max(1.0, settings.depth_debug_mjpeg_fps)
    while True:
        if shared_state.stop_event.is_set():
            break
        raw, vision, upd = await shared_state.snapshot_debug_bundle()
        data = _encode_debug_bundle_jpeg(raw, vision, upd) or _waiting_debug_jpeg_bytes()
        if data:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
        await asyncio.sleep(period)


@app.get("/debug/depth.mjpg")
async def debug_depth_mjpeg() -> StreamingResponse:
    if not settings.depth_debug_enabled:
        raise HTTPException(status_code=404, detail="depth debug disabled")
    return StreamingResponse(
        _mjpeg_depth_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers=_DEBUG_NO_CACHE,
    )


@app.get("/debug", response_class=HTMLResponse)
async def debug_depth_page() -> HTMLResponse:
    if not settings.depth_debug_enabled:
        return HTMLResponse("<p>Depth debug disabled (set VISION_DEPTH_DEBUG=true).</p>")
    html = """<!doctype html>
<html><head><meta charset="utf-8"><title>Vision debug</title>
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate" />
<meta http-equiv="Pragma" content="no-cache" />
<meta http-equiv="Expires" content="0" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
:root { color-scheme: dark; }
body {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  margin: 20px 24px 40px;
  background: #0a0a0c;
  color: #f2f2f4;
  font-size: 1.125rem;
  line-height: 1.55;
  max-width: 56rem;
}
h1 { font-size: clamp(1.75rem, 4vw, 2.5rem); font-weight: 700; margin: 0 0 0.35em; letter-spacing: -0.02em; }
h2 {
  font-size: clamp(1.15rem, 2.5vw, 1.45rem);
  font-weight: 650;
  color: #9fd6ff;
  margin: 1.1em 0 0.5em;
  border-bottom: 1px solid #2a3340;
  padding-bottom: 0.2em;
}
.fps-banner {
  background: linear-gradient(160deg, #152a45 0%, #0f1a2e 100%);
  border: 1px solid #3d6fa8;
  border-radius: 10px;
  padding: 1rem 1.25rem 1.1rem;
  margin: 0 0 1.25rem;
  box-shadow: 0 4px 18px rgba(0,0,0,.35);
}
.fps-banner-numbers {
  font-size: clamp(1.35rem, 3.2vw, 1.95rem);
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  color: #fff;
  letter-spacing: 0.02em;
  line-height: 1.35;
}
.fps-banner-hint {
  margin-top: 0.55rem;
  font-size: clamp(0.95rem, 2vw, 1.1rem);
  color: #b8c9dc;
  line-height: 1.4;
}
#depth-health {
  display: block;
  background: #12141a;
  color: #eceef2;
  padding: 1.1rem 1.25rem;
  border: 1px solid #353b4a;
  border-radius: 10px;
  max-width: 100%;
  white-space: pre-wrap;
  word-break: break-word;
  font-size: clamp(0.95rem, 1.8vw, 1.15rem);
  line-height: 1.5;
  font-family: ui-monospace, "Cascadia Code", "Consolas", monospace;
  overflow-x: auto;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.04);
}
.doc { font-size: clamp(1rem, 1.9vw, 1.2rem); line-height: 1.65; color: #d8dce6; }
.doc code, .doc strong { font-size: 0.98em; }
code {
  background: #1c212c;
  color: #e8ecf4;
  padding: 0.12em 0.35em;
  border-radius: 4px;
  border: 1px solid #333a4a;
}
a { color: #7ec8ff; font-size: 1.05em; }
a:visited { color: #b0a8ff; }
.note { border-left: 4px solid #c66; padding: 0.75rem 0 0.75rem 1rem; margin: 1.25rem 0; background: #1a1214; border-radius: 0 8px 8px 0; }
img { max-width: 100%; border: 1px solid #3a4252; border-radius: 6px; }
#depth-mode-banner {
  border-radius: 10px;
  padding: 0.95rem 1.15rem;
  margin: 0 0 1rem;
  font-size: clamp(1rem, 2vw, 1.2rem);
  line-height: 1.45;
  border: 2px solid #444;
}
#depth-mode-banner.ok {
  background: #0f2418;
  border-color: #2f8f5a;
  color: #e8fff0;
}
#depth-mode-banner.warn {
  background: #2a2210;
  border-color: #c9a227;
  color: #fff8e8;
}
#depth-mode-banner.bad {
  background: #2a1218;
  border-color: #c94a4a;
  color: #ffe8ec;
}
#depth-mode-banner .sub { font-size: 0.92em; opacity: 0.92; margin-top: 0.35em; font-family: ui-monospace, monospace; word-break: break-all; }
</style></head>
<body>
<p class="doc" style="margin-top:0">
If the live image below looks empty, the MJPEG stream was not receiving JPEG parts yet (no ingest frame in the debug buffer).
Confirm <a href="/health"><code>/health</code></a> shows <code>status: active</code> and rising <code>frames_in</code> for <code>WHEP</code>/<code>RTSP</code>.
</p>
<h1>Vision debug</h1>
<div id="depth-mode-banner" class="warn" role="status" aria-live="polite">Checking depth backend…</div>
<h2>Generated depth (inference)</h2>
<div class="fps-banner" role="status" aria-live="polite">
  <div class="fps-banner-numbers" id="depth-fps-numbers">loading…</div>
  <div class="fps-banner-hint" id="depth-fps-hint">Same FPS as the top bar on the live stream below (when inference is running).</div>
</div>
<h2>Active depth stack (<code>/health</code>)</h2>
<pre id="depth-health">loading…</pre>
<script>
function setDepthModeBanner(j) {
  const ban = document.getElementById("depth-mode-banner");
  if (!ban) return;
  const vdaActive = j.video_depth_streaming_active === true;
  const mid = j.model_id != null ? String(j.model_id) : "";
  const stack = j.depth_stack != null ? String(j.depth_stack) : "";
  const label = j.depth_stack_label != null ? String(j.depth_stack_label) : "";
  const failed = j.neural_failed === true;
  const err = j.model_last_error != null ? String(j.model_last_error) : "";
  if (vdaActive) {
    ban.className = "ok";
    ban.innerHTML = "<strong>Video Depth Anything</strong> (streaming).<div class=\"sub\">"
      + (mid ? "checkpoint: " + mid : "") + "</div>";
    return;
  }
  if (failed) {
    ban.className = "bad";
    ban.innerHTML = "<strong>Video depth failed</strong> — check paths and <code>vision_server/requirements.txt</code>.<div class=\"sub\">"
      + (err ? err : label) + "</div>";
    return;
  }
  ban.className = "warn";
  ban.innerHTML = "<strong>Not running neural depth</strong> (paths or checkpoint missing).<div class=\"sub\">"
    + (label || stack) + "</div>";
}

async function refreshDepthHealth() {
  const el = document.getElementById("depth-health");
  const numEl = document.getElementById("depth-fps-numbers");
  const hintEl = document.getElementById("depth-fps-hint");
  try {
    const r = await fetch("/health", { cache: "no-store" });
    const j = await r.json();
    setDepthModeBanner(j);
    const fps = typeof j.depth_pipeline_fps === "number" ? j.depth_pipeline_fps.toFixed(1) : "?";
    const lat = typeof j.depth_pipeline_latency_ms === "number" ? j.depth_pipeline_latency_ms.toFixed(0) : "?";
    const seq = j.vision_seq != null ? j.vision_seq : "?";
    numEl.textContent = "FPS " + fps + "   ·   latency " + lat + " ms   ·   seq " + seq;
    hintEl.textContent = "Depth pass (not camera ingest FPS). Matches MJPEG overlay when active.";
    const lines = {
      video_depth_streaming_active: j.video_depth_streaming_active,
      video_depth_root: j.video_depth_root,
      video_depth_checkpoint: j.video_depth_checkpoint,
      video_depth_encoder: j.video_depth_encoder,
      depth_pipeline_fps: j.depth_pipeline_fps,
      depth_pipeline_latency_ms: j.depth_pipeline_latency_ms,
      vision_seq: j.vision_seq,
      detect_mode: j.detect_mode,
      depth_stack: j.depth_stack,
      depth_stack_label: j.depth_stack_label,
      depth_backend: j.depth_backend,
      model_id: j.model_id,
      neural_failed: j.neural_failed,
      model_status: j.model_status,
      model_last_error: j.model_last_error,
    };
    el.textContent = JSON.stringify(lines, null, 2);
  } catch (e) {
    el.textContent = "Could not fetch /health: " + e;
    numEl.textContent = "Could not load stats";
    hintEl.textContent = String(e);
    const ban = document.getElementById("depth-mode-banner");
    if (ban) { ban.className = "bad"; ban.textContent = "Could not read /health — cannot verify depth backend."; }
  }
}
refreshDepthHealth();
setInterval(refreshDepthHealth, 2000);
</script>
<p class="doc">
<strong>Left:</strong> live ingest.<br/>
<strong>Right:</strong> same depth tensor as inference (<strong>Video Depth Anything</strong> streaming). Docker bakes <code>third_party/Video-Depth-Anything</code> → <code>/vda</code> and <code>metric_video_depth_anything_vitb.pth</code> → <code>/models</code> (see Dockerfile).
<code>VISION_DEPTH_DEBUG_DISPLAY_MODE=fixed</code> maps ~meters to grayscale (brighter = closer). <code>relative</code> is edge relief, not absolute meters.
</p>
<p class="doc"><strong>Latency:</strong> the <strong>left</strong> image follows the live ingest path; the <strong>right</strong> panel updates when inference finishes (depth only). Raise <code>VISION_DEPTH_DEBUG_MJPEG_FPS</code> for snappier compositing (default 30).</p>
<p class="doc note">
<strong>What &quot;meters&quot; mean here:</strong> One RGB camera does not produce true range without
stereo, known intrinsics + scale, IMU fusion, ToF, or LiDAR. Monocular metric models still give
<strong>approximate</strong> meters (scene-dependent). Values are for UI / clearance hints;
they are <strong>not</strong> guaranteed physical distance without calibration.
</p>
<p class="doc">Bottom bar: <code>nearest</code>/<code>center</code> use those scaled values. Top bar: <code>seq</code>, counts, FPS (same as <code>depth_pipeline_fps</code> above).</p>
<img src="/debug/depth.mjpg" alt="vision debug stream" />
<p class="doc">Single frame: <a href="/debug/depth.jpg">/debug/depth.jpg</a></p>
<p class="doc">Vision panel only: <code>VISION_DEPTH_DEBUG_SPLIT=false</code>. Literal gray depth: <code>VISION_DEPTH_DEBUG_DISPLAY_MODE=fixed</code>.</p>
</body></html>"""
    return HTMLResponse(content=html)


@app.websocket("/ws/vision")
async def vision_ws(ws: WebSocket) -> None:
    await ws_hub.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        logger.info("Vision client disconnected")
    except Exception:
        logger.exception("Unexpected websocket error")
    finally:
        await ws_hub.disconnect(ws)
