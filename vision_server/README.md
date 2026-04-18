# Video depth vision service

Minimal FastAPI stack: **Video Depth Anything** (streaming), **WHEP/RTSP ingest**, **`/debug`** (MJPEG + JPEG), **`/health`**, **`/ws/vision`** (depth telemetry; `objects` is always empty).

## Layout

- `third_party/Video-Depth-Anything` — vendored upstream Python (Docker copies to `/vda`).
- `vision_server/models/metric_video_depth_anything_vitb.pth` — ViT-B metric weights (Docker copies to `/models`). Large files: use **Git LFS** if you host on GitHub.

## Run (Docker, from `vision/`)

```bash
docker compose up vision_server --build
```

Defaults in `docker-compose.yml` point `VISION_VIDEO_DEPTH_ROOT` and `VISION_VIDEO_DEPTH_CHECKPOINT` at `/vda` and `/models` (no bind mounts required).

## Run (local Python, from `vision/vision_server/`)

With a venv and `pip install -r requirements.txt`, paths resolve under `vision/` when the `VISION_VIDEO_DEPTH_*` env vars are unset (see `app/config.py`).

## Endpoints

- `GET /health` — ingest + depth stack status
- `GET /metrics` — counters and latency
- `GET /debug` — debug page (requires `VISION_DEPTH_DEBUG=true`)
- `GET /debug/depth.mjpg`, `GET /debug/depth.jpg` — composited stream / snapshot
- `WS /ws/vision` — `VISION_UPDATE` JSON with depth summaries

## Tuning

Examples: `VISION_TARGET_FPS`, `VISION_WS_PUSH_HZ`, `VISION_MAX_QUEUE_SIZE`, `VISION_VIDEO_DEPTH_INPUT_SIZE`, `VISION_VIDEO_INFER_W` / `VISION_VIDEO_INFER_H`, `VISION_DEPTH_DEBUG_MJPEG_FPS`.

## Windows / leftover `vision/server`

If a `vision/server/node_modules` directory exists from an old Node bridge and `rm` fails with **permission denied** (files owned by root, e.g. from Docker), delete it from an elevated shell, for example:

`rmdir /s /q` on the folder in **Command Prompt (Admin)**, or remove the folder in Explorer with admin rights.

That tree is not part of this service; you can ignore it if it is listed in `vision/.gitignore`.
