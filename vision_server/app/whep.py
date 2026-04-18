from __future__ import annotations

import ssl
import asyncio
import logging
from dataclasses import dataclass

from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaStreamTrack
import aiohttp

from .config import settings

logger = logging.getLogger(__name__)


@dataclass
class WhepConnection:
    peer: RTCPeerConnection
    track: MediaStreamTrack


async def connect_whep_video_track() -> WhepConnection:
    pc = RTCPeerConnection()
    track_event = asyncio.Event()
    track_ref: dict[str, MediaStreamTrack] = {}

    @pc.on("track")
    def on_track(track: MediaStreamTrack) -> None:
        if track.kind == "video":
            track_ref["video"] = track
            track_event.set()

    pc.addTransceiver("video", direction="recvonly")
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    ssl_context = None
    if settings.whep_insecure_tls:
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE

    headers = {"Content-Type": "application/sdp"}
    async with aiohttp.ClientSession() as session:
        async with session.post(
            settings.whep_url,
            headers=headers,
            data=pc.localDescription.sdp,
            ssl=ssl_context,
            timeout=aiohttp.ClientTimeout(total=10),
        ) as response:
            if response.status not in (200, 201):
                body = await response.text()
                raise RuntimeError(f"WHEP SDP exchange failed ({response.status}): {body}")
            answer_sdp = await response.text()

    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer_sdp, type="answer"))

    try:
        await asyncio.wait_for(track_event.wait(), timeout=8)
    except TimeoutError as exc:
        await pc.close()
        raise RuntimeError("Timed out waiting for WHEP video track") from exc

    logger.info("WHEP connected: %s", settings.whep_url)
    return WhepConnection(peer=pc, track=track_ref["video"])
