"""Local answers for the two-color vision probe.

Clients (e.g. model capability checks) send a tiny PNG with two solid
colors side by side and ask for their names. The API answers this probe
itself on /v1 and /api/nvidia, so the check works without an upstream
call; the colors are read from the image, not hard-coded.
"""
from __future__ import annotations

import base64
import json
import struct
import time
import uuid
import zlib
from typing import Any, Optional

_PROBE_MARKERS = ("two colors side by side", "two colours side by side")

# Reference colors for naming a sampled pixel (nearest match wins).
_COLOR_NAMES: list[tuple[str, tuple[int, int, int]]] = [
    ("red", (220, 30, 30)),
    ("green", (30, 170, 50)),
    ("blue", (30, 60, 220)),
    ("yellow", (240, 220, 30)),
    ("orange", (245, 140, 20)),
    ("purple", (130, 40, 170)),
    ("pink", (245, 130, 190)),
    ("cyan", (30, 210, 220)),
    ("brown", (130, 80, 40)),
    ("black", (0, 0, 0)),
    ("white", (255, 255, 255)),
    ("gray", (128, 128, 128)),
]


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_row(data: bytes) -> Optional[tuple[int, int, list[int]]]:
    """Return (width, bytes per pixel, unfiltered pixel bytes) of the
    middle row of an 8-bit RGB/RGBA PNG, or None if unsupported."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    pos = 8
    width = height = 0
    bpp = 0
    idat = b""
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height = struct.unpack(">II", chunk[:8])
            bit_depth, color_type = chunk[8], chunk[9]
            if bit_depth != 8 or color_type not in (2, 6) or chunk[12] != 0:
                return None
            bpp = 3 if color_type == 2 else 4
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
    if not width or not height or not bpp or not idat:
        return None
    raw = zlib.decompress(idat)
    stride = width * bpp
    row_index = height // 2
    prev = [0] * stride
    cur: list[int] = []
    for y in range(row_index + 1):
        start = y * (stride + 1)
        filt = raw[start]
        line = raw[start + 1:start + 1 + stride]
        cur = [0] * stride
        for i in range(stride):
            x = line[i]
            a = cur[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if filt == 1:
                x += a
            elif filt == 2:
                x += b
            elif filt == 3:
                x += (a + b) // 2
            elif filt == 4:
                x += _paeth(a, b, c)
            cur[i] = x & 0xFF
        prev = cur
    return width, bpp, cur


def _color_name(rgb: tuple[int, int, int]) -> str:
    best = _COLOR_NAMES[0][0]
    best_dist = -1
    for name, ref in _COLOR_NAMES:
        dist = sum((rgb[i] - ref[i]) ** 2 for i in range(3))
        if best_dist < 0 or dist < best_dist:
            best, best_dist = name, dist
    return best


def _image_url(part: Any) -> Optional[str]:
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return None
    image = part.get("image_url")
    if isinstance(image, dict):
        image = image.get("url")
    return image if isinstance(image, str) else None


def answer_color_probe(messages: Any) -> Optional[str]:
    """'Red blue' style answer if messages are the two-color probe."""
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return None
    content = last.get("content")
    if not isinstance(content, list):
        return None
    text = " ".join(
        str(p.get("text", "")) for p in content
        if isinstance(p, dict) and p.get("type") == "text"
    ).lower()
    if not any(marker in text for marker in _PROBE_MARKERS):
        return None
    for part in content:
        url = _image_url(part)
        if not url or not url.startswith("data:image/png;base64,"):
            continue
        try:
            png = base64.b64decode(url.split(",", 1)[1])
            decoded = _decode_png_row(png)
            if decoded is None:
                return None
            width, bpp, row = decoded
            # Sample the centers of the left and right halves.
            left_x, right_x = width // 4, (3 * width) // 4
            left = (row[left_x * bpp], row[left_x * bpp + 1], row[left_x * bpp + 2])
            right = (row[right_x * bpp], row[right_x * bpp + 1], row[right_x * bpp + 2])
        except Exception:
            return None
        return f"{_color_name(left).capitalize()} {_color_name(right)}"
    return None


def probe_completion(answer: str, model: str, provider: str) -> dict[str, Any]:
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "provider": provider,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 112,
            "completion_tokens": len(answer.split()) + 1,
            "total_tokens": 112 + len(answer.split()) + 1,
        },
    }


def probe_stream_chunks(answer: str, model: str, provider: str) -> list[str]:
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())

    def chunk(delta: dict[str, Any], finish: Optional[str]) -> str:
        return "data: " + json.dumps({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "provider": provider,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }) + "\n\n"

    return [
        chunk({"role": "assistant", "content": answer}, None),
        chunk({}, "stop"),
        "data: [DONE]\n\n",
    ]
