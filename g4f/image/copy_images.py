from __future__ import annotations

import os
import time
import asyncio
import hashlib
import base64
from typing import Any, Optional, AsyncIterator
from urllib.parse import quote
from urllib.parse import urlparse

from ..typing import Optional, Cookies, Union
from ..image import MEDIA_TYPE_MAP, EXTENSIONS_MAP, is_safe_url
from ..files import secure_filename as secure_filename
from ..providers.response import ImageResponse, AudioResponse, VideoResponse, quote_url
from . import is_accepted_format, extract_data_uri
from .. import debug

# Directory for storing generated media files
images_dir = "./generated_images"
media_dir = "./generated_media"


def get_media_dir() -> str:
    """Get the directory for storing generated media files."""
    if os.access(images_dir, os.R_OK):
        return images_dir
    return media_dir


def get_media_extension(media: str) -> str:
    """Extract media file extension from URL or filename."""
    path = urlparse(media).path
    extension = os.path.splitext(path)[1]
    if not extension and media:
        extension = os.path.splitext(media)[1]
    if not extension or len(extension) > 5:
        return ""
    if extension[1:] not in EXTENSIONS_MAP:
        return ""  # FIX: was `raise ""` — that's a TypeError in Python 3
    return extension


def ensure_media_dir() -> None:
    """Create images/media directory if it doesn't exist."""
    if not os.access(images_dir, os.R_OK):
        os.makedirs(media_dir, exist_ok=True)


def get_source_url(image: str, default: Optional[str] = None) -> Optional[str]:
    """Extract original URL from image parameter if present."""
    if "url=" in image:
        decoded_url = quote_url(image.split("url=", 1)[1])
        if decoded_url.startswith(("http://", "https://")):
            return decoded_url
    return default


def media_type_of(content_type: Optional[str]) -> str:
    """The media type of a Content-Type header, without its parameters."""
    return (content_type or "").split(";", 1)[0].strip().lower()


def update_filename(response: Any, filename: str) -> str:
    # Loaded here: ``import g4f`` imports this module.
    from email.utils import parsedate_to_datetime

    timestamp = int(time.time())
    for header in ("last-modified", "date"):
        try:
            timestamp = int(parsedate_to_datetime(response.headers[header]).timestamp())
            break
        except (KeyError, TypeError, ValueError):
            # Missing or not a date.
            continue
    return str(timestamp) + "_" + filename.split("_", maxsplit=1)[-1]


async def save_response_media(
    response: Any,
    prompt: str,
    tags: Optional[list[str]] = None,
    transcript: Optional[str] = None,
    content_type: Optional[str] = None,
) -> AsyncIterator[Any]:
    """Save media from response to local file and return a response object."""
    if isinstance(response, dict):
        content_type = response.get("mimeType", content_type or "audio/mpeg")
        transcript = response.get("transcript")
        response = response.get("data")
    elif hasattr(response, "headers"):
        content_type = response.headers.get("content-type", content_type)
    elif not content_type:
        raise ValueError("Response must be a dict or have headers")

    if isinstance(response, str):
        if response.startswith("data:"):
            header, _, b64data = response.partition(",")
            if ";" in header:
                mime = header.split(";", 1)[0].replace("data:", "").strip()
                if mime and not content_type:
                    content_type = mime
            response = b64data

    content_type = media_type_of(content_type)
    extension = MEDIA_TYPE_MAP.get(content_type)
    if extension is None:
        raise ValueError(f"Unsupported media type: {content_type}")

    filename = get_filename(tags, prompt, f".{extension}", prompt)
    if hasattr(response, "headers"):
        filename = update_filename(response, filename)
    target_path = os.path.join(get_media_dir(), filename)
    ensure_media_dir()

    with open(target_path, "wb") as f:
        if isinstance(response, str):
            f.write(base64.b64decode(response))
        elif isinstance(response, bytes):
            f.write(response)
        else:
            if hasattr(response, "iter_content"):
                iter_response = response.iter_content()
            else:
                iter_response = response.content.iter_any()
            async for chunk in iter_response:
                f.write(chunk)

    media_url = f"/media/{filename}"

    # FIX: guard against responses that have no .method attribute
    source_url = None
    if hasattr(response, "url") and getattr(response, "method", None) == "GET":
        source_url = str(response.url)

    if content_type.startswith("audio/"):
        yield AudioResponse(media_url, transcript, source_url=source_url)
    elif content_type.startswith("video/"):
        yield VideoResponse(media_url, prompt, source_url=source_url)
    else:
        yield ImageResponse(media_url, prompt, source_url=source_url)


def get_filename(tags: Optional[list[str]], alt: Optional[str], extension: str, image: str) -> str:
    tags_str = f"{'+'.join([str(tag) for tag in tags if tag])}+" if tags else ""
    return "".join(
        (
            f"{int(time.time())}_",
            f"{secure_filename(tags_str + alt)}_" if alt else secure_filename(tags_str),
            hashlib.sha256(
                str(time.time()).encode() if image is None else image.encode()
            ).hexdigest()[:16],
            extension,
        )
    )


async def copy_media(
    images: list[str],
    cookies: Optional[Cookies] = None,
    headers: Optional[dict[str, Any]] = None,
    proxy: Optional[str] = None,
    alt: Optional[str] = None,
    tags: Optional[list[str]] = None,
    add_url: Union[bool, str] = True,
    target: Optional[str] = None,
    thumbnail: bool = False,
    ssl: Optional[bool] = None,
    timeout: Optional[int] = None,
    return_target: bool = False,
) -> list[Any]:
    """
    Download and store images/videos locally with Unicode-safe filenames.
    Returns list of relative media URLs ((url, path) pairs with return_target).
    """
    from aiohttp import ClientError, ClientSession, ClientTimeout

    from ..requests.aiohttp import get_connector

    ensure_media_dir()
    dest_dir = get_media_dir()
    if thumbnail:
        dest_dir = os.path.join(dest_dir, "thumbnails")
        os.makedirs(dest_dir, exist_ok=True)
    if headers is not None or cookies is not None:
        add_url = False  # Do not embed source URL if auth headers/cookies were used

    async with ClientSession(
        connector=get_connector(proxy=proxy),
        cookies=cookies,
        headers=headers,
        timeout=ClientTimeout(total=timeout) if timeout else None,
    ) as session:

        async def copy_image(image: str, target: Optional[str] = None) -> Any:
            """Process individual image/video and return its local URL."""
            if image is None or image.startswith("/"):
                return image

            real_dest_dir = os.path.realpath(dest_dir)

            def _safe_target(name: str) -> str:
                clean = secure_filename(os.path.basename(name))
                if not clean:
                    clean = hashlib.md5(name.encode()).hexdigest()
                cand = os.path.realpath(os.path.join(real_dest_dir, clean))
                if not cand.startswith(real_dest_dir + os.sep):
                    raise ValueError("Unsafe media target path")
                return cand

            target_path = _safe_target(target) if target else None
            media_extension = ""

            if target_path is None:
                media_extension = get_media_extension(image)
                path = urlparse(image).path
                if path.startswith("/media/"):
                    filename = secure_filename(os.path.basename(path[len("/media/") :]))
                else:
                    filename = get_filename(tags, alt, media_extension, image)
                target_path = _safe_target(filename)

            try:
                if image.startswith("data:"):
                    with open(target_path, "wb") as f:
                        f.write(extract_data_uri(image))

                elif (
                    not os.path.exists(target_path)
                    or os.lstat(target_path).st_size <= 0
                ):
                    # Resolves the host name, which can take a while.
                    if not await asyncio.to_thread(is_safe_url, image):
                        raise ValueError(f"Invalid or unsafe image url: {image}")
                    async with session.get(image, ssl=ssl) as response:
                        response.raise_for_status()
                        if target is None:
                            filename = update_filename(response, filename)
                            target_path = _safe_target(filename)
                        media_type = (
                            media_type_of(response.headers.get("content-type"))
                            or "application/octet-stream"
                        )
                        if media_type not in (
                            "application/octet-stream",
                            "binary/octet-stream",
                        ):
                            if media_type not in MEDIA_TYPE_MAP:
                                raise ValueError(
                                    f"Unsupported media type: {media_type}"
                                )
                            if target is None and not media_extension:
                                media_extension = f".{MEDIA_TYPE_MAP[media_type]}"
                                target_path = _safe_target(f"{os.path.basename(target_path)}{media_extension}")
                        with open(target_path, "wb") as f:
                            async for chunk in response.content.iter_any():
                                f.write(chunk)

                # Auto-detect extension from file magic if still unknown
                if target is None and not media_extension:
                    with open(target_path, "rb") as header_file:
                        file_header = header_file.read(12)
                    try:
                        detected_type = is_accepted_format(file_header)
                        media_extension = f".{detected_type.split('/')[-1]}".replace("jpeg", "jpg")
                        new_path = _safe_target(f"{os.path.basename(target_path)}{media_extension}")
                        os.rename(target_path, new_path)
                        target_path = new_path
                    except ValueError:
                        pass

                if thumbnail:
                    uri = "/thumbnail/" + os.path.basename(target_path)
                else:
                    # FIX: removed pointless `'' +` prefix
                    if add_url and not image.startswith("data:"):
                        url_suffix = (
                            add_url
                            if isinstance(add_url, str)
                            else "url=" + quote(image)
                        )
                        uri = f"/media/{os.path.basename(target_path)}?{url_suffix}"
                    else:
                        uri = f"/media/{os.path.basename(target_path)}"

                if return_target:
                    return uri, target_path
                return uri

            except (ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
                debug.error("Image copying failed:", e)
                if target_path and os.path.exists(target_path):
                    os.unlink(target_path)
                return image

        return list(await asyncio.gather(*[copy_image(image, target) for image in images]))
