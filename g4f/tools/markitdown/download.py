"""Loads an address for the converters."""

from __future__ import annotations

from email.message import Message
from typing import Optional
from urllib.parse import unquote, urljoin, urlsplit

from .base import FileConversionException, StreamInfo

MAX_DOWNLOAD_SIZE = 200 * 1024 * 1024
MAX_REDIRECTS = 10
# Wikipedia refuses programs that pretend to be a browser.
PROGRAM = "markitdown-lite/1.0 (python-requests)"
BROWSER = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"
)


def download(url: str, accept: Optional[str] = None, user_agent: Optional[str] = None) -> tuple[bytes, StreamInfo]:
    """The content of an address and what the server says about it.

    A public address may not redirect to a local one.
    """
    import requests

    from ...image import is_safe_url

    if user_agent is None:
        host = urlsplit(url).hostname or ""
        user_agent = PROGRAM if host.endswith((".wikipedia.org", ".wikimedia.org")) else BROWSER
    public: Optional[bool] = None
    with requests.Session() as session:
        session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept": accept or "text/markdown, text/html;q=0.9, text/plain;q=0.8, */*;q=0.1",
                "Accept-Language": "en-US,en;q=0.9",
            }
        )
        for _ in range(MAX_REDIRECTS + 1):
            with session.get(url, stream=True, timeout=(15, 60), allow_redirects=False) as response:
                if response.is_redirect:
                    target = urljoin(url, response.headers["Location"])
                    if public is None:
                        public = is_safe_url(url)
                    if not target.startswith(("http://", "https://")) or public and not is_safe_url(target):
                        raise FileConversionException(f"Blocked redirect to {target}")
                    url = target
                    continue
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_content(65536):
                    data += chunk
                    if len(data) > MAX_DOWNLOAD_SIZE:
                        raise FileConversionException(f"{url} is too large")
                message = Message()
                message["Content-Type"] = response.headers.get("Content-Type", "")
                message["Content-Disposition"] = response.headers.get("Content-Disposition", "")
                typed = bool(response.headers.get("Content-Type"))
                return bytes(data), StreamInfo(
                    mimetype=message.get_content_type() if typed else None,
                    charset=message.get_content_charset(),
                    filename=message.get_filename() or unquote(urlsplit(url).path.rpartition("/")[2]) or None,
                    url=url,
                )
    raise FileConversionException("Too many redirects")
