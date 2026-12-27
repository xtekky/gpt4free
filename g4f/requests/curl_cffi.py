from __future__ import annotations
from typing import Any, AsyncGenerator, Coroutine, Generator, Literal, Optional, Union, cast

try:
    from curl_cffi.requests import AsyncSession as AsyncSession, Response

    has_curl_cffi = True
except ImportError:
    # Fallback for systems where curl_cffi is not available or causes illegal instruction errors
    class AsyncSession:  # type: ignore[no-redef]  # fallback when curl_cffi is missing
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("curl_cffi is not available on this platform")

    class Response:  # type: ignore[no-redef]  # fallback when curl_cffi is missing
        pass

    has_curl_cffi = False

if has_curl_cffi:
    try:
        from curl_cffi import CurlMime

        has_curl_mime = True
    except ImportError:
        has_curl_mime = False
    try:
        from curl_cffi import CurlWsFlag

        has_curl_ws = True
    except ImportError:
        has_curl_ws = False
else:
    has_curl_mime = False
    has_curl_ws = False
from functools import partialmethod
import inspect
import json
from ..cookies import BrowserConfig
from .tracking import start_request
from .pass_hop import add_pass_hop


def _request_body_text(value: Any) -> Optional[str]:
    """Return a textual body for simple request payloads, ignoring streams."""
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        try:
            return json.dumps(value, ensure_ascii=False)
        except Exception:
            return None
    return None


if has_curl_cffi:

    class StreamResponse:
        """
        A wrapper class for handling asynchronous streaming responses.

        Attributes:
            inner (Response): The original Response object.
        """

        def __init__(
            self,
            inner: Union[Response, Coroutine[Any, Any, Response]],
            tracker: Any = None,
        ) -> None:
            """Initialize the StreamResponse with the provided Response object."""
            self.inner: Any = inner
            self._tracker = tracker

        async def text(self) -> str:
            """Asynchronously get the response text."""
            return cast(str, await self.inner.atext())

        def raise_for_status(self) -> None:
            """Raise an HTTPError if one occurred."""
            self.inner.raise_for_status()

        async def json(self, **kwargs: Any) -> Any:
            """Asynchronously parse the JSON response content."""
            return json.loads(await self.inner.acontent(), **kwargs)

        def iter_lines(self) -> AsyncGenerator[bytes, None]:
            """Asynchronously iterate over the lines of the response."""
            return cast(AsyncGenerator[bytes, None], self.inner.aiter_lines())

        def iter_content(self) -> AsyncGenerator[bytes, None]:
            """Asynchronously iterate over the response content."""
            return cast(AsyncGenerator[bytes, None], self.inner.aiter_content())

        async def sse(self) -> AsyncGenerator[dict[str, Any], None]:
            """Asynchronously iterate over the Server-Sent Events of the response."""
            async for line in self.iter_lines():
                if line.startswith(b"data:"):  # The space after it is optional.
                    chunk = line[5:].strip()
                    if chunk == b"[DONE]":
                        break
                    try:
                        yield json.loads(chunk)
                    except json.JSONDecodeError:
                        continue

        async def __aenter__(self) -> StreamResponse:
            """Asynchronously enter the runtime context for the response object."""
            try:
                inner: Response = await self.inner
            except BaseException as error:
                if self._tracker is not None:
                    self._tracker.finish(error=error)
                raise
            self.inner = inner
            self.url = inner.url
            self.method = inner.request.method if inner.request is not None else ""
            self.request = inner.request
            self.status: int = inner.status_code
            self.reason: str = inner.reason
            self.ok: bool = inner.ok
            self.headers = inner.headers
            self.cookies = inner.cookies
            if self._tracker is not None:
                self._tracker.finish(
                    status=inner.status_code,
                    headers=inner.headers,
                    url=inner.url,
                )
            return self

        async def __aexit__(self, *args: Any) -> None:
            """Asynchronously exit the runtime context for the response object."""
            await self.inner.aclose()

    class StreamSession(AsyncSession[Response]):
        """
        An asynchronous session class for handling HTTP requests with streaming.

        Inherits from AsyncSession.
        """

        def __init__(
            self, impersonate: Optional[str] = None, ca_bundle: Optional[str] = None, **kwargs: Any
        ) -> None:
            if impersonate == "chrome":
                impersonate = BrowserConfig.impersonate
            # Custom CA bundle (explicit, or G4F_CA_BUNDLE / SSL_CERT_FILE /
            # REQUESTS_CA_BUNDLE) so it works on this backend too, not
            # only in the aiohttp session.
            from .aiohttp import resolve_ca_bundle

            self._ca_bundle = resolve_ca_bundle(ca_bundle)
            if self._ca_bundle and "verify" not in kwargs:
                kwargs["verify"] = self._ca_bundle
            super().__init__(impersonate=impersonate, **kwargs)

        def request(  # type: ignore[override, unused-ignore]  # sync wrapper: returns an async-context-manager response, unlike the parent coroutine
            self, method: str, url: str, ssl: Any = None, **kwargs: Any
        ) -> StreamResponse:
            if (
                has_curl_mime
                and kwargs.get("data")
                and isinstance(kwargs.get("data"), CurlMime)
            ):
                kwargs["multipart"] = kwargs.pop("data")
            """Create and return a StreamResponse object for the given HTTP request."""
            hop = add_pass_hop(url, {})
            if hop:
                # New dict: the caller's headers may be reused for other hosts.
                kwargs["headers"] = {**(kwargs.get("headers") or {}), **hop}
            body = kwargs.get("json")
            if body is None:
                body = kwargs.get("data")
            tracker = start_request(
                method,
                url,
                kwargs.get("headers"),
                _request_body_text(body),
            )
            if ssl is None:
                # Don't let verify=None clobber a session CA bundle.
                ssl = getattr(self, "_ca_bundle", None)
            try:
                inner = super().request(
                    cast(
                        Literal["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "TRACE", "PATCH", "QUERY"],
                        method,
                    ),
                    url,
                    stream=True,
                    verify=ssl,
                    **kwargs,
                )
            except BaseException as error:
                if tracker is not None:
                    tracker.finish(error=error)
                raise
            return StreamResponse(inner, tracker=tracker)

        def ws_connect(  # type: ignore[override, unused-ignore]  # returns the g4f WebSocket wrapper, not curl_cffi's context type
            self, url: str, *args: Any, **kwargs: Any
        ) -> WebSocket:
            return WebSocket(self, url, **kwargs)

        def _ws_connect(self, url: str, **kwargs: Any) -> Any:
            return super().ws_connect(url, **kwargs)

        # Defining HTTP methods as partial methods of the request method.
        head = partialmethod(request, "HEAD")
        get = partialmethod(request, "GET")
        post = partialmethod(request, "POST")
        put = partialmethod(request, "PUT")
        patch = partialmethod(request, "PATCH")
        delete = partialmethod(request, "DELETE")
        options = partialmethod(request, "OPTIONS")

else:
    # Fallback classes when curl_cffi is not available
    class StreamResponse:  # type: ignore[no-redef]  # fallback when curl_cffi is missing
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("curl_cffi is not available on this platform")

    class StreamSession:  # type: ignore[no-redef]  # fallback when curl_cffi is missing
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("curl_cffi is not available on this platform")


if has_curl_cffi and has_curl_mime:

    class FormData(CurlMime):
        def add_field(
            self,
            name: str,
            data: Any = None,
            content_type: Optional[str] = None,
            filename: Optional[str] = None,
        ) -> None:
            self.addpart(name, content_type=content_type, filename=filename, data=data)

else:

    class FormData:  # type: ignore[no-redef]  # fallback when curl_cffi is missing
        def __init__(self) -> None:
            raise RuntimeError("curl_cffi FormData is not available on this platform")


if has_curl_cffi and has_curl_ws:

    class WebSocket:
        """WebSocket wrapper compatible with curl_cffi >= 0.16 (and older).

        curl_cffi 0.16 replaced the old recv()/send() API with AsyncWebSocket
        (recv_str/send_str, keyword-only timeout, ``closed`` attribute). The
        wrapper is awaitable directly and also usable as async context manager.
        """

        def __init__(self, session: StreamSession, url: str, **kwargs: Any) -> None:
            self.session: StreamSession = session
            self.url: str = url
            if "autoping" in kwargs:
                del kwargs["autoping"]
            self.options: dict[str, Any] = kwargs
            self.inner: Any = None
            self._closed: bool = False

        def __await__(self) -> Generator[Any, None, WebSocket]:
            return self._connect().__await__()

        async def _connect(self) -> WebSocket:
            if self.inner is None:
                self.inner = await self.session._ws_connect(self.url, **self.options)
            return self

        async def __aenter__(self) -> WebSocket:
            return await self._connect()

        async def __aexit__(self, *args: Any) -> None:
            await self.close()

        @property
        def closed(self) -> bool:
            if self._closed:
                return True
            if self.inner is None:
                return False
            closed = getattr(self.inner, "closed", None)
            if callable(closed):
                return bool(closed())
            return bool(closed)

        async def close(self) -> None:
            self._closed = True
            if self.inner is not None:
                inner_close = getattr(self.inner, "close", None)
                if inner_close is not None:
                    result = inner_close()
                    if inspect.iscoroutine(result):
                        await result
                self.inner = None

        async def receive_str(self, **kwargs: Any) -> str:
            await self._connect()
            timeout = kwargs.get("timeout")
            if hasattr(self.inner, "recv_str"):
                # curl_cffi >= 0.16: recv_str(*, timeout=None) -> str
                if timeout:
                    return cast(str, await self.inner.recv_str(timeout=timeout))
                return cast(str, await self.inner.recv_str())
            method = (
                self.inner.arecv if hasattr(self.inner, "arecv") else self.inner.recv
            )
            data = await method()
            if isinstance(data, tuple):
                data = data[0]
            return data.decode(errors="ignore") if isinstance(data, bytes) else cast(str, data)

        async def recv(self, **kwargs: Any) -> Any:
            """Return (data, flags) like the legacy curl_cffi recv API."""
            await self._connect()
            timeout = kwargs.get("timeout")
            if hasattr(self.inner, "recv"):
                if timeout:
                    return await self.inner.recv(timeout=timeout)
                return await self.inner.recv()
            data = await self.receive_str(**kwargs)
            return data, 0

        async def send_str(self, data: str) -> None:
            await self._connect()
            if hasattr(self.inner, "send_str"):
                # curl_cffi >= 0.16
                await self.inner.send_str(data)
            else:
                method = (
                    self.inner.asend if hasattr(self.inner, "asend") else self.inner.send
                )
                await method(data.encode(), CurlWsFlag.TEXT)

        async def send(self, data: Any) -> None:
            await self._connect()
            if hasattr(self.inner, "send_str"):
                # curl_cffi >= 0.16
                if isinstance(data, str):
                    await self.inner.send_str(data)
                else:
                    await self.inner.send(data)
            else:
                method = (
                    self.inner.asend if hasattr(self.inner, "asend") else self.inner.send
                )
                await method(
                    data if isinstance(data, bytes) else data.encode(), CurlWsFlag.TEXT
                )

else:

    class WebSocket:  # type: ignore[no-redef]  # fallback when curl_cffi is missing
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("curl_cffi WebSocket is not available on this platform")
