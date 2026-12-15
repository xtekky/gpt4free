from __future__ import annotations

import re
import base64
import html
import json
from typing import Any, Dict, List, Optional, TypeVar, Union, TYPE_CHECKING
from abc import abstractmethod
from urllib.parse import quote, unquote


_JsonT = TypeVar("_JsonT", bound="JsonMixin")
_ObjectT = TypeVar("_ObjectT", bound="ObjectMixin")

def is_content(chunk: object) -> bool:
    if isinstance(chunk, Reasoning):
        if chunk.is_thinking is None and chunk.token is None:
            return False
        return True
    return isinstance(chunk, (str, MediaResponse, AudioResponse, ToolCalls))


def quote_url(url: str) -> str:
    """
    Quote parts of a URL while preserving the domain structure.

    Args:
        url: The URL to quote

    Returns:
        str: The properly quoted URL
    """
    # Only unquote if needed to avoid double-unquoting
    if "%" in url:
        url = unquote(url)

    url_parts = url.split("//", maxsplit=1)
    # If there is no "//" in the URL, then it is a relative URL
    if len(url_parts) == 1:
        return quote(url_parts[0], "/?&=#")

    protocol, rest = url_parts
    domain_parts = rest.split("/", maxsplit=1)
    # If there is no "/" after the domain, then it is a domain URL
    if len(domain_parts) == 1:
        return f"{protocol}//{domain_parts[0]}"

    domain, path = domain_parts
    return f"{protocol}//{domain}/{quote(path, '/?&=#')}"


def quote_title(title: str) -> str:
    """
    Normalize whitespace in a title.

    Args:
        title: The title to normalize

    Returns:
        str: The title with normalized whitespace
    """
    return " ".join(title.split()) if title else ""


def format_link(url: str, title: Optional[str] = None) -> str:
    """
    Format a URL and title as a markdown link.

    Args:
        url: The URL to link to
        title: The title to display. If None, extracts from URL

    Returns:
        str: The formatted markdown link
    """
    if title is None or not title.strip():
        try:
            title = unquote(
                url.split("//", maxsplit=1)[1].split("?")[0].replace("www.", "")
            )
        except IndexError:
            title = url
    return f"[{quote_title(title)}]({quote_url(url)})"


def format_image(image: str, alt: str, preview: Optional[str] = None) -> str:
    """
    Formats the given image as a markdown string.

    Args:
        image: The image to format.
        alt: The alt text for the image.
        preview: The preview URL format. Defaults to the original image.

    Returns:
        str: The formatted markdown string.
    """
    preview_url = preview.replace("{image}", image) if preview else image
    # if preview_url.startswith("/media/"):
    #    preview_url = "/thumbnail" + preview_url[6:]
    return f"[![{quote_title(alt)}]({quote_url(preview_url)})]({quote_url(image)})"


def _preview_at(preview: Optional[Union[str, List[str]]], index: int) -> Optional[str]:
    """A shared preview, an item-specific one, or no preview for this item."""
    if isinstance(preview, list):
        return preview[index] if index < len(preview) else None
    return preview


def format_images_markdown(
    images: Union[str, List[str]], alt: str, preview: Optional[Union[str, List[str]]] = None
) -> str:
    """
    Formats the given images as a markdown string.

    Args:
        images: The image or list of images to format.
        alt: The alt text for the images.
        preview: The preview URL format or list of preview URLs.
            If not provided, original images are used.

    Returns:
        str: The formatted markdown string.
    """
    if isinstance(images, list) and len(images) == 1:
        images = images[0]

    if isinstance(images, str):
        result = format_image(images, alt, _preview_at(preview, 0))
    else:
        result = "\n".join(
            format_image(
                image,
                f"#{idx+1} {alt}",
                _preview_at(preview, idx),
            )
            for idx, image in enumerate(images)
        )
    return result


class ResponseType:
    @abstractmethod
    def __str__(self) -> str:
        """Convert the response to a string representation."""
        raise NotImplementedError


class JsonMixin:
    def __init__(self, **kwargs: Any) -> None:
        """Initialize with keyword arguments as attributes."""
        for key, value in kwargs.items():
            setattr(self, key, value)

    def get_dict(self) -> Dict[str, Any]:
        """Return a dictionary of non-private attributes."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if not key.startswith("__")
        }

    @classmethod
    def from_dict(cls: type[_JsonT], data: Dict[str, Any]) -> _JsonT:
        """Create an instance from a dictionary."""
        return cls(**data)

    def reset(self) -> None:
        """Reset all attributes."""
        self.__dict__ = {}


class RawResponse(ResponseType, JsonMixin):
    def __str__(self) -> str:
        """Raw backend data carries no text."""
        return ""


class ObjectMixin:
    def __init__(self, **kwargs: Any) -> None:
        """Initialize with keyword arguments as attributes."""
        for key, value in kwargs.items():
            setattr(
                self,
                key,
                ObjectMixin.from_dict(value)
                if isinstance(value, dict)
                else [
                    ObjectMixin.from_dict(v) if isinstance(v, dict) else v
                    for v in value
                ]
                if isinstance(value, list)
                else value,
            )

    def get_dict(self) -> Dict[str, Any]:
        """Return a dictionary of non-private attributes."""
        return {
            key: value.get_dict()
            if isinstance(value, ObjectMixin)
            else [v.get_dict() if isinstance(v, ObjectMixin) else v for v in value]
            if isinstance(value, list)
            else value
            for key, value in self.__dict__.items()
            if not key.startswith("__")
        }

    def get(self, key: str, default: Any = None) -> Any:
        """Get an attribute value by key."""
        return getattr(self, key, default)

    @classmethod
    def from_dict(cls: type[_ObjectT], data: Dict[str, Any]) -> _ObjectT:
        """Create an instance from a dictionary."""
        return cls(**data)


class JsonResponse(ResponseType, ObjectMixin):
    def __str__(self) -> str:
        return str(self.get_dict())
    def model_dump_json(self, *args: Any, **kwargs: Any) -> str:
        """Return a JSON string representation of the object."""
        return json.dumps(self.get_dict())

class HiddenResponse(ResponseType):
    def __str__(self) -> str:
        """Hidden responses return an empty string."""
        return ""


class HeadersResponse(HiddenResponse, ObjectMixin):
    pass


class JsonRequest(HiddenResponse, ObjectMixin):
    pass


class FinishReason(JsonMixin, HiddenResponse):
    def __init__(self, reason: str) -> None:
        """Initialize with a reason."""
        self.reason = reason


class ToolCalls(HiddenResponse):
    def __init__(self, list: List[Any]) -> None:
        """Initialize with a list of tool calls."""
        self.list = list

    def get_list(self) -> List[Any]:
        """Return the list of tool calls."""
        return self.list


class Usage(JsonMixin, HiddenResponse):
    def __init__(
        self,
        promptTokens: Optional[int] = None,
        completionTokens: Optional[int] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        output_tokens_details: Optional[Dict[str, Any]] = None,
        promptTokenCount: Optional[int] = None,
        candidatesTokenCount: Optional[int] = None,
        totalTokenCount: Optional[int] = None,
        prompt: Optional[int] = None,
        completion: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        if promptTokens is not None:
            kwargs["prompt_tokens"] = promptTokens
        if completionTokens is not None:
            kwargs["completion_tokens"] = completionTokens
        if input_tokens is not None:
            kwargs["prompt_tokens"] = input_tokens
        if output_tokens is not None:
            kwargs["completion_tokens"] = output_tokens
        if promptTokenCount is not None:
            kwargs["prompt_tokens"] = promptTokenCount
        if candidatesTokenCount is not None:
            kwargs["completion_tokens"] = candidatesTokenCount
        if totalTokenCount is not None:
            kwargs["total_tokens"] = totalTokenCount
        if prompt is not None:
            kwargs["prompt_tokens"] = prompt
        if completion is not None:
            kwargs["completion_tokens"] = completion
        if output_tokens_details is not None:
            for key, value in output_tokens_details.items():
                kwargs[key] = value
        if (
            "total_tokens" not in kwargs
            and "prompt_tokens" in kwargs
            and "completion_tokens" in kwargs
        ):
            kwargs["total_tokens"] = (
                kwargs["prompt_tokens"] + kwargs["completion_tokens"]
            )
        return super().__init__(**kwargs)


class AuthResult(JsonMixin, HiddenResponse):
    # Providers store arbitrary fields on it (set from keyword arguments).
    if TYPE_CHECKING:
        def __getattr__(self, name: str) -> Any: ...
        def __setattr__(self, name: str, value: Any) -> None: ...


class TitleGeneration(HiddenResponse):
    def __init__(self, title: str) -> None:
        """Initialize with a title."""
        self.title = title


class DebugResponse(HiddenResponse):
    def __init__(self, log: str) -> None:
        """Initialize with a log message."""
        self.log = log


class PlainTextResponse(HiddenResponse):
    def __init__(self, text: str) -> None:
        self.text = text


class VariantResponse(HiddenResponse):
    def __init__(self, text: str) -> None:
        self.text = text


class ContinueResponse(HiddenResponse):
    def __init__(self, text: str) -> None:
        self.text = text


class Reasoning(ResponseType):
    def __init__(
        self,
        token: Optional[str] = None,
        label: Optional[str] = None,
        status: Optional[str] = None,
        is_thinking: Optional[str] = None,
    ) -> None:
        """Initialize with token, status, and thinking state."""
        self.token = token
        self.label = label
        self.status = status
        self.is_thinking = is_thinking

    def __str__(self) -> str:
        """Return string representation based on available attributes."""
        if self.is_thinking is not None:
            return self.is_thinking
        if self.token is not None:
            return self.token
        if self.status is not None:
            if self.label is not None:
                return f"{self.label}: {self.status}\n"
            return f"{self.status}\n"
        return ""

    def get_dict(self) -> Dict[str, Any]:
        """Return a dictionary representation of the reasoning."""
        if self.label is not None:
            return {"label": self.label, "status": self.status}
        if self.is_thinking is None:
            if self.status is None:
                return {"token": self.token}
            return {"token": self.token, "status": self.status}
        return {
            "token": self.token,
            "status": self.status,
            "is_thinking": self.is_thinking,
        }


class Sources(ResponseType):
    def __init__(self, sources: List[Dict[str, str]]) -> None:
        """Initialize with a list of source dictionaries."""
        self.list: List[Dict[str, str]] = []
        for source in sources:
            self.add_source(source)

    def add_source(self, source: Union[Dict[str, str], str]) -> None:
        """Add a source to the list, cleaning the URL if necessary."""
        source = source if isinstance(source, dict) else {"url": source}
        url = source.get("url", source.get("link", None))
        if url is not None:
            url = re.sub(r"[&?]utm_source=.+", "", url)
            source["url"] = url
            self.list.append(source)

    def __str__(self) -> str:
        """Return formatted sources as a string."""
        if not self.list:
            return ""
        return "\n\n\n\n" + (
            "\n>\n".join(
                [
                    f"> [{idx}] {format_link(link['url'], link.get('title', link.get('name', None)))}"
                    for idx, link in enumerate(self.list)
                ]
            )
        )


class SearchResults(ResponseType):
    def __init__(self, sources: List[Dict[str, str]]) -> None:
        """Initialize with a list of source dictionaries."""
        self.list = sources

    def __str__(self) -> str:
        """Return formatted sources as a string."""
        if not self.list:
            return ""
        return (
            "".join(
                [
                    f"> **{format_link(link['link'], link.get('title', link.get('name', None)))}**\n> {link.get('snippet', '')}\n"
                    for link in self.list
                ]
            )
        )


class SourceLink(ResponseType):
    def __init__(self, title: str, url: str) -> None:
        self.title = title
        self.url = url

    def __str__(self) -> str:
        title = f"[{self.title}]"
        return f" {format_link(self.url, title)}"


class YouTubeResponse(HiddenResponse):
    def __init__(self, ids: List[str], add_links: bool = False) -> None:
        """Initialize with a list of YouTube IDs."""
        self.ids = ids
        self.add_links = add_links

    def to_string(self) -> str:
        """Return YouTube embeds as a string."""
        if not self.ids:
            return ""
        template = '<iframe type="text/html" src="https://www.youtube.com/embed/{id}"></iframe>'
        if self.add_links:
            template += '\n\n<a href="https://www.youtube.com/watch?v={id}">Watch on YouTube</a>'
        return "\n\n" + ("\n".join([template.format(id=id) for id in self.ids]))


class AudioResponse(ResponseType):
    def __init__(self, data: str, transcript: Optional[str] = None, **kwargs: Any) -> None:
        """Initialize with audio data bytes."""
        self.data = data
        self.transcript = transcript
        self.options = kwargs

    def to_uri(self) -> str:
        if isinstance(self.data, str):
            if self.data.startswith("/media/"):
                return quote(self.data, "/?&=")
            return self.data
        """Return audio data as a base64-encoded data URI."""
        data_base64 = base64.b64encode(self.data).decode()
        return f"data:audio/mpeg;base64,{data_base64}"

    def __str__(self) -> str:
        """Return audio as html element."""
        if isinstance(self.data, str) and self.data.startswith("data:"):
            return f"<audio controls></audio>" + (
                f"\n\n{self.transcript}" if self.transcript else ""
            )
        return f'<audio controls src="{self.to_uri()}"></audio>' + (
            f"\n\n{self.transcript}" if self.transcript else ""
        )


class BaseConversation(ResponseType):
    def __str__(self) -> str:
        """Return an empty string by default."""
        return ""


class JsonConversation(BaseConversation, JsonMixin):
    # Providers store arbitrary fields on it (set from keyword arguments).
    if TYPE_CHECKING:
        def __getattr__(self, name: str) -> Any: ...
        def __setattr__(self, name: str, value: Any) -> None: ...


class SynthesizeData(HiddenResponse, JsonMixin):
    def __init__(self, provider: str, data: Dict[str, Any]) -> None:
        """Initialize with provider and data."""
        self.provider = provider
        self.data = data


class SuggestedFollowups(HiddenResponse):
    def __init__(self, suggestions: list[str]) -> None:
        self.suggestions = suggestions


class RequestLogin(HiddenResponse):
    def __init__(self, label: str, login_url: str) -> None:
        """Initialize with label and login URL."""
        self.label = label
        self.login_url = login_url

    def to_string(self) -> str:
        """Return formatted login link as a string."""
        return format_link(self.login_url, f"[Login to {self.label}]") + "\n\n"


class MediaResponse(ResponseType):
    def __init__(
        self, urls: Union[str, List[str]], alt: str, options: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> None:
        """Initialize with images, alt text, and options."""
        self.urls = kwargs.get("images", urls)
        self.alt = alt
        self.options = {} if options is None else options

    def get(self, key: str, default: Any = None) -> Any:
        """Get an option value by key."""
        return self.options.get(key, default)

    def get_list(self) -> List[str]:
        """Return images as a list."""
        return [self.urls] if isinstance(self.urls, str) else self.urls


class ImageResponse(MediaResponse):
    def __str__(self) -> str:
        return self.to_string()

    def to_string(self) -> str:
        """Return images as markdown."""
        if self.get("width") and self.get("height"):
            return "\n".join(
                [
                    f'<a href="{html.escape(url)}" data-src="{self.get("image", url)}" data-width="{self.get("width")}" data-height="{self.get("height")}" data-source="{html.escape(self.get("source_url", ""))}">'
                    + f'<img src="{self.get("thumbnail", url.replace("/media/", "/thumbnail/"))}" alt="{html.escape(" ".join(self.alt.split()))}" width="{html.escape(str(self.get("thumbnail_width", "")))}" height="{html.escape(str(self.get("thumbnail_height", "")))}"></a>'
                    for url in self.get_list()
                ]
            )
        return format_images_markdown(self.urls, self.alt, self.get("preview"))


class VideoResponse(MediaResponse):
    def __str__(self) -> str:
        """Return videos as html elements."""
        result = []
        for idx, video in enumerate(self.get_list()):
            image = _preview_at(self.get("preview"), idx)
            poster = f' poster="{quote_url(image)}"' if image else ""
            result.append(f'<video src="{quote_url(video)}"{poster}></video>')
        return "\n".join(result)


class ImagePreview(HiddenResponse, ImageResponse):
    pass


class PreviewResponse(HiddenResponse):
    def __init__(self, data: Any) -> None:
        """Initialize with data."""
        self.data = data

    def to_string(self) -> str:
        """Return data as a string."""
        return (
            "".join([str(item) for item in self.data])
            if isinstance(self.data, list)
            else str(self.data)
        )


class Parameters(ResponseType, JsonMixin):
    def __str__(self) -> str:
        """Return an empty string."""
        return ""


class ProviderInfo(HiddenResponse, JsonMixin):
    if TYPE_CHECKING:
        name: Optional[str]
        model: Optional[str]
