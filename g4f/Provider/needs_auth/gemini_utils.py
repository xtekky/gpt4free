from __future__ import annotations

import json
import re

from ...errors import RateLimitError, ResponseError
from typing import Any, Iterator, Optional, Sequence, Union


BARD_ERROR_PATTERN = re.compile(r"BardErrorInfo\s*\[(\d+)\]")
LENGTH_MARKER_PATTERN = re.compile(r"(\d+)\n")
ACCOUNT_STATUS_AVAILABLE = 1000
ACCOUNT_STATUS_UNAUTHENTICATED = 1016
MODEL_HEADER_KEY = "x-goog-ext-525001261-jspb"
MODEL_HEADER_AUXILIARY = {
    "x-goog-ext-73010989-jspb": "[0]",
    "x-goog-ext-73010990-jspb": "[0]",
}
MODEL_FAMILIES = {
    "gemini-3.6-flash": "flash",
    "gemini-3.5-flash-lite": "flash",
    "gemini-3.1-pro": "pro",
    "gemini-3.7-flash": "flash",
    "gemini-3.8-flash": "flash",
    "gemini-3.8-pro": "pro",
}
ANONYMOUS_MODELS = {
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
}
KNOWN_MODEL_IDS = {
    "fbb127bbb056c959": "flash",
    "5bf011840784117a": "thinking",
    "9d8ca3786ebdfbea": "pro",
}
GEMINI_ERROR_MESSAGES = {
    1013: "Gemini encountered a temporary generation error",
    1037: "Gemini usage limit exceeded for the requested model",
    1040: "Gemini asks you to accept its updated Terms of Service",
    1050: "The requested Gemini model is inconsistent with the conversation",
    1052: "The requested Gemini model header is invalid or unavailable",
    1060: "Gemini temporarily blocked this IP address",
    1095: "Gemini refused this request for now",
    1096: "Gemini rejected the conversation for this session (error code 1096)",
    1097: (
        "Gemini rejected the request with error code 1097 "
        "(session desynchronized; retry, or export fresh cookies "
        "if it persists)"
    ),
    1100: "Gemini could not read the attachment",
}


def iter_wrb_payloads(value: Any) -> Iterator[str]:
    if isinstance(value, list):
        if len(value) >= 3 and value[0] == "wrb.fr" and isinstance(value[2], str):
            yield value[2]
            return
        for item in value:
            yield from iter_wrb_payloads(item)


def get_nested_value(
    value: Any, path: Sequence[Union[int, str]], default: Any = None
) -> Any:
    current = value
    for key in path:
        if isinstance(key, int):
            if not isinstance(current, list) or not -len(current) <= key < len(current):
                return default
        elif not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return default if current is None else current


def get_field(container: Any, index: int, default: Any = None) -> Any:
    """Read a Gemini rich-block field.

    Gemini sometimes stores field N at list index N and sometimes stores it in a
    sparse trailing object under the string key str(N + 1).
    """
    if not isinstance(container, list) or not container:
        return default
    value = container[index] if index < len(container) else None
    is_plain_object = isinstance(value, dict)
    if (
        value is None
        or is_plain_object
        or (isinstance(value, list) and not value)
    ):
        tail = container[-1]
        if isinstance(tail, dict):
            sparse = tail.get(str(index + 1), default)
            if sparse is not None:
                value = sparse
    return default if value is None else value


def extract_candidate_content(candidate: list[Any]) -> tuple[str, str]:
    """Return (text, thoughts) from a Gemini candidate."""
    text = get_nested_value(candidate, [1, 0], "")
    thoughts = get_nested_value(candidate, [37, 0, 0], "")
    if not isinstance(thoughts, str):
        thoughts = ""
    if not isinstance(text, str):
        text = ""
    if re.match(r"^https?://googleusercontent\.com/card_content/\d+", text):
        card = get_nested_value(candidate, [22, 0])
        if isinstance(card, str) and card:
            text = card
    text = re.sub(r"https?://googleusercontent\.com/(?:\w+/)+\d+\n*", "", text)
    return text, thoughts


def extract_candidate_state(candidate: list[Any]) -> tuple[int, bool]:
    state = get_nested_value(candidate, [8, 0], 0)
    if not isinstance(state, int):
        state = 0
    rich = get_nested_value(candidate, [12])
    busy = get_field(rich, 6) is not None
    return state, busy


def _is_http_link(value: Any) -> bool:
    return isinstance(value, str) and bool(re.match(r"^https?://\S+$", value)) and not value.startswith("http://googleusercontent.com/")


def _find_links(
    node: Any, out: Optional[list[str]] = None, depth: int = 0
) -> list[str]:
    if out is None:
        out = []
    if depth > 14 or len(out) >= 24:
        return out
    if isinstance(node, str):
        if _is_http_link(node) and node not in out:
            out.append(node)
    elif isinstance(node, list):
        for item in node:
            _find_links(item, out, depth + 1)
    elif isinstance(node, dict):
        for item in node.values():
            _find_links(item, out, depth + 1)
    return out


def _pick_pair(link_list: Any, whole: Any = None) -> Optional[dict[str, str]]:
    urls: list[str] = []
    if isinstance(link_list, list):
        for item in link_list:
            if _is_http_link(item):
                urls.append(item)
    if not urls and whole is not None:
        urls = _find_links(whole, [], 0)
    if not urls:
        return None
    if len(urls) >= 2:
        return {"thumb": urls[0], "url": urls[1]}
    return {"thumb": "", "url": urls[0]}


def extract_rich_media(candidate: list[Any]) -> dict[str, Any]:
    """Extract web images, generated images, video/gif and music from rich block [12]."""
    rich = get_nested_value(candidate, [12])
    result: dict[str, list[Any]] = {
        "generated_images": [], "web_images": [], "videos": [], "audio": []
    }
    if not isinstance(rich, list):
        return result

    # Generated images: field 7 -> [0] list, per item [0][3][3]
    made = get_nested_value(get_field(rich, 7, []), [0], [])
    if isinstance(made, list):
        for item in made:
            img = get_nested_value(item, [0, 3, 3])
            if isinstance(img, list):
                for part in img:
                    if isinstance(part, str) and part.startswith("http"):
                        result["generated_images"].append(part)
                        break
            elif isinstance(img, str) and img.startswith("http"):
                result["generated_images"].append(img)

    # Web images: field 1
    web = get_field(rich, 1)
    if isinstance(web, list):
        for item in web:
            url = get_nested_value(item, [0, 0, 0])
            if not _is_http_link(url):
                continue
            alt = get_nested_value(item, [0, 4])
            if not isinstance(alt, str) or not alt:
                alt = get_nested_value(item, [7, 0], "")
            source = get_nested_value(item, [1, 0, 0])
            result["web_images"].append({
                "url": url,
                "alt": alt[:120] if isinstance(alt, str) else "",
                "source": source if _is_http_link(source) else "",
            })

    # Video/GIF: field 59 -> [0][0][0][0][7] = [thumbnail, video]
    video = get_field(rich, 59)
    if video is not None:
        pair = _pick_pair(get_nested_value(video, [0, 0, 0, 0, 7]), video)
        if pair:
            result["videos"].append(pair)

    # Music: field 86 -> [0][1][7] = [cover, mp3], [1][1][7] = [cover, mp4]
    music = get_field(rich, 86)
    if music is not None:
        audio_pair = _pick_pair(get_nested_value(music, [0, 1, 7]))
        video_pair = _pick_pair(get_nested_value(music, [1, 1, 7]))
        if not audio_pair and not video_pair:
            audio_pair = _pick_pair(None, music)
        if audio_pair or video_pair:
            result["audio"].append({
                "url": (audio_pair or {}).get("url", ""),
                "thumb": (audio_pair or video_pair or {}).get("thumb", ""),
                "video_url": (video_pair or {}).get("url", ""),
            })

    return result


def _utf16_char_count(value: str, start: int, units: int) -> tuple[int, int]:
    count = found = 0
    while found < units and start + count < len(value):
        size = 2 if ord(value[start + count]) > 0xFFFF else 1
        if found + size > units:
            break
        found += size
        count += 1
    return count, found


def parse_google_frames(content: str) -> tuple[list[Any], str]:
    """Parse Google's length-prefixed frames, including UTF-16 lengths."""
    frames = []
    position = 0
    while position < len(content):
        while position < len(content) and content[position].isspace():
            position += 1
        if position >= len(content):
            break
        match = LENGTH_MARKER_PATTERN.match(content, position)
        if match is None:
            break
        length = int(match.group(1))
        start = match.start() + len(match.group(1))
        char_count, units_found = _utf16_char_count(content, start, length)
        if units_found < length:
            break
        end = start + char_count
        chunk = content[start:end].strip()
        position = end
        if not chunk:
            continue
        try:
            parsed = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(parsed, list):
            frames.extend(parsed)
        else:
            frames.append(parsed)
    return frames, content[position:]


def _iter_google_json(content: str) -> Iterator[Any]:
    content = content.lstrip()
    if content.startswith(")]}'"):
        content = content[4:].lstrip()
    frames, _ = parse_google_frames(content)
    if frames:
        yield from frames
        return
    try:
        parsed = json.loads(content)
    except ValueError:
        parsed = None
    if parsed is not None:
        if isinstance(parsed, list):
            yield from parsed
        else:
            yield parsed
        return
    for line in content.splitlines():
        line = line.strip()
        if not line or line.isdigit():
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, list):
            yield from parsed
        else:
            yield parsed


def _compute_model_capacity(
    tier_flags: list[Any], capability_flags: list[Any]
) -> tuple[int, int]:
    if 21 in tier_flags:
        return 1, 13
    if 22 in tier_flags:
        return 2, 13
    if 115 in capability_flags:
        return 4, 12
    if 16 in tier_flags or 106 in capability_flags:
        return 3, 12
    if 8 in tier_flags or (106 not in capability_flags and 19 in capability_flags):
        return 2, 12
    return 1, 12


def _model_family(model_id: str, display_name: str, description: str) -> str | None:
    if model_id in KNOWN_MODEL_IDS:
        return KNOWN_MODEL_IDS[model_id]
    label = f"{display_name} {description}".lower()
    if "thinking" in label:
        return "thinking"
    if "pro" in label:
        return "pro"
    if "flash" in label:
        return "flash"
    return None


def build_model_headers(
    model_id: str, capacity: int, capacity_field: int
) -> dict[str, str]:
    header = [1, None, None, None, model_id, None, None, 0, [4], None, None]
    if capacity_field == 13:
        header.extend([None, capacity])
    else:
        header.append(capacity)
    return {
        MODEL_HEADER_KEY: json.dumps(header, separators=(",", ":")),
        **MODEL_HEADER_AUXILIARY,
    }


def parse_account_models(content: str) -> tuple[int | None, dict[str, dict[str, Any]]]:
    status_code: int | None = None
    registry: dict[str, dict[str, Any]] = {}
    for frame in _iter_google_json(content):
        for payload in iter_wrb_payloads(frame):
            try:
                body = json.loads(payload)
            except (TypeError, ValueError):
                continue
            current_status = get_nested_value(body, [14])
            if isinstance(current_status, int):
                status_code = current_status
            models_list = get_nested_value(body, [15], [])
            if not isinstance(models_list, list):
                continue
            tier_flags = get_nested_value(body, [16], [])
            capability_flags = get_nested_value(body, [17], [])
            tier_flags = tier_flags if isinstance(tier_flags, list) else []
            capability_flags = (
                capability_flags if isinstance(capability_flags, list) else []
            )
            capacity, capacity_field = _compute_model_capacity(
                tier_flags, capability_flags
            )
            for model_data in models_list:
                if not isinstance(model_data, list):
                    continue
                label = get_nested_value(model_data, [-1], "")
                model_id = get_nested_value(model_data, [0], "")
                display_name = get_nested_value(model_data, [1], "")
                description = get_nested_value(model_data, [2], "")
                mode = get_nested_value(model_data, [17], "")
                if not isinstance(model_id, str) or not model_id:
                    continue
                family = _model_family(model_id, display_name, description)
                # The authenticated response commonly omits field 14. Gemini's
                # web client treats an absent status as the normal/available
                # state; explicit non-1000 values describe restricted states.
                available = status_code in (None, ACCOUNT_STATUS_AVAILABLE)
                if status_code == ACCOUNT_STATUS_UNAUTHENTICATED:
                    available = family == "flash"
                registry[model_id] = {
                    "id": model_id,
                    "label": label,
                    "mode": mode,
                    "family": family,
                    "display_name": display_name,
                    "description": description,
                    "capacity": capacity,
                    "capacity_field": capacity_field,
                    "available": available,
                    "headers": build_model_headers(model_id, capacity, capacity_field),
                }
    if registry and status_code is None:
        status_code = ACCOUNT_STATUS_AVAILABLE
    return status_code, registry


def extract_reasoning(response_part: list[Any]) -> str | None:
    candidates = get_nested_value(response_part, [4], [])
    if not isinstance(candidates, list):
        return None
    for candidate in candidates:
        reasoning = get_nested_value(candidate, [37, 0, 0])
        if isinstance(reasoning, str) and reasoning:
            return reasoning
    return None


def extract_gemini_error_code(value: Any) -> int | None:
    if isinstance(value, str):
        match = BARD_ERROR_PATTERN.search(value)
        return int(match.group(1)) if match else None
    if not isinstance(value, list):
        return None
    if value and value[0] == "wrb.fr":
        code = get_nested_value(value, [5, 2, 0, 1, 0])
        if isinstance(code, int):
            return code
    for item in value:
        code = extract_gemini_error_code(item)
        if code is not None:
            return code
    return None


def raise_gemini_error(code: int, model: str) -> None:
    message = GEMINI_ERROR_MESSAGES.get(
        code, f"Gemini rejected the request with error code {code}"
    )
    if code in (1037, 1060):
        raise RateLimitError(f"{message}: {model}")
    raise ResponseError(f"{message}: {model}")
