from __future__ import annotations

from pydantic import BaseModel, Field, model_validator
from typing import Any, Literal, Union, Optional

from ..typing import Messages


class RequestConfig(BaseModel):
    model: str = Field(default="")
    provider: Optional[str] = None
    media: Optional[list[tuple[str, str]]] = None
    modalities: Optional[list[Literal["text", "audio"]]] = None
    temperature: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: Union[list[str], str, None] = None
    api_key: Optional[Union[str, dict[str, str]]] = None
    web_search: Optional[Union[str, bool]] = None
    conversation: Optional[dict[str, Any]] = None
    timeout: Optional[int] = None
    stream_timeout: Optional[int] = None
    tool_calls: list[Any] = Field(
        default=[],
        examples=[
            [
                {
                    "function": {
                        "arguments": {
                            "query": "search query",
                            "max_results": 5,
                            "max_words": 2500,
                            "backend": "auto",
                            "add_text": True,
                            "timeout": 5,
                        },
                        "name": "search_tool",
                    },
                    "type": "function",
                }
            ]
        ],
    )
    reasoning_effort: Optional[
        Literal["none", "low", "medium", "high", "xhigh"]
    ] = None
    logit_bias: Optional[dict[str, Any]] = None
    audio: Optional[dict[str, Any]] = None
    response_format: Optional[dict[str, Any]] = None
    download_media: bool = False
    raw: bool = False
    extra_body: Optional[dict[str, Any]] = None
    prompt_cache_key: Optional[str] = None
    # When set (or when env G4F_TOOL_EMULATION=1), the server will attempt to
    # emulate OpenAI tool_calls for providers that don't support tools natively.
    tool_emulation: Optional[bool] = None
    # Total time budget in seconds for agent models (e.g. "agent-tools").
    # After this the agent stops passing responses and ends with a finish reason.
    agent_timeout: Optional[int] = None


class ChatCompletionsConfig(RequestConfig):
    messages: Messages = Field(
        examples=[[{"role": "system", "content": ""}, {"role": "user", "content": ""}]]
    )
    stream: bool = False
    image: Optional[str] = None
    image_name: Optional[str] = None
    images: Optional[list[tuple[str, str]]] = None
    tools: Optional[list[Any]] = None
    parallel_tool_calls: Optional[bool] = None
    tool_choice: Optional[Union[str, dict[str, Any]]] = None
    conversation_id: Optional[str] = None


class ResponsesConfig(RequestConfig):
    input: Union[Messages, str]
    stream: bool = False
    instructions: Optional[str] = None
    previous_response_id: Optional[str] = None


class MessagesConfig(BaseModel):
    """Anthropic Messages API request body."""

    model: str = Field(default="")
    messages: Messages = Field(examples=[[{"role": "user", "content": "Hello"}]])
    system: Optional[Union[str, list[Any]]] = None
    max_tokens: int = 4096
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[list[str]] = None
    metadata: Optional[dict[str, Any]] = None
    tools: Optional[list[Any]] = None
    tool_choice: Optional[Union[str, dict[str, Any]]] = None
    provider: Optional[str] = None
    api_key: Optional[Union[str, dict[str, str]]] = None
    conversation: Optional[dict[str, Any]] = None
    conversation_id: Optional[str] = None
    timeout: Optional[int] = None
    stream_timeout: Optional[int] = None
    image: Optional[str] = None
    image_name: Optional[str] = None
    images: Optional[list[tuple[str, str]]] = None
    media: Optional[list[tuple[str, str]]] = None
    web_search: Optional[Union[str, bool]] = None
    response_format: Optional[dict[str, Any]] = None
    reasoning_effort: Optional[
        Literal["none", "low", "medium", "high", "xhigh"]
    ] = None
    raw: bool = False
    extra_body: Optional[dict[str, Any]] = None
    tool_emulation: Optional[bool] = None


class ImageGenerationConfig(BaseModel):
    prompt: str
    model: Optional[str] = None
    provider: Optional[str] = None
    response_format: Optional[str] = None
    api_key: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    num_inference_steps: Optional[int] = None
    seed: Optional[int] = None
    guidance_scale: Optional[int] = None
    aspect_ratio: Optional[str] = None
    n: Optional[int] = None
    negative_prompt: Optional[str] = None
    resolution: Optional[str] = None
    audio: Optional[dict[str, Any]] = None
    download_media: bool = True

    @model_validator(mode="before")
    def parse_size(cls, values: Any) -> Any:
        if values.get("width") is not None and values.get("height") is not None:
            return values

        size = values.get("size")
        if size:
            try:
                width, height = map(int, size.split("x"))
                values["width"] = width
                values["height"] = height
            except (ValueError, AttributeError):
                pass  # If the format is incorrect, we simply ignore it.
        return values


class ProviderResponseModel(BaseModel):
    id: str
    object: str = "provider"
    created: int
    url: Optional[str]
    label: Optional[str]


class ProviderResponseDetailModel(ProviderResponseModel):
    models: list[str]
    image_models: list[str]
    vision_models: list[str]
    params: list[str]


class ModelResponseModel(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: Optional[str]
    tags: list[str] = Field(default_factory=list)


class UploadResponseModel(BaseModel):
    bucket_id: str
    url: str


class ErrorResponseModel(BaseModel):
    error: ErrorResponseMessageModel
    model: Optional[str] = None
    provider: Optional[str] = None


class ErrorResponseMessageModel(BaseModel):
    message: str
    type: Optional[str] = None
    param: Optional[str] = None
    code: Optional[str] = None


class FileResponseModel(BaseModel):
    filename: str


class TranscriptionResponseModel(BaseModel):
    text: str
    model: str
    provider: str


class AudioSpeechConfig(BaseModel):
    input: str
    model: Optional[str] = None
    provider: Optional[str] = None
    voice: Optional[str] = None
    instrcutions: str = "Speech this text in a natural way."
    response_format: Optional[str] = None
    language: Optional[str] = None
    download_media: bool = True


class HoerspielConfig(BaseModel):
    """Multi-voice Hörspiel: script text (or dict) -> segments + manifest."""

    script: Union[str, dict[str, Any]]
    provider: Optional[str] = None
    language: Optional[str] = None
    response_format: Optional[str] = None
    narrate_directions: bool = False
    dry_run: bool = False
