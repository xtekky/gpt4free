from __future__ import annotations

import base64
import json
import os
from typing import Any, Collection, Optional, List, Union, cast
from time import time

from ..image.copy_images import get_media_dir
from ..client.helper import filter_markdown
from ..providers.response import BaseConversation, HeadersResponse, Reasoning, ToolCalls, AudioResponse
from .helper import filter_none

try:
    from pydantic import BaseModel as _PydanticBaseModel, PrivateAttr, field_serializer
except ImportError:

    class _PydanticBaseModel:  # type: ignore[no-redef]  # fallback when pydantic is missing
        @classmethod
        def model_construct(cls, **data: Any) -> Any:
            new = cls()
            for key, value in data.items():
                setattr(new, key, value)
            return new

    class field_serializer:  # type: ignore[no-redef]  # fallback when pydantic is missing
        def __init__(self, field_name: str) -> None:
            self.field_name = field_name

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return args[0]

    def PrivateAttr(default: Any = None) -> Any:  # type: ignore[no-redef, unused-ignore]  # fallback when pydantic is missing
        return default


class BaseModel(_PydanticBaseModel):
    @classmethod
    def model_construct(cls, **data: Any) -> Any:  # type: ignore[override, unused-ignore]  # custom constructor signature
        if hasattr(super(), "model_construct"):
            return super().model_construct(**data)
        return cls.construct(**data)


def _save_base64(payload: str, path: str) -> None:
    # Validate before opening the destination so malformed data cannot
    # truncate an existing file. Allow line-wrapped base64.
    data = base64.b64decode("".join(payload.split()), validate=True)
    with open(path, "wb") as f:
        f.write(data)


class PromptTokenDetails(BaseModel):
    cached_tokens: int
    audio_tokens: int


class CompletionTokenDetails(BaseModel):
    reasoning_tokens: int
    image_tokens: int
    audio_tokens: int
    accepted_prediction_tokens: Optional[int] = None
    rejected_prediction_tokens: Optional[int] = None


class UsageModel(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: PromptTokenDetails
    completion_tokens_details: CompletionTokenDetails
    cache: Optional[str] = None
    estimated_cost: Optional[float] = None

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        prompt_tokens_details: Optional[dict[str, Any]] = None,
        completion_tokens_details: Optional[dict[str, Any]] = None,
        estimated_cost: Optional[float] = None,
        market_cost: Optional[float] = None,
        pollen_cost: Optional[float] = None,
        **kwargs: Any,
    ) -> UsageModel:
        return cast(UsageModel, super().model_construct(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=PromptTokenDetails.model_construct(
                **prompt_tokens_details
                if prompt_tokens_details
                else {"cached_tokens": 0}
            ),
            completion_tokens_details=CompletionTokenDetails.model_construct(
                **completion_tokens_details if completion_tokens_details else {}
            ),
            estimated_cost=estimated_cost or market_cost or pollen_cost,
            **kwargs,
        ))


class ToolFunctionModel(BaseModel):
    name: str
    arguments: str


class ToolCallModel(BaseModel):
    index: int = 0
    id: str
    type: str
    function: Optional[ToolFunctionModel] = None
    extra_content: Optional[dict[str, Any]] = None

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls, function: Optional[dict[str, Any]] = None, index: int = 0, **kwargs: Any
    ) -> ToolCallModel:
        # A provider can send the call header before its function delta.
        if function is None:
            return cast(ToolCallModel, super().model_construct(index=index, **kwargs))
        function = dict(function)
        # Ensure arguments is always a JSON-encoded string (OpenAI schema)
        if "arguments" in function:
            arguments = function["arguments"]
            if not isinstance(arguments, str):
                try:
                    function["arguments"] = json.dumps(
                        arguments if arguments is not None else {}, ensure_ascii=True
                    )
                except (TypeError, ValueError):
                    function["arguments"] = str(arguments)
        return cast(ToolCallModel, super().model_construct(
            index=index,
            **kwargs,
            function=ToolFunctionModel.model_construct(**function),
        ))


class ChatCompletionChunk(BaseModel):
    # Upstream response headers, attached by client.response; not a field,
    # so they stay out of model_dump()/serialization.
    _headers: Optional[HeadersResponse] = PrivateAttr(default=None)
    id: str
    object: str
    created: int
    model: Optional[str]
    provider: Optional[str]
    choices: List[ChatCompletionDeltaChoice]
    usage: UsageModel
    conversation: dict[str, Any]

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls,
        content: Any,  # text, Reasoning or ToolCalls
        finish_reason: Optional[str],
        completion_id: Optional[str] = None,
        created: Optional[int] = None,
        usage: Optional[UsageModel] = None,
        conversation: Optional[Union[dict[str, Any], BaseConversation]] = None,
    ) -> ChatCompletionChunk:
        return cast(ChatCompletionChunk, super().model_construct(
            id=f"chatcmpl-{completion_id}" if completion_id else None,
            object="chat.completion.chunk",
            created=created,
            model=None,
            provider=None,
            choices=[
                ChatCompletionDeltaChoice.model_construct(
                    ChatCompletionDelta.model_construct(content), finish_reason
                )
            ],
            **filter_none(usage=usage, conversation=conversation),
        ))

    @field_serializer("conversation")
    def serialize_conversation(self, conversation: Any) -> Any:
        if hasattr(conversation, "get_dict"):
            return conversation.get_dict()
        return conversation


class ResponseMessage(BaseModel):
    type: str = "message"
    role: str
    content: list[ResponseMessageContent]

    @classmethod
    def model_construct(cls, content: str) -> ResponseMessage:  # type: ignore[override, unused-ignore]  # custom constructor signature
        return cast(ResponseMessage, super().model_construct(
            role="assistant", content=[ResponseMessageContent.model_construct(content)]
        ))


class ResponseMessageContent(BaseModel):
    type: str
    text: str

    @classmethod
    def model_construct(cls, text: str) -> ResponseMessageContent:  # type: ignore[override, unused-ignore]  # custom constructor signature
        return cast(ResponseMessageContent, super().model_construct(type="output_text", text=text))

    @field_serializer("text")
    def serialize_text(self, text: str) -> str:
        return str(text)


class AudioResponseModel(BaseModel):
    data: str
    transcript: Optional[str] = None

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls, data: str, transcript: Optional[str] = None
    ) -> AudioResponseModel:
        return cast(AudioResponseModel, super().model_construct(data=data, transcript=transcript))


class ChatCompletionMessage(BaseModel):
    role: str
    content: str
    reasoning: Optional[str] = None
    tool_calls: Optional[list[ToolCallModel]] = None
    audio: Optional[AudioResponseModel] = None

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls, content: str, reasoning: Optional[list[Reasoning]] = None, tool_calls: Optional[list[Any]] = None
    ) -> ChatCompletionMessage:
        audio = None
        if isinstance(content, AudioResponse):
            uri = content.to_uri()
            if uri.startswith("data:"):
                audio = AudioResponseModel.model_construct(
                    data=uri.partition(",")[2], transcript=content.transcript
                )
        reasoning_value: Any = reasoning
        if reasoning is not None and isinstance(reasoning, list):
            reasoning_value = "".join([str(part) for part in reasoning])
        return cast(ChatCompletionMessage, super().model_construct(
            role="assistant",
            content=content,
            **filter_none(tool_calls=tool_calls, reasoning=reasoning_value, audio=audio),
        ))

    @field_serializer("content")
    def serialize_content(self, content: Optional[str]) -> Optional[str]:
        # null (e.g. a tool-call-only message), not the string "None".
        return None if content is None else str(content)

    def save(
        self,
        filepath: str,
        allowed_types: Optional[Collection[Optional[str]]] = None,
    ) -> None:
        if self.audio is not None:
            _save_base64(self.audio.data, filepath)
            return
        if hasattr(self.content, "data"):
            os.rename(self.content.data.replace("/media", get_media_dir()), filepath)
            return
        if self.content.startswith("data:"):
            _save_base64(self.content.split(",", 1)[-1], filepath)
            return
        content = filter_markdown(
            self.content, allowed_types, self.content if not allowed_types else None
        )
        if content is not None:
            with open(filepath, "w") as f:
                f.write(content)


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatCompletionMessage
    finish_reason: str

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls, message: ChatCompletionMessage, finish_reason: str
    ) -> ChatCompletionChoice:
        return cast(ChatCompletionChoice, super().model_construct(
            index=0, message=message, finish_reason=finish_reason
        ))


class ChatCompletion(BaseModel):
    # Upstream response headers, attached by client.response; not a field,
    # so they stay out of model_dump()/serialization.
    _headers: Optional[HeadersResponse] = PrivateAttr(default=None)
    id: str
    object: str
    created: int
    model: Optional[str]
    provider: Optional[str]
    choices: list[ChatCompletionChoice]
    usage: UsageModel
    conversation: dict[str, Any]

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls,
        content: str,
        finish_reason: str,
        completion_id: Optional[str] = None,
        created: Optional[int] = None,
        tool_calls: Optional[list[ToolCallModel]] = None,
        usage: Optional[UsageModel] = None,
        conversation: Optional[Union[dict[str, Any], BaseConversation]] = None,
        reasoning: Optional[list[Reasoning]] = None,
    ) -> ChatCompletion:
        return cast(ChatCompletion, super().model_construct(
            id=f"chatcmpl-{completion_id}" if completion_id else None,
            object="chat.completion",
            created=created,
            model=None,
            provider=None,
            choices=[
                ChatCompletionChoice.model_construct(
                    ChatCompletionMessage.model_construct(
                        content, reasoning, tool_calls
                    ),
                    finish_reason,
                )
            ],
            **filter_none(usage=usage, conversation=conversation),
        ))

    @field_serializer("conversation")
    def serialize_conversation(self, conversation: Any) -> Any:
        if hasattr(conversation, "get_dict"):
            return conversation.get_dict()
        return conversation


class ClientResponse(BaseModel):
    id: str
    object: str
    created_at: int
    model: str
    provider: Optional[str]
    output: list[ResponseMessage]
    usage: UsageModel
    conversation: dict[str, Any]

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls,
        content: str,
        response_id: Optional[str] = None,
        created_at: Optional[int] = None,
        usage: Optional[UsageModel] = None,
        conversation: Optional[dict[str, Any]] = None,
    ) -> ClientResponse:
        return cast(ClientResponse, super().model_construct(
            id=f"resp-{response_id}" if response_id else None,
            object="response",
            created_at=created_at,
            model=None,
            provider=None,
            output=[
                ResponseMessage.model_construct(content),
            ],
            **filter_none(usage=usage, conversation=conversation),
        ))

    @field_serializer("conversation")
    def serialize_conversation(self, conversation: Any) -> Any:
        if hasattr(conversation, "get_dict"):
            return conversation.get_dict()
        return conversation


class ChatCompletionDelta(BaseModel):
    role: str
    content: Optional[str]
    reasoning: Optional[str] = None
    tool_calls: Optional[list[ToolCallModel]] = None

    @classmethod
    def model_construct(cls, content: Any) -> ChatCompletionDelta:  # type: ignore[override, unused-ignore]  # custom constructor signature
        if isinstance(content, Reasoning):
            return cast(ChatCompletionDelta, super().model_construct(
                role="assistant", content=None, reasoning=str(content)
            ))
        elif isinstance(content, ToolCalls) and content.get_list():
            return cast(ChatCompletionDelta, super().model_construct(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCallModel.model_construct(**tool_call)
                    for tool_call in content.get_list()
                ],
            ))
        return cast(ChatCompletionDelta, super().model_construct(role="assistant", content=content))

    @field_serializer("content")
    def serialize_content(self, content: Optional[str]) -> Optional[str]:
        if content is None:
            return ""
        if isinstance(content, (Reasoning, ToolCalls)):
            return None
        return str(content)


class ChatCompletionDeltaChoice(BaseModel):
    index: int
    delta: ChatCompletionDelta
    finish_reason: Optional[str]

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls, delta: ChatCompletionDelta, finish_reason: Optional[str]
    ) -> ChatCompletionDeltaChoice:
        return cast(ChatCompletionDeltaChoice, super().model_construct(
            index=0, delta=delta, finish_reason=finish_reason
        ))


class Image(BaseModel):
    url: Optional[str]
    b64_json: Optional[str]
    revised_prompt: Optional[str]

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls, url: Optional[str] = None, b64_json: Optional[str] = None, revised_prompt: Optional[str] = None
    ) -> Image:
        return cast(Image, super().model_construct(
            **filter_none(url=url, b64_json=b64_json, revised_prompt=revised_prompt)
        ))

    def save(self, path: str) -> None:
        data = getattr(self, "b64_json", None)
        url = getattr(self, "url", None)
        if data is not None:
            _save_base64(data, path)
        elif url and url.startswith("data:"):
            _save_base64(url.split(",", 1)[-1], path)
        elif url and url.startswith("/media/"):
            os.rename(url.replace("/media", get_media_dir()), path)


class ImagesResponse(BaseModel):
    data: List[Image]
    model: str
    provider: str
    created: int

    @classmethod
    def model_construct(  # type: ignore[override, unused-ignore]  # custom constructor signature
        cls,
        data: List[Image],
        created: Optional[int] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> ImagesResponse:
        if created is None:
            created = int(time())
        return cast(ImagesResponse, super().model_construct(
            data=data, model=model, provider=provider, created=created
        ))
