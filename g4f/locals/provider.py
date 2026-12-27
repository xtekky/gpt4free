from __future__ import annotations

import os
import sys

from gpt4all import GPT4All
from .models import get_models, resolve_model_name
from ..typing import Messages
from ..providers.helper import to_string
from typing import Any, Iterator, Optional

MODEL_LIST: Optional[dict[str, dict[str, Any]]] = None

# The model of the last answer, by its path. Loading one reads gigabytes, so
# it is kept for the next request. A running answer takes it out, because a
# model can only write one answer at a time.
_idle_models: dict[str, GPT4All] = {}


def load_model(model_dir: str, model_file: str) -> GPT4All:
    model = _idle_models.pop(os.path.join(model_dir, model_file), None)
    if model is None:
        _idle_models.clear()  # Another model: free its memory first.
        model = GPT4All(
            model_name=model_file,
            # n_threads=8,
            verbose=False,
            allow_download=False,
            model_path=model_dir,
        )
    return model


def find_model_dir(model_file: str) -> str:
    local_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(os.path.dirname(local_dir))

    new_model_dir = os.path.join(project_dir, "models")
    new_model_file = os.path.join(new_model_dir, model_file)
    if os.path.isfile(new_model_file):
        return new_model_dir

    old_model_dir = os.path.join(local_dir, "models")
    old_model_file = os.path.join(old_model_dir, model_file)
    if os.path.isfile(old_model_file):
        return old_model_dir

    working_dir = "./"
    for root, dirs, files in os.walk(working_dir):
        if model_file in files:
            return root

    return new_model_dir


class LocalProvider:
    @staticmethod
    def create_completion(
        model: str, messages: Messages, stream: bool = False, **kwargs: Any
    ) -> Iterator[str]:
        global MODEL_LIST
        if MODEL_LIST is None:
            MODEL_LIST = get_models()
        # Tolerate legacy truncated names (e.g. "qwen2") from before the
        # get_model_name fix; see resolve_model_name.
        resolved = resolve_model_name(MODEL_LIST, model)
        if resolved is None:
            raise ValueError(f'Model "{model}" not found / not yet implemented')
        model = resolved

        model_info = MODEL_LIST[model]
        model_file = model_info["path"]
        model_dir = find_model_dir(model_file)
        if not os.path.isfile(os.path.join(model_dir, model_file)):
            if sys.stdin is None or not sys.stdin.isatty():
                # Nobody can answer the question below, and a server would
                # wait for it forever.
                raise ValueError(
                    f'Model "{model_file}" not found. Download it to "{model_dir}".'
                )
            print(f'Model file "models/{model_file}" not found.')
            download = input(f"Do you want to download {model_file}? [y/n]: ")
            if download in ["y", "Y"]:
                GPT4All.download_model(model_file, model_dir)
            else:
                raise ValueError(f'Model "{model_file}" not found.')

        system_message = "\n".join(
            to_string(message["content"]) for message in messages if message["role"] == "system"
        )

        # Use the model's own catalog prompt template (e.g. Llama 3
        # header tokens) instead of a generic USER/ASSISTANT wrapper:
        # instruct models prompted off-template ramble instead of
        # answering. Catalog templates use %1 (user) / %2 (assistant);
        # gpt4all's chat_session wants {0} / {1}.
        catalog_template = model_info.get("prompt")
        catalog_system = model_info.get("system") or ""
        if catalog_template:
            prompt_template = (
                catalog_template.replace("{", "{{").replace("}", "}}")
                .replace("%1", "{0}")
                .replace("%2", "{1}")
            )
            if "{0}" not in prompt_template:
                prompt_template += "{0}"
            if system_message and catalog_system:
                # Keep the model's system framing (headers/eot), swap
                # in the caller's instruction where the catalog has
                # its default assistant line, else append it.
                if "You are a helpful assistant." in catalog_system:
                    system_message = catalog_system.replace(
                        "You are a helpful assistant.", system_message
                    )
                else:
                    system_message = catalog_system.rstrip() + "\n" + system_message
            elif not system_message:
                system_message = catalog_system
            turns = [m for m in messages if m["role"] != "system"]
            if len(turns) == 1:
                conversation = to_string(turns[0]["content"])
            else:
                conversation = "\n".join(
                    f"{m['role'].upper()}: {to_string(m['content'])}" for m in turns
                )
        else:
            if not system_message:
                system_message = (
                    "A chat between a curious user and an artificial "
                    "intelligence assistant."
                )
            prompt_template = "USER: {0}\nASSISTANT: "
            conversation = (
                "\n".join(
                    f"{message['role'].upper()}: {to_string(message['content'])}"
                    for message in messages
                    if message["role"] != "system"
                )
                + "\nASSISTANT: "
            )

        def should_not_stop(token_id: int, token: str) -> bool:
            return "USER" not in token

        generate_kwargs: dict[str, Any] = {}
        if kwargs.get("temperature") is not None:
            generate_kwargs["temp"] = float(kwargs["temperature"])
        if kwargs.get("max_tokens"):
            generate_kwargs["max_tokens"] = int(kwargs["max_tokens"])

        gpt4all = load_model(model_dir, model_file)
        with gpt4all.chat_session(system_message, prompt_template):
            if stream:
                for token in gpt4all.generate(
                    conversation,
                    streaming=True,
                    callback=should_not_stop,
                    **generate_kwargs,
                ):
                    yield str(token)
            else:
                yield str(
                    gpt4all.generate(
                        conversation, callback=should_not_stop, **generate_kwargs
                    )
                )
        _idle_models.clear()
        _idle_models[os.path.join(model_dir, model_file)] = gpt4all
