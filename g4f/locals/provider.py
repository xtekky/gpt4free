from __future__ import annotations

import os

from gpt4all import GPT4All
from .models import get_models, resolve_model_name
from ..typing import Messages
from ..providers.helper import to_string
from typing import Any, Iterator, Optional

MODEL_LIST: Optional[dict[str, dict[str, Any]]] = None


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
            print(f'Model file "models/{model_file}" not found.')
            download = input(f"Do you want to download {model_file}? [y/n]: ")
            if download in ["y", "Y"]:
                GPT4All.download_model(model_file, model_dir)
            else:
                raise ValueError(f'Model "{model_file}" not found.')

        gpt4all = GPT4All(
            model_name=model_file,
            # n_threads=8,
            verbose=False,
            allow_download=False,
            model_path=model_dir,
        )

        system_message = "\n".join(
            to_string(message["content"]) for message in messages if message["role"] == "system"
        )
        if not system_message:
            system_message = "A chat between a curious user and an artificial intelligence assistant."

        prompt_template = "USER: {0}\nASSISTANT: "
        conversation = (
            "\n".join(
                f"{message['role'].upper()}: {message['content']}"
                for message in messages
                if message["role"] != "system"
            )
            + "\nASSISTANT: "
        )

        def should_not_stop(token_id: int, token: str) -> bool:
            return "USER" not in token

        with gpt4all.chat_session(system_message, prompt_template):
            if stream:
                for token in gpt4all.generate(
                    conversation, streaming=True, callback=should_not_stop
                ):
                    yield str(token)
            else:
                yield str(gpt4all.generate(conversation, callback=should_not_stop))
