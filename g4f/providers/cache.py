from __future__ import annotations

import os
import json
from typing import Optional, Any

from ..files import secure_filename
from ..config import get_cache_dir

class FileStorage:
    def __init__(self, storage_dir: Optional["str | None"] = None) -> None:
        if storage_dir is None:
            storage_dir = os.path.join(get_cache_dir(), ".models")
        self.storage_dir = storage_dir

    def get_file(self, key: str) -> str:
        return (
            os.path.join(
                self.storage_dir, *[secure_filename(part) for part in key.split("/")]
            )
            + ".json"
        )

    def set(self, key: str, value: Any) -> None:
        file = self.get_file(key)
        dirname = os.path.dirname(file)
        if not os.path.exists(dirname):
            os.makedirs(dirname)
        try:
            with open(file, "w", encoding="utf-8") as f:
                json.dump(value, f)
        except Exception as e:
            print(f"Error writing to {file}: {e}")

    def get(self, key: str) -> Any:
        try:
            with open(self.get_file(key), "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
            return None

    def delete(self, key: str) -> None:
        try:
            os.remove(self.get_file(key))
        except (FileNotFoundError, OSError) as e:
            pass

    def clear(self) -> None:
        for root, dirs, files in os.walk(self.storage_dir, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
