"""Local-models screen: downloaded models, sizes, download buttons.

Static checks (no Android SDK in CI unit tests): the catalog covers
llama.cpp, WebGPU and Chrome AI, and the UI wires download/delete.
"""

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
JAVA = (REPO / "projects" / "android" / "app" / "src" / "main" / "java"
        / "dev" / "g4f" / "android")


def read(*parts):
    return JAVA.joinpath(*parts).read_text(encoding="utf-8")


class AndroidModelsTests(unittest.TestCase):
    def test_catalog_covers_all_engines_with_sizes(self):
        catalog = read("LocalModels.java")
        for engine in ("LLAMACPP", "WEBGPU", "CHROME_AI"):
            self.assertIn(engine, catalog)
        for model in ("qwen3", "bonsai-1.7b", "Llama-3.2-1B",
                      "Llama-3.1-8B", "gemini-nano"):
            self.assertIn(model, catalog.lower() if model == "qwen3" else catalog)
        self.assertIn("formatBytes", catalog)
        self.assertIn("webViewStorageBytes", catalog)

    def test_llamacpp_download_delete_size(self):
        local_llm = read("LocalLlm.java")
        for name in ("downloadedBytes()", "downloadModelAsync()",
                     "deleteModel()", "MODEL_BYTES"):
            self.assertIn(name, local_llm)

    def test_models_tab_and_download_buttons(self):
        activity = read("container", "ContainerActivity.java")
        self.assertIn('addFixedButton("models", "Models"', activity)
        self.assertIn("G4FModels", activity)
        self.assertIn("LanguageModel.availability", activity)
        self.assertIn("LanguageModel.create", activity)
        view = read("container", "ModelsView.java")
        self.assertIn('"Download"', view)
        self.assertIn('"Delete"', view)
        self.assertIn("downloaded", view)


if __name__ == "__main__":
    unittest.main()
