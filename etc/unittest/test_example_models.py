import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEAD = ("gpt-4o-mini", "gpt-4.1", "gpt-3.5-turbo", '"openai"')


class TestExampleModels(unittest.TestCase):
    def test_examples_use_auto_not_dead_models(self):
        bad = []
        for path in sorted((ROOT / "etc" / "examples").glob("*.py")):
            for i, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
                if "model=" in line and any(d in line for d in DEAD):
                    bad.append(f"{path.name}:{i}: {line.strip()}")
        self.assertEqual(bad, [])
