"""Moved to tools/commit.py; also available as ``g4f tool commit``."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).parents[2] / "tools" / "commit.py"), run_name="__main__")
