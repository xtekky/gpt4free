"""Moved to tools/md2html.py; also available as ``g4f tool md2html``."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).parents[2] / "tools" / "md2html.py"), run_name="__main__")
