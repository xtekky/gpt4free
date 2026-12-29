"""Moved to tools/improve_code.py; also available as ``g4f tool improve_code``."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).parents[2] / "tools" / "improve_code.py"), run_name="__main__")
