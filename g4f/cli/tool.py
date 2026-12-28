"""``g4f tool``: start one of the helper scripts of the project.

The general ones are installed with g4f (``tools/``). The ones that maintain
gpt4free itself are only in a source checkout (``etc/tool/``) and run there.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

TOOLS = {
    "commit": "Write the message for the staged changes with AI and commit them",
    "improve_code": "Let a model improve a Python file",
    "md2html": "Convert Markdown files to HTML (GitHub API)",
}
PROJECT_TOOLS = {
    "create_provider": "Write a new provider from a cURL command",
    "diff_docs": "Suggest README changes for a git diff",
    "generate_registry": "Regenerate providers.json and the model map",
    "openapi": "Write openapi.json",
    "readme_table": "Print the provider and model tables",
    "translate_readme": "Translate the README",
    "contributers": "Print the contributors as HTML",
}


def _script(name: str) -> Path:
    return ROOT / ("tools" if name in TOOLS else "etc/tool") / f"{name}.py"


def list_tools() -> str:
    lines = ["usage: g4f tool <name> [options]", ""]
    for title, tools in (("Tools:", TOOLS), ("For work on gpt4free itself:", PROJECT_TOOLS)):
        found = [f"  {name:<18} {text}" for name, text in tools.items() if _script(name).is_file()]
        if found:
            lines += [title, *found, ""]
    return "\n".join(lines).rstrip()


def run_tool(arguments: list[str]) -> int:
    if not arguments or arguments[0] in ("list", "-h", "--help"):
        print(list_tools())
        return 0
    name = arguments[0].replace("-", "_")
    if name not in TOOLS and name not in PROJECT_TOOLS:
        print(f"Unknown tool: {arguments[0]}\n\n{list_tools()}", file=sys.stderr)
        return 2
    script = _script(name)
    if not script.is_file():
        print(f"{name} needs a source checkout of gpt4free", file=sys.stderr)
        return 1
    if name in PROJECT_TOOLS:
        # They read and write files of the project.
        os.chdir(ROOT)
        sys.path.insert(0, str(ROOT))
    sys.argv = [f"g4f tool {name}", *arguments[1:]]
    runpy.run_path(str(script), run_name="__main__")
    return 0
