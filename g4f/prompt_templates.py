"""Optional prompt-template addon (``pip install "g4f[prompts]"``).

Opt-in and disabled by default: nothing in g4f imports this module at
startup and no template is ever applied to a request automatically. It
only runs when a user explicitly renders a template, e.g. via the
``g4f prompt`` CLI (see ``g4f/cli/prompt.py``) or by importing it::

    from g4f.prompt_templates import render_template

    prompt = render_template("summarize", {"text": long_text})

Templates use Jinja2 syntax (``{{ variable }}``, ``{% if %}``,
``{% for %}``) rendered in Jinja's sandboxed environment with strict
undefined variables, so a typo'd variable name is an error instead of
silently rendering as an empty string, and templates cannot reach
Python internals. Jinja2 is the only dependency and is imported lazily:
listing/showing templates works without it, rendering raises
:class:`PromptDependencyError` with the install hint.

Built-in templates can be overridden (and new ones added) with files in
``~/.g4f/prompts/`` named ``<name>.md``, ``<name>.txt`` or
``<name>.j2`` (``<name>.md.j2`` also works). A user file with the same
name as a built-in wins. No API key and no network are involved.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

__all__ = [
    "BUILTIN_TEMPLATES",
    "INSTALL_HINT",
    "PromptDependencyError",
    "PromptTemplate",
    "PromptTemplateError",
    "default_user_dir",
    "get_template",
    "is_available",
    "list_templates",
    "render_template",
    "render_text",
]

INSTALL_HINT = (
    "jinja2 is not installed. Install the optional prompts extra with "
    "'pip install \"g4f[prompts]\"' (or 'pip install jinja2'). "
    "No API key is needed."
)

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VARIABLE_RE = re.compile(r"\{\{-?\s*([A-Za-z_][A-Za-z0-9_]*)")
_SUFFIXES = (".md.j2", ".txt.j2", ".md", ".txt", ".j2")


class PromptTemplateError(RuntimeError):
    """Unknown template, bad name, or a rendering failure."""


class PromptDependencyError(PromptTemplateError):
    """jinja2 (the optional ``g4f[prompts]`` dependency) is missing."""


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    description: str
    text: str
    # "builtin" or the path of the user file it was loaded from.
    source: str = "builtin"

    @property
    def variables(self) -> Tuple[str, ...]:
        """Variable names referenced with ``{{ name }}``, sorted.

        A lightweight scan (no jinja2 needed); variables only used in
        ``{% if name %}`` blocks are not listed.
        """
        return tuple(sorted(set(_VARIABLE_RE.findall(self.text))))


_BUILTIN: Dict[str, Tuple[str, str]] = {
    "summarize": (
        "Summarize a text, optionally as bullet points",
        "Summarize the following text in {{ language | default('English') }}"
        "{% if style is defined %} as {{ style }}{% endif %}.\n"
        "Keep the key facts, names and numbers; drop repetition.\n\n"
        "{{ text }}\n",
    ),
    "translate": (
        "Translate a text into a target language",
        "Translate the following text into {{ language }}.\n"
        "Preserve formatting, code and proper names. "
        "Output only the translation.\n\n{{ text }}\n",
    ),
    "explain": (
        "Explain a topic at a chosen level",
        "Explain {{ topic }} for a {{ level | default('beginner') }} audience.\n"
        "Use one concrete example{% if analogy is defined %}"
        " and an analogy involving {{ analogy }}{% endif %}.\n",
    ),
    "rewrite": (
        "Rewrite a text in a chosen tone",
        "Rewrite the following text in a {{ tone | default('clear and concise') }}"
        " tone{% if language is defined %}, in {{ language }}{% endif %}.\n"
        "Keep the meaning and all facts unchanged.\n\n{{ text }}\n",
    ),
    "code-review": (
        "Review a code snippet for bugs and risks",
        "Review the following {{ language | default('') }} code.\n"
        "List concrete bugs, security risks and edge cases first, "
        "then smaller style points. Quote the lines you mean.\n\n"
        "```{{ language | default('') }}\n{{ code }}\n```\n",
    ),
    "brainstorm": (
        "Brainstorm ideas on a topic",
        "Brainstorm {{ count | default(10) }} ideas about {{ topic }}.\n"
        "Make them varied: include at least one cheap, one bold and "
        "one unconventional idea. One line per idea.\n",
    ),
}

BUILTIN_TEMPLATES: Dict[str, PromptTemplate] = {
    name: PromptTemplate(name=name, description=description, text=text)
    for name, (description, text) in _BUILTIN.items()
}


def is_available() -> bool:
    """True when jinja2 (the ``g4f[prompts]`` extra) is importable."""
    try:
        importlib.import_module("jinja2")
    except ImportError:
        return False
    return True


def default_user_dir() -> Path:
    return Path.home() / ".g4f" / "prompts"


def _check_name(name: str) -> str:
    if not _NAME_RE.match(name) or ".." in name:
        raise PromptTemplateError(
            f"Invalid template name {name!r}: use letters, digits, '.', "
            "'-' or '_' (no path separators)."
        )
    return name


def _user_templates(directory: Path) -> Dict[str, PromptTemplate]:
    found: Dict[str, PromptTemplate] = {}
    if not directory.is_dir():
        return found
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        for suffix in _SUFFIXES:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        else:
            continue
        if not _NAME_RE.match(name) or ".." in name:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        found[name] = PromptTemplate(
            name=name,
            description=f"User template ({path.name})",
            text=text,
            source=str(path),
        )
    return found


def list_templates(directory: Optional[Path] = None) -> List[PromptTemplate]:
    """All templates (built-ins plus user files), sorted by name.

    A user file overrides a built-in of the same name.
    """
    merged = dict(BUILTIN_TEMPLATES)
    merged.update(_user_templates(directory or default_user_dir()))
    return [merged[name] for name in sorted(merged)]


def get_template(name: str, directory: Optional[Path] = None) -> PromptTemplate:
    _check_name(name)
    for template in list_templates(directory):
        if template.name == name:
            return template
    known = ", ".join(t.name for t in list_templates(directory))
    raise PromptTemplateError(f"Unknown template {name!r}. Available: {known}")


def render_text(text: str, variables: Optional[Mapping[str, Any]] = None) -> str:
    """Render template ``text`` with ``variables`` (sandboxed, strict)."""
    try:
        jinja2 = importlib.import_module("jinja2")
        sandbox = importlib.import_module("jinja2.sandbox")
    except ImportError as error:
        raise PromptDependencyError(INSTALL_HINT) from error
    environment = sandbox.SandboxedEnvironment(
        undefined=jinja2.StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
    )
    try:
        template = environment.from_string(text)
        rendered: str = template.render(dict(variables or {}))
    except Exception as error:
        raise PromptTemplateError(f"Could not render template: {error}") from error
    return rendered


def render_template(
    name: str,
    variables: Optional[Mapping[str, Any]] = None,
    directory: Optional[Path] = None,
) -> str:
    """Render the named built-in or user template with ``variables``."""
    return render_text(get_template(name, directory).text, variables)
