from __future__ import annotations

import asyncio
from typing import Any, Optional, cast

try:
    from ddgs.exceptions import DDGSException
except ImportError:

    class DDGSException(Exception):  # type: ignore[no-redef]  # fallback when ddgs is missing
        pass


from ..providers.response import Sources
from ..Provider.search.DDGS import SearchResults
from ..errors import MissingRequirementsError
from ..Provider.search.CachedSearch import CachedSearch
from .. import debug
from ..providers.asyncio import run_async

DEFAULT_INSTRUCTIONS = """
Using the provided web search results, to write a comprehensive reply to the user request.
Make sure to add the sources of cites using [[Number]](Url) notation after the reference. Example: [[0]](http://google.com)
"""


async def do_search(
    prompt: str,
    query: Optional[str] = None,
    instructions: str = DEFAULT_INSTRUCTIONS,
    **kwargs: Any,
) -> tuple[str, Optional[Sources]]:
    # Nothing to search for: keep the prompt as it is, without sources.
    if not isinstance(prompt, str) or not prompt.strip():
        return prompt, None

    if instructions and instructions in prompt:
        return prompt, None

    if prompt.startswith("##") and query is None:
        return prompt, None

    if query is None:
        query = prompt.strip().splitlines()[0]

    search_results = cast(SearchResults, await anext(
        CachedSearch.create_async_generator("", [], prompt=query, **kwargs)
    ))

    if instructions:
        new_prompt = f"{search_results}\n\nInstruction: {instructions}\n\nUser request:\n{prompt}"
    else:
        new_prompt = f"{search_results}\n\n{prompt}"

    debug.log(f"Web search: '{query.strip()[:50]}...'")
    debug.log(
        f"with {len(search_results.results)} Results {search_results.used_words} Words"
    )

    return new_prompt.strip(), search_results.get_sources()


def get_search_message(
    prompt: str, raise_search_exceptions: bool = False, **kwargs: Any
) -> str:
    """
    Synchronously obtains the search message by wrapping the async search call.
    """
    try:
        result, _ = run_async(do_search(prompt, **kwargs))
        return result
    # Use the new DDGSError exception
    except (DDGSException, MissingRequirementsError) as e:
        if raise_search_exceptions:
            raise e
        debug.error("Couldn't do web search:", e)
        return prompt
