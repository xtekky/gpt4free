"""GitHub and Wikipedia addresses, read from the source instead of the HTML page.

Nothing is converted: files, patches, issues and articles are available as
text. :func:`site_to_markdown` returns None for every other address, and when
a source does not answer (GitHub allows 60 API requests an hour without an
account); the page itself is loaded then.

``GITHUB_TOKEN`` is not used on purpose: the API server converts addresses for
its users, who could read private repositories with it.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional
from urllib.parse import quote, unquote, urlencode, urlsplit

from .base import DocumentConverterResult, FileConversionException, markdown_table

API = "https://api.github.com/repos/"
# A pull request can change thousands of generated lines.
MAX_DIFF = 500_000
README_NAMES = ("README.md", "readme.md", "README.rst", "README")


def _get(url: str, accept: Optional[str] = None) -> str:
    from .download import PROGRAM, download

    return download(url, accept, PROGRAM)[0].decode("utf-8", "replace")


def _api(path: str) -> Any:
    return json.loads(_get(API + path, "application/vnd.github+json"))


def _optional(path: str, default: Any) -> Any:
    try:
        return _api(path)
    except (OSError, ValueError, FileConversionException):
        return default


def _join(*parts: Optional[str]) -> str:
    return "\n\n".join(part.strip() for part in parts if part and part.strip())


def _facts(**values: Any) -> str:
    return "\n".join(
        f"- **{name.replace('_', ' ')}:** {value}" for name, value in values.items() if value not in (None, "", [])
    )


def _login(item: dict[str, Any]) -> str:
    # The account may be deleted.
    return str((item.get("user") or item.get("author") or {}).get("login") or "ghost")


def _day(value: Optional[str]) -> str:
    return (value or "")[:10]


def _diff(text: str) -> str:
    if not text.strip():
        return ""
    if len(text) > MAX_DIFF:
        text = f"{text[:MAX_DIFF]}\n[... {len(text) - MAX_DIFF} more characters]"
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}diff\n{text.rstrip()}\n{fence}"


def github_raw_url(url: str) -> str:
    """The address of the file itself for a file page on GitHub."""
    found = re.match(r"https?://(?:www\.)?github\.com/([^/]+/[^/]+)/(?:blob|raw)/([^?#]+)", url)
    if found:
        return f"https://raw.githubusercontent.com/{found[1]}/{found[2]}"
    found = re.match(r"https?://gist\.github\.com/([^/]+/[0-9a-fA-F]+)/?(?:[?#]|$)", url)
    return f"https://gist.githubusercontent.com/{found[1]}/raw" if found else url


def _repository(repo: str) -> DocumentConverterResult:
    info = _optional(repo, {})
    text = ""
    for name in README_NAMES:
        try:
            text = _get(f"https://raw.githubusercontent.com/{repo}/HEAD/{name}")
            break
        except OSError:
            continue
    if not text and not info:
        raise FileConversionException(f"{repo} cannot be read")
    facts = _facts(
        Stars=info.get("stargazers_count"),
        Forks=info.get("forks_count"),
        Language=info.get("language"),
        License=(info.get("license") or {}).get("spdx_id"),
        Topics=", ".join(info.get("topics") or []),
        Homepage=info.get("homepage"),
        Default_branch=info.get("default_branch"),
        Last_push=_day(info.get("pushed_at")),
    )
    title = info.get("full_name") or repo
    return DocumentConverterResult(
        _join(f"# {title}", info.get("description"), facts, "---" if text else None, text), title
    )


def _folder(repo: str, ref: str, path: str) -> DocumentConverterResult:
    items = _api(f"{repo}/contents/{quote(path)}?{urlencode({'ref': ref})}")
    if not isinstance(items, list):
        raise FileConversionException("Not a folder")
    title = f"{repo}/{path}".rstrip("/")
    items.sort(key=lambda item: (item.get("type") != "dir", item["name"].lower()))
    lines = [
        f"- [{item['name']}{'/' if item.get('type') == 'dir' else ''}]({item.get('html_url')})"
        + (f" ({item['size']:,} bytes)" if item.get("size") else "")
        for item in items
    ]
    return DocumentConverterResult(_join(f"# {title}", f"Branch or tag: {ref}", "\n".join(lines)), title)


def _commit(repo: str, sha: str) -> DocumentConverterResult:
    address = f"https://github.com/{repo}/commit/{sha}"
    patch = _get(f"{address}.patch")
    head, _, rest = patch.partition("\n\n")
    if not head.startswith("From "):
        # A merge has no patch of its own.
        info = _api(f"{repo}/commits/{sha}")
        author = (info["commit"].get("author") or {})
        sha, name, date, message = info["sha"], author.get("name"), author.get("date"), info["commit"]["message"]
        diff = _get(f"{address}.diff")
    else:
        # Header lines may be folded.
        headers = dict(re.findall(r"^(From|Date|Subject): (.*)$", re.sub(r"\n[ \t]+", " ", head), re.M))
        sha = head.split(" ", 2)[1]
        name = re.sub(r"\s*<[^>]*>$", "", headers.get("From", ""))
        date = headers.get("Date")
        body, separator, diff = rest.partition("\ndiff --git ")
        diff = f"diff --git {diff}" if separator else ""
        message = _join(re.sub(r"^\[PATCH[^\]]*\] ", "", headers.get("Subject", "")), body.rpartition("\n---\n")[0] or None)
        if not separator:
            message = _join(message, body)
    subject, _, description = message.partition("\n")
    return DocumentConverterResult(
        _join(f"# {subject}", _facts(Commit=sha, Repository=repo, Author=name, Date=date), description, _diff(diff)),
        subject,
    )


def _comments(items: Any) -> str:
    parts = []
    for item in items if isinstance(items, list) else ():
        if (item.get("body") or "").strip():
            place = f" on `{item['path']}`" if item.get("path") else ""
            parts.append(
                f"### {_login(item)}{place}, {_day(item.get('created_at') or item.get('submitted_at'))}\n\n{item['body'].strip()}"
            )
    return "## Comments\n\n" + "\n\n".join(parts) if parts else ""


def _issue(repo: str, number: str) -> DocumentConverterResult:
    issue = _api(f"{repo}/issues/{number}")
    if issue.get("pull_request"):
        return _pull(repo, number)
    comments = _optional(f"{repo}/issues/{number}/comments?per_page=100", []) if issue.get("comments") else []
    title = f"{issue['title']} (#{number})"
    reason = f" ({issue['state_reason']})" if issue.get("state_reason") else ""
    facts = _facts(
        Issue=f"{repo}#{number}",
        State=f"{issue.get('state')}{reason}",
        Author=_login(issue),
        Created=_day(issue.get("created_at")),
        Labels=", ".join(label["name"] for label in issue.get("labels") or []),
        Comments=issue.get("comments"),
    )
    return DocumentConverterResult(_join(f"# {title}", facts, issue.get("body"), _comments(comments)), title)


def _pull(repo: str, number: str) -> DocumentConverterResult:
    diff = _get(f"https://github.com/{repo}/pull/{number}.diff")
    pull = _optional(f"{repo}/pulls/{number}", {})
    comments = []
    if pull.get("comments"):
        comments += _optional(f"{repo}/issues/{number}/comments?per_page=100", [])
    if pull.get("review_comments"):
        comments += _optional(f"{repo}/pulls/{number}/comments?per_page=100", [])
    title = f"{pull.get('title') or 'Pull request'} (#{number})"
    facts = _facts(
        Pull_request=f"{repo}#{number}",
        State="merged" if pull.get("merged") else "draft" if pull.get("draft") else pull.get("state"),
        Author=_login(pull) if pull else None,
        Created=_day(pull.get("created_at")),
        Branches=f"{pull['head']['label']} -> {pull['base']['label']}" if pull else None,
        Changes=f"{pull.get('changed_files')} files, +{pull.get('additions')} -{pull.get('deletions')}" if pull else None,
    )
    return DocumentConverterResult(
        _join(f"# {title}", facts, pull.get("body"), _comments(comments), "## Changes" if diff else None, _diff(diff)),
        title,
    )


def _release_text(release: dict[str, Any], level: str) -> str:
    assets = "\n".join(
        f"- [{asset['name']}]({asset['browser_download_url']}) ({asset['size']:,} bytes)"
        for asset in release.get("assets") or []
    )
    return _join(
        f"{level} {release.get('name') or release['tag_name']}",
        _facts(
            Tag=release["tag_name"],
            Published=_day(release.get("published_at")),
            Author=_login(release),
            Pre_release="yes" if release.get("prerelease") else None,
        ),
        release.get("body"),
        f"{level}# Files\n\n{assets}" if assets else None,
    )


def _releases(repo: str, tag: Optional[str]) -> DocumentConverterResult:
    if tag:
        release = _api(f"{repo}/releases/{'latest' if tag == 'latest' else f'tags/{quote(tag)}'}")
        return DocumentConverterResult(_release_text(release, "#"), release.get("name") or release["tag_name"])
    releases = _api(f"{repo}/releases?per_page=10")
    title = f"Releases of {repo}"
    return DocumentConverterResult(_join(f"# {title}", *(_release_text(item, "##") for item in releases)), title)


def _list(repo: str, kind: str) -> DocumentConverterResult:
    items = _api(f"{repo}/{kind}?per_page=50")
    title = f"Open {'pull requests' if kind == 'pulls' else 'issues'} of {repo}"
    rows = [["Number", "Title", "Author", "Updated"]] + [
        [f"[#{item['number']}]({item['html_url']})", item["title"], _login(item), _day(item.get("updated_at"))]
        for item in items
        # The API counts pull requests as issues.
        if kind == "pulls" or not item.get("pull_request")
    ]
    return DocumentConverterResult(_join(f"# {title}", markdown_table(rows)), title)


def _github(path: str, has_query: bool) -> Optional[DocumentConverterResult]:
    found = re.match(r"/([A-Za-z0-9-]+)/([\w.-]+)(?:/(.*))?$", path.rstrip("/"))
    # Pages of GitHub itself look like repositories.
    if not found or found[1] in (
        "about", "apps", "collections", "enterprise", "features", "login", "marketplace",
        "orgs", "resources", "search", "security", "settings", "solutions", "sponsors", "topics", "trending", "users",
    ):
        return None
    repo, rest = f"{found[1]}/{found[2].removesuffix('.git')}", found[3] or ""
    if not rest:
        return _repository(repo)
    if match := re.match(r"(?:commit|pull/\d+/(?:commits|changes))/([0-9a-fA-F]{7,64})(?:\.patch|\.diff)?$", rest):
        return _commit(repo, match[1])
    if match := re.match(r"pull/(\d+)(?:/(?:files|commits|checks|changes))?$", rest):
        return _pull(repo, match[1])
    if match := re.match(r"issues/(\d+)$", rest):
        return _issue(repo, match[1])
    if match := re.match(r"releases(?:/(latest)|/tag/(.+))?$", rest):
        return _releases(repo, match[1] or match[2])
    if match := re.match(r"compare/([^?#]+)$", rest):
        if "..." in match[1]:
            title = f"{repo}: {match[1]}"
            return DocumentConverterResult(
                _join(f"# {title}", _diff(_get(f"https://github.com/{repo}/compare/{quote(match[1], safe='/.:')}.diff"))), title
            )
    if match := re.match(r"tree/([^/]+)(?:/(.*))?$", rest):
        return _folder(repo, match[1], match[2] or "")
    # A search has a query; the page knows how to answer it.
    if rest in ("issues", "pulls") and not has_query:
        return _list(repo, rest)
    return None


def _wikipedia(host: str, title: str) -> Optional[DocumentConverterResult]:
    # Special pages, files and the like are not articles.
    if re.match(r"(?:Special|Spezial|File|Datei|Category|Kategorie):", title):
        return None
    query = urlencode(
        {
            "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
            "format": "json", "formatversion": 2, "titles": title,
        }
    )
    page = json.loads(_get(f"https://{host}/w/api.php?{query}", "application/json"))["query"]["pages"][0]
    text = page.get("extract")
    if not text:
        return None
    # "== History ==" is a heading of the second level.
    text = re.sub(r"^(={2,6}) *(.+?) *\1 *$", lambda match: f"\n{'#' * len(match[1])} {match[2]}\n", text, flags=re.M)
    # Headings whose content was only a table or a list of references.
    previous = ""
    while previous != text:
        previous = text
        text = re.sub(r"^(#{2,6}) .+\n+(?=(#{2,6}) )", lambda match: "" if len(match[2]) <= len(match[1]) else match[0], text, flags=re.M)
    text = re.sub(r"\n+#{2,6} [^\n]+\s*$", "", text)
    paragraphs = re.sub(r"(?<!\n)\n(?!\n)", "\n\n", re.sub(r"\n{3,}", "\n\n", text))
    source = f"Source: https://{host}/wiki/{quote(page['title'].replace(' ', '_'))}"
    return DocumentConverterResult(_join(f"# {page['title']}", paragraphs, source), page["title"])


def site_to_markdown(url: str) -> Optional[DocumentConverterResult]:
    """The text behind a GitHub or Wikipedia address, or None to load the page."""
    try:
        parts = urlsplit(url)
        host, path = (parts.hostname or "").lower(), unquote(parts.path)
        if host in ("github.com", "www.github.com"):
            return _github(path, bool(parts.query))
        found = re.fullmatch(r"([a-z-]+)\.(?:m\.)?wikipedia\.org", host)
        if found and path.startswith("/wiki/") and not parts.query:
            return _wikipedia(f"{found[1]}.wikipedia.org", path[6:].replace("_", " "))
    except (OSError, ValueError, KeyError, IndexError, TypeError, FileConversionException):
        # Not found, over the limit or another format: the page may still work.
        # The errors of requests are OSErrors.
        pass
    return None
