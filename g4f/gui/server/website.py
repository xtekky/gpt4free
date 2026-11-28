from __future__ import annotations

import os
import inspect
import requests
import re
import time
import hashlib
import ipaddress
from datetime import datetime
from urllib.parse import quote_plus, urlsplit
from flask import jsonify, send_from_directory, redirect, request, Response, abort
from html import escape

from .locale import BASE_URL, COPY, LOCALES, PAGES, page_path, seo_document

from ...files import secure_filename
from ...cookies import get_cookies_dir
from ...errors import VersionNotFoundError
from ...config import STATIC_URL, DOWNLOAD_URL, DIST_DIR, GITHUB_URL
from ... import version
from .versioned import (
    VersionedError,
    load_versioned_file,
    normalize_version,
    request_candidates,
    rewrite_versioned_html,
)

_gui_session = requests.Session()
_CONTENT_PATTERN = re.compile(r"<!-- CONTENT_START -->.*?<!-- CONTENT_END -->", re.DOTALL)
_providers_cache: list[dict] | None = None
_providers_cache_time: float = 0.0
_providers_cards_cache: str | None = None
_PROVIDERS_TTL: float = 300.0
_template_cache: dict[str, str] = {}
_latest_version_cache: tuple[float, str] | None = None
_LATEST_VERSION_TTL: float = 300.0


# Injected into chat pages only when a host app enables the Android mobile MCP
# bridge. The chat UI is normally fetched from the CDN, so shipping a patched
# addon-init.js inside the APK would not reach the phone; this small bootstrap
# probes the native server and registers it through the loaded MCPClient.
_MOBILE_MCP_BOOTSTRAP = """
<script id="g4f-mobile-mcp-auto">
(function () {
  if (window.__g4fMobileMcpAuto) return;
  window.__g4fMobileMcpAuto = true;
  var origin = '__MOBILE_MCP_ORIGIN__';
  var endpoint = origin + '/mcp';
  var expected = ['turnOnFlashlight', 'turnOffFlashlight', 'createContact',
                  'sendEmail', 'showLocationOnMap', 'openWifiSettings',
                  'createCalendarEvent'];

  function isLoopback() {
    try {
      var host = new URL(location.href).hostname;
      return host === '127.0.0.1' || host === 'localhost' || host === '[::1]';
    } catch (error) {
      return false;
    }
  }

  function waitForMcpClient(timeoutMs) {
    if (window.mcpClient) return Promise.resolve();
    return new Promise(function (resolve) {
      var started = Date.now();
      var timer = setInterval(function () {
        if (window.mcpClient || Date.now() - started >= timeoutMs) {
          clearInterval(timer);
          resolve();
        }
      }, 50);
    });
  }

  function register() {
    var client = window.mcpClient;
    if (!client || !Array.isArray(client.servers)) return;
    if (client.servers.some(function (server) { return server.url === endpoint; })) return;
    try {
      client.addServer({
        name: 'Mobile Actions',
        url: origin,
        auto: true,
        mobile: true
      });
    } catch (error) {
      client.servers.push({
        id: String(Date.now()),
        name: 'Mobile Actions',
        url: endpoint,
        enabled: true,
        auto: true,
        mobile: true
      });
      client.saveServers();
    }
    try { window.renderMCPServers && window.renderMCPServers(); } catch (error) {}
    try {
      if (client.fetchAllTools) {
        client.fetchAllTools().then(function () {
          try {
            client.getAllTools().forEach(function (tool) {
              if (tool.serverUrl === endpoint && !client.selectedTools.includes(tool.toolId)) {
                client.selectedTools.push(tool.toolId);
              }
            });
            client.saveSelectedTools();
            window.renderMCPTools && window.renderMCPTools();
          } catch (error) {}
        });
      }
    } catch (error) {}
  }

  async function detect() {
    if (!isLoopback()) return;
    var controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    var timer = controller ? setTimeout(function () { controller.abort(); }, 2000) : null;
    try {
      var response = await fetch(origin + '/health', {
        signal: controller ? controller.signal : undefined,
        cache: 'no-store'
      });
      if (!response.ok) return;
      var info = await response.json();
      var tools = info && info.tools;
      if (!Array.isArray(tools)) return;
      if (!expected.every(function (name) { return tools.indexOf(name) !== -1; })) return;
      // Addons load on first interaction or after the page's 5s fallback
      // timer, so allow extra time for mcpClient to appear on window.
      await waitForMcpClient(20000);
      register();
    } catch (error) {
      // Mobile MCP is optional; the app works without it.
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  detect();
})();
</script>
"""


def mobile_mcp_origin() -> str:
    """Loopback origin of the native Android MCP server."""
    url = os.environ.get("G4F_MOBILE_MCP_URL", "http://127.0.0.1:1338/mcp")
    parts = urlsplit(url)
    if parts.scheme and parts.netloc:
        return f"{parts.scheme}://{parts.netloc}"
    return "http://127.0.0.1:1338"


def mobile_mcp_enabled() -> bool:
    return os.environ.get("G4F_MOBILE_MCP", "").strip().lower() in {"1", "true", "yes", "on"}


def inject_mobile_mcp_bootstrap(html: str) -> str:
    """Add the mobile server bootstrap to a chat HTML document once."""
    if "g4f-mobile-mcp-auto" in html:
        return html
    script = _MOBILE_MCP_BOOTSTRAP.replace("__MOBILE_MCP_ORIGIN__", mobile_mcp_origin())
    if "</body>" in html.lower():
        index = html.lower().rfind("</body>")
        return html[:index] + script + html[index:]
    return html + script


def with_mobile_mcp_bootstrap(result, filename: str):
    """Decorate only chat HTML responses when the host app enabled the bridge."""
    if not mobile_mcp_enabled():
        return result
    if filename != "chat/index" and not filename.endswith(".html"):
        return result
    if isinstance(result, Response):
        if result.status_code != 200 or not (result.mimetype or "").startswith("text/html"):
            return result
        result.direct_passthrough = False
        html = inject_mobile_mcp_bootstrap(result.get_data(as_text=True))
        response = Response(html, mimetype="text/html")
        if "Cache-Control" in result.headers:
            response.headers["Cache-Control"] = result.headers["Cache-Control"]
        response.set_etag(hashlib.sha256(html.encode("utf-8")).hexdigest()[:32])
        return response.make_conditional(request)
    if isinstance(result, str):
        return inject_mobile_mcp_bootstrap(result)
    return result


def redirect_home():
    return redirect("/chat/")


def _latest_version() -> str:
    """Return the version used for ``{{ v }}`` asset cache busting.

    ``version.utils.latest_version`` performs a PyPI/GitHub lookup on first use.
    Successful lookups are memoised, but failures are not, so an offline host
    would block every page request for the full request timeout. Cache the
    resolved value for a few minutes instead.
    """
    global _latest_version_cache
    now = time.time()
    if _latest_version_cache and now - _latest_version_cache[0] < _LATEST_VERSION_TTL:
        return _latest_version_cache[1]
    try:
        value = version.utils.latest_version
    except VersionNotFoundError:
        value = version.utils.current_version
    value = str(value)
    _latest_version_cache = (now, value)
    return value


def _html_response(html: str) -> Response:
    """Build a revalidatable HTML response for the local GUI snapshot.

    The page is a few dozen kilobytes, so repeat visits should get a cheap
    304 instead of downloading and re-parsing it. The ETag is derived from
    the rendered markup (which already includes the cache-busting version).
    """
    response = Response(html, mimetype="text/html")
    response.headers["Cache-Control"] = "public, max-age=0, must-revalidate"
    response.set_etag(hashlib.sha256(html.encode("utf-8")).hexdigest()[:32])
    return response.make_conditional(request)


def render(filename="home", download_url: str = GITHUB_URL):
    if download_url == GITHUB_URL:
        filename += "" if "." in filename else ".html"
    html = None
    is_temp = False
    if os.path.exists(DIST_DIR) and not request.args.get("debug"):
        base_dir = os.path.abspath(os.path.dirname(DIST_DIR))
        path = os.path.abspath(os.path.join(base_dir, filename))
        if not path.startswith(base_dir + os.sep) and path != base_dir:
            return redirect("/")
        if os.path.exists(path):
            if path.endswith(".html"):
                with open(path, "r", encoding="utf-8") as f:
                    html = f.read()
                return _html_response(html.replace("{{ v }}", _latest_version()))
            # Web app manifests must be re-fetched promptly, otherwise
            # installability checks keep using a stale cached manifest.
            # JS/CSS keep a short max-age (they are versioned with ?v=) so a
            # repeat visit does not revalidate every module; after an update
            # the query string changes and the new files are fetched.
            if path.endswith((".webmanifest", ".json")):
                max_age = 0
            elif path.endswith((".js", ".css")):
                max_age = 600
            else:
                max_age = 31536000
            return send_from_directory(
                os.path.dirname(path), os.path.basename(path), max_age=max_age
            )
    latest_version = _latest_version()
    today = datetime.today().strftime("%Y-%m-%d")
    cache_dir = os.path.join(get_cookies_dir(), ".gui_cache", today)
    qs_suffix = ""
    if not request.args.get("g4f_session") and request.query_string:
        qs_suffix = "_" + hashlib.md5(request.query_string).hexdigest()[:8]
    safe_filename = secure_filename(os.path.basename(filename))
    safe_prefix = secure_filename(f"{version.utils.current_version}-{latest_version}")
    cache_file_name = f"{safe_prefix}{qs_suffix}.{safe_filename}"
    real_cache_dir = os.path.realpath(cache_dir)
    cache_file = os.path.realpath(os.path.join(cache_dir, cache_file_name))
    if not cache_file.startswith(real_cache_dir + os.sep):
        raise ValueError("Invalid cache path")
    if os.path.isfile(cache_file + ".js"):
        cache_file += ".js"
    if not os.path.exists(cache_file):
        if os.access(cache_file, os.W_OK):
            is_temp = True
        else:
            os.makedirs(cache_dir, exist_ok=True)
        if html is None:
            try:
                response = _gui_session.get(f"{download_url}{filename}", timeout=10)
                response.raise_for_status()
            except requests.exceptions.SSLError:
                response = _gui_session.get(f"{download_url}{filename}", timeout=10, verify=False)  # codeql[py/insecure-protocol]
                response.raise_for_status()
            except requests.RequestException:
                try:
                    response = _gui_session.get(f"{DOWNLOAD_URL}{filename}", timeout=10)
                    response.raise_for_status()
                except requests.exceptions.SSLError:
                    response = _gui_session.get(f"{DOWNLOAD_URL}{filename}", timeout=10, verify=False)  # codeql[py/insecure-protocol]
                    response.raise_for_status()
                except requests.RequestException:
                    found = None
                    for root, _, files in os.walk(cache_dir):
                        for file in files:
                            if file.startswith(secure_filename(filename)):
                                found = os.path.abspath(root), file
                                break
                        if found:
                            break
                    if found:
                        return send_from_directory(found[0], found[1], max_age=31536000)
                    else:
                        raise
            if not cache_file.endswith(".js") and response.headers.get(
                "Content-Type", ""
            ).startswith("application/javascript"):
                cache_file += ".js"
            if filename.endswith(".html") or filename.endswith("/"):
                html = response.text
                dist_url = (
                    "/dist/" if os.path.exists(DIST_DIR) else f"{STATIC_URL}dist/"
                )
                html = html.replace('"../dist/', f'"{dist_url}')
                html = html.replace('"/dist/', f'"{dist_url}')
                html = html.replace('"dist/', f'"{dist_url}')
                html = html.replace("'../dist/", f"'{dist_url}")
                html = html.replace("'/dist/", f"'{dist_url}")
                html = html.replace("'dist/", f"'{dist_url}")
        if html is None:
            with open(cache_file, "wb") as f:
                f.write(response.content)
        else:
            html = html.replace("{{ v }}", latest_version)
            if is_temp:
                return html
            with open(cache_file, "w", encoding="utf-8") as f:
                f.write(html)
    return send_from_directory(
        os.path.abspath(cache_dir), os.path.basename(cache_file), max_age=31536000
    )


class Website:
    def __init__(self, app) -> None:
        self.app = app
        self.routes = {
            "/": {"function": self._index, "methods": ["GET", "POST"]},
            "/chat/": {"function": self._chat, "methods": ["GET", "POST"]},
            "/<filename>.html": {"function": self._index, "methods": ["GET", "POST"]},
            "/chat/<filename>": {"function": self._chat, "methods": ["GET", "POST"]},
            "/v<version>": {"function": self._versioned, "methods": ["GET"]},
            "/v<version>/": {"function": self._versioned, "methods": ["GET"]},
            "/v<version>/<path:filename>": {
                "function": self._versioned,
                "methods": ["GET"],
            },
            "/private/": {"function": self._private, "methods": ["GET", "POST"]},
            "/private/<path:filename>": {
                "function": self._private,
                "methods": ["GET", "POST"],
            },
            "/media/": {"function": redirect_home, "methods": ["GET", "POST"]},
            "/dist/<path:name>": {"function": self._dist, "methods": ["GET"]},
            "/playground/": {"function": self._playground, "methods": ["GET"]},
            "/playground/<path:filename>": {
                "function": self._playground,
                "methods": ["GET"],
            },
            "/apps/": {"function": self._apps, "methods": ["GET"]},
            "/apps/<path:filename>": {"function": self._apps, "methods": ["GET"]},
            "/agent": {"function": self._agent, "methods": ["GET"]},
            "/agent/": {"function": self._agent, "methods": ["GET"]},
            "/browser": {"function": self._browser, "methods": ["GET"]},
            "/browser/": {"function": self._browser, "methods": ["GET"]},
            "/logs": {"function": self._logs, "methods": ["GET"]},
            "/logs/": {"function": self._logs, "methods": ["GET"]},
            "/status": {"function": self._status, "methods": ["GET"]},
            "/status/": {"function": self._status, "methods": ["GET"]},
            "/stats": {"function": self._stats, "methods": ["GET"]},
            "/stats/": {"function": self._stats, "methods": ["GET"]},
            "/providers": {"function": self._providers, "methods": ["GET"]},
            "/providers/": {"function": self._providers, "methods": ["GET"]},
            "/providers.html": {"function": self._providers, "methods": ["GET"]},
            "/providers/<name>": {"function": self._provider_detail, "methods": ["GET"]},
            "/headers": {"function": self._headers, "methods": ["GET"]},
            "/country-ip": {"function": self._country_ip, "methods": ["GET"]},
            "/meta": {"function": self._meta, "methods": ["GET"]},
            "/sitemap.xml": {"function": self._sitemap, "methods": ["GET"]},
        }

    def _headers(self):
        # Avoid reflecting credentials or session cookies in a public endpoint.
        hidden = {"authorization", "proxy-authorization", "cookie", "x-api-key", "x-auth-token"}
        response = jsonify({key: "[redacted]" if key.lower() in hidden or any(
                                word in key.lower() for word in ("token", "secret", "key", "credential")) else value
                            for key, value in request.headers.items()})
        response.headers["Cache-Control"] = "no-store"
        return response

    def _country_ip(self):
        # remote_addr is set by the web server; never trust client-supplied X-Forwarded-For.
        ip = request.remote_addr
        try:
            ip = str(ipaddress.ip_address(ip))
        except (ValueError, TypeError):
            ip = None
        # This header is meaningful only when a trusted edge strips incoming
        # copies and supplies its own country code.
        country = request.headers.get("CF-IPCountry", "").upper()
        if not re.fullmatch(r"[A-Z]{2}", country):
            country = None
        response = jsonify({"ip": ip, "country": country})
        response.headers["Cache-Control"] = "no-store"
        return response

    def _meta(self, locale="en"):
        locale = request.environ.get("g4f.locale", locale)
        if locale not in LOCALES:
            locale = "en"
        response = jsonify({
            "locale": locale,
            "routes": {
                page: {
                    "url": BASE_URL + page_path(page, locale),
                    "title": COPY[locale][page][0],
                    "description": COPY[locale][page][1],
                    "alternates": {lang: BASE_URL + page_path(page, lang) for lang in LOCALES},
                }
                for page in PAGES
            },
        })
        response.headers["Content-Language"] = locale
        return response

    def _sitemap(self):
        entries = []
        for page in PAGES:
            for locale in LOCALES:
                url = BASE_URL + page_path(page, locale)
                alternates = "".join(
                    f'<xhtml:link rel="alternate" hreflang="{lang}" href="{escape(BASE_URL + page_path(page, lang), quote=True)}"/>'
                    for lang in LOCALES
                )
                entries.append(f"<url><loc>{escape(url)}</loc>{alternates}</url>")
        xml = ('<?xml version="1.0" encoding="UTF-8"?>'
               '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
               'xmlns:xhtml="http://www.w3.org/1999/xhtml">'
               + "".join(entries) + "</urlset>")
        return Response(xml, mimetype="application/xml")

    def _index(self, filename="home"):
        try:
            result = render(filename)
        except requests.RequestException:
            abort(404)
        if request.method != "GET" or filename not in PAGES:
            return result
        # render() returns a prepared Response when the page is served from
        # the local dist directory or from the download cache, and a plain
        # HTML string when it was just fetched. seo_document() only accepts
        # markup, so decorating a Response raised a TypeError (HTTP 500) on
        # every cached request (e.g. the Android app polling "/").
        if isinstance(result, Response):
            if result.status_code != 200:
                return result
            if not (result.mimetype or "").startswith("text/html"):
                return result
            # send_from_directory() responses are in direct passthrough
            # mode; materialise the body so it can be decorated.
            result.direct_passthrough = False
            decorated = seo_document(result.get_data(as_text=True), filename, "en")
            response = Response(decorated, mimetype="text/html")
            if "Cache-Control" in result.headers:
                response.headers["Cache-Control"] = result.headers["Cache-Control"]
            response.set_etag(hashlib.sha256(decorated.encode("utf-8")).hexdigest()[:32])
            return response.make_conditional(request)
        return seo_document(result, filename, "en")

    def _agent(self):
        return render("agent")

    def _stats(self):
        return render("stats")

    def _status(self):
        return render("status")

    def _browser(self):
        return render("browser")

    def _logs(self):
        return render("logs")

    def _get_providers(self):
        """Load all providers and return a list of dicts with their attributes (cached with 300s TTL)."""
        global _providers_cache, _providers_cache_time
        now = time.time()
        if _providers_cache is not None and (now - _providers_cache_time) < _PROVIDERS_TTL:
            return _providers_cache

        from g4f.Provider import ProviderLoader

        providers = []
        for name in ProviderLoader.names:
            try:
                provider = ProviderLoader.from_name(name)
                url = getattr(provider, "url", None)
                screenshot_url = getattr(provider, "screenshot_url", None)
                login_url = getattr(provider, "login_url", None)
                # Skip model list fetching here — it's slow for 108+ providers.
                # Models are loaded lazily in _provider_detail() for a single provider.
                models = getattr(provider, "models", None)
                if callable(models):
                    models = None
                needs_auth = getattr(provider, "needs_auth", False)
                working = getattr(provider, "working", False)
                supports_stream = getattr(provider, "supports_stream", False)
                supports_message_history = getattr(provider, "supports_message_history", False)
                supports_system_message = getattr(provider, "supports_system_message", False)
                params = provider.get_params()
                providers.append({
                    "name": name,
                    "url": url,
                    "screenshot_url": screenshot_url,
                    "login_url": login_url,
                    "models": models if isinstance(models, list) else list(models) if models else [],
                    "needs_auth": needs_auth,
                    "working": working,
                    "supports_stream": supports_stream,
                    "supports_message_history": supports_message_history,
                    "supports_system_message": supports_system_message,
                    "params": params,
                })
            except Exception:
                raise
        _providers_cache = providers
        _providers_cache_time = now
        return providers

    def _providers(self):
        global _providers_cards_cache
        providers = self._get_providers()

        template_path = os.path.join(os.path.dirname(__file__), "providers.html")
        if not os.path.exists(template_path):
            return "Providers template not found"

        if template_path not in _template_cache:
            with open(template_path, "r", encoding="utf-8") as f:
                _template_cache[template_path] = f.read()
        html = _template_cache[template_path]

        if _providers_cards_cache is None or (time.time() - _providers_cache_time) >= _PROVIDERS_TTL:
            # Build HTML cards
            cards_html = """
            <div class="page-header">
                <h1>Available Providers</h1>
                <p>Browse the list of AI providers supported by G4F</p>
            </div>

            <div class="providers-list">
            """
            for p in providers:
                if not p["working"]:
                    continue  # Skip non-working providers
                models_html = ""
                if p["models"]:
                    models_list = ", ".join(p["models"][:5]) if isinstance(p["models"], list) else ""
                    if len(p["models"]) > 5:
                        models_list += f" (+{len(p['models']) - 5} more)"
                    models_html = f"<div class='provider-details'><strong>Models:</strong> <span class='notranslate'>{models_list}</span></div>"
                else:
                    models_html = "<div class='provider-details'><em>No specific models</em></div>"

                url_html = f"<div class='provider-url notranslate'>{p['url']}</div>" if p["url"] else ""
                auth_html = "<div class='provider-details'><strong>Auth:</strong> Required</div>" if p["needs_auth"] else ""
                working_html = "<div class='provider-details'><strong>Status:</strong> Working</div>" if p["working"] else ""

                cards_html += f"""
                <div class="provider-card" onclick="window.location.href='/providers/{p['name']}'">
                    <div class="provider-name notranslate">{p['name']}</div>
                    {url_html}
                    {models_html}
                    {auth_html}
                    {working_html}
                    <div class="provider-actions">
                        <a href="/providers/{p['name']}" class="btn btn-primary">Details</a>
                        <a href="{p['url']}" target="_blank" class="btn btn-secondary">Website</a>
                    </div>
                </div>
                """
            cards_html += "\n        </div>"
            _providers_cards_cache = cards_html
        else:
            cards_html = _providers_cards_cache

        result = _CONTENT_PATTERN.sub(f"<!-- CONTENT_START -->{cards_html}<!-- CONTENT_END -->", html)
        return seo_document(result, "providers", "en")

    def _provider_detail(self, name: str = ""):
        from html import escape

        providers = self._get_providers()
        names = [p["name"] for p in providers]

        # Find the current provider (case-insensitive)
        idx = None
        for i, n in enumerate(names):
            if n.lower() == name.lower():
                idx = i
                break

        if idx is None:
            return self._providers()

        p = providers[idx]
        working_providers = [p for p in providers if p["working"]]
        prev_p = working_providers[idx - 1] if idx > 0 and idx < len(working_providers) - 1 else working_providers[-1]
        next_p = working_providers[idx + 1] if idx < len(working_providers) - 1 else working_providers[0]

        # Lazily load models for this single provider only
        from g4f.Provider import ProviderLoader
        models = []
        try:
            provider = ProviderLoader.from_name(p["name"])
            raw_models = getattr(provider, "models", None)
            if callable(raw_models):
                try:
                    raw_models = raw_models()
                except Exception:
                    raw_models = []
            if raw_models:
                models = raw_models if isinstance(raw_models, list) else list(raw_models)
            else:
                # Fall back to get_models() if available
                get_models = getattr(provider, "get_models", None)
                if callable(get_models):
                    try:
                        raw_models = get_models()
                        if inspect.isawaitable(raw_models):
                            import asyncio as _aio
                            try:
                                raw_models = _aio.get_event_loop().run_until_complete(raw_models)
                            except RuntimeError:
                                raw_models = _aio.new_event_loop().run_until_complete(raw_models)
                        models = list(raw_models) if raw_models else []
                    except Exception:
                        models = []
        except Exception:
            pass

        if models:
            models_html = "<ul class='model-list notranslate'>" + "".join(
                f"<li>{escape(str(m))}</li>" for m in models
            ) + "</ul>"
        else:
            models_html = "<p><em>No specific models listed</em></p>"

        # Build params list HTML
        if p["params"]:
            params_html = "<pre class='notranslate'>" + escape(str(p["params"])) + "</pre>"
        else:
            params_html = "<p><em>None</em></p>"

        def _yes_no(value: bool, yes_icon: str = "✅", no_icon: str = "❌") -> str:
            """Render a boolean cell. The icon stays untranslated, the word
            ("Yes"/"No") is a separate text node so it can be translated."""
            if value:
                return f"<span class='notranslate'>{yes_icon}</span> Yes"
            return f"<span class='notranslate'>{no_icon}</span> No"

        # Build attributes table
        if p["url"]:
            url_cell = (
                f'<a href="{escape(p["url"])}" target="_blank" class="notranslate">'
                f"{escape(p['url'])}</a>"
            )
        else:
            url_cell = "<span>N/A</span>"
        attrs_html = f"""
        <table class="attr-table">
            <tr><th>URL</th><td>{url_cell}</td></tr>
            <tr><th>Working</th><td>{_yes_no(p['working'])}</td></tr>
            <tr><th>Needs Auth</th><td>{_yes_no(p['needs_auth'], '🔒', '🔓')}</td></tr>
            <tr><th>Supports Stream</th><td>{_yes_no(p['supports_stream'])}</td></tr>
            <tr><th>Supports Message History</th><td>{_yes_no(p['supports_message_history'])}</td></tr>
            <tr><th>Supports System Message</th><td>{_yes_no(p['supports_system_message'])}</td></tr>
        </table>
        """

        # Screenshot / logo section
        screenshot_url = p.get("screenshot_url") or p.get("url") or ""
        create_url = f"/screenshot?url={quote_plus(str(screenshot_url))}"
        screenshot_url = screenshot_url.replace("https://", "").replace("http://", "").replace("www.", "")
        logo_url = "https://g4f.space/logo/" + p.get("name", "").replace(
            'MetaAIAccount', 'Facebook AI').replace(
            'MetaAI', 'Facebook AI').replace(
            'Aria', '').replace(
            'OpenAI', 'ChatGPT').replace(
            'Video', 'TV').replace(
            'Phi-4', 'Windows').replace(
            '(Text Generation)', '').replace(
            'Glhf', 'AI').replace(
            'GithubCopilot', 'GitHub Copilot').replace(
            'PerplexityApi', 'Perplexity API').replace(
            'Gemini', '').replace(
            'API', '').replace(
            '-2.5M', '').replace(
            'grok', 'xAI').replace(
            'Qwen_Qwen_3', 'Qwen').replace(
            'Yupp', 'with yupp').replace(
            'groq', 'Groq')
        screenshot_html = f"""
        <div class="screenshot-section">
            <img src="/screenshot/{quote_plus(screenshot_url)}.webp" data-src="{create_url}" alt="{escape(p['name'])} logo" class="provider-logo"
                 style="max-width:100%;border-radius:8px;border:1px solid var(--card-border)" />
            <img src="{logo_url}" alt="{escape(p['name'])} logo" class="provider-logo" style="max-width:100%;border-radius:8px;border:1px solid var(--card-border)" />
            <p class="screenshot-caption"><span>Load screenshot from</span> <span class="notranslate">{escape(p['url'] or 'N/A')}</span></p>
        </div>
        <script>
            const img = document.querySelector('img[data-src="{create_url}"]');
            const input = document.createElement('input');
            const previewImg = document.querySelector('img[src="{logo_url}"]');
            img.parentElement.appendChild(previewImg);
            let n = 1;
            let previewRemoved = false;
            const createSrc = img.dataset.src;
            img.onload = () => {{
                input.placeholder = 'Ask {escape(p.get("label", p["name"]))}';
                if (!previewRemoved && previewImg.parentNode) {{
                    previewImg.parentNode.removeChild(previewImg);
                    previewRemoved = true;
                    document.querySelector('.screenshot-caption').style.display = 'none';
                }}
            }};
            img.onmouseenter = () => {{
                if (!previewRemoved || !img.complete) return;
                n = (n % 3) + 1;
                if (n <= 3) {{
                    const append = n == 1 ? ".webp" : `_${{n}}.webp`;
                    img.src = `/screenshot/{quote_plus(screenshot_url)}${{append}}`;
                }}
            }};
            img.onmouseleave = img.onmouseenter;
            img.ontouchstart = img.onmouseenter;
            img.onerror = () => {{
                input.placeholder = 'Ask {escape(p.get("label", p["name"]))}';
                if (img.src.includes(createSrc)) {{
                    img.parentNode.removeChild(img);
                    return;
                }}
                if (n === 1) {{
                    img.src = createSrc;
                    return;
                }}
                n = 3; // Stop carousel on error
                img.src = createSrc;
            }};
            input.type = 'text';
            input.placeholder = 'Ask {escape(p.get("label", p["name"]))}';
            input.className = 'provider-input';
            input.addEventListener('change', function(event) {{
                if (!event.target.value) {{
                    img.src = createSrc;
                    return;
                }}
                let newUrl = '';
                if ('{p["name"]}' == 'YouTube') {{
                    const createUrl = new URL('{create_url}', location.origin);
                    const queryUrl = new URL(createUrl.searchParams.get('url'));
                    queryUrl.pathname = "/results";
                    queryUrl.searchParams.set('search_query', event.target.value);
                    newUrl = "/screenshot?url=" + encodeURIComponent(queryUrl.toString());
                }} else if ('{create_url}'.includes('q=Hello')) {{
                    newUrl = "{create_url}".replace("q=Hello", "q=" + encodeURIComponent(event.target.value));
                }} else {{
                    newUrl = createSrc + encodeURIComponent('?q=' + event.target.value);
                }}
                if (img.src !== newUrl) {{
                    img.src = newUrl;
                }}
                input.value = '';
                input.placeholder = 'Is Loading...';
            }});
            const inputContainer = document.createElement('div');
            inputContainer.className = 'provider-input-container';
            inputContainer.appendChild(input);
            img.parentElement.appendChild(inputContainer);
        </script>
        """

        def _nav_prev_next(extra_class: str = "") -> str:
            return f"""
        <div class="nav-prev-next {extra_class}">
            <a href="/providers/{escape(prev_p['name'])}" class="nav-btn nav-prev">
                <span class="notranslate">←</span> <span class="notranslate">{escape(prev_p['name'])}</span>
            </a>
            <a href="/providers/" class="nav-btn nav-back">All Providers</a>
            <a href="/providers/{escape(next_p['name'])}" class="nav-btn nav-next">
                <span class="notranslate">{escape(next_p['name'])}</span> <span class="notranslate">→</span>
            </a>
        </div>
        """

        detail_html = f"""
        <div class="detail-header">
            <h1 class="notranslate">{escape(p['name'])}</h1>
            <p class="detail-subtitle" data-tpl="Provider #{{0}} of {{1}}" data-a0="{idx + 1}" data-a1="{len(providers)}">Provider #{idx + 1} of {len(providers)}</p>
        </div>

        {_nav_prev_next()}

        <div class="detail-grid">
            <div class="detail-card">
                <h2>Attributes</h2>
                {attrs_html}
            </div>
            <div class="detail-card">
                <h2>Logo / Screenshot</h2>
                {screenshot_html}
            </div>
        </div>

        <div class="detail-card detail-models">
            <h2 data-tpl="Models ({{0}})" data-a0="{len(p['models'])}">Models ({len(p['models'])})</h2>
            {models_html}
        </div>

        <div class="detail-card">
            <h2>Parameters</h2>
            {params_html}
        </div>

        {_nav_prev_next("nav-prev-next-bottom")}
        """

        # Read the template and inject detail content
        template_path = os.path.join(os.path.dirname(__file__), "providers.html")
        if not os.path.exists(template_path):
            return "Providers template not found"

        if template_path not in _template_cache:
            with open(template_path, "r", encoding="utf-8") as f:
                _template_cache[template_path] = f.read()
        html = _template_cache[template_path]

        html = _CONTENT_PATTERN.sub(f"<!-- CONTENT_START -->{detail_html}<!-- CONTENT_END -->", html)
        html = html.replace(
            "<title>Providers</title>",
            f"<title>{escape(p['name'])} – Provider Details</title>"
        )
        return html

    def _versioned(self, version: str, filename: str = ""):
        """Serve the GUI files that were current for ``version``.

        ``/v8.8.12/chat/`` renders the chat page from the g4f.dev snapshot that
        followed the v8.8.12 release. Root-relative assets are rewritten to the
        same snapshot so an old page never mixes in new JavaScript or CSS.
        """
        try:
            version = normalize_version(version)
        except ValueError:
            abort(404)

        content = None
        mimetype = None
        commit = None
        for candidate in request_candidates(filename):
            try:
                content, mimetype, commit = load_versioned_file(version, candidate)
                break
            except VersionedError:
                continue
        if content is None:
            abort(404)

        if mimetype == "text/html":
            html = content.decode("utf-8", errors="replace")
            html = rewrite_versioned_html(html, version)
            response = Response(html, mimetype="text/html")
            response.headers["Cache-Control"] = "public, max-age=3600"
        else:
            response = Response(content, mimetype=mimetype)
            response.headers["Cache-Control"] = (
                "public, max-age=31536000, immutable"
            )
        response.headers["X-G4F-Version"] = version
        if commit:
            response.headers["X-G4F-Gui-Commit"] = commit
        return response

    def _chat(self, filename=""):
        filename = f"chat/{filename}" if filename else "chat/index"
        return with_mobile_mcp_bootstrap(render(filename), filename)

    def _private(self, filename=""):
        filename = f"private/{filename}" if filename else "private/index"
        return render(filename)

    def _dist(self, name: str):
        return render(f"dist/{name}")

    def _apps(self, filename: str = "index.html"):
        return render(f"apps/{filename}")

    def _playground(self, filename: str = "index.html"):
        PLAYGROUND_URL = (
            "https://raw.githubusercontent.com/gpt4free/playground/refs/heads/main/"
        )
        if not filename or filename.endswith("/"):
            filename = "index.html"
        filename += "" if "." in filename else ".html"
        # Serve from local ./playground directory if present
        local_dir = os.path.abspath("./playground")
        local_path = os.path.normpath(os.path.join(local_dir, filename))
        if local_path.startswith(local_dir + os.sep) and os.path.isfile(local_path):
            return send_from_directory(
                os.path.dirname(local_path),
                os.path.basename(local_path),
                max_age=31536000,
            )
        # Use cache dir
        cache_dir = os.path.join(get_cookies_dir(), ".playground_cache")
        safe_path = os.path.normpath(os.path.join(cache_dir, filename))
        if not safe_path.startswith(cache_dir + os.sep) and safe_path != cache_dir:
            return jsonify({"error": "Invalid filename"}), 400
        # Serve from cache if present
        if os.path.isfile(safe_path):
            return send_from_directory(
                os.path.dirname(safe_path),
                os.path.basename(safe_path),
                max_age=31536000,
            )
        # Download and cache from GitHub
        os.makedirs(os.path.dirname(safe_path), exist_ok=True)
        try:
            response = _gui_session.get(f"{PLAYGROUND_URL}{filename}", timeout=10)
            response.raise_for_status()
        except requests.exceptions.SSLError:
            try:
                response = _gui_session.get(
                    f"{PLAYGROUND_URL}{filename}", timeout=10, verify=False
                )
                response.raise_for_status()
            except requests.RequestException:
                pass
        except requests.RequestException:
            pass

        if "response" in locals() and response.status_code == 200:
            with open(safe_path, "wb") as f:
                f.write(response.content)
            return send_from_directory(
                os.path.dirname(safe_path),
                os.path.basename(safe_path),
                max_age=31536000,
            )
        # SPA fallback: serve index.html for unknown sub-paths
        index_path = os.path.join(cache_dir, "index.html")
        if os.path.isfile(index_path):
            return send_from_directory(cache_dir, "index.html")
        local_index = os.path.join(local_dir, "index.html")
        if os.path.isfile(local_index):
            return send_from_directory(local_dir, "index.html")
        return redirect("https://gpt4free.github.io/playground")
