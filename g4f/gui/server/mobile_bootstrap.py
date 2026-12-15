"""Chat-page bootstrap for the Android native MCP server.

Kept separate from ``website.py`` because the helpers are useful to lightweight
tools and unit tests that run with ``requirements-min.txt``, where Flask is not
installed. Flask is imported lazily only for the response-object branch.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any
from urllib.parse import urlsplit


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


def with_mobile_mcp_bootstrap(result: Any, filename: str) -> Any:
    """Decorate only chat HTML responses when the host app enabled the bridge."""
    if not mobile_mcp_enabled():
        return result
    if filename != "chat/index" and not filename.endswith(".html"):
        return result
    if isinstance(result, str):
        return inject_mobile_mcp_bootstrap(result)
    # Only the GUI server needs Flask. Import here so the helpers above remain
    # usable in minimal installs (and unit tests) that do not ship Flask.
    from flask import Response, request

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
    return result
