/**
 * g4f extension — passes messages between content/chat-engine.js in the page
 * and the service worker (lib/port-fetch.js messages, lib/chat-page.js).
 */
{
  let port = null;
  const reply = (message) => window.postMessage({ type: "g4f-engine:from", message }, location.origin);
  window.addEventListener("message", (event) => {
    if (event.source !== window || event.data?.type !== "g4f-engine:to") return;
    try {
      if (!port) {
        port = chrome.runtime.connect({ name: "g4f-chat-page" });
        port.onMessage.addListener(reply);
        port.onDisconnect.addListener(() => { port = null; reply({ type: "closed" }); });
      }
      port.postMessage(event.data.message);
    } catch { // the extension was reloaded
      port = null;
      reply({ type: "closed" });
    }
  });
}
