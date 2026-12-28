/**
 * g4f extension — the full chat page (g4f.dev/chat/) on the g4f in this browser.
 *
 * The page asks a backend for providers, models and answers. While the engine
 * is set to this browser, content/chat-engine.js hands those requests over and
 * they are answered here: the engine only has g4f's API, so the GUI's
 * /backend-api/v2 routes are translated to it.
 */
import { toBase64 } from "./port-fetch.js";

const ORIGIN = "https://g4f.dev";
const SCRIPT = "g4f-chat-engine";
const BASE = "http://g4f.localhost";
const AUTO = "AnyProvider"; // the page's name for automatic selection

/** Load the page's side only while the engine is this browser. */
export async function registerChatPage(enabled) {
  const [registered] = await chrome.scripting.getRegisteredContentScripts({ ids: [`${SCRIPT}-relay`] });
  if (!!registered === enabled) return;
  const ids = [`${SCRIPT}-relay`, SCRIPT];
  if (!enabled) return chrome.scripting.unregisterContentScripts({ ids });
  const common = { matches: [`${ORIGIN}/chat/*`, `${ORIGIN}/*/chat/*`], allFrames: true, runAt: "document_start" };
  await chrome.scripting.registerContentScripts([
    { ...common, id: ids[0], js: ["content/chat-engine-relay.js"] },
    { ...common, id: ids[1], js: ["content/chat-engine.js"], world: "MAIN" },
  ]);
}

export const isChatPage = (sender) => {
  try {
    const { origin, pathname } = new URL(sender.url);
    return origin === ORIGIN && /^(\/[^/]+)?\/chat\//.test(pathname);
  } catch { return false; }
};

const json = (data, status = 200) => new Response(JSON.stringify(data), {
  status, headers: { "content-type": "application/json" },
});

/** Answers the page's requests with engine(url, init), a fetch(). */
export function chatPageFetch(engine) {
  return async (url, { method = "GET", headers: list = [], body, signal } = {}) => {
    const { pathname } = new URL(url);
    const headers = new Headers(list);
    // The page sends the user's g4f.dev login; providers must not get it.
    const session = headers.get("x-g4f-session");
    const ownKey = (key) => typeof key === "string" && key !== "" && key !== session && !/^(g4f|gfs)_/.test(key);
    const bearer = headers.get("authorization")?.replace(/^Bearer /i, "");
    const key = [headers.get("x-api-key"), bearer].find(ownKey);
    const send = (path, init = {}) => engine(BASE + path, {
      ...init, signal,
      headers: [["content-type", "application/json"], ...(init.key ? [["authorization", `Bearer ${init.key}`]] : [])],
    });

    const [, resource, name] = pathname.match(/^\/backend-api\/v2\/(providers|models|conversation)(?:\/([^/]+))?$/) || [];
    if (resource === "providers") return providers(await send("/v1/providers"));
    if (resource === "models") {
      const auto = !name || name === AUTO || name === "default";
      return models(await send(auto ? "/v1/models" : `/api/${name}/models`, { key }), !name);
    }
    if (resource === "conversation" && method === "POST") {
      const request = await readConversation(body, headers);
      const { provider } = request;
      const auto = !provider || provider === AUTO || provider === "default";
      const response = await send(auto ? "/v1/chat/completions" : `/api/${encodeURIComponent(provider)}/chat/completions`, {
        method, body: new TextEncoder().encode(JSON.stringify(completion(request, ownKey))),
      });
      if (!response.ok) return response;
      return new Response(response.body.pipeThrough(chatEvents(auto ? AUTO : provider)), {
        headers: { "content-type": "text/event-stream" },
      });
    }
    if (/^\/api\/[^/]+\/(models|(.+\/)?chat\/completions|images\/generations)$/.test(pathname)) {
      return send(pathname, { method, body, key });
    }
    return json({ error: { message: "Not available in this browser's g4f" } }, 404);
  };
}

async function providers(response) {
  if (!response.ok) return response;
  const entry = ({ id, label }) => ({
    name: id, label: label || id, parent: null, image: 0, audio: 0, video: 0, vision: false,
    nodriver: false, hf_space: false, active_by_default: true, auth: false, login_url: null, live: 0, login: false,
  });
  return json([entry({ id: AUTO, label: "Auto" }), ...(await response.json()).map(entry)]);
}

async function models(response, byProvider) {
  if (!response.ok) return response;
  const { data = [] } = await response.json();
  if (byProvider) return json({ [AUTO]: data.map(({ id }) => id) });
  return json(data.map((model, index) => ({ label: model.id, default: index === 0, tags: [], ...model })));
}

/** The page's JSON body, or a form with that JSON and images. */
async function readConversation(body, headers) {
  const type = headers.get("content-type") || "";
  if (!type.includes("multipart/form-data")) return JSON.parse(new TextDecoder().decode(body));
  const form = await new Response(body, { headers: { "content-type": type } }).formData();
  const request = JSON.parse(form.get("json"));
  const urls = form.getAll("media_url").map(String);
  for (const file of form.getAll("files")) {
    if (!file.type.startsWith("image/")) throw new Error(`${file.name}: only images can be attached with g4f in this browser`);
    urls.push(`data:${file.type};base64,${toBase64(new Uint8Array(await file.arrayBuffer()))}`);
  }
  const last = request.messages.findLast(({ role }) => role === "user");
  if (last && urls.length) {
    last.content = [
      ...(Array.isArray(last.content) ? last.content : [{ type: "text", text: last.content }]),
      ...urls.map((url) => ({ type: "image_url", image_url: { url } })),
    ];
  }
  return request;
}

/** Fields only the GUI's backend knows. */
const GUI_ONLY = ["id", "conversation_id", "provider", "action", "prompt", "download_media", "store_request", "debug_mode", "ignored"];

function completion(request, ownKey) {
  const body = { ...request, stream: true };
  for (const name of GUI_ONLY) delete body[name];
  if (body.api_key && typeof body.api_key === "object") {
    body.api_key = Object.fromEntries(Object.entries(body.api_key).filter(([, key]) => ownKey(key)));
    if (!Object.keys(body.api_key).length) delete body.api_key;
  } else if (!ownKey(body.api_key)) delete body.api_key;
  for (const name of Object.keys(body)) if (body[name] == null) delete body[name];
  return body;
}

/** chat.completion.chunk lines -> the events the GUI's backend sends. */
export function chatEvents(provider) {
  const decoder = new TextDecoder(), encoder = new TextEncoder();
  let buffer = "", named = "";
  const read = (line, emit) => {
    if (!line.startsWith("data:")) return;
    const data = line.slice(5).trim();
    if (!data || data === "[DONE]") return;
    let chunk;
    try { chunk = JSON.parse(data); } catch { return; }
    if (chunk.error) {
      const message = chunk.error.message || String(chunk.error);
      return emit({ type: "error", error: "Error", message });
    }
    const name = chunk.provider || provider;
    if (chunk.model && named !== `${name}:${chunk.model}`) {
      named = `${name}:${chunk.model}`;
      emit({ type: "provider", provider: { name, label: name, model: chunk.model } });
    }
    const { delta, finish_reason: reason } = chunk.choices?.[0] || {};
    const reasoning = delta?.reasoning || delta?.reasoning_content;
    if (reasoning) emit({ type: "reasoning", token: reasoning });
    if (delta?.content) emit({ type: "content", content: delta.content });
    if (delta?.tool_calls?.length) emit({ type: "tool_calls", tool_calls: delta.tool_calls });
    if (chunk.conversation) {
      emit({ type: "conversation", conversation: provider === AUTO ? chunk.conversation : { [provider]: chunk.conversation } });
    }
    if (chunk.usage) emit({ type: "usage", usage: chunk.usage });
    if (reason) emit({ type: "finish", finish: { reason } });
  };
  return new TransformStream({
    transform(bytes, controller) {
      const lines = (buffer + decoder.decode(bytes, { stream: true })).split("\n");
      buffer = lines.pop();
      for (const line of lines) read(line, (event) => controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`)));
    },
    flush(controller) {
      read(buffer, (event) => controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`)));
    },
  });
}
