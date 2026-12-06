/* G4F app front-end. Talks to the Rust core through Tauri commands; when opened
   in a normal browser (development) it falls back to fetch + localStorage. */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const md = window.G4FMarkdown;
  const tauri = window.__TAURI__;

  // ---------------------------------------------------------------- backend
  const backend = tauri
    ? {
        invoke: (cmd, args) => tauri.core.invoke(cmd, args),
        loadSettings: () => tauri.core.invoke("load_settings"),
        saveSettings: (settings) => tauri.core.invoke("save_settings", { settings }),
        loadChats: () => tauri.core.invoke("load_conversations"),
        saveChats: (data) => tauri.core.invoke("save_conversations", { data }),
        models: (settings) => tauri.core.invoke("list_models", { settings }),
        providers: (settings) => tauri.core.invoke("list_providers", { settings }),
        check: (settings) => tauri.core.invoke("check_server", { settings }),
        chat(id, settings, messages, onEvent) {
          let unlisten = null;
          const ready = tauri.event.listen("chat-event", (e) => {
            if (e.payload.request_id !== id) return;
            onEvent(e.payload);
            if (e.payload.kind === "done" && unlisten) unlisten();
          }).then((u) => (unlisten = u));
          return ready.then(() => tauri.core.invoke("start_chat", { requestId: id, settings, messages }));
        },
        cancel: (id) => tauri.core.invoke("cancel_chat", { requestId: id }),
      }
    : browserBackend();

  function browserBackend() {
    const ctrls = {};
    const base = (s) => (s.server_url || location.origin).replace(/\/+$/, "");
    const headers = (s) => Object.assign({ "content-type": "application/json" }, s.api_key ? { authorization: "Bearer " + s.api_key } : {});
    return {
      loadSettings: async () => JSON.parse(localStorage.getItem("g4f.settings") || "null"),
      saveSettings: async (s) => localStorage.setItem("g4f.settings", JSON.stringify(s)),
      loadChats: async () => JSON.parse(localStorage.getItem("g4f.chats") || "null"),
      saveChats: async (d) => localStorage.setItem("g4f.chats", JSON.stringify(d)),
      models: async (s) => {
        const provider = (s.provider || "").trim();
        const path = provider ? "/api/" + encodeURIComponent(provider) + "/models" : "/v1/models";
        const r = await fetch(base(s) + path, { headers: headers(s) });
        if (!r.ok) throw new Error("HTTP " + r.status);
        return ((await r.json()).data || []).map((m) => m.id);
      },
      providers: async (s) => await (await fetch(base(s) + "/v1/providers", { headers: headers(s) })).json(),
      check: async (s) => { const r = await fetch(base(s) + "/v1/models", { headers: headers(s) }); if (!r.ok) throw new Error("HTTP " + r.status); return { ok: true }; },
      async chat(id, s, messages, onEvent) {
        const ctrl = (ctrls[id] = new AbortController());
        try {
          const body = { messages, stream: true, model: s.model || undefined, provider: s.provider || undefined };
          const r = await fetch(base(s) + "/v1/chat/completions", { method: "POST", headers: headers(s), body: JSON.stringify(body), signal: ctrl.signal });
          if (!r.ok) { const t = await r.text(); let m = t; try { m = JSON.parse(t).error.message; } catch (_) {} throw new Error(m); }
          const reader = r.body.getReader(); const dec = new TextDecoder(); let buf = "";
          for (;;) {
            const { value, done } = await reader.read(); if (done) break;
            buf += dec.decode(value, { stream: true });
            let idx;
            while ((idx = buf.indexOf("\n\n")) >= 0) {
              const frame = buf.slice(0, idx); buf = buf.slice(idx + 2);
              const data = frame.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("\n");
              if (!data || data === "[DONE]") continue;
              const j = JSON.parse(data);
              if (j.error) throw new Error(j.error.message);
              if (j.provider || j.model) onEvent({ kind: "provider", provider: j.provider, model: j.model });
              const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
              if (d.reasoning) onEvent({ kind: "reasoning", text: d.reasoning });
              if (d.content) onEvent({ kind: "content", text: d.content });
            }
          }
        } catch (e) { if (e.name !== "AbortError") onEvent({ kind: "error", text: String(e.message || e) }); }
        onEvent({ kind: "done" });
      },
      cancel: async (id) => ctrls[id] && ctrls[id].abort(),
    };
  }

  // ------------------------------------------------------------------ state
  const DEFAULTS = { server_url: "http://127.0.0.1:1337", api_key: "", model: "", provider: "", theme: "system", show_reasoning: true };
  let settings = Object.assign({}, DEFAULTS);
  let chats = [];
  let activeId = null;
  let running = null; // { requestId, chatId, msg }
  let models = [];
  let modelsKey = null;
  let modelsRequest = 0;

  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  const active = () => chats.find((c) => c.id === activeId);

  let saveTimer = null;
  function persist() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => backend.saveChats({ chats, activeId }).catch(() => {}), 300);
  }

  // --------------------------------------------------------------- elements
  const el = {
    app: $("#app"), messages: $("#messages"), empty: $("#empty"), input: $("#input"), send: $("#send"),
    composer: $("#composer"), chatList: $("#chat-list"), modelLabel: $("#model-label"), dot: $("#status-dot"),
    scrollDown: $("#scroll-down"), hint: $("#provider-hint"), toast: $("#toast"),
  };

  function toast(text) {
    el.toast.textContent = text;
    el.toast.classList.add("show");
    clearTimeout(toast.t);
    toast.t = setTimeout(() => el.toast.classList.remove("show"), 1800);
  }

  function vibrate(ms) { try { navigator.vibrate && navigator.vibrate(ms); } catch (_) {} }

  function applyTheme() {
    document.documentElement.dataset.theme = settings.theme || "system";
    document.querySelectorAll("#theme button").forEach((b) => b.classList.toggle("active", b.dataset.theme === settings.theme));
  }

  // ------------------------------------------------------------ chat list
  function groupLabel(ts) {
    const d = new Date(ts), now = new Date();
    const days = Math.floor((new Date(now.toDateString()) - new Date(d.toDateString())) / 864e5);
    return days <= 0 ? "Today" : days === 1 ? "Yesterday" : days < 7 ? "Previous 7 days" : "Older";
  }

  function renderChatList() {
    const q = $("#chat-search").value.trim().toLowerCase();
    const list = chats.filter((c) => !q || c.title.toLowerCase().includes(q) || c.messages.some((m) => (m.content || "").toLowerCase().includes(q)))
      .sort((a, b) => b.updated - a.updated);
    el.chatList.innerHTML = "";
    let group = null;
    list.forEach((c, i) => {
      const g = groupLabel(c.updated);
      if (g !== group) {
        group = g;
        const h = document.createElement("div");
        h.className = "chat-group"; h.textContent = g;
        el.chatList.appendChild(h);
      }
      const b = document.createElement("button");
      b.className = "chat-item" + (c.id === activeId ? " active" : "");
      b.style.animationDelay = Math.min(i * 25, 300) + "ms";
      b.innerHTML = '<span class="title"></span><span class="del" title="Delete" role="button" aria-label="Delete chat"><svg viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg></span>';
      b.querySelector(".title").textContent = c.title || "New chat";
      b.addEventListener("click", (e) => {
        if (e.target.closest(".del")) { deleteChat(c.id); return; }
        openChat(c.id); closeDrawer();
      });
      el.chatList.appendChild(b);
    });
  }

  function deleteChat(id) {
    if (running && running.chatId === id) stop();
    chats = chats.filter((c) => c.id !== id);
    if (activeId === id) activeId = chats.length ? chats.sort((a, b) => b.updated - a.updated)[0].id : null;
    persist(); renderChatList(); renderMessages();
    toast("Chat deleted");
  }

  function newChat() {
    if (running) stop();
    const cur = active();
    if (cur && !cur.messages.length) { closeDrawer(); el.input.focus(); return; }
    activeId = null;
    renderChatList(); renderMessages(); closeDrawer();
    el.input.focus();
  }

  function openChat(id) { activeId = id; persist(); renderChatList(); renderMessages(); }

  // --------------------------------------------------------------- messages
  const ICONS = {
    copy: '<svg viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
    retry: '<svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 0 1 15.5-6.3L21 8M21 3v5h-5M21 12a9 9 0 0 1-15.5 6.3L3 16M3 21v-5h5"/></svg>',
    chevron: '<svg viewBox="0 0 24 24"><path d="m9 6 6 6-6 6"/></svg>',
  };

  function messageNode(m, isLast) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + m.role + (isLast ? " last" : "");
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    wrap.appendChild(bubble);
    if (m.role === "user") {
      bubble.textContent = m.content;
      return wrap;
    }
    const meta = document.createElement("div");
    meta.className = "meta";
    wrap.appendChild(meta);
    updateAssistant(wrap, m);
    return wrap;
  }

  function updateAssistant(wrap, m) {
    const bubble = wrap.querySelector(".bubble");
    const streaming = !!m.streaming;
    wrap.classList.toggle("streaming", streaming && !!m.content);
    let html = "";
    if (m.reasoning && settings.show_reasoning) {
      const thinking = streaming && !m.content;
      html += '<details class="reasoning' + (thinking ? " thinking" : "") + '"' + (thinking ? " open" : "") + ">" +
        "<summary>" + ICONS.chevron + '<span class="label">' + (thinking ? "Thinking..." : "Thought process") + "</span></summary>" +
        '<div class="body">' + md.escape(m.reasoning) + "</div></details>";
    }
    if (m.content) html += '<div class="md">' + md.render(m.content) + "</div>";
    else if (streaming) html += '<div class="typing"><i></i><i></i><i></i></div>';
    if (m.error) html += '<div class="error-box">' + md.escape(m.error) + "</div>";
    // Keep the reasoning panel's open state while streaming.
    const prev = bubble.querySelector("details.reasoning");
    const wasOpen = prev && prev.open;
    bubble.innerHTML = html;
    const det = bubble.querySelector("details.reasoning");
    if (det && prev && !streaming) det.open = wasOpen;
    const rb = bubble.querySelector(".reasoning .body");
    if (rb) rb.scrollTop = rb.scrollHeight;

    const meta = wrap.querySelector(".meta");
    meta.innerHTML = "";
    if (m.provider) {
      const tag = document.createElement("span");
      tag.className = "provider-tag";
      tag.textContent = m.provider + (m.model ? " · " + m.model : "");
      meta.appendChild(tag);
    }
    if (!streaming) {
      const actions = document.createElement("span");
      actions.className = "actions";
      actions.innerHTML = '<button data-a="copy" title="Copy">' + ICONS.copy + '</button><button data-a="retry" title="Regenerate">' + ICONS.retry + "</button>";
      meta.appendChild(actions);
    }
  }

  function renderMessages() {
    const chat = active();
    el.messages.querySelectorAll(".msg").forEach((n) => n.remove());
    const msgs = chat ? chat.messages : [];
    el.empty.style.display = msgs.length ? "none" : "";
    msgs.forEach((m, i) => {
      const node = messageNode(m, i === msgs.length - 1);
      node.style.animation = "none"; // no entrance animation on bulk render
      node.dataset.index = i;
      el.messages.appendChild(node);
    });
    scrollToBottom(false);
  }

  function nearBottom() { const s = el.messages; return s.scrollHeight - s.scrollTop - s.clientHeight < 120; }
  function scrollToBottom(smooth) {
    const s = el.messages;
    s.style.scrollBehavior = smooth ? "smooth" : "auto";
    s.scrollTop = s.scrollHeight;
    s.style.scrollBehavior = "";
  }
  el.messages.addEventListener("scroll", () => el.scrollDown.classList.toggle("show", !nearBottom()), { passive: true });
  el.scrollDown.addEventListener("click", () => scrollToBottom(true));

  el.messages.addEventListener("click", (e) => {
    const copyCode = e.target.closest(".copy-code");
    if (copyCode) {
      const code = copyCode.closest(".code").querySelector("code").innerText;
      navigator.clipboard.writeText(code).then(() => { copyCode.lastChild.textContent = "Copied"; setTimeout(() => (copyCode.lastChild.textContent = "Copy"), 1400); });
      vibrate(8);
      return;
    }
    const btn = e.target.closest(".meta button");
    if (!btn) return;
    const idx = +btn.closest(".msg").dataset.index;
    const chat = active();
    if (!chat) return;
    if (btn.dataset.a === "copy") { navigator.clipboard.writeText(chat.messages[idx].content || ""); toast("Copied"); vibrate(8); }
    if (btn.dataset.a === "retry" && !running) { chat.messages = chat.messages.slice(0, idx); renderMessages(); generate(); }
  });

  // ------------------------------------------------------------- sending
  function setBusy(busy) {
    el.send.classList.toggle("busy", busy);
    el.send.setAttribute("aria-label", busy ? "Stop" : "Send");
    updateSendState();
  }
  function updateSendState() { el.send.disabled = !running && !el.input.value.trim(); }

  function autosize() {
    el.input.style.height = "auto";
    el.input.style.height = Math.min(el.input.scrollHeight, 200) + "px";
    updateSendState();
  }

  function send(text) {
    text = (text || "").trim();
    if (!text || running) return;
    let chat = active();
    if (!chat) {
      chat = { id: uid(), title: text.slice(0, 48), created: Date.now(), updated: Date.now(), messages: [] };
      chats.push(chat);
      activeId = chat.id;
    }
    chat.messages.push({ role: "user", content: text });
    chat.updated = Date.now();
    el.input.value = ""; autosize();
    el.empty.style.display = "none";
    const node = messageNode(chat.messages[chat.messages.length - 1], false);
    node.dataset.index = chat.messages.length - 1;
    el.messages.appendChild(node);
    renderChatList();
    vibrate(10);
    generate();
  }

  function generate() {
    const chat = active();
    if (!chat) return;
    const history = chat.messages.filter((m) => !m.error || m.content).map((m) => ({ role: m.role, content: m.content || "" }));
    const msg = { role: "assistant", content: "", reasoning: "", streaming: true };
    chat.messages.push(msg);
    el.messages.querySelectorAll(".msg.last").forEach((n) => n.classList.remove("last"));
    const node = messageNode(msg, true);
    node.dataset.index = chat.messages.length - 1;
    el.messages.appendChild(node);
    scrollToBottom(true);
    const requestId = uid();
    running = { requestId, chatId: chat.id, msg, node };
    setBusy(true);
    let frame = 0;
    const paint = () => {
      frame = 0;
      const stick = nearBottom();
      updateAssistant(node, msg);
      if (stick) scrollToBottom(false);
    };
    const schedule = () => { if (!frame) frame = requestAnimationFrame(paint); };
    backend.chat(requestId, settings, history, (ev) => {
      if (!running || running.requestId !== requestId) return;
      if (ev.kind === "content") msg.content += ev.text;
      else if (ev.kind === "reasoning") msg.reasoning += ev.text;
      else if (ev.kind === "provider") { if (ev.provider) msg.provider = ev.provider; if (ev.model) msg.model = ev.model; el.hint.textContent = msg.provider ? "via " + msg.provider : ""; }
      else if (ev.kind === "error") { msg.error = ev.text; el.dot.className = "dot err"; vibrate([20, 40, 20]); }
      else if (ev.kind === "done") { finish(); return; }
      schedule();
    }).catch((e) => { msg.error = String(e && e.message ? e.message : e); finish(); });

    function finish() {
      if (!running || running.requestId !== requestId) return;
      if (frame) cancelAnimationFrame(frame);
      msg.streaming = false;
      if (!msg.content && !msg.error) msg.error = "No response received.";
      if (!msg.error) el.dot.className = "dot ok";
      running = null;
      chat.updated = Date.now();
      paint();
      setBusy(false);
      persist();
      renderChatList();
    }
    running.finish = finish;
  }

  function stop() {
    if (!running) return;
    const r = running;
    backend.cancel(r.requestId).catch(() => {});
    r.msg.streaming = false;
    if (!r.msg.content && !r.msg.error) r.msg.error = "Stopped.";
    r.finish && r.finish();
  }

  el.composer.addEventListener("submit", (e) => { e.preventDefault(); running ? stop() : send(el.input.value); });
  el.input.addEventListener("input", autosize);
  el.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && window.matchMedia("(pointer: fine)").matches) {
      e.preventDefault(); running ? null : send(el.input.value);
    }
  });
  document.querySelectorAll("#suggestions button").forEach((b) => b.addEventListener("click", () => send(b.dataset.prompt)));

  // --------------------------------------------------------------- drawer
  const openDrawer = () => el.app.classList.add("drawer-open");
  const closeDrawer = () => el.app.classList.remove("drawer-open");
  $("#toggle-drawer").addEventListener("click", openDrawer);
  $("#scrim").addEventListener("click", closeDrawer);
  $("#new-chat").addEventListener("click", newChat);
  $("#chat-search").addEventListener("input", renderChatList);
  // Swipe from the left edge to open, swipe left to close.
  let touch = null;
  document.addEventListener("touchstart", (e) => { const t = e.touches[0]; touch = { x: t.clientX, y: t.clientY, open: el.app.classList.contains("drawer-open") }; }, { passive: true });
  document.addEventListener("touchend", (e) => {
    if (!touch) return;
    const t = e.changedTouches[0], dx = t.clientX - touch.x, dy = Math.abs(t.clientY - touch.y);
    if (!touch.open && touch.x < 28 && dx > 60 && dy < 50) openDrawer();
    if (touch.open && dx < -60 && dy < 50) closeDrawer();
    touch = null;
  }, { passive: true });

  // --------------------------------------------------------------- sheets
  function openSheet(sheet) { sheet.classList.add("open"); }
  function closeSheet(sheet) { sheet.classList.remove("open"); sheet.querySelector(".sheet-panel").style.transform = ""; }
  document.querySelectorAll(".sheet").forEach((sheet) => {
    const panel = sheet.querySelector(".sheet-panel");
    sheet.addEventListener("click", (e) => { if (e.target === sheet) closeSheet(sheet); });
    // drag to dismiss
    let start = null;
    panel.addEventListener("pointerdown", (e) => {
      if (panel.scrollTop > 0 || e.target.closest("input,select,button,.list")) return;
      start = e.clientY; sheet.classList.add("dragging"); panel.setPointerCapture(e.pointerId);
    });
    panel.addEventListener("pointermove", (e) => { if (start !== null) panel.style.transform = "translateY(" + Math.max(0, e.clientY - start) + "px)"; });
    const end = (e) => {
      if (start === null) return;
      const dy = e.clientY - start; start = null; sheet.classList.remove("dragging");
      if (dy > 110) closeSheet(sheet); else panel.style.transform = "";
    };
    panel.addEventListener("pointerup", end);
    panel.addEventListener("pointercancel", end);
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { document.querySelectorAll(".sheet.open").forEach(closeSheet); closeDrawer(); } });

  // model picker
  function renderModels() {
    const q = $("#model-search").value.trim().toLowerCase();
    const list = $("#model-list");
    list.innerHTML = "";
    const all = [""].concat(models.filter((m) => m && m !== "auto")).filter((m) => !q || m.toLowerCase().includes(q)).slice(0, 300);
    all.forEach((m, i) => {
      const b = document.createElement("button");
      b.className = m === (settings.model || "") ? "selected" : "";
      b.style.animationDelay = Math.min(i * 12, 240) + "ms";
      b.innerHTML = "<span></span>";
      b.firstChild.textContent = m || "Auto - best available model";
      b.addEventListener("click", () => {
        settings.model = m; updateModelLabel(); backend.saveSettings(settings).catch(() => {});
        closeSheet($("#model-sheet")); vibrate(8);
      });
      list.appendChild(b);
    });
    if (!all.length) list.innerHTML = '<p class="muted small">No models found.</p>';
  }
  function updateModelLabel() { el.modelLabel.textContent = settings.model || "auto"; }
  const modelKey = (s) => (s.server_url || "") + "\u0000" + (s.provider || "");
  $("#model-chip").addEventListener("click", async () => {
    openSheet($("#model-sheet")); renderModels();
    if (modelsKey !== modelKey(settings)) {
      await refreshModels();
      renderModels();
    }
  });
  $("#model-search").addEventListener("input", renderModels);

  async function refreshModels(force, source) {
    const snapshot = Object.assign({}, source || settings);
    const key = modelKey(snapshot);
    if (!force && key === modelsKey) return models;
    const request = ++modelsRequest;
    try {
      const list = await backend.models(snapshot);
      if (request !== modelsRequest) return models;
      models = list;
      modelsKey = key;
      el.dot.className = "dot ok";
    } catch (e) {
      if (request !== modelsRequest) return models;
      models = [];
      modelsKey = null;
      el.dot.className = "dot err";
    }
    return models;
  }

  // settings
  function fillSettings() {
    $("#server-url").value = settings.server_url || "";
    $("#api-key").value = settings.api_key || "";
    $("#show-reasoning").checked = settings.show_reasoning !== false;
    applyTheme();
  }
  async function loadProviders() {
    const sel = $("#provider");
    try {
      const list = await backend.providers(readForm());
      sel.innerHTML = '<option value="">Auto (AnyProvider)</option>' + list.map((p) => '<option value="' + md.escape(p.id) + '">' + md.escape(p.label || p.id) + "</option>").join("");
    } catch (_) {}
    sel.value = settings.provider || "";
  }
  function readForm() {
    return Object.assign({}, settings, {
      server_url: $("#server-url").value.trim() || DEFAULTS.server_url,
      api_key: $("#api-key").value.trim(),
      provider: $("#provider").value,
      show_reasoning: $("#show-reasoning").checked,
    });
  }
  const openSettings = () => { fillSettings(); openSheet($("#settings-sheet")); closeDrawer(); loadProviders(); };
  $("#open-settings").addEventListener("click", openSettings);
  $("#open-settings-2").addEventListener("click", openSettings);
  document.querySelectorAll("#theme button").forEach((b) => b.addEventListener("click", () => { settings.theme = b.dataset.theme; applyTheme(); }));
  $("#provider").addEventListener("change", async () => {
    await refreshModels(true, readForm());
    renderModels();
  });
  $("#test-server").addEventListener("click", async () => {
    const status = $("#server-status");
    status.textContent = "Connecting...";
    try { await backend.check(readForm()); status.textContent = "Connected ✓"; el.dot.className = "dot ok"; loadProviders(); }
    catch (e) { status.textContent = "Failed: " + (e && e.message ? e.message : e); el.dot.className = "dot err"; }
  });
  $("#save-settings").addEventListener("click", async () => {
    const before = { server_url: settings.server_url, provider: settings.provider };
    settings = readForm();
    await backend.saveSettings(settings).catch(() => {});
    closeSheet($("#settings-sheet"));
    renderMessages();
    toast("Saved");
    if (before.server_url !== settings.server_url || before.provider !== settings.provider) {
      const list = await refreshModels(true);
      if (settings.model && list.length && !list.includes(settings.model)) {
        settings.model = "";
        updateModelLabel();
        await backend.saveSettings(settings).catch(() => {});
      }
      renderModels();
    }
  });

  // ----------------------------------------------------------------- init
  (async function init() {
    try { settings = Object.assign({}, DEFAULTS, (await backend.loadSettings()) || {}); } catch (_) {}
    try {
      const data = (await backend.loadChats()) || {};
      chats = Array.isArray(data.chats) ? data.chats : [];
      chats.forEach((c) => c.messages.forEach((m) => (m.streaming = false)));
      activeId = chats.some((c) => c.id === data.activeId) ? data.activeId : null;
    } catch (_) {}
    applyTheme(); updateModelLabel(); renderChatList(); renderMessages(); autosize();
    refreshModels();
  })();
})();
