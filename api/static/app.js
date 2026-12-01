"use strict";

// All dynamic text is inserted with textContent / DOM nodes, never innerHTML,
// so model output (or a hostile note) can't inject markup or script.

const $ = (id) => document.getElementById(id);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

const EXAMPLES = [
  "What is the lethal trifecta for agents?",
  "Quiz me with 3 questions on hybrid search",
  "Summarize the multi-agent architectures",
  "What is the capital of France?",
];
const KIND_LABEL = { notes: "notes", upload: "your file", web: "web" };
const INTENT_LABEL = { qa: "answer", quiz: "quiz", summarize: "summary", out_of_scope: "out of scope", blocked: "blocked" };

let sessionId = null;
let busy = false;

// ---------------------------------------------------------------- rendering

const CITE = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\[\]]+\.(?:pdf|txt|md)(?:,\s*p\.\s*\d+)?\])/gi;

function renderInline(parent, text) {
  let last = 0;
  for (const m of text.matchAll(CITE)) {
    if (m.index > last) parent.append(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) parent.append(el("strong", "", tok.slice(2, -2)));
    else if (tok.startsWith("`")) parent.append(el("code", "", tok.slice(1, -1)));
    else parent.append(el("span", "cite", tok));
    last = m.index + tok.length;
  }
  if (last < text.length) parent.append(text.slice(last));
}

function renderRich(parent, text) {
  for (const block of text.split(/\n{2,}/)) {
    const lines = block.split("\n").filter((l) => l.trim() !== "");
    if (!lines.length) continue;
    const bullet = lines.every((l) => /^\s*[-*•]\s+/.test(l));
    const numbered = lines.every((l) => /^\s*\d+[.)]\s+/.test(l));
    if (bullet || numbered) {
      const list = el(numbered ? "ol" : "ul");
      for (const l of lines) {
        const li = el("li");
        renderInline(li, l.replace(/^\s*([-*•]|\d+[.)])\s+/, ""));
        list.append(li);
      }
      parent.append(list);
    } else {
      const p = el("p");
      lines.forEach((l, i) => {
        if (i) p.append(el("br"));
        renderInline(p, l);
      });
      parent.append(p);
    }
  }
}

function addUser(text) {
  const wrap = el("div", "msg user");
  wrap.append(el("div", "bubble", text));
  $("log").append(wrap);
  scrollDown();
}

function addAssistant(data) {
  const wrap = el("div", "msg assistant");
  const muted = data.intent === "out_of_scope" || data.intent === "blocked";
  const bubble = el("div", muted ? "bubble notice" : "bubble");
  renderRich(bubble, data.answer);
  wrap.append(bubble);

  if (data.sources && data.sources.length) {
    const d = el("details", "sources");
    d.append(el("summary", "", `Sources (${data.sources.length})`));
    const ol = el("ol");
    for (const s of data.sources) {
      const li = el("li");
      li.append(el("span", `kind ${s.kind}`, KIND_LABEL[s.kind] || s.kind));
      if (s.kind === "web" && typeof s.url === "string" && s.url.startsWith("https://")) {
        const a = el("a", "loc", s.url);
        a.href = s.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        li.append(a);
      } else {
        li.append(el("span", "loc", s.location));
      }
      li.append(el("span", "", " — " + s.preview));
      ol.append(li);
    }
    d.append(ol);
    wrap.append(d);
  }

  const meta = el("div", "meta");
  meta.append(el("span", "badge", INTENT_LABEL[data.intent] || data.intent));
  if (data.latency_ms) {
    const u = data.usage || {};
    const cost = u.cost_usd != null ? ` · ~$${u.cost_usd.toFixed(4)}` : "";
    const web = data.web_searches ? ` · ${data.web_searches} web search${data.web_searches > 1 ? "es" : ""}` : "";
    const mine = data.used_uploads ? " · your files included" : "";
    meta.append(el("span", "", `${(data.latency_ms / 1000).toFixed(1)}s · ${u.llm_calls || 0} LLM calls${cost}${web}${mine}`));
  }
  wrap.append(meta);
  $("log").append(wrap);
  scrollDown();
}

function addError(text) {
  const wrap = el("div", "msg assistant");
  wrap.append(el("div", "bubble error", text));
  $("log").append(wrap);
  scrollDown();
}

function scrollDown() {
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}

// ---------------------------------------------------------------- quota

let dailyMessages = null;

function showQuota(q) {
  if (q) {
    dailyMessages = q.limit;
    fillGuide();
  }
  const node = $("quota");
  if (!q) {
    node.textContent = "";
    return;
  }
  node.textContent = `${q.remaining} of ${q.limit} left today`;
  node.classList.toggle("low", q.remaining <= 3);
}

async function refreshQuota() {
  try {
    const res = await fetch("/auth/me");
    if (res.ok) showQuota((await res.json()).quota);
  } catch (e) {
    /* the badge is informational only */
  }
}

// ---------------------------------------------------------------- actions

function showView(view) {
  if (view === "chat") document.body.dataset.signedIn = "1";
  else delete document.body.dataset.signedIn;
  $("signin").hidden = view !== "signin";
  $("chat").hidden = view !== "chat";
  $("who").hidden = view !== "chat";
}

async function send(text) {
  if (busy || !text.trim()) return;
  busy = true;
  $("send").disabled = true;
  $("chips").hidden = true;
  addUser(text);
  $("input").value = "";

  const thinking = el("div", "msg assistant");
  const tb = el("div", "bubble", "Searching your notes…");
  thinking.append(tb);
  $("log").append(thinking);
  scrollDown();
  const started = Date.now();
  const timer = setInterval(() => {
    tb.textContent = `Searching your notes… ${Math.round((Date.now() - started) / 1000)}s`;
  }, 1000);

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: sessionId, use_web: $("use-web").checked }),
    });
    thinking.remove();
    if (res.status === 401) {
      startSignIn("Your session expired. Please sign in again.");
      return;
    }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      addError(typeof body.detail === "string" ? body.detail : "Something went wrong. Please try again.");
      if (res.status === 429 || res.status === 503) refreshQuota();
      return;
    }
    sessionId = body.session_id;
    addAssistant(body);
    showQuota(body.quota);
  } catch (e) {
    thinking.remove();
    addError("Couldn't reach the server. Check your connection and try again.");
  } finally {
    clearInterval(timer);
    busy = false;
    $("send").disabled = false;
    $("input").focus();
  }
}

async function newChat() {
  const old = sessionId;
  sessionId = null;
  $("log").replaceChildren();
  $("chips").hidden = false;
  if (old) fetch(`/sessions/${encodeURIComponent(old)}`, { method: "DELETE" }).catch(() => {});
  $("input").focus();
}

async function signOut() {
  await fetch("/auth/logout", { method: "POST" }).catch(() => {});
  location.reload();
}

// ---------------------------------------------------------------- tabs + "How to use" guide

const TABS = ["chat", "guide"];

function selectTab(name, focus) {
  for (const t of TABS) {
    const on = t === name;
    $(`tab-${t}`).setAttribute("aria-selected", String(on));
    $(`tab-${t}`).tabIndex = on ? 0 : -1;
    $(`panel-${t}`).hidden = !on;
  }
  if (focus) $(`tab-${name}`).focus();
  try {
    history.replaceState(null, "", name === "guide" ? "#how-to-use" : location.pathname + location.search);
  } catch (e) {
    /* the hash is a convenience only */
  }
}

function initTabs() {
  for (const t of TABS) $(`tab-${t}`).addEventListener("click", () => selectTab(t));
  $("tablist-keys").addEventListener("keydown", (e) => {
    const i = TABS.findIndex((t) => $(`tab-${t}`).getAttribute("aria-selected") === "true");
    const next = { ArrowRight: (i + 1) % TABS.length, ArrowLeft: (i + TABS.length - 1) % TABS.length, Home: 0, End: TABS.length - 1 }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    selectTab(TABS[next], true);
  });
  for (const link of document.querySelectorAll("[data-goto]")) link.addEventListener("click", () => selectTab(link.dataset.goto));
  // "Use" buttons put an example into the message box (they are only visible when signed in)
  for (const b of document.querySelectorAll(".try")) {
    b.addEventListener("click", () => {
      selectTab("chat");
      $("input").value = b.dataset.prompt;
      $("input").focus();
    });
  }
  selectTab(location.hash === "#how-to-use" ? "guide" : "chat");
}

// Numbers and availability in the guide come from the server's real settings, so it never goes stale.
function fillGuide() {
  const up = (config && config.uploads) || {};
  const limits = (config && config.limits) || {};
  const values = {
    max_mb: up.max_mb,
    max_pages: up.max_pages,
    max_files: up.max_files,
    ttl_minutes: up.ttl_minutes,
    daily_web_cap: limits.daily_web_cap,
    max_message_chars: limits.max_message_chars,
    daily_messages: dailyMessages !== null ? dailyMessages : limits.daily_user_cap,
  };
  for (const node of document.querySelectorAll("[data-fill]")) {
    const v = values[node.dataset.fill];
    if (v !== undefined && v !== null) node.textContent = String(v);
  }
  if (!config) return; // keep the defaults written in the page if the config couldn't be loaded
  const web = Boolean(config.web_search);
  const uploads = Boolean(config.uploads);
  for (const n of document.querySelectorAll(".if-web")) n.hidden = !web;
  for (const n of document.querySelectorAll(".if-no-web")) n.hidden = web;
  for (const n of document.querySelectorAll(".if-uploads")) n.hidden = !uploads;
}

// ---------------------------------------------------------------- config, uploads, web toggle

let config = null;

async function loadConfig() {
  try {
    config = await (await fetch("/auth/config")).json();
  } catch (e) {
    config = null;
  }
  fillGuide();
}

function setupExtras() {
  $("web-toggle").hidden = !(config && config.web_search);
  const up = config && config.uploads;
  $("files").hidden = !up;
  if (!up) return;
  $("files-note").textContent =
    `PDF, TXT or Markdown · up to ${up.max_mb} MB each · up to ${up.max_files} files. ` +
    `Private to you, searched together with the demo notes, and deleted when you sign out or after ` +
    `${up.ttl_minutes} minutes of inactivity.`;
  loadFiles();
}

function formatSize(bytes) {
  return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

async function loadFiles() {
  let data;
  try {
    const res = await fetch("/uploads");
    if (res.status === 401) return startSignIn("Your session expired. Please sign in again.");
    if (!res.ok) return;
    data = await res.json();
  } catch (e) {
    return;
  }
  $("files-summary").textContent = data.files.length ? `Your files (${data.files.length})` : "Your files";
  const list = $("file-list");
  list.replaceChildren();
  for (const f of data.files) {
    const li = el("li");
    li.append(el("span", "name", f.name), el("span", "info", `${formatSize(f.size_bytes)} · ${f.chunks} sections`));
    const del = el("button", "ghost", "Delete");
    del.type = "button";
    del.addEventListener("click", async () => {
      del.disabled = true;
      await fetch(`/uploads/${encodeURIComponent(f.id)}`, { method: "DELETE" }).catch(() => {});
      loadFiles();
    });
    li.append(del);
    list.append(li);
  }
}

async function uploadFiles(files) {
  const status = $("upload-status");
  for (const file of files) {
    status.className = "status";
    status.textContent = `Processing ${file.name}… (this can take a few seconds)`;
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch("/uploads", { method: "POST", body: form });
      const body = await res.json().catch(() => ({}));
      if (res.status === 401) return startSignIn("Your session expired. Please sign in again.");
      if (!res.ok) {
        status.className = "status error";
        status.textContent = `${file.name}: ${typeof body.detail === "string" ? body.detail : "upload failed"}`;
        continue;
      }
      status.textContent =
        `${file.name} added (${body.chunks} sections).` + (body.warnings && body.warnings.length ? ` Note: ${body.warnings[0]}` : "");
    } catch (e) {
      status.className = "status error";
      status.textContent = `${file.name}: couldn't reach the server.`;
    }
  }
  await loadFiles();
}

function initUploads() {
  const input = $("file-input");
  const zone = $("dropzone");
  $("pick").addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    uploadFiles(Array.from(input.files));
    input.value = "";
  });
  for (const type of ["dragenter", "dragover"]) {
    zone.addEventListener(type, (e) => {
      e.preventDefault();
      zone.classList.add("over");
    });
  }
  for (const type of ["dragleave", "drop"]) {
    zone.addEventListener(type, (e) => {
      e.preventDefault();
      zone.classList.remove("over");
    });
  }
  zone.addEventListener("drop", (e) => uploadFiles(Array.from(e.dataTransfer.files)));
}

// ---------------------------------------------------------------- sign-in (Google)

function loadGoogle() {
  return new Promise((resolve, reject) => {
    if (window.google && window.google.accounts) return resolve();
    const s = document.createElement("script");
    s.src = "https://accounts.google.com/gsi/client";
    s.async = true;
    s.defer = true;
    s.onload = resolve;
    s.onerror = reject;
    document.head.append(s);
  });
}

async function onCredential(response) {
  const msg = $("signin-msg");
  msg.textContent = "Signing you in…";
  try {
    const res = await fetch("/auth/google", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ credential: response.credential }),
    });
    if (res.ok) {
      location.reload();
      return;
    }
    const body = await res.json().catch(() => ({}));
    msg.textContent = typeof body.detail === "string" ? body.detail : "Sign-in failed. Please try again.";
  } catch (e) {
    msg.textContent = "Couldn't reach the server. Check your connection and try again.";
  }
}

async function startSignIn(message) {
  showView("signin");
  $("signin-msg").textContent = message || "Access is limited to invited reviewers.";
  if (!config) await loadConfig();
  const cfg = config;
  if (!cfg || cfg.auth_mode !== "google" || !cfg.google_client_id) {
    $("signin-msg").textContent = "Sign-in isn't available right now.";
    return;
  }
  try {
    await loadGoogle();
    $("g-signin").replaceChildren();
    window.google.accounts.id.initialize({
      client_id: cfg.google_client_id,
      callback: onCredential,
      auto_select: false,
      cancel_on_tap_outside: true,
    });
    window.google.accounts.id.renderButton($("g-signin"), { theme: "outline", size: "large", text: "signin_with", shape: "pill" });
  } catch (e) {
    $("signin-msg").textContent = "Couldn't load Google sign-in. Check your connection and try again.";
  }
}

async function init() {
  for (const text of EXAMPLES) {
    const b = el("button", "chip", text);
    b.type = "button";
    b.addEventListener("click", () => send(text));
    $("chips").append(b);
  }
  $("form").addEventListener("submit", (e) => {
    e.preventDefault();
    send($("input").value);
  });
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send($("input").value);
    }
  });
  $("new-chat").addEventListener("click", newChat);
  $("signout").addEventListener("click", signOut);
  initUploads();
  initTabs();
  await loadConfig();

  try {
    const res = await fetch("/auth/me");
    if (res.ok) {
      const me = await res.json();
      $("who-email").textContent = me.auth_mode === "dev" ? "local dev mode" : me.email || "";
      $("signout").hidden = me.auth_mode === "dev";
      showQuota(me.quota);
      showView("chat");
      setupExtras();
      $("input").focus();
      return;
    }
  } catch (e) {
    /* fall through to the sign-in view */
  }
  await startSignIn();
}

init();
