// Run with: cd tests/frontend && npm install && npm test
// Real-DOM test of the "How to use" tab (jsdom): runs the page's actual HTML + app.js with a mocked fetch.
const { JSDOM } = require("jsdom"); // devDependency, see package.json
const fs = require("fs");
const ROOT = require("path").join(__dirname, "..", "..", "api", "static");
const html = fs.readFileSync(`${ROOT}/index.html`, "utf8").replace(/<script[^>]*src=[^>]*><\/script>/, "");
const js = fs.readFileSync(`${ROOT}/app.js`, "utf8");

let passed = 0, failed = 0;
const check = (name, cond) => { cond ? passed++ : (failed++, console.log("  FAIL:", name)); };

async function load({ url = "http://localhost:8000/", routes }) {
  const dom = new JSDOM(html, { url, runScripts: "outside-only", pretendToBeVisual: true });
  const w = dom.window;
  const errors = [];
  w.addEventListener("error", (e) => errors.push(String(e.message)));
  w.scrollTo = () => {};
  w.fetch = async (u) => {
    const r = routes[String(u).split("?")[0]];
    if (r instanceof Error) throw r;
    if (!r) return { ok: false, status: 404, json: async () => ({}) };
    return { ok: r.status < 400, status: r.status, json: async () => r.body };
  };
  w.eval(js);
  await new Promise((r) => setTimeout(r, 80));
  return { w, d: w.document, errors };
}
const key = (w, el, k) => el.dispatchEvent(new w.KeyboardEvent("keydown", { key: k, bubbles: true }));
const txt = (d, sel) => [...d.querySelectorAll(sel)].map((n) => n.textContent);
const selected = (d) => ["chat", "guide"].find((t) => d.getElementById(`tab-${t}`).getAttribute("aria-selected") === "true");

const FULL_CONFIG = {
  auth_mode: "dev", google_client_id: null, web_search: true,
  uploads: { max_files: 3, max_mb: 7, max_pages: 80, ttl_minutes: 45, extensions: [".pdf", ".txt", ".md"] },
  limits: { daily_user_cap: 25, daily_web_cap: 4, max_message_chars: 900 },
};
const ME = { email: "dev@localhost", auth_mode: "dev", quota: { used: 2, limit: 12, remaining: 10, resets_in_seconds: 100 } };

(async () => {
  console.log("A) signed in, web search + uploads enabled");
  {
    const { w, d, errors } = await load({ routes: { "/auth/config": { status: 200, body: FULL_CONFIG }, "/auth/me": { status: 200, body: ME }, "/uploads": { status: 200, body: { files: [] } } } });
    check("opens on the Chat tab", selected(d) === "chat" && !d.getElementById("panel-chat").hidden && d.getElementById("panel-guide").hidden);
    check("signed-in flag is set (shows the Use buttons)", d.body.dataset.signedIn === "1");
    d.getElementById("tab-guide").click();
    check("clicking How to use shows the guide and hides chat", selected(d) === "guide" && !d.getElementById("panel-guide").hidden && d.getElementById("panel-chat").hidden);
    check("aria + roving tabindex follow the selection", d.getElementById("tab-guide").tabIndex === 0 && d.getElementById("tab-chat").tabIndex === -1);
    check("URL hash is updated for deep links", w.location.hash === "#how-to-use");
    const filled = Object.fromEntries([...d.querySelectorAll("[data-fill]")].map((n) => [n.dataset.fill, n.textContent]));
    check("max_mb filled", filled.max_mb === "7");
    check("max_pages filled", filled.max_pages === "80");
    check("max_files filled", filled.max_files === "3");
    check("ttl_minutes filled", filled.ttl_minutes === "45");
    check("daily_web_cap filled", filled.daily_web_cap === "4");
    check("max_message_chars filled", filled.max_message_chars === "900");
    check("daily_messages filled from the user's quota", filled.daily_messages === "12");
    check("web section shown, 'not enabled' note hidden", d.querySelector(".if-web").hidden === false && d.querySelector(".if-no-web").hidden === true);
    check("upload guidance shown", [...d.querySelectorAll(".if-uploads")].every((n) => n.hidden === false));
    // keyboard navigation on the tablist
    const tablist = d.getElementById("tablist-keys");
    key(w, tablist, "ArrowLeft");
    check("ArrowLeft wraps to Chat", selected(d) === "chat");
    key(w, tablist, "ArrowRight");
    check("ArrowRight goes to the guide", selected(d) === "guide");
    key(w, tablist, "Home");
    check("Home selects the first tab", selected(d) === "chat");
    key(w, tablist, "End");
    check("End selects the last tab", selected(d) === "guide");
    key(w, tablist, "x");
    check("other keys do nothing", selected(d) === "guide");
    // the 'Use' buttons
    d.querySelector(".try").click();
    check("a Use button switches to Chat and fills the message box", selected(d) === "chat" && d.getElementById("input").value === d.querySelector(".try").dataset.prompt);
    check("every example button carries a prompt", [...d.querySelectorAll(".try")].every((b) => b.dataset.prompt && b.dataset.prompt.length > 5));
    check("no script errors", errors.length === 0);
    if (errors.length) console.log("   errors:", errors);
  }

  console.log("A2) signed OUT: the public config supplies the daily limit");
  {
    const { d } = await load({ routes: { "/auth/config": { status: 200, body: FULL_CONFIG }, "/auth/me": { status: 401, body: {} } } });
    check("daily limit comes from the public config before sign-in", txt(d, '[data-fill="daily_messages"]')[0] === "25");
    check("signed-out guide shows the real file limit too", txt(d, '[data-fill="max_mb"]')[0] === "7");
  }

  console.log("B) web search and uploads NOT available");
  {
    const cfg = { ...FULL_CONFIG, web_search: false, uploads: null };
    const { d } = await load({ routes: { "/auth/config": { status: 200, body: cfg }, "/auth/me": { status: 200, body: ME } } });
    check("web block hidden, 'not turned on' note visible", d.querySelector(".if-web").hidden === true && d.querySelector(".if-no-web").hidden === false);
    check("upload sections hidden", [...d.querySelectorAll(".if-uploads")].every((n) => n.hidden === true));
    check("the web toggle in the chat is hidden too", d.getElementById("web-toggle").hidden === true && d.getElementById("files").hidden === true);
  }

  console.log("C) not signed in, config unreachable");
  {
    const { w, d, errors } = await load({ routes: { "/auth/config": new Error("offline"), "/auth/me": { status: 401, body: {} } } });
    check("sign-in panel is shown on the Chat tab", !d.getElementById("signin").hidden && selected(d) === "chat");
    check("no signed-in flag, so the Use buttons stay hidden", d.body.dataset.signedIn === undefined);
    check("without config: no web claims, uploads hidden, defaults kept", d.querySelector(".if-web").hidden === true && d.querySelector(".if-no-web").hidden === false && d.querySelector("#g-upload").hidden === true);
    check("defaults stay in the numbers", txt(d, '[data-fill="daily_messages"]')[0] === "30");
    d.querySelector('[data-goto="guide"]').click();
    check("the sign-in panel links to the guide", selected(d) === "guide" && !d.getElementById("panel-guide").hidden);
    check("no script errors", errors.length === 0);
  }

  console.log("D) deep link");
  {
    const { d } = await load({ url: "http://localhost:8000/#how-to-use", routes: { "/auth/config": { status: 200, body: FULL_CONFIG }, "/auth/me": { status: 401, body: {} } } });
    check("opening #how-to-use lands on the guide even when signed out", selected(d) === "guide" && !d.getElementById("panel-guide").hidden);
  }

  console.log(`\n${passed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
})();
