// PersistentLLM page sender.
// On the keyboard shortcut: read the app's needs-you list, ignore every tab whose URL isn't
// on that list, send the page's title, URL and visible text to the app on 127.0.0.1, then
// open the next waiting page in a new tab.

const DEFAULT_PORT = 8765;
const MAX_TEXT = 2000000; // the app rejects larger pages

const TRACKING_EXACT = new Set([
  "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid", "igsh",
  "yclid", "srsltid", "twclid", "ttclid", "_hsenc", "_hsmi", "mkt_tok", "vero_id",
  "wickedid", "oly_enc_id", "oly_anon_id", "rb_clickid", "s_cid", "ref_src", "ref_url",
  "spm", "scm"
]);
const TRACKING_PREFIXES = ["utm_", "pk_", "mtm_", "hsa_", "mc_", "ga_"];

function isTracking(name) {
  const low = name.toLowerCase();
  return TRACKING_EXACT.has(low) || TRACKING_PREFIXES.some((p) => low.startsWith(p));
}

// Same rules as persistentllm/matching.py: ignore scheme, www., trailing slash, fragment,
// tracking parameters and query order.
function urlParts(raw) {
  let u;
  try {
    u = new URL(raw);
  } catch (e) {
    return null;
  }
  if (u.protocol !== "http:" && u.protocol !== "https:") return null;
  let host = u.hostname.toLowerCase().replace(/\.$/, "").replace(/^www\./, "");
  if (u.port && u.port !== "80" && u.port !== "443") host += ":" + u.port;
  let path = u.pathname || "";
  if (path.length > 1) path = path.replace(/\/+$/, "");
  if (path === "/") path = "";
  if (host === "reddit.com" || host.endsWith(".reddit.com")) {
    // The title after a Reddit thread id is optional.
    const thread = path.match(/^(\/r\/[^/]+\/comments\/[^/]+)\/[^/]+$/i);
    if (thread) path = thread[1];
  }
  const pairs = [];
  for (const [k, v] of u.searchParams.entries()) {
    if (!isTracking(k)) pairs.push([k, v]);
  }
  pairs.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  const query = pairs.map(([k, v]) => encodeURIComponent(k) + "=" + encodeURIComponent(v)).join("&");
  return { host, path, query };
}

function canonicalUrl(raw) {
  const p = urlParts(raw);
  return p ? p.host + p.path + (p.query ? "?" + p.query : "") : String(raw || "").trim();
}

// Could opening `listed` have ended at `opened`? The same page, or a post in that thread.
function looseMatch(opened, listed) {
  const a = urlParts(opened);
  const b = urlParts(listed);
  if (!a || !b || a.host !== b.host || a.query !== b.query) return false;
  if (a.path === b.path) return true;
  return !!b.path && a.path.startsWith(b.path) && /^\/post-\d+$/.test(a.path.slice(b.path.length));
}

function findOnList(url, pages) {
  const key = canonicalUrl(url);
  const exact = pages.find((p) => canonicalUrl(p.url) === key);
  if (exact) return exact;
  const loose = pages.filter((p) => looseMatch(url, p.url));
  return loose.length === 1 ? loose[0] : null;
}

async function settings() {
  const data = await chrome.storage.local.get({ port: DEFAULT_PORT, token: "" });
  return { port: Number(data.port) || DEFAULT_PORT, token: String(data.token || "") };
}

function showBadge(text, color) {
  chrome.action.setBadgeBackgroundColor({ color });
  chrome.action.setBadgeText({ text });
  setTimeout(() => chrome.action.setBadgeText({ text: "" }), 4000);
}

async function captureActiveTab() {
  const { port, token } = await settings();
  if (!token) {
    showBadge("pair", "#b00020");
    return;
  }
  let pages;
  try {
    const r = await fetch(`http://127.0.0.1:${port}/needs`, {
      headers: { "X-PersistentLLM-Token": token }
    });
    if (r.status === 401 || r.status === 403) {
      showBadge("pair", "#b00020");
      return;
    }
    if (!r.ok) {
      showBadge("!", "#b00020");
      return;
    }
    pages = (await r.json()).pages || [];
  } catch (e) {
    showBadge("off", "#666666");
    return;
  }
  if (!pages.length) {
    showBadge("0", "#666666"); // connected, but nothing is waiting
    return;
  }

  const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (!tab || tab.id == null) {
    showBadge("n/a", "#666666");
    return;
  }
  let tabUrl = tab.url || "";
  if (!tabUrl) {
    try {
      const res = await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: () => location.href
      });
      tabUrl = (res && res[0] && res[0].result) || "";
    } catch (e) {
      showBadge("n/a", "#666666"); // a page Chrome doesn't let extensions read
      return;
    }
  }
  if (!findOnList(tabUrl, pages)) { // nothing is read or sent from a tab that isn't on the list
    showBadge("n/a", "#666666");
    return;
  }

  let page;
  try {
    const res = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => ({
        title: document.title || "",
        url: location.href,
        text: document.body ? (document.body.innerText || "") : ""
      })
    });
    page = res && res[0] && res[0].result;
  } catch (e) {
    showBadge("!", "#b00020");
    return;
  }
  if (!page || !page.text) {
    showBadge("empty", "#b00020");
    return;
  }
  const text = page.text.length > MAX_TEXT ? page.text.slice(0, MAX_TEXT) : page.text;
  let body;
  try {
    const r = await fetch(`http://127.0.0.1:${port}/capture`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-PersistentLLM-Token": token },
      body: JSON.stringify({ url: page.url, title: page.title, text })
    });
    body = await r.json().catch(() => ({}));
    if (!r.ok || !body.ok) {
      showBadge("!", "#b00020");
      return;
    }
  } catch (e) {
    showBadge("off", "#666666");
    return;
  }
  showBadge("OK", "#1a7f37");
  if (body.next) await chrome.tabs.create({ url: body.next, active: true });
}

chrome.commands.onCommand.addListener((command) => {
  if (command === "capture-page") captureActiveTab();
});

chrome.action.onClicked.addListener(() => chrome.runtime.openOptionsPage());
