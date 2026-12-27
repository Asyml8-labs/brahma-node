// SPDX-License-Identifier: AGPL-3.0-only
// The browser device page (docs/devices.md, "Browser"). The pairing link comes from the URL
// fragment (#link=..., which the browser never sends to the server) or is pasted, and is kept in
// localStorage only when the owner ticks "Remember". The device itself runs in worker.js. It serves
// only while the tab is visible: hiding the tab sends Goodbye, showing it again reconnects, and
// closing it sends Goodbye too. The Screen Wake Lock keeps the screen on while serving, where the
// browser has it (secure contexts only).
//
// Two addresses can serve this page (docs/node-https.md). On the node's secure address (https) the page
// is a secure context: crypto.subtle, the screen wake lock, and wss:// back to the same origin (worker.js
// picks the scheme). On the plain address (http on the LAN) it works as before and shows a quiet link to
// the secure address when this device can reach it, or a plain message saying why not.
import { parseLink } from "/brahma/host/attach.js";

const KEY = "brahma.device.link";
const SECURE = location.protocol === "https:";
const PROBE_MS = 5000;
const EMPTY_MS = 15000;            // serving this long with no experts: say so
const MB = 2 ** 20;
const $ = (id) => document.getElementById(id);
const STATES = { idle: "Not started", connecting: "Connecting", serving: "Serving", waiting: "Reconnecting",
                 disconnected: "Disconnected", stopped: "Stopped", refused: "Refused by the node (unpaired or revoked)",
                 "wrong key": "This link's key does not match the node", paused: "Paused while the tab is hidden" };

let worker = null, wake = null, wanted = false, linkText = "", secureUrl = null, empty = 0;

function defaultBudget() {
  const ua = navigator.userAgent;
  if (/iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1)) return "300";
  if (/Android/.test(ua)) return "500";
  return "1024";
}

function storage() {
  try { return window.localStorage; } catch { return null; }   // blocked in some private modes
}

function readLink() {
  const h = new URLSearchParams(location.hash.slice(1)).get("link");
  if (h) {
    history.replaceState(null, "", location.pathname);      // the key leaves the address bar at once
    return h;
  }
  const s = storage();
  return (s && s.getItem(KEY)) || "";
}

function show(link) {
  let parsed = null;
  try { parsed = link ? parseLink(link) : null; } catch { parsed = null; }
  $("pair").hidden = !!parsed;
  $("ready").hidden = !parsed;
  if (parsed) { $("device").textContent = parsed.name || parsed.device_id; $("node").textContent = String(parsed.node_id); }
  return parsed;
}

function size(b) {
  if (b >= 1024 * MB) return `${(b / (1024 * MB)).toFixed(1)} GB`;
  if (b >= MB) return `${Math.round(b / MB)} MB`;
  return b ? `${Math.ceil(b / 1024)} KB` : "0 MB";
}

function explain(s) {
  if (s.state === "wrong key") return "This node does not hold this link's key. Pair this browser again on the node it belongs to.";
  if (s.state === "refused") {
    return s.error === "revoked" ? "The node revoked this device. Pair again with brahma device pair."
      : `The node refused this device${s.error ? `: ${s.error}` : ""}. Pair again with brahma device pair.`;
  }
  return "";
}

function render(s) {
  if (s.state === "stopped" && wanted && document.visibilityState === "hidden") s = { ...s, state: "paused" };
  $("state").textContent = (STATES[s.state] || s.state) + (s.error && !STATES[s.state] ? `: ${s.error}` : "");
  if (s.experts !== undefined) $("experts").textContent = String(s.experts);
  if (s.state !== "serving" || s.experts) { clearTimeout(empty); empty = 0; $("empty").hidden = true; }
  else empty ||= setTimeout(() => { $("empty").hidden = false; }, EMPTY_MS);
  if (s.items !== undefined) $("calls").textContent = String(s.items);
  if (s.p50_ms !== undefined && s.p50_ms !== null) $("p50").textContent = `${s.p50_ms.toFixed(1)} ms`;
  // in memory the weights are FP32: twice the FP16 payload the node counts against the budget
  if (s.held_bytes !== undefined) $("weights").textContent = `${size(2 * s.held_bytes)} of ${size(2 * s.budget_bytes)}`;
  if (s.crypto) $("crypto").textContent = s.crypto === "subtle" ? "the browser's (crypto.subtle)" : "built into the page (plain JS)";
  if (s.state === "refused" || s.state === "wrong key") { $("error").textContent = explain(s); wanted = false; buttons(); }
}

async function keepAwake() {
  if (!("wakeLock" in navigator)) {
    $("wake-note").textContent = "This browser cannot keep the screen on from a page served over the network. "
      + (secureUrl ? "Open the secure page (link below) to keep it on, or set " : "Set ")
      + "the screen to stay on while you serve, or the tab stops when the screen locks.";
    return;
  }
  if (wake) return;
  try {
    wake = await navigator.wakeLock.request("screen");
    $("wake").textContent = "Yes";
    $("wake-note").textContent = "The screen stays on while this tab serves.";
    wake.addEventListener("release", () => { wake = null; $("wake").textContent = "No"; });
  } catch {
    $("wake").textContent = "Not allowed by this browser";
    $("wake-note").textContent = "The screen may lock and stop this tab.";
  }
}

function start() {
  if (!worker) {
    worker = new Worker("/brahma/host/worker.js", { type: "module" });
    worker.onmessage = (ev) => render(ev.data);
  }
  $("error").textContent = "";
  worker.postMessage({ cmd: "start", link: linkText, budgetMB: Number($("budget").value),
                       appVersion: document.body.dataset.version || "", deviceModel: navigator.platform || "browser" });
  keepAwake();
}

function pause(reason) {
  if (worker) worker.postMessage({ cmd: "stop", reason });
  if (wake) wake.release().catch(() => {});
}

function buttons() {
  $("start").hidden = wanted;
  $("stop").hidden = !wanted;
  $("forget").hidden = !linkText;
}

function remember() {
  const s = storage();
  if (!s) return;
  if ($("remember").checked && show(linkText)) s.setItem(KEY, linkText); else s.removeItem(KEY);
}

$("budget").value = defaultBudget();
linkText = readLink();
show(linkText);
{ const s = storage(); $("remember").checked = !!(s && s.getItem(KEY)); }
buttons();

$("link").addEventListener("change", () => {
  linkText = $("link").value.trim(); $("link").value = ""; show(linkText); buttons(); secureHref();
});
$("start").addEventListener("click", () => {
  if (!show(linkText)) { $("state").textContent = "Paste a valid brahma-attach:// link first"; return; }
  remember();
  wanted = true; buttons(); start();
});
$("stop").addEventListener("click", () => { wanted = false; buttons(); pause("stopped by the owner"); });
$("forget").addEventListener("click", () => {
  wanted = false; pause("unpaired in this browser");
  const s = storage();
  if (s) s.removeItem(KEY);
  linkText = ""; $("remember").checked = false; show(""); buttons(); secureHref();
  $("state").textContent = "Forgotten";
});
$("remember").addEventListener("change", remember);
$("budget").addEventListener("change", () => { if (wanted && document.visibilityState === "visible") start(); });
document.addEventListener("visibilitychange", () => {
  if (!wanted) return;
  if (document.visibilityState === "hidden") { pause("tab hidden"); render({ state: "stopped" }); }
  else start();
});
window.addEventListener("pagehide", () => { if (wanted) pause("page closed"); });
window.addEventListener("hashchange", () => {        // a link opened in a tab that already shows this page
  const h = new URLSearchParams(location.hash.slice(1)).get("link");
  if (!h) return;
  history.replaceState(null, "", location.pathname);
  if (wanted) { wanted = false; pause("paired again"); }
  linkText = h; show(linkText); buttons(); secureHref();
});

// -- the secure address (plain page only) ---------------------------------------------------------
function secureHref() {
  let ok = false;
  try { ok = !!parseLink(linkText); } catch { ok = false; }
  if (secureUrl) $("secure-link").href = secureUrl + (ok ? `#link=${encodeURIComponent(linkText)}` : "");
}

function secureProblem(text, rebind, domain) {
  $("secure-message").textContent = text;
  $("rebind-help").hidden = !rebind;
  $("rebind-domain").textContent = domain || "the node domain";
  for (const el of document.querySelectorAll(".rebind-domain")) el.textContent = domain || "domain";
  $("secure-problem").hidden = false;
}

async function checkSecure() {
  let info;
  try {
    const r = await fetch("/brahma/host/info", { cache: "no-store" });
    info = (await r.json()).secure;
  } catch {
    return;                                                     // an older node: nothing to offer
  }
  if (!info || info.state === "off") return;
  if (info.state !== "ok") {
    if (info.message) secureProblem(info.message, false, info.domain);
    return;
  }
  const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), PROBE_MS);
  try {
    await fetch(`${info.origin}/brahma/host/ping`, { mode: "no-cors", cache: "no-store", signal: ctl.signal });
    secureUrl = info.url;
    secureHref();
    $("secure").hidden = false;
  } catch {
    secureProblem(`This device could not reach the node's secure address (${info.name}). Most often the router's `
      + "DNS rebinding protection blocks names that point to home addresses. This page keeps working.", true, info.domain);
  } finally {
    clearTimeout(t);
  }
}

if (!SECURE) checkSecure();
