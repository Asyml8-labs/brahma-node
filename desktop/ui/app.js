// SPDX-License-Identifier: AGPL-3.0-only
// The app's own screens: activation, progress, paused, failed, over the startup scene (scene.js).
// Once the node is up, the Rust side opens the node's chat page in its own window, which takes over.
(() => {
  const T = window.__TAURI__;
  const $ = (id) => document.getElementById(id);
  const screens = ["checking", "no_runtime", "needs_activation", "working", "starting", "running", "paused", "failed"];
  let pairMode = false;
  let shownLink = null;

  function show(phase) {
    for (const s of screens) $(s).hidden = s !== phase;
  }

  function setPairMode(on) {
    pairMode = on;
    $("act-title").textContent = on ? "Pair with another device" : "Activate this computer";
    $("act-lede").textContent = on
      ? "On a device already on your account, open Settings > Add a device, and paste its link here."
      : "Paste the activation key from your Mybrahma email.";
    $("key-label").textContent = on ? "Pairing link" : "Activation key";
    $("key").placeholder = on ? "mybrahma://pair?token=…" : "MB1-…";
    $("act-go").textContent = on ? "Pair" : "Activate";
    $("nokey").hidden = on;
    $("mode").textContent = on ? "Use an activation key instead" : "Pair with another device instead";
  }

  const gb = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : (b / 1e6).toFixed(0) + " MB");

  function timeLeft(p) {
    if (!(p.rate > 0)) return "waiting for the connection";
    const s = (p.total - p.bytes) / p.rate;
    if (s < 60) return "less than a minute left";
    if (s < 5400) return "about " + plural(Math.round(s / 60), "minute") + " left";
    return "about " + plural(Math.round(s / 3600), "hour") + " left";
  }
  const plural = (n, unit) => n + " " + unit + (n === 1 ? "" : "s");

  function render(st) {
    show(st.phase);
    $("ver").textContent = "Mybrahma " + st.version;
    $("replaced").hidden = !st.replaced;
    $("replaced-text").textContent = st.replaced || "";
    const p = st.progress;
    $("dl").hidden = !p;
    $("work-bar").classList.toggle("known", !!p);
    $("work-bar").firstElementChild.style.width = p ? Math.min(99, (100 * p.bytes) / p.total) + "%" : "";
    if (p) $("dl-info").textContent = gb(p.bytes) + " of " + gb(p.total) + (p.rate > 0 ? " · " + gb(p.rate) + "/s" : "") + " · " + timeLeft(p);
    $("home").textContent = st.home;
    if (st.phase === "working") $("step").textContent = st.step;
    if (st.phase === "failed") {
      $("fail-msg").textContent = st.message;
      if (st.log) $("log").textContent = st.log;
      $("logbox").open = true;
    }
    if (st.phase === "needs_activation") {
      $("act-go").disabled = $("find-go").disabled = false;
      $("find-note").textContent = "Find it on this Wi-Fi and approve the link on both."
        + (st.find_gb ? " This computer downloads its model first, " + st.find_gb.toFixed(1) + " GB." : "");
      const n = $("notice");
      n.hidden = !st.notice;
      n.textContent = st.notice || "";
      // A link fills the form; activating still takes a press of the button.
      const key = st.link && JSON.stringify(st.link);
      if (st.link && key !== shownLink) {
        shownLink = key;
        setPairMode(st.link.kind === "pair");
        $("key").value = st.link.kind === "pair" ? st.link.link : st.link.key;
      }
    }
  }

  function log(line) {
    const pre = $("log");
    pre.textContent = (pre.textContent + line + "\n").split("\n").slice(-400).join("\n");
    pre.scrollTop = pre.scrollHeight;
  }

  if (!T) {
    show("no_runtime");
    return;
  }
  const invoke = T.core.invoke;
  let told = false;                          // a status event has come
  const listening = [
    T.event.listen("status", (e) => { told = true; render(e.payload); }),
    T.event.listen("log", (e) => log(e.payload)),
  ];

  $("act-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const value = $("key").value.trim();
    if (!value) return;
    $("act-go").disabled = true;
    $("notice").hidden = true;
    const args = { name: $("name").value.trim() || null, contribute: $("contribute").checked };
    try {
      if (pairMode) await invoke("pair", { link: value, ...args });
      else await invoke("activate", { key: value, ...args });
    } catch (err) {
      $("act-go").disabled = false;
      $("notice").textContent = String(err);
      $("notice").hidden = false;
    }
  });
  $("find-go").addEventListener("click", async () => {
    $("find-go").disabled = true;
    try { await invoke("find_devices"); } catch (err) {
      $("find-go").disabled = false;
      $("notice").textContent = String(err);
      $("notice").hidden = false;
    }
  });
  $("mode").addEventListener("click", () => setPairMode(!pairMode));
  for (const b of document.querySelectorAll(".resume")) b.addEventListener("click", () => invoke("retry"));
  $("showlog").addEventListener("click", () => invoke("show_log"));
  $("replaced-ok").addEventListener("click", () => invoke("dismiss"));

  // The first status is asked for once the events arrive, so no change is missed in between. Its answer
  // can still come after a newer event (a slow computer drawing the first frame), and is then out of date.
  Promise.all(listening).then(() => invoke("status")).then((st) => { if (!told) render(st); })
    .catch(() => { if (!told) show("checking"); });
})();
