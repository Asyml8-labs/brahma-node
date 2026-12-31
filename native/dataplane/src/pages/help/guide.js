// SPDX-License-Identifier: AGPL-3.0-only
// Search, filters and Save as PDF for the guide. Everything happens in this page: nothing typed here is
// sent anywhere. The address keeps the filter, so /help/?os=mac&q=voice can be shared, and a help link
// can open one section with /help/#set-voice.
(() => {
  const $ = (id) => document.getElementById(id);
  const q = $("q"), picks = { os: $("os"), topic: $("topic"), level: $("level") };
  const entries = [...document.querySelectorAll(".entry")], topics = [...document.querySelectorAll(".topic")];
  const form = document.querySelector(".finder"), contents = document.querySelector(".toc details");
  const plain = (s) => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f'’]/g, "");
  const text = new Map(entries.map((e) =>
    [e, plain(`${e.textContent} ${e.dataset.words} ${e.closest(".topic").querySelector("h2").textContent}`)]));

  const reset = () => { q.value = ""; for (const el of Object.values(picks)) el.value = ""; };

  function mark(words) {
    if (!window.Highlight || !CSS.highlights) return;
    CSS.highlights.delete("found");
    const long = words.filter((w) => w.length > 1), found = new Highlight();
    if (!long.length) return;
    for (const e of entries) {
      if (e.hidden) continue;
      const walk = document.createTreeWalker(e, NodeFilter.SHOW_TEXT);
      for (let n; (n = walk.nextNode()); ) {
        const t = n.data.toLowerCase();
        for (const w of long) for (let i = t.indexOf(w); i >= 0; i = t.indexOf(w, i + w.length)) {
          const r = new Range();
          r.setStart(n, i);
          r.setEnd(n, i + w.length);
          found.add(r);
        }
      }
    }
    CSS.highlights.set("found", found);
  }

  function show() {
    const words = plain(q.value).split(/\s+/).filter(Boolean);
    const f = Object.fromEntries(Object.entries(picks).map(([k, el]) => [k, el.value]));
    let n = 0;
    for (const e of entries) {
      const ok = (!f.os || e.dataset.os.split(" ").includes(f.os)) && (!f.level || e.dataset.level === f.level) &&
        (!f.topic || e.closest(".topic").dataset.topic === f.topic) && words.every((w) => text.get(e).includes(w));
      e.hidden = !ok;
      n += ok;
      document.querySelector(`.toc a[href="#${e.id}"]`).parentElement.hidden = !ok;
      for (const d of e.querySelectorAll("details")) d.open = ok && words.some((w) => plain(d.textContent).includes(w));
    }
    for (const t of topics) {
      t.hidden = !t.querySelector(".entry:not([hidden])");
      document.querySelector(`[data-toc="${t.dataset.topic}"]`).hidden = t.hidden;
    }
    const says = Object.values(picks).filter((el) => el.value).map((el) => el.selectedOptions[0].textContent);
    if (words.length) says.push(`“${q.value.trim()}”`);
    $("count").textContent = says.length ? `${n} of ${entries.length} sections` : `${entries.length} sections`;
    $("clear").hidden = !says.length;
    $("none").hidden = n > 0;
    $("pdf").disabled = !n;
    $("printed").textContent = `${$("printed").dataset.from} · ${says.join(", ") || "the whole guide"}`;
    mark(words);
  }

  function changed() {
    show();
    const p = new URLSearchParams();
    if (q.value.trim()) p.set("q", q.value.trim());
    for (const [k, el] of Object.entries(picks)) if (el.value) p.set(k, el.value);
    history.replaceState(null, "", location.pathname + (`${p}` ? `?${p}` : ""));
  }

  // A link to a section works whatever the filter hides.
  function goTo() {
    const e = document.getElementById(location.hash.slice(1));
    if (!e || !e.matches(".entry,.topic")) return;
    if (e.hidden) {
      reset();
      show();
      history.replaceState(null, "", location.pathname + location.hash);
    }
    e.scrollIntoView();
  }

  // The print holds what the filter shows, with every option list open and every picture loaded.
  let shut = [];
  addEventListener("beforeprint", () => {
    shut = [...document.querySelectorAll(".entry:not([hidden]) details:not([open])")];
    for (const d of shut) d.open = true;
  });
  addEventListener("afterprint", () => { for (const d of shut) d.open = false; });
  $("pdf").addEventListener("click", async () => {
    const b = $("pdf"), says = b.textContent;
    b.disabled = true;
    b.textContent = "Getting pictures…";
    await Promise.all([...document.querySelectorAll(".entry:not([hidden]) img")].map((i) => {
      i.loading = "eager";
      return i.decode().catch(() => {});
    }));
    b.disabled = false;
    b.textContent = says;
    print();
  });

  form.hidden = false;
  if (innerWidth < 1000) contents.open = false;
  const sizes = () => {
    const root = document.documentElement.style, top = document.querySelector(".site-top");
    root.setProperty("--top", `${top ? top.offsetHeight : 0}px`);
    root.setProperty("--finder", getComputedStyle(form).position === "sticky" ? `${form.offsetHeight}px` : "0px");
  };
  sizes();
  addEventListener("resize", sizes);

  const start = new URLSearchParams(location.search);
  q.value = start.get("q") || "";
  for (const k in picks) if ([...picks[k].options].some((o) => o.value === start.get(k))) picks[k].value = start.get(k);
  let wait;
  q.addEventListener("input", () => { clearTimeout(wait); wait = setTimeout(changed, 120); });
  form.addEventListener("submit", (e) => { e.preventDefault(); changed(); });
  for (const el of Object.values(picks)) el.addEventListener("change", changed);
  for (const id of ["clear", "clear2"]) $(id).addEventListener("click", () => { reset(); changed(); q.focus(); });
  addEventListener("hashchange", goTo);
  show();
  if (location.hash) goTo();
})();
