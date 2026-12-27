// SPDX-License-Identifier: AGPL-3.0-only
// The notice while an agent uses the computer (src-tauri/src/computer.rs).
(() => {
  "use strict";
  const T = window.__TAURI__, $ = (id) => document.getElementById(id);
  let told = false;
  function render(u) {
    if (!u) return;
    $("what").textContent = u.asking ? `${u.who} has a question for you`
      : u.app ? `${u.who} is using ${u.app}` : `${u.who} is using this computer`;
    $("more").textContent = u.keys ? `Stop it with ${u.keys}` : "";
    $("answer").hidden = !u.asking;
  }
  $("answer").addEventListener("click", () => T.core.invoke("computer_answer"));
  $("stop").addEventListener("click", async () => {
    $("stop").disabled = true;
    try { await T.core.invoke("computer_stop"); } catch (e) { $("more").textContent = `Could not stop it: ${e}`; $("stop").disabled = false; }
  });
  T.event.listen("computer", (e) => { told = true; render(e.payload); })
    .then(() => T.core.invoke("computer")).then((u) => { if (!told) render(u); });
})();
