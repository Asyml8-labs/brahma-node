// SPDX-License-Identifier: AGPL-3.0-only
// The device runs here, off the page's main thread, so computing an expert never blocks the page.
// The page posts {cmd: "start", link, budgetMB, appVersion, deviceModel} and {cmd: "stop", reason};
// the worker posts back status objects. The WebSocket goes to the origin that served this file,
// which is the parent's attach port (docs/attach-protocol.md).
import { AttachClient } from "./client.js";

let client = null;

self.onmessage = async (ev) => {
  const m = ev.data || {};
  if (m.cmd === "start") {
    if (client) await client.stop("restarting");
    const proto = self.location.protocol === "https:" ? "wss:" : "ws:";
    const c = client = new AttachClient(m.link, {
      url: `${proto}//${self.location.host}/brahma/attach/v1`,
      budgetMB: m.budgetMB, appVersion: m.appVersion || "", deviceModel: m.deviceModel || "browser",
      platform: "browser", onStatus: (s) => self.postMessage(s),
    });
    c.run().catch((e) => self.postMessage({ state: c.state, error: String(e && e.message || e) }));
  } else if (m.cmd === "stop" && client) {
    const c = client;
    client = null;
    await c.stop(m.reason || "stopping");
  }
};
