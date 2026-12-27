// SPDX-License-Identifier: AGPL-3.0-only
// Runs the browser device's AttachClient in Node 22+ or Deno against a real parent (tests/test_devices_browser.py).
//   node tests/js/device_run.mjs '<brahma-attach link>' [budget MB] [js|subtle]
// Prints one JSON status line per change. Exit 3: refused (unknown or revoked); 4: wrong key.
// SIGTERM sends Goodbye, waits for the connection to close, and exits 0.
import * as A from "../../brahma/devices/browser/attach.js";
import { AttachClient, AuthError, Refused } from "../../brahma/devices/browser/client.js";

const [link, budget = "1", backend = "js"] = process.argv.slice(2);
const c = new AttachClient(link, {
  budgetMB: Number(budget), platform: "browser", appVersion: "test", deviceModel: "node",
  crypto: backend === "subtle" ? A.subtleCrypto(globalThis.crypto.subtle) : A.jsCrypto,
  onStatus: (s) => console.log(JSON.stringify(s, (k, v) => (typeof v === "bigint" ? String(v) : v))),
});
const running = c.run();
process.on("SIGTERM", async () => {
  await c.stop("test done");
  try { await running; } catch { /* reported below */ }
  process.exit(0);
});
try {
  await running;
} catch (e) {
  console.log(JSON.stringify({ exit: e.constructor.name, message: e.message }));
  process.exit(e instanceof Refused ? 3 : e instanceof AuthError ? 4 : 1);
}
