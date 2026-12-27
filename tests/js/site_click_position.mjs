// SPDX-License-Identifier: AGPL-3.0-only
// site/analytics.js in headless Chromium: a click at a known point on a scrolled page is recorded with
// x as a share of the viewport width and y as a share of the page height. Prints "ok" or throws.
// Run by tests/test_site_analytics.py; exits 3 when Playwright is not installed.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require("playwright")); } catch (e) { process.exit(3); }

const SITE = path.resolve(path.dirname(new URL(import.meta.url).pathname), "../../site");
const batches = [];
const page = `<!doctype html><meta name="viewport" content="width=device-width">
<body style="margin:0"><div style="height:3000px;position:relative">
<button id="b" style="position:absolute;left:250px;top:1500px;width:100px;height:40px">Go</button></div>
<script src="/analytics.js" data-endpoint="https://example.invalid" data-key="k"></script></body>`;
const server = http.createServer((req, res) => {
  if (req.method === "POST") {
    let body = ""; req.on("data", (c) => (body += c));
    req.on("end", () => { batches.push(JSON.parse(body)); res.writeHead(204, { "Access-Control-Allow-Origin": "*" }); res.end(); });
    return;
  }
  if (req.method === "OPTIONS") {
    res.writeHead(204, { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*", "Access-Control-Allow-Methods": "POST" });
    return res.end();
  }
  if (req.url === "/analytics.js") { res.writeHead(200, { "Content-Type": "text/javascript" }); return res.end(fs.readFileSync(path.join(SITE, "analytics.js"))); }
  res.writeHead(200, { "Content-Type": "text/html" }); res.end(page);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const origin = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch();
try {
  const ctx = await browser.newContext({
    viewport: { width: 1000, height: 800 },
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36",
  });
  // A person's browser for the tracker: local previews send only with a8_debug, to the a8_endpoint stand-in.
  await ctx.addInitScript((o) => {
    Object.defineProperty(navigator, "webdriver", { get: () => false });
    localStorage.setItem("a8_debug", "1"); localStorage.setItem("a8_endpoint", o);
  }, origin);
  const p = await ctx.newPage();
  await p.goto(origin + "/");
  await p.evaluate(() => window.scrollTo(0, 1200));
  await p.waitForTimeout(100);
  await p.mouse.click(300, 320);                                // the button's middle: page y = 1200 + 320
  await p.close({ runBeforeUnload: true });                   // pagehide flushes the queue
  for (let i = 0; i < 40 && !batches.some((b) => b.p.events.some((e) => e.n === "click")); i++) await new Promise((r) => setTimeout(r, 100));
  const clicks = batches.flatMap((b) => b.p.events).filter((e) => e.n === "click");
  if (clicks.length !== 1) throw new Error("expected one click, got " + JSON.stringify(batches));
  const x = clicks[0].x;
  const want = { x: 0.3, y: Math.round((1520 / 3000) * 1000) / 1000 };
  if (x.x !== want.x || x.y !== want.y || x.text !== "Go") throw new Error("got " + JSON.stringify(x) + ", want " + JSON.stringify(want));
  process.stdout.write("ok");
} finally {
  await browser.close(); server.close();
}
