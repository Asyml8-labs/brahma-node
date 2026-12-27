// SPDX-License-Identifier: AGPL-3.0-only
// The browser host's attach.js against devices/fixtures/v1, as docs/attach-protocol.md
// ("Conformance") checks every port. Run: node tests/js/attach_conformance.mjs
// (or deno run --allow-read tests/js/attach_conformance.mjs). Exits non-zero on the first failure.
// Prints the Result frame for two u64 call ids above 2^53, which tests/test_devices_browser.py
// compares with Python protobuf's bytes.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as A from "../../brahma/devices/browser/attach.js";

const FIX = new URL("../../devices/fixtures/v1/", import.meta.url);
const load = (n) => JSON.parse(readFileSync(new URL(n, FIX), "utf8"));
const f32 = (h) => new Float32Array(A.unhex(h).buffer);
const ENCS = { FP32: 0, FP16: 1, INT8: 2, INT4: 3 };
const ENC_NAMES = ["FP32", "FP16", "INT8", "INT4"];
const STATUS_NAMES = ["OK", "NOT_HOSTED", "OVERLOADED"];
let checks = 0;

function ok(cond, what) {
  if (!cond) { console.error(`FAIL ${what}`); process.exit(1); }
  checks++;
}
function sameBytes(a, b) { return a.length === b.length && a.every((x, i) => x === b[i]); }
function sameF32(a, b) {
  if (a.length !== b.length) return false;
  const ua = new Uint32Array(a.buffer, a.byteOffset, a.length), ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
  return ua.every((x, i) => x === ub[i]);
}
function relL2(y, ref) {
  let d = 0, n = 0;
  for (let i = 0; i < y.length; i++) { d += (y[i] - ref[i]) ** 2; n += ref[i] ** 2; }
  return Math.sqrt(d) / Math.max(Math.sqrt(n), 1e-12);
}

// -- encodings: encoders byte-exact, decoders value-exact -------------------------------------------
const enc = load("encodings.json");
ok(enc.group === 64, "group of 64");
for (const c of enc.cases) {
  const x = f32(c.input_f32);
  const numel = c.shape.reduce((a, b) => a * b, 1);
  for (const [name, e] of Object.entries(c.encodings)) {
    ok(A.hex(A.encode(x, ENCS[name])) === e.bytes, `encode ${c.name} ${name}`);
    ok(sameF32(A.decode(A.unhex(e.bytes), ENCS[name], numel), f32(e.decoded_f32)), `decode ${c.name} ${name}`);
  }
}

// -- kernel -------------------------------------------------------------------------------------------
const k = load("kernel.json");
const raw = new Uint8Array(readFileSync(fileURLToPath(new URL(k.raw_file, FIX))));
ok(raw.length === k.size && A.hex(A.sha256(raw)) === k.sha256, "kernel.raw size and SHA-256 (JS)");
ok(A.hex(await A.subtleCrypto(globalThis.crypto.subtle).sha256(raw)) === k.sha256, "kernel.raw SHA-256 (subtle)");
const ex = new A.Expert(raw, k.hidden, k.ffn);
const numel = k.rows * k.hidden;
const BOUND = { FP32: 5e-3, FP16: 5e-3, INT8: 1.2e-2, INT4: 0.05 };
for (const [name, call] of Object.entries(k.calls)) {
  const e = ENCS[name];
  const ref = f32(call.reference_f32);
  const x = A.decode(A.unhex(call.request), e, numel);
  const y = ex.run(x);
  ok(y.every((v, i) => Math.abs(v - ref[i]) <= 1e-5 + 1e-4 * Math.abs(ref[i])), `kernel FP32 math on ${name} rows`);
  const out = A.computeItem(ex, { data: A.unhex(call.request), encoding: e, shape: [k.rows, k.hidden] });
  ok(out.encoding === e && out.shape.join() === `${k.rows},${k.hidden}`, `computeItem ${name} encoding and shape`);
  const got = A.decode(out.data, e, numel);
  const wired = A.decode(A.encode(ref, e), e, numel);            // the reference through the same encoding
  ok(relL2(got, wired) < BOUND[name], `computeItem ${name} within rel L2 ${BOUND[name]}`);
  if (name === "FP16") {
    let mx = 0, md = 0;
    for (let i = 0; i < ref.length; i++) { mx = Math.max(mx, Math.abs(ref[i])); md = Math.max(md, Math.abs(got[i] - ref[i])); }
    ok(md < 2e-3 * mx + 1e-3, "FP16 output within 2e-3*max|ref| + 1e-3");
  }
}
let threw = false;
try { A.computeItem(ex, { data: new Uint8Array(4), encoding: 0, shape: [1, 1] }); } catch (e) { threw = e instanceof A.ProtocolError; }
ok(threw, "computeItem refuses rows that are not [n, H]");

// -- crypto: link, keys, proofs, session keys and every sealed frame byte for byte -------------------
const c = load("crypto.json");
const key = A.deviceKey(c.mesh_key, c.device_id);
ok(A.hex(key) === c.device_key, "device key");
const dn = A.unhex(c.device_nonce), pn = A.unhex(c.parent_nonce);
ok(A.hex(A.parentProof(key, c.device_id, dn, pn, c.parent_node_id)) === c.parent_proof, "parent proof");
ok(A.hex(A.deviceProof(key, c.device_id, dn, pn, c.parent_node_id)) === c.device_proof, "device proof");
const sk = A.sessionKeys(key, dn, pn);
ok(A.hex(sk.d2p) === c.k_d2p && A.hex(sk.p2d) === c.k_p2d, "session keys");
const hello = { kind: "hello", hello: { version: 1, device_id: c.device_id, device_nonce: dn, platform: "fixture", app_version: "0" } };
ok(A.hex(A.clear(hello)) === c.clear_hello_wire, "clear Hello on the wire");
ok(A.openClear(A.unhex(c.clear_hello_wire)).hello.device_id === c.device_id, "clear Hello opens");
const link = A.parseLink(c.link);
ok(link.host === "192.168.1.10" && link.port === 47180 && link.device_id === c.device_id && A.hex(link.key) === c.device_key
   && link.node_id === c.parent_node_id && link.name === "Fixture tablet", "link fields");
ok(A.wsUrl(link) === c.ws_url, "WebSocket URL");
const key64 = c.link.split("key=")[1].split("&")[0];
const v6 = A.parseLink(`brahma-attach://[fe80::1]:1/?id=d-1&key=${key64}`);
ok(v6.host === "fe80::1" && v6.port === 1 && A.wsUrl(v6) === "ws://[fe80::1]:1/brahma/attach/v1", "IPv6 link and WebSocket URL");
for (const bad of ["brahma-attach://h:0/?id=d-1&key=" + key64, "brahma-attach://h:70000/?id=d-1&key=" + key64,
                   "brahma-attach://h:1/?key=" + key64, "brahma-attach://h:1/?id=d-1&key=AAAA", "https://h:1/?id=d-1"]) {
  let threw = false;
  try { A.parseLink(bad); } catch { threw = true; }
  ok(threw, `bad link refused: ${bad.slice(0, 40)}`);
}

for (const backend of [A.jsCrypto, A.subtleCrypto(globalThis.crypto.subtle)]) {
  const tx = { d2p: A.sealer(backend, sk.d2p, A.D2P), p2d: A.sealer(backend, sk.p2d, A.P2D) };
  const rx = { d2p: A.opener(backend, sk.d2p, A.D2P), p2d: A.opener(backend, sk.p2d, A.P2D) };
  for (const s of c.sealed) {
    const frame = A.decodeFrame(A.unhex(s.frame));
    ok(A.hex(A.encodeFrame(frame)) === s.frame, `${backend.name}: ${s.direction} frame ${s.seq} re-encodes`);
    ok(A.hex(await tx[s.direction].seal(frame)) === s.wire, `${backend.name}: ${s.direction} frame ${s.seq} sealed bytes`);
    const opened = await rx[s.direction].open(A.unhex(s.wire));
    ok(A.hex(A.encodeFrame(opened)) === s.frame, `${backend.name}: ${s.direction} frame ${s.seq} opens`);
  }
  // replay, reorder, tamper and wrong direction are refused
  const first = c.sealed.find((s) => s.direction === "p2d");
  const second = c.sealed.filter((s) => s.direction === "p2d")[1];
  const refuse = async (what, fn) => {
    let bad = false;
    try { await fn(); } catch (e) { bad = e instanceof A.ProtocolError; }
    ok(bad, `${backend.name}: ${what} refused`);
  };
  await refuse("replay", () => A.opener(backend, sk.p2d, A.P2D).open(A.unhex(c.sealed.at(-1).wire)));
  await refuse("out of order", () => A.opener(backend, sk.p2d, A.P2D).open(A.unhex(second.wire)));
  const t = A.unhex(first.wire); t[t.length - 1] ^= 1;
  await refuse("tampered tag", () => A.opener(backend, sk.p2d, A.P2D).open(t));
  const b = A.unhex(first.wire); b[9] ^= 1;
  await refuse("tampered body", () => A.opener(backend, sk.p2d, A.P2D).open(b));
  await refuse("wrong direction", () => A.opener(backend, sk.p2d, A.D2P).open(A.unhex(first.wire)));
  const live = A.opener(backend, sk.p2d, A.P2D);
  await live.open(A.unhex(first.wire));
  await refuse("replay after open", () => live.open(A.unhex(first.wire)));
}

// a long message (many blocks and a partial one) gives the same bytes on both AES paths and both hashes
{
  const m = new Uint8Array(100003);
  for (let i = 0; i < m.length; i++) m[i] = (i * 31 + 7) & 255;
  const iv = new Uint8Array(12).fill(9), aad = new Uint8Array(8).fill(3);
  const sub = A.subtleCrypto(globalThis.crypto.subtle);
  const a = await A.jsCrypto.aead(sk.d2p).seal(iv, m, aad), b = await sub.aead(sk.d2p).seal(iv, m, aad);
  ok(sameBytes(a, b), "AES-256-GCM, 100 kB: JS == crypto.subtle");
  ok(sameBytes(await A.jsCrypto.aead(sk.d2p).open(iv, b, aad), m), "AES-256-GCM, 100 kB: JS opens crypto.subtle's");
  ok(sameBytes(A.sha256(m), await sub.sha256(m)), "SHA-256, 100 kB: JS == crypto.subtle");
}

// -- frames: decode to the listed fields, re-encode to the same bytes ----------------------------------
function toJson(v, field) {               // as google.protobuf.json_format.MessageToDict with field names kept
  if (typeof v === "bigint") return v.toString();
  if (v instanceof Uint8Array) return Buffer.from(v).toString("base64");
  if (Array.isArray(v)) return v.map((x) => toJson(x, field));
  if (v && typeof v === "object") {
    const o = {};
    for (const [n, x] of Object.entries(v)) {
      if (x === null || x === "" || x === 0 || x === false || x === 0n || (x instanceof Uint8Array && !x.length)
          || (Array.isArray(x) && !x.length)) continue;
      o[n] = toJson(x, n);
    }
    return o;
  }
  if (typeof v === "number" && (field === "encoding" || field === "encodings")) return ENC_NAMES[v];
  if (typeof v === "number" && field === "status") return STATUS_NAMES[v];
  return v;
}
function enumsDefault(fields) {           // MessageToDict omits zero enums; the JS side omits them too
  return JSON.parse(JSON.stringify(fields), (k, v) => (k === "encoding" && v === "FP32") || (k === "status" && v === "OK") ? undefined : v);
}
for (const fr of load("frames.json").frames) {
  const d = A.decodeFrame(A.unhex(fr.hex));
  ok(d.kind === fr.name, `frame ${fr.name} kind`);
  ok(deepEqual(enumsDefault(toJson(d[d.kind])), enumsDefault(fr.fields[fr.name])), `frame ${fr.name} fields`);
  ok(A.hex(A.encodeFrame(d)) === fr.hex, `frame ${fr.name} re-encodes`);
}
function deepEqual(a, b) {
  if (Array.isArray(a) || Array.isArray(b)) return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((x, i) => deepEqual(x, b[i]));
  if (a && b && typeof a === "object" && typeof b === "object") {
    const ka = Object.keys(a).sort(), kb = Object.keys(b).sort();
    return deepEqual(ka, kb) && ka.every((x) => deepEqual(a[x], b[x]));
  }
  return a === b;
}

// u64 call ids above 2^53 come back exactly: decoded as BigInt, echoed in the Result unchanged
for (const big of [(1n << 63n) + 1n, (1n << 64n) - 1n]) {
  const d = A.decodeFrame(A.encodeFrame({ kind: "call", call: { call_id: big, items: [] } }));
  ok(d.call.call_id === big, `u64 call id ${big} decodes exactly`);
  const r = A.hex(A.encodeFrame({ kind: "result", result: { call_id: d.call.call_id, items: [] } }));
  ok(A.decodeFrame(A.unhex(r)).result.call_id === big, `u64 call id ${big} echoed in the Result`);
  console.log(`u64 result ${big} ${r}`);
}
ok(A.tensorBytes(100, A.ENC.INT4) === 2 * 2 + 32 * 2 && A.tensorBytes(100, A.ENC.INT8) === 2 * 2 + 64 * 2, "tensor sizes, 100 values");

console.log(`attach.js conformance: ${checks} checks passed`);
