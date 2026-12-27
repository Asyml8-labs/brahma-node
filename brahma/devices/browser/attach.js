// SPDX-License-Identifier: AGPL-3.0-only
// Attach protocol v1 for browsers (docs/attach-protocol.md): the protobuf frames, the pairing link,
// the wire encodings, the expert kernel, and the session crypto.
//
// No dependencies and no build step: the node serves this file as is. A page on a LAN address over
// plain http is not a secure context, so it has no crypto.subtle; SHA-256, HMAC, HKDF and
// AES-256-GCM are implemented here in plain JS and checked byte for byte against the golden vectors
// in devices/fixtures/v1 (tests/js/attach_conformance.mjs). When crypto.subtle exists in a secure
// context (https, localhost, Node, Deno) the sealed frames and payload hashes use it instead; both
// give the same bytes.

export const VERSION = 1;
export const PATH = "/brahma/attach/v1";
export const NONCE_BYTES = 32;
export const KEY_BYTES = 32;
export const MAX_MESSAGE = 8 << 20;
export const CHUNK = 1 << 20;
export const HEARTBEAT_MS = 2000;
export const IDLE_CLOSE_MS = 10000;
export const ENC = { FP32: 0, FP16: 1, INT8: 2, INT4: 3 };
export const STATUS = { OK: 0, NOT_HOSTED: 1, OVERLOADED: 2 };
const GROUP = 64;
const te = new TextEncoder();
const td = new TextDecoder("utf-8", { fatal: true });

export class ProtocolError extends Error {}

// -- bytes ------------------------------------------------------------------------------------------

export function concat(...parts) {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
export const utf8 = (s) => te.encode(s);
export function hex(b) { return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join(""); }
export function unhex(s) {
  const out = new Uint8Array(s.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(s.substr(2 * i, 2), 16);
  return out;
}
export function u64le(n) {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setBigUint64(0, BigInt(n), true);
  return b;
}
function u32le(n) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, n >>> 0, true);
  return b;
}
export function equalCT(a, b) {                 // constant time for equal lengths
  if (a.length !== b.length) return false;
  let d = 0;
  for (let i = 0; i < a.length; i++) d |= a[i] ^ b[i];
  return d === 0;
}
export function b64urlDecode(s) {
  if (!/^[A-Za-z0-9_-]*$/.test(s)) throw new Error("not base64url");
  const t = s.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((s.length + 3) % 4);
  const bin = atob(t);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
export function randomBytes(n) {               // works in insecure contexts too
  const b = new Uint8Array(n);
  globalThis.crypto.getRandomValues(b);
  return b;
}

// -- protobuf (proto/attach.proto) --------------------------------------------------------------------
// [field number, name, type, repeated]. Types: uint32, uint64 (BigInt), bool, enum, string, bytes,
// float, or a message name. Encoding follows proto3 as protobuf-python writes it: fields in number
// order, defaults omitted, repeated numbers packed, a set sub-message always written.

const S = {
  Tensor: [[1, "data", "bytes"], [2, "encoding", "enum"], [3, "shape", "uint32", true]],
  Hello: [[1, "version", "uint32"], [2, "device_id", "string"], [3, "device_nonce", "bytes"],
          [4, "platform", "string"], [5, "app_version", "string"]],
  Challenge: [[1, "parent_nonce", "bytes"], [2, "parent_proof", "bytes"], [3, "parent_node_id", "uint32"]],
  Proof: [[1, "device_proof", "bytes"]],
  Capabilities: [[1, "memory_budget_bytes", "uint64"], [2, "cores", "uint32"], [3, "encodings", "enum", true],
                 [4, "device_model", "string"], [5, "charging", "bool"], [6, "thermal", "uint32"],
                 [7, "max_inflight", "uint32"]],
  ExpertSpec: [[1, "expert_id", "string"], [2, "hidden", "uint32"], [3, "ffn", "uint32"], [4, "size", "uint64"],
               [5, "sha256", "bytes"]],
  Assign: [[1, "experts", "ExpertSpec", true]],
  WeightChunk: [[1, "expert_id", "string"], [2, "offset", "uint64"], [3, "data", "bytes"], [4, "last", "bool"]],
  Loaded: [[1, "expert_id", "string"], [2, "ok", "bool"], [3, "error", "string"]],
  Release: [[1, "expert_ids", "string", true]],
  Item: [[1, "expert_id", "string"], [2, "tensor", "Tensor"]],
  Call: [[1, "call_id", "uint64"], [2, "items", "Item", true]],
  ItemResult: [[1, "expert_id", "string"], [2, "status", "enum"], [3, "output", "Tensor"]],
  Result: [[1, "call_id", "uint64"], [2, "items", "ItemResult", true], [3, "compute_ms", "float"]],
  Heartbeat: [[1, "time_ms", "uint64"], [2, "charging", "bool"], [3, "thermal", "uint32"]],
  Goodbye: [[1, "reason", "string"]],
  Error: [[1, "message", "string"]],
};
export const KINDS = ["hello", "challenge", "proof", "capabilities", "assign", "weight_chunk", "loaded", "release",
                      "call", "result", "heartbeat", "goodbye", "error"];
const KIND_TYPE = ["Hello", "Challenge", "Proof", "Capabilities", "Assign", "WeightChunk", "Loaded", "Release",
                   "Call", "Result", "Heartbeat", "Goodbye", "Error"];
const SCALAR = new Set(["uint32", "uint64", "bool", "enum", "string", "bytes", "float"]);

class Writer {
  constructor() { this.buf = new Uint8Array(256); this.n = 0; }
  ensure(k) {
    if (this.n + k <= this.buf.length) return;
    let c = this.buf.length * 2;
    while (c < this.n + k) c *= 2;
    const b = new Uint8Array(c);
    b.set(this.buf.subarray(0, this.n));
    this.buf = b;
  }
  byte(x) { this.ensure(1); this.buf[this.n++] = x; }
  varint(v) {                                   // Number up to 2^53 or BigInt
    if (typeof v === "bigint") {
      if (v < 0n) throw new ProtocolError("negative varint");
      while (v >= 0x80n) { this.byte(Number(v & 0x7fn) | 0x80); v >>= 7n; }
      this.byte(Number(v));
      return;
    }
    if (v < 0) throw new ProtocolError("negative varint");
    while (v >= 0x80) { this.byte((v % 0x80) | 0x80); v = Math.floor(v / 0x80); }
    this.byte(v);
  }
  bytes(b) { this.varint(b.length); this.ensure(b.length); this.buf.set(b, this.n); this.n += b.length; }
  f32(x) { this.ensure(4); new DataView(this.buf.buffer).setFloat32(this.n, x, true); this.n += 4; }
  done() { return this.buf.slice(0, this.n); }
}

function isDefault(type, v) {
  if (v === undefined || v === null) return true;
  switch (type) {
    case "uint32": case "enum": case "float": return v === 0;
    case "uint64": return BigInt(v) === 0n;
    case "bool": return v === false;
    case "string": case "bytes": return v.length === 0;
    default: return false;                      // a set sub-message is always written
  }
}

function writeMessage(w, type, obj) {
  for (const [no, name, ft, rep] of S[type]) {
    const v = obj[name];
    if (rep) {
      if (!v || v.length === 0) continue;
      if (ft === "uint32" || ft === "enum") {   // packed
        const inner = new Writer();
        for (const x of v) inner.varint(x >>> 0);
        w.varint((no << 3) | 2);
        w.bytes(inner.done());
      } else {
        for (const x of v) writeField(w, no, ft, x);
      }
    } else if (!isDefault(ft, v)) {
      writeField(w, no, ft, v);
    }
  }
}

function writeField(w, no, ft, v) {
  switch (ft) {
    case "uint32": case "enum": w.varint((no << 3) | 0); w.varint(v >>> 0); return;
    case "uint64": w.varint((no << 3) | 0); w.varint(BigInt(v)); return;
    case "bool": w.varint((no << 3) | 0); w.varint(v ? 1 : 0); return;
    case "string": w.varint((no << 3) | 2); w.bytes(utf8(v)); return;
    case "bytes": w.varint((no << 3) | 2); w.bytes(v); return;
    case "float": w.varint((no << 3) | 5); w.f32(v); return;
    default: { const inner = new Writer(); writeMessage(inner, ft, v); w.varint((no << 3) | 2); w.bytes(inner.done()); }
  }
}

class Reader {
  constructor(b) { this.b = b; this.i = 0; this.dv = new DataView(b.buffer, b.byteOffset, b.byteLength); }
  get more() { return this.i < this.b.length; }
  varint() {                                    // BigInt
    let r = 0n, s = 0n;
    for (let k = 0; k < 10; k++) {
      if (this.i >= this.b.length) throw new ProtocolError("truncated varint");
      const x = this.b[this.i++];
      r |= BigInt(x & 0x7f) << s;
      if (!(x & 0x80)) return r & 0xffffffffffffffffn;
      s += 7n;
    }
    throw new ProtocolError("varint too long");
  }
  len() {
    const n = Number(this.varint());
    if (n > this.b.length - this.i) throw new ProtocolError("truncated field");
    const out = this.b.subarray(this.i, this.i + n);
    this.i += n;
    return out;
  }
  skip(wt) {
    if (wt === 0) this.varint();
    else if (wt === 1) this.i += 8;
    else if (wt === 2) this.len();
    else if (wt === 5) this.i += 4;
    else throw new ProtocolError(`wire type ${wt}`);
    if (this.i > this.b.length) throw new ProtocolError("truncated field");
  }
}

function defaults(type) {
  const o = {};
  for (const [, name, ft, rep] of S[type]) {
    if (rep) o[name] = [];
    else if (ft === "uint64") o[name] = 0n;
    else if (ft === "uint32" || ft === "enum" || ft === "float") o[name] = 0;
    else if (ft === "bool") o[name] = false;
    else if (ft === "string") o[name] = "";
    else if (ft === "bytes") o[name] = new Uint8Array(0);
    else o[name] = null;
  }
  return o;
}

function scalarFrom(r, ft, wt) {
  if (ft === "float") {
    if (wt !== 5) throw new ProtocolError("float wire type");
    if (r.i + 4 > r.b.length) throw new ProtocolError("truncated float");
    const x = r.dv.getFloat32(r.i, true);
    r.i += 4;
    return x;
  }
  if (wt !== 0) throw new ProtocolError("varint wire type");
  const v = r.varint();
  if (ft === "uint64") return v;
  if (ft === "bool") return v !== 0n;
  return Number(v & 0xffffffffn);
}

function readMessage(bytes, type) {
  const o = defaults(type);
  const byNo = new Map(S[type].map((f) => [f[0], f]));
  const r = new Reader(bytes);
  while (r.more) {
    const key = Number(r.varint());
    const no = key >>> 3, wt = key & 7;
    const f = byNo.get(no);
    if (!f) { r.skip(wt); continue; }
    const [, name, ft, rep] = f;
    let v;
    if (ft === "string") { if (wt !== 2) throw new ProtocolError("string wire type"); v = td.decode(r.len()); }
    else if (ft === "bytes") { if (wt !== 2) throw new ProtocolError("bytes wire type"); v = r.len().slice(); }
    else if (!SCALAR.has(ft)) { if (wt !== 2) throw new ProtocolError("message wire type"); v = readMessage(r.len(), ft); }
    else if (rep && wt === 2) {                 // packed
      const sub = new Reader(r.len());
      while (sub.more) o[name].push(scalarFrom(sub, ft, ft === "float" ? 5 : 0));
      continue;
    } else v = scalarFrom(r, ft, wt);
    if (rep) o[name].push(v); else o[name] = v;
  }
  return o;
}

/** {kind: "hello", hello: {...}} -> Frame bytes */
export function encodeFrame(f) {
  const i = KINDS.indexOf(f.kind);
  if (i < 0) throw new ProtocolError(`unknown frame kind ${f.kind}`);
  const w = new Writer();
  writeField(w, i + 1, KIND_TYPE[i], f[f.kind] || {});
  return w.done();
}

/** Frame bytes -> {kind, [kind]: {...}} */
export function decodeFrame(bytes) {
  const r = new Reader(bytes);
  let out = null;
  while (r.more) {
    const key = Number(r.varint());
    const no = key >>> 3, wt = key & 7;
    if (no >= 1 && no <= KINDS.length) {
      if (wt !== 2) throw new ProtocolError("frame wire type");
      out = { kind: KINDS[no - 1], [KINDS[no - 1]]: readMessage(r.len(), KIND_TYPE[no - 1]) };
    } else r.skip(wt);
  }
  if (!out) throw new ProtocolError("empty frame");
  return out;
}

// -- pairing link ---------------------------------------------------------------------------------------

/** brahma-attach://host:port/?id=...&key=...&node=...&name=... */
export function parseLink(url) {
  const m = /^brahma-attach:\/\/(\[[^\]]+\]|[^/:?#[\]]+):(\d+)\/?\?(.*)$/.exec(String(url).trim());
  if (!m) throw new Error("not a brahma-attach:// link");
  const q = new URLSearchParams(m[3]);
  const id = q.get("id") || "";
  if (!id) throw new Error("the link has no device id");
  const key = b64urlDecode(q.get("key") || "");
  if (key.length !== KEY_BYTES) throw new Error("device key must be 32 bytes");
  const host = m[1].startsWith("[") ? m[1].slice(1, -1) : m[1];
  const port = Number(m[2]);
  if (!(port > 0 && port < 65536)) throw new Error("the link's port is not 1 to 65535");
  return { host, port, device_id: id, key, node_id: Number(q.get("node") || 0), name: q.get("name") || "" };
}
export function wsUrl(link) {
  const h = link.host.includes(":") ? `[${link.host}]` : link.host;
  return `ws://${h}:${link.port}${PATH}`;
}

// -- FP16 ----------------------------------------------------------------------------------------------

const f32b = new Float32Array(1);
const u32b = new Uint32Array(f32b.buffer);
export const F16 = (() => {                     // binary16 bits -> FP32 value
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) t[h] = s * m * 2 ** -24;
    else if (e === 31) t[h] = m ? NaN : s * Infinity;
    else t[h] = s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return t;
})();

/** FP32 value -> binary16 bits, round to nearest even (as numpy astype(float16)). */
export function toF16(v) {
  f32b[0] = v;
  const x = u32b[0];
  const sign = (x >>> 16) & 0x8000;
  let e = (x >>> 23) & 0xff;
  const m = x & 0x7fffff;
  if (e === 255) return sign | 0x7c00 | (m ? 0x200 | (m >>> 13) : 0);
  e = e - 127 + 15;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    const M = m | 0x800000, shift = 14 - e;
    let mant = M >>> shift;
    const rem = M & ((1 << shift) - 1), half = 1 << (shift - 1);
    if (rem > half || (rem === half && (mant & 1))) mant++;
    return sign | mant;
  }
  let h = sign | (e << 10) | (m >>> 13);
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return h;
}

// -- wire encodings (brahma/quant.py, attach-v1 INT4) ------------------------------------------------

function rint(r) {                              // round half to even
  const f = Math.floor(r), d = r - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function tensorBytes(numel, enc) {
  const groups = Math.ceil(numel / GROUP);
  if (enc === ENC.FP32) return 4 * numel;
  if (enc === ENC.FP16) return 2 * numel;
  if (enc === ENC.INT8) return 2 * groups + GROUP * groups;
  if (enc === ENC.INT4) return 2 * groups + (GROUP / 2) * groups;
  throw new ProtocolError(`unknown encoding ${enc}`);
}

/** Float32Array -> bytes, exactly as brahma.quant.encode(..., int4_v1=True). */
export function encode(x, enc) {
  const n = x.length;
  if (enc === ENC.FP32) return new Uint8Array(Float32Array.from(x).buffer);
  if (enc === ENC.FP16) {
    const h = new Uint16Array(n);
    for (let i = 0; i < n; i++) h[i] = toF16(x[i]);
    return new Uint8Array(h.buffer);
  }
  if (enc !== ENC.INT8 && enc !== ENC.INT4) throw new ProtocolError(`unknown encoding ${enc}`);
  const groups = Math.ceil(n / GROUP), qmax = enc === ENC.INT8 ? 127 : 7, qmin = enc === ENC.INT8 ? -127 : -8;
  const out = new Uint8Array(tensorBytes(n, enc));
  const dv = new DataView(out.buffer);
  const q = new Int8Array(groups * GROUP);
  const tiny = Math.fround(1e-8);
  for (let g = 0; g < groups; g++) {
    let amax = 0;
    for (let i = g * GROUP; i < Math.min(n, (g + 1) * GROUP); i++) amax = Math.max(amax, Math.abs(x[i]));
    const sbits = toF16(Math.max(Math.fround(amax / qmax), tiny));
    dv.setUint16(2 * g, sbits, true);
    const s = F16[sbits];
    for (let k = 0; k < GROUP; k++) {
      const i = g * GROUP + k;
      const v = i < n ? x[i] : 0;
      q[i] = s === 0 ? 0 : Math.min(qmax, Math.max(qmin, rint(Math.fround(v / s))));
    }
  }
  const body = 2 * groups;
  if (enc === ENC.INT8) {
    out.set(new Uint8Array(q.buffer), body);
  } else {
    for (let i = 0; i < q.length; i += 2) out[body + i / 2] = ((q[i] + 8) & 0xf) | (((q[i + 1] + 8) & 0xf) << 4);
  }
  return out;
}

/** bytes -> Float32Array of numel values, exactly as brahma.quant.decode. */
export function decode(b, enc, numel) {
  if (b.length !== tensorBytes(numel, enc)) throw new ProtocolError("tensor has the wrong number of bytes");
  const out = new Float32Array(numel);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (enc === ENC.FP32) { for (let i = 0; i < numel; i++) out[i] = dv.getFloat32(4 * i, true); return out; }
  if (enc === ENC.FP16) { for (let i = 0; i < numel; i++) out[i] = F16[dv.getUint16(2 * i, true)]; return out; }
  const groups = Math.ceil(numel / GROUP), body = 2 * groups;
  for (let i = 0; i < numel; i++) {
    const s = F16[dv.getUint16(2 * Math.floor(i / GROUP), true)];
    let q;
    if (enc === ENC.INT8) q = (b[body + i] << 24) >> 24;
    else { const byte = b[body + (i >> 1)]; q = ((i & 1) ? byte >> 4 : byte & 0xf) - 8; }
    out[i] = Math.fround(q * s);
  }
  return out;
}

// -- SHA-256, HMAC, HKDF ---------------------------------------------------------------------------------

const K256 = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);

/** Incremental SHA-256. */
export class Sha256 {
  constructor() {
    this.h = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
    this.buf = new Uint8Array(64); this.nbuf = 0; this.len = 0; this.w = new Uint32Array(64);
  }
  _block(b, o) {
    const w = this.w, h = this.h;
    for (let i = 0; i < 16; i++) w[i] = (b[o + 4 * i] << 24) | (b[o + 4 * i + 1] << 16) | (b[o + 4 * i + 2] << 8) | b[o + 4 * i + 3];
    for (let i = 16; i < 64; i++) {
      const a = w[i - 15], c = w[i - 2];
      const s0 = ((a >>> 7) | (a << 25)) ^ ((a >>> 18) | (a << 14)) ^ (a >>> 3);
      const s1 = ((c >>> 17) | (c << 15)) ^ ((c >>> 19) | (c << 13)) ^ (c >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) | 0;
    }
    let A = h[0], B = h[1], C = h[2], D = h[3], E = h[4], F = h[5], G = h[6], H = h[7];
    for (let i = 0; i < 64; i++) {
      const S1 = ((E >>> 6) | (E << 26)) ^ ((E >>> 11) | (E << 21)) ^ ((E >>> 25) | (E << 7));
      const t1 = (H + S1 + ((E & F) ^ (~E & G)) + K256[i] + w[i]) | 0;
      const S0 = ((A >>> 2) | (A << 30)) ^ ((A >>> 13) | (A << 19)) ^ ((A >>> 22) | (A << 10));
      const t2 = (S0 + ((A & B) ^ (A & C) ^ (B & C))) | 0;
      H = G; G = F; F = E; E = (D + t1) | 0; D = C; C = B; B = A; A = (t1 + t2) | 0;
    }
    h[0] += A; h[1] += B; h[2] += C; h[3] += D; h[4] += E; h[5] += F; h[6] += G; h[7] += H;
  }
  update(b) {
    let i = 0;
    this.len += b.length;
    if (this.nbuf) {
      const k = Math.min(64 - this.nbuf, b.length);
      this.buf.set(b.subarray(0, k), this.nbuf); this.nbuf += k; i = k;
      if (this.nbuf === 64) { this._block(this.buf, 0); this.nbuf = 0; }
    }
    for (; i + 64 <= b.length; i += 64) this._block(b, i);
    if (i < b.length) { this.buf.set(b.subarray(i), 0); this.nbuf = b.length - i; }
    return this;
  }
  digest() {
    const bits = this.len * 8;
    const pad = new Uint8Array(((this.nbuf < 56) ? 56 : 120) - this.nbuf + 8);
    pad[0] = 0x80;
    const dv = new DataView(pad.buffer);
    dv.setUint32(pad.length - 8, Math.floor(bits / 2 ** 32));
    dv.setUint32(pad.length - 4, bits >>> 0);
    this.update(pad);
    const out = new Uint8Array(32);
    const o = new DataView(out.buffer);
    for (let i = 0; i < 8; i++) o.setUint32(4 * i, this.h[i]);
    return out;
  }
}
export const sha256 = (b) => new Sha256().update(b).digest();

export function hmacSha256(key, msg) {
  const k = key.length > 64 ? sha256(key) : key;
  const pad = new Uint8Array(64); pad.set(k);
  const ipad = pad.map((x) => x ^ 0x36), opad = pad.map((x) => x ^ 0x5c);
  return sha256(concat(opad, sha256(concat(ipad, msg))));
}

export function hkdfSha256(ikm, salt, info, length) {
  const prk = hmacSha256(salt && salt.length ? salt : new Uint8Array(32), ikm);
  const out = new Uint8Array(length);
  let t = new Uint8Array(0), o = 0;
  for (let i = 1; o < length; i++) {
    t = hmacSha256(prk, concat(t, info, new Uint8Array([i])));
    out.set(t.subarray(0, Math.min(t.length, length - o)), o);
    o += t.length;
  }
  return out;
}

// -- AES-256-GCM ---------------------------------------------------------------------------------------

const SBOX = new Uint8Array(256), TE = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)];
(() => {
  const exp = new Uint8Array(256), log = new Uint8Array(256);
  for (let i = 0, x = 1; i < 256; i++) { exp[i] = x; log[x] = i; x ^= (x << 1) ^ (x & 0x80 ? 0x11b : 0); x &= 0xff; }
  for (let i = 0; i < 256; i++) {
    let x = i ? exp[255 - log[i]] : 0;
    let s = x;
    for (let k = 0; k < 4; k++) { x = ((x << 1) | (x >> 7)) & 0xff; s ^= x; }
    SBOX[i] = s ^ 0x63;
  }
  for (let i = 0; i < 256; i++) {
    const s = SBOX[i], s2 = ((s << 1) ^ (s & 0x80 ? 0x11b : 0)) & 0xff, s3 = s2 ^ s;
    const t = ((s2 << 24) | (s << 16) | (s << 8) | s3) >>> 0;
    TE[0][i] = t; TE[1][i] = ((t >>> 8) | (t << 24)) >>> 0; TE[2][i] = ((t >>> 16) | (t << 16)) >>> 0;
    TE[3][i] = ((t >>> 24) | (t << 8)) >>> 0;
  }
})();

function expandKey256(key) {
  const w = new Uint32Array(60);
  for (let i = 0; i < 8; i++) w[i] = (key[4 * i] << 24) | (key[4 * i + 1] << 16) | (key[4 * i + 2] << 8) | key[4 * i + 3];
  let rcon = 1;
  for (let i = 8; i < 60; i++) {
    let t = w[i - 1];
    if (i % 8 === 0) {
      t = ((SBOX[(t >>> 16) & 255] << 24) | (SBOX[(t >>> 8) & 255] << 16) | (SBOX[t & 255] << 8) | SBOX[t >>> 24]) ^ (rcon << 24);
      rcon = ((rcon << 1) ^ (rcon & 0x80 ? 0x11b : 0)) & 0xff;
    } else if (i % 8 === 4) {
      t = (SBOX[t >>> 24] << 24) | (SBOX[(t >>> 16) & 255] << 16) | (SBOX[(t >>> 8) & 255] << 8) | SBOX[t & 255];
    }
    w[i] = w[i - 8] ^ t;
  }
  return w;
}

function aesBlock(rk, i0, i1, i2, i3, out) {   // 14 rounds; words big-endian
  const [T0, T1, T2, T3] = TE;
  let s0 = i0 ^ rk[0], s1 = i1 ^ rk[1], s2 = i2 ^ rk[2], s3 = i3 ^ rk[3], k = 4;
  for (let r = 1; r < 14; r++, k += 4) {
    const t0 = T0[s0 >>> 24] ^ T1[(s1 >>> 16) & 255] ^ T2[(s2 >>> 8) & 255] ^ T3[s3 & 255] ^ rk[k];
    const t1 = T0[s1 >>> 24] ^ T1[(s2 >>> 16) & 255] ^ T2[(s3 >>> 8) & 255] ^ T3[s0 & 255] ^ rk[k + 1];
    const t2 = T0[s2 >>> 24] ^ T1[(s3 >>> 16) & 255] ^ T2[(s0 >>> 8) & 255] ^ T3[s1 & 255] ^ rk[k + 2];
    const t3 = T0[s3 >>> 24] ^ T1[(s0 >>> 16) & 255] ^ T2[(s1 >>> 8) & 255] ^ T3[s2 & 255] ^ rk[k + 3];
    s0 = t0; s1 = t1; s2 = t2; s3 = t3;
  }
  const f = (a, b, c, d, x) => (((SBOX[a >>> 24] << 24) | (SBOX[(b >>> 16) & 255] << 16) | (SBOX[(c >>> 8) & 255] << 8) | SBOX[d & 255]) ^ x) >>> 0;
  out[0] = f(s0, s1, s2, s3, rk[56]); out[1] = f(s1, s2, s3, s0, rk[57]);
  out[2] = f(s2, s3, s0, s1, rk[58]); out[3] = f(s3, s0, s1, s2, rk[59]);
}

const LAST4 = new Uint32Array([0x0000, 0x1c20, 0x3840, 0x2460, 0x7080, 0x6ca0, 0x48c0, 0x54e0,
                               0xe100, 0xfd20, 0xd940, 0xc560, 0x9180, 0x8da0, 0xa9c0, 0xb5e0]);

class Gcm {
  constructor(key) {
    this.rk = expandKey256(key);
    const h = new Uint32Array(4);
    aesBlock(this.rk, 0, 0, 0, 0, h);
    const T = this.T = new Uint32Array(64);    // 16 multiples of H, 4 words each (Shoup's 4-bit table)
    let v0 = h[0], v1 = h[1], v2 = h[2], v3 = h[3];
    T.set([v0, v1, v2, v3], 8 * 4);
    for (let i = 4; i > 0; i >>= 1) {
      const lsb = v3 & 1;
      v3 = (v3 >>> 1) | (v2 << 31); v2 = (v2 >>> 1) | (v1 << 31); v1 = (v1 >>> 1) | (v0 << 31); v0 = v0 >>> 1;
      if (lsb) v0 ^= 0xe1000000;
      T.set([v0 >>> 0, v1 >>> 0, v2 >>> 0, v3 >>> 0], i * 4);
    }
    for (let i = 2; i <= 8; i *= 2) for (let j = 1; j < i; j++) for (let k = 0; k < 4; k++) T[(i + j) * 4 + k] = T[i * 4 + k] ^ T[j * 4 + k];
  }
  mult(x) {                                     // x: Uint8Array(16), in place: x = x * H
    const T = this.T;
    let lo = x[15] & 0xf;
    let z0 = T[lo * 4], z1 = T[lo * 4 + 1], z2 = T[lo * 4 + 2], z3 = T[lo * 4 + 3];
    for (let i = 15; i >= 0; i--) {
      lo = x[i] & 0xf;
      const hi = x[i] >> 4;
      if (i !== 15) {
        const rem = z3 & 0xf;
        z3 = (z3 >>> 4) | (z2 << 28); z2 = (z2 >>> 4) | (z1 << 28); z1 = (z1 >>> 4) | (z0 << 28); z0 = (z0 >>> 4) ^ (LAST4[rem] << 16);
        z0 ^= T[lo * 4]; z1 ^= T[lo * 4 + 1]; z2 ^= T[lo * 4 + 2]; z3 ^= T[lo * 4 + 3];
      }
      const rem = z3 & 0xf;
      z3 = (z3 >>> 4) | (z2 << 28); z2 = (z2 >>> 4) | (z1 << 28); z1 = (z1 >>> 4) | (z0 << 28); z0 = (z0 >>> 4) ^ (LAST4[rem] << 16);
      z0 ^= T[hi * 4]; z1 ^= T[hi * 4 + 1]; z2 ^= T[hi * 4 + 2]; z3 ^= T[hi * 4 + 3];
    }
    const dv = new DataView(x.buffer, x.byteOffset, 16);
    dv.setUint32(0, z0 >>> 0); dv.setUint32(4, z1 >>> 0); dv.setUint32(8, z2 >>> 0); dv.setUint32(12, z3 >>> 0);
  }
  ghash(aad, ct) {
    const y = new Uint8Array(16);
    const absorb = (b) => {
      for (let i = 0; i < b.length; i += 16) {
        const n = Math.min(16, b.length - i);
        for (let k = 0; k < n; k++) y[k] ^= b[i + k];
        this.mult(y);
      }
    };
    absorb(aad); absorb(ct);
    const lens = new Uint8Array(16), dv = new DataView(lens.buffer);
    dv.setUint32(0, Math.floor(aad.length * 8 / 2 ** 32)); dv.setUint32(4, (aad.length * 8) >>> 0);
    dv.setUint32(8, Math.floor(ct.length * 8 / 2 ** 32)); dv.setUint32(12, (ct.length * 8) >>> 0);
    for (let k = 0; k < 16; k++) y[k] ^= lens[k];
    this.mult(y);
    return y;
  }
  ctr(iv, data) {                               // 96-bit IV; counter starts at 2 for data
    const dvIv = new DataView(iv.buffer, iv.byteOffset, 12);
    const i0 = dvIv.getUint32(0), i1 = dvIv.getUint32(4), i2 = dvIv.getUint32(8);
    const out = new Uint8Array(data.length), ks = new Uint32Array(4), kb = new Uint8Array(16), kd = new DataView(kb.buffer);
    let c = 2;
    for (let i = 0; i < data.length; i += 16, c++) {
      aesBlock(this.rk, i0, i1, i2, c >>> 0, ks);
      kd.setUint32(0, ks[0]); kd.setUint32(4, ks[1]); kd.setUint32(8, ks[2]); kd.setUint32(12, ks[3]);
      const n = Math.min(16, data.length - i);
      for (let k = 0; k < n; k++) out[i + k] = data[i + k] ^ kb[k];
    }
    return out;
  }
  tag(iv, aad, ct) {
    const s = this.ghash(aad, ct);
    const dvIv = new DataView(iv.buffer, iv.byteOffset, 12), ek = new Uint32Array(4);
    aesBlock(this.rk, dvIv.getUint32(0), dvIv.getUint32(4), dvIv.getUint32(8), 1, ek);
    const t = new Uint8Array(16), dt = new DataView(t.buffer);
    for (let k = 0; k < 4; k++) dt.setUint32(4 * k, ek[k]);
    for (let k = 0; k < 16; k++) t[k] ^= s[k];
    return t;
  }
  seal(iv, pt, aad) { const ct = this.ctr(iv, pt); return concat(ct, this.tag(iv, aad, ct)); }
  open(iv, sealed, aad) {
    if (sealed.length < 16) throw new ProtocolError("sealed frame too short");
    const ct = sealed.subarray(0, sealed.length - 16), tag = sealed.subarray(sealed.length - 16);
    if (!equalCT(this.tag(iv, aad, ct), tag)) throw new ProtocolError("frame failed authentication");
    return this.ctr(iv, ct);
  }
}

// -- crypto back ends ------------------------------------------------------------------------------------

/** Plain JS: works on any page, including http on a LAN address. */
export const jsCrypto = {
  name: "js",
  aead(key) {
    const g = new Gcm(key);
    return { seal: async (iv, pt, aad) => g.seal(iv, pt, aad), open: async (iv, ct, aad) => g.open(iv, ct, aad) };
  },
  sha256: async (b) => sha256(b),
};

/** crypto.subtle (secure contexts and Node): same bytes, faster on large frames. */
export function subtleCrypto(subtle) {
  return {
    name: "subtle",
    aead(key) {
      const k = subtle.importKey("raw", key, { name: "AES-GCM" }, false, ["encrypt", "decrypt"]);
      return {
        seal: async (iv, pt, aad) => new Uint8Array(await subtle.encrypt({ name: "AES-GCM", iv, additionalData: aad, tagLength: 128 }, await k, pt)),
        open: async (iv, ct, aad) => {
          try {
            return new Uint8Array(await subtle.decrypt({ name: "AES-GCM", iv, additionalData: aad, tagLength: 128 }, await k, ct));
          } catch { throw new ProtocolError("frame failed authentication"); }
        },
      };
    },
    sha256: async (b) => new Uint8Array(await subtle.digest("SHA-256", b)),
  };
}

export function pickCrypto() {
  const s = globalThis.crypto && globalThis.crypto.subtle;
  return s && globalThis.isSecureContext !== false ? subtleCrypto(s) : jsCrypto;
}

// -- keys, proofs and sealed frames (brahma/devices/wire.py) ------------------------------------------

export function deviceKey(meshKey, deviceId) {
  return hkdfSha256(utf8(meshKey), null, utf8("brahma-device-v1|" + deviceId), 32);
}
function transcript(role, deviceId, dn, pn, nodeId) {
  return concat(utf8(`brahma-attach-v1|${role}|${deviceId}|`), dn, pn, u32le(nodeId));
}
export const parentProof = (key, id, dn, pn, node) => hmacSha256(key, transcript("parent", id, dn, pn, node));
export const deviceProof = (key, id, dn, pn, node) => hmacSha256(key, transcript("device", id, dn, pn, node));
export function sessionKeys(key, dn, pn) {
  const okm = hkdfSha256(key, concat(dn, pn), utf8("brahma-attach-v1|session"), 64);
  return { d2p: okm.slice(0, 32), p2d: okm.slice(32, 64) };
}

export const D2P = new Uint8Array([0x64, 0x32, 0x70, 0]), P2D = new Uint8Array([0x70, 0x32, 0x64, 0]);
const CLEAR_KINDS = ["hello", "challenge", "proof", "error"];
const SEQ_LIMIT = 2n ** 32n - 1024n;

/** A clear handshake frame: u64le(0) + Frame. */
export function clear(frame) {
  if (!CLEAR_KINDS.includes(frame.kind)) throw new ProtocolError(`${frame.kind} may not be sent in the clear`);
  return concat(u64le(0), encodeFrame(frame));
}
export function openClear(msg) {
  if (msg.length < 8) throw new ProtocolError("short frame");
  const seq = new DataView(msg.buffer, msg.byteOffset, 8).getBigUint64(0, true);
  if (seq !== 0n) throw new ProtocolError("expected a clear frame");
  const f = decodeFrame(msg.subarray(8));
  if (!CLEAR_KINDS.includes(f.kind)) throw new ProtocolError(`${f.kind} sent in the clear`);
  return f;
}

/** Sealer for one direction: seq (u64 LE, from 1) || AES-256-GCM(key, nonce = dir || seq, aad = seq). */
export function sealer(crypto, key, dir) {
  const aead = crypto.aead(key);
  let seq = 0n;
  return {
    get seq() { return seq; },
    async seal(frame) {
      if (seq + 1n >= SEQ_LIMIT) throw new ProtocolError("session key used up; reconnect");
      seq += 1n;
      const head = u64le(seq);
      return concat(head, await aead.seal(concat(dir, head), encodeFrame(frame), head));
    },
  };
}

/** Opener for one direction: any gap, replay, reorder or bad tag is a ProtocolError. */
export function opener(crypto, key, dir) {
  const aead = crypto.aead(key);
  let seq = 0n;
  return {
    get seq() { return seq; },
    async open(msg) {
      if (msg.length < 8 + 16) throw new ProtocolError("short frame");
      const head = msg.slice(0, 8);
      const s = new DataView(head.buffer).getBigUint64(0, true);
      if (s !== seq + 1n) throw new ProtocolError(`sequence ${s}, expected ${seq + 1n}`);
      const pt = await aead.open(concat(dir, head), msg.subarray(8), head);
      seq = s;
      return decodeFrame(pt);
    },
  };
}

// -- the expert (brahma-expert-raw-v1) ------------------------------------------------------------------

/** One expert widened to FP32 once: y = (silu(x gateᵀ) * (x upᵀ)) downᵀ. */
export class Expert {
  constructor(payload, hidden, ffn) {
    const n = hidden * ffn;
    if (payload.length !== 6 * n) throw new ProtocolError("payload is not 2 x 3 x hidden x ffn bytes");
    const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    this.hidden = hidden; this.ffn = ffn;
    this.gate = new Float32Array(n); this.up = new Float32Array(n); this.down = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      this.gate[i] = F16[dv.getUint16(2 * i, true)];
      this.up[i] = F16[dv.getUint16(2 * (n + i), true)];
      this.down[i] = F16[dv.getUint16(2 * (2 * n + i), true)];
    }
  }
  /** rows Float32Array [n * hidden] -> Float32Array [n * hidden] */
  run(x) {
    const H = this.hidden, F = this.ffn, rows = x.length / H;
    const y = new Float32Array(x.length), act = new Float32Array(F);
    const gate = this.gate, up = this.up, down = this.down;
    for (let r = 0; r < rows; r++) {
      const xo = r * H;
      for (let j = 0; j < F; j++) {
        let g = 0, u = 0;
        const wo = j * H;
        for (let i = 0; i < H; i++) { const v = x[xo + i]; g += v * gate[wo + i]; u += v * up[wo + i]; }
        g = Math.fround(g); u = Math.fround(u);
        act[j] = (g / (1 + Math.exp(-g))) * u;
      }
      for (let i = 0; i < H; i++) {
        let s = 0;
        const wo = i * F;
        for (let j = 0; j < F; j++) s += act[j] * down[wo + j];
        y[xo + i] = s;
      }
    }
    return y;
  }
}

/** One call item: decode the rows, run the expert, encode the answer in the request's encoding and shape. */
export function computeItem(expert, tensor) {
  const shape = tensor.shape;
  let numel = 1;
  for (const d of shape) numel *= d;
  const enc = tensor.encoding;
  if (!shape.length || shape[shape.length - 1] !== expert.hidden || numel === 0 || !(enc >= 0 && enc <= 3)) {
    throw new ProtocolError("call rows are not [n, H] in a known encoding");
  }
  const x = decode(tensor.data, enc, numel);
  return { data: encode(expert.run(x), enc), encoding: enc, shape: shape.slice() };
}
