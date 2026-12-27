// SPDX-License-Identifier: AGPL-3.0-only
// The browser device for the attach protocol (docs/attach-protocol.md): it behaves like the Python
// reference device, brahma/devices/client.py. It connects out to its parent, proves it holds the
// device key, loads the experts the parent assigns (checking size and SHA-256), answers expert calls
// with the JS kernel in attach.js, and reconnects with backoff when the connection drops.
//
// Runs in a dedicated worker on the page (worker.js) and in Node 22+ (tests). Activations are never
// logged or stored: they exist only while a call is computed and go back to the parent in a Result.
import * as A from "./attach.js";

const TICK_MS = 500;
const HANDSHAKE_MS = 10000;
const BACKOFF_MS = [1000, 2000, 4000, 8000, 16000, 30000];
const ENCODINGS = [A.ENC.FP32, A.ENC.FP16, A.ENC.INT8, A.ENC.INT4];

/** The parent refused this device (unknown, revoked, wrong version): reconnecting will not help. */
export class Refused extends Error {}
/** The other end does not hold the device key: it is not this device's parent. */
export class AuthError extends Error {}
class Closed extends Error {}

/** One WebSocket with a promise-based recv(), binary messages only. */
class Conn {
  constructor(WS, url) {
    this.queue = []; this.waiters = []; this.closed = false;
    this.ws = new WS(url);
    this.ws.binaryType = "arraybuffer";
    this.opened = new Promise((res, rej) => {
      this.ws.onopen = () => res();
      this.ws.onerror = () => rej(new Closed("connection failed"));
    });
    this.ws.onmessage = (ev) => {
      const m = typeof ev.data === "string" ? new A.ProtocolError("text message")
        : ev.data.byteLength > A.MAX_MESSAGE ? new A.ProtocolError("message over 8 MiB") : new Uint8Array(ev.data);
      const w = this.waiters.shift();
      if (w) w(m); else this.queue.push(m);
    };
    this.ws.onclose = () => {
      this.closed = true;
      for (const w of this.waiters.splice(0)) w(new Closed("closed"));
    };
  }
  async recv() {
    const m = this.queue.length ? this.queue.shift()
      : this.closed ? new Closed("closed") : await new Promise((res) => this.waiters.push(res));
    if (m instanceof Error) throw m;
    return m;
  }
  send(b) {
    if (this.closed) throw new Closed("closed");
    this.ws.send(b);
  }
  close() { try { this.ws.close(); } catch { /* already closed */ } }
}

export class AttachClient {
  /**
   * link: a brahma-attach:// URL or parsed link. Options: url (WebSocket URL; default from the link),
   * budgetMB (RAM for weights; FP32 in memory is twice the FP16 payload, so half of it is asked for),
   * maxInflight, platform, appVersion, deviceModel, cores, charging, crypto, WebSocket, onStatus.
   */
  constructor(link, opts = {}) {
    this.link = typeof link === "string" ? A.parseLink(link) : link;
    this.url = opts.url || A.wsUrl(this.link);
    this.budget = Math.floor(((opts.budgetMB ?? 512) * 2 ** 20) / 2);
    this.maxInflight = Math.max(1, opts.maxInflight | 0 || 1);
    this.platform = opts.platform || "browser";
    this.appVersion = opts.appVersion || "";
    this.deviceModel = (opts.deviceModel || "browser").slice(0, 64);
    this.cores = opts.cores || globalThis.navigator?.hardwareConcurrency || 1;
    this.charging = opts.charging ?? true;
    this.crypto = opts.crypto || A.pickCrypto();
    this.WS = opts.WebSocket || globalThis.WebSocket;
    this.onStatus = opts.onStatus || (() => {});
    this.experts = new Map(); this.sizes = new Map(); this.incoming = new Map();
    this.calls = 0; this.items = 0; this.overloaded = 0; this.sessions = 0;
    this.computeMs = [];
    this.state = "idle"; this.parent = 0;
    this._stop = false; this._conn = null; this._tx = null; this._inflight = 0;
    this._wake = null;
  }

  status(extra = {}) {
    const lat = [...this.computeMs].sort((a, b) => a - b);
    this.onStatus({ state: this.state, parent: this.parent, experts: this.experts.size, calls: this.calls,
                    items: this.items, sessions: this.sessions, p50_ms: lat.length ? lat[lat.length >> 1] : null,
                    crypto: this.crypto.name, held_bytes: this._held(), budget_bytes: this.budget, ...extra });
  }

  // -- lifecycle --------------------------------------------------------------------------------
  /** Keeps the device attached until stop(), a refusal (Refused) or an authentication failure (AuthError). */
  async run() {
    let attempt = 0;
    while (!this._stop) {
      const t0 = Date.now();
      try {
        await this.session();
      } catch (e) {
        if (e instanceof Refused || e instanceof AuthError) {
          this.state = e instanceof Refused ? "refused" : "wrong key";
          this.status({ error: e.message });
          throw e;
        }
        if (!(e instanceof Closed || e instanceof A.ProtocolError || e instanceof TypeError || e instanceof RangeError)) throw e;
      }
      if (this._stop) break;
      attempt = Date.now() - t0 > 30000 ? 0 : attempt + 1;
      const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)] * (0.8 + 0.4 * Math.random());
      this.state = "waiting"; this.status({ retry_ms: Math.round(delay) });
      await new Promise((res) => { this._wake = res; setTimeout(res, delay); });
      this._wake = null;
    }
    this.state = "stopped"; this.status();
  }

  /** Goodbye, then close. run() returns. */
  async stop(reason = "stopping") {
    this._stop = true;
    if (this._wake) this._wake();
    const c = this._conn;
    if (c && this._tx) {
      try { await withTimeout(this._send({ kind: "goodbye", goodbye: { reason } }), 1000); } catch { /* gone already */ }
    }
    if (c) c.close();
  }

  // -- one connection ---------------------------------------------------------------------------
  async session() {
    const conn = this._conn = new Conn(this.WS, this.url);
    this._tx = null;
    this.state = "connecting"; this.status();
    let ticker = null;
    try {
      await withTimeout(conn.opened.then(() => this._handshake(conn)), HANDSHAKE_MS);
      this.sessions++;
      this.state = "serving"; this.status();
      ticker = setInterval(() => this._tick(conn), TICK_MS);
      await this._receive(conn);
    } finally {
      if (ticker) clearInterval(ticker);
      conn.close();
      this._conn = this._tx = null;
      this.experts.clear(); this.sizes.clear(); this.incoming.clear();
      if (!this._stop && this.state === "serving") { this.state = "disconnected"; this.status(); }
    }
  }

  async _handshake(conn) {
    const link = this.link, dn = A.randomBytes(A.NONCE_BYTES);
    conn.send(A.clear({ kind: "hello", hello: { version: A.VERSION, device_id: link.device_id, device_nonce: dn,
                                                platform: this.platform, app_version: this.appVersion } }));
    const f = A.openClear(await conn.recv());
    if (f.kind === "error") throw new Refused(f.error.message.slice(0, 200));
    if (f.kind !== "challenge") throw new A.ProtocolError(`expected Challenge, got ${f.kind}`);
    const c = f.challenge;
    const want = A.parentProof(link.key, link.device_id, dn, c.parent_nonce, c.parent_node_id);
    if (c.parent_nonce.length !== A.NONCE_BYTES || !A.equalCT(c.parent_proof, want)) {
      throw new AuthError("the parent's proof does not match this device's key");
    }
    this.parent = c.parent_node_id;
    conn.send(A.clear({ kind: "proof", proof: {
      device_proof: A.deviceProof(link.key, link.device_id, dn, c.parent_nonce, c.parent_node_id) } }));
    const keys = A.sessionKeys(link.key, dn, c.parent_nonce);
    this._tx = A.sealer(this.crypto, keys.d2p, A.D2P);
    this._rx = A.opener(this.crypto, keys.p2d, A.P2D);
    this._lastRx = this._lastTx = Date.now();
    await this._send({ kind: "capabilities", capabilities: this.capabilities() });
  }

  capabilities() {
    return { memory_budget_bytes: BigInt(this.budget), cores: this.cores, encodings: ENCODINGS,
             device_model: this.deviceModel, charging: this.charging, thermal: 0, max_inflight: this.maxInflight };
  }

  async _send(frame) {                          // seal in order: frames must leave in seq order
    if (!this._tx || !this._conn) throw new Closed("not attached");
    const conn = this._conn, tx = this._tx;
    const prev = this._sending || Promise.resolve();
    const p = prev.then(async () => { conn.send(await tx.seal(frame)); this._lastTx = Date.now(); });
    this._sending = p.catch(() => {});
    return p;
  }

  _tick(conn) {
    const now = Date.now();
    if (now - this._lastRx > A.IDLE_CLOSE_MS) { conn.close(); return; }
    if (now - this._lastTx >= A.HEARTBEAT_MS) {
      this._send({ kind: "heartbeat", heartbeat: { time_ms: BigInt(now), charging: this.charging } }).catch(() => {});
    }
  }

  async _receive(conn) {
    for (;;) {
      const f = await this._rx.open(await conn.recv());
      this._lastRx = Date.now();
      switch (f.kind) {
        case "call": await this._onCall(f.call); break;
        case "weight_chunk": await this._onChunk(f.weight_chunk); break;
        case "assign": this._onAssign(f.assign); break;
        case "release": for (const eid of f.release.expert_ids) this._drop(eid); this.status(); break;
        case "heartbeat": break;
        case "goodbye": return;
        case "error":
          if (f.error.message === "revoked") { this._stop = true; throw new Refused("revoked"); }
          return;
        default: throw new A.ProtocolError(`a parent may not send ${f.kind}`);
      }
    }
  }

  // -- weights ----------------------------------------------------------------------------------
  _held() {                                     // FP16 payload bytes of the experts loaded
    let n = 0;
    for (const s of this.sizes.values()) n += s;
    return n;
  }

  _used() {
    let n = 0;
    for (const s of this.sizes.values()) n += s;
    for (const i of this.incoming.values()) if (!i.error) n += Number(i.spec.size);
    return n;
  }

  _onAssign(a) {
    for (const spec of a.experts) {
      const eid = spec.expert_id;
      if (this.incoming.has(eid)) throw new A.ProtocolError(`${eid} assigned twice`);
      this._drop(eid);
      const h = spec.hidden, f = spec.ffn, size = Number(spec.size);
      let error = "";
      if (h <= 0 || f <= 0 || size !== 6 * h * f) error = "size is not 2 x 3 x hidden x ffn";
      else if (spec.sha256.length !== 32) error = "sha256 must be 32 bytes";
      else if (this._used() + size > this.budget) error = "over the memory budget";
      let buf = null;
      if (!error) {
        try { buf = new Uint8Array(size); } catch { error = "out of memory"; }
      }
      this.incoming.set(eid, { spec, error, got: 0, buf });
    }
  }

  async _onChunk(c) {
    const inc = this.incoming.get(c.expert_id);
    if (!inc) throw new A.ProtocolError("weights for an expert that was not assigned");
    const n = c.data.length, off = Number(c.offset), size = Number(inc.spec.size);
    if (!inc.error) {
      if (off !== inc.got || n > A.CHUNK || inc.got + n > size) {
        inc.error = "chunks out of order or past the expert's size"; inc.buf = null;
      } else { inc.buf.set(c.data, inc.got); inc.got += n; }
    }
    if (!c.last) return;
    this.incoming.delete(c.expert_id);
    const eid = c.expert_id, spec = inc.spec;
    let error = inc.error;
    if (!error && inc.got !== size) error = "payload shorter than its size";
    if (!error && !A.equalCT(await this.crypto.sha256(inc.buf), spec.sha256)) error = "sha256 mismatch";
    if (!error) {
      try {
        this.experts.set(eid, new A.Expert(inc.buf, spec.hidden, spec.ffn));
        this.sizes.set(eid, size);
      } catch (e) {
        if (!(e instanceof RangeError)) throw e;
        error = "out of memory";                  // the tab could not allocate the FP32 weights
      }
    }
    inc.buf = null;
    await this._send({ kind: "loaded", loaded: { expert_id: eid, ok: !error, error } });
    this.status();
  }

  _drop(eid) {
    this.experts.delete(eid);
    this.sizes.delete(eid);
    const inc = this.incoming.get(eid);
    if (inc && !inc.error) { inc.error = "released"; inc.buf = null; }
  }

  // -- calls ------------------------------------------------------------------------------------
  async _onCall(call) {
    this.calls++;
    if (this._inflight >= this.maxInflight) {
      this.overloaded++;
      await this._reply({ call_id: call.call_id, items: call.items.map((i) => ({ expert_id: i.expert_id, status: A.STATUS.OVERLOADED })) });
      return;
    }
    this._inflight++;
    try {
      const t0 = performance.now();
      const items = call.items.map((it) => {
        const ex = this.experts.get(it.expert_id);
        if (!ex) return { expert_id: it.expert_id, status: A.STATUS.NOT_HOSTED };
        const output = A.computeItem(ex, it.tensor);   // a ProtocolError closes the session
        this.items++;
        return { expert_id: it.expert_id, status: A.STATUS.OK, output };
      });
      const ms = performance.now() - t0;
      this.computeMs.push(ms);
      if (this.computeMs.length > 256) this.computeMs.shift();
      await this._reply({ call_id: call.call_id, items, compute_ms: ms });
    } finally {
      this._inflight--;
    }
    if (!this._statusTimer) {                    // at most one status a second, and always the latest
      this._statusTimer = setTimeout(() => { this._statusTimer = null; this.status(); }, 1000);
    }
  }

  async _reply(r) {
    try { await this._send({ kind: "result", result: r }); } catch { /* the session is gone; the parent computed it */ }
  }
}

function withTimeout(p, ms) {
  let t;
  return Promise.race([p, new Promise((_, rej) => { t = setTimeout(() => rej(new Closed("handshake timed out")), ms); })])
    .finally(() => clearTimeout(t));
}
