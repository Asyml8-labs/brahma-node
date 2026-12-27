# SPDX-License-Identifier: AGPL-3.0-only
"""Attach protocol v1: keys, proofs, frame sealing, pairing links and the raw weight format.

Everything here is pure computation shared by the parent (hub) and every device port; the exact
rules are in docs/attach-protocol.md and the golden values in devices/fixtures/v1/.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import struct
from dataclasses import dataclass
from urllib.parse import parse_qs, quote, urlsplit

import numpy as np
import torch
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from ..generated import attach_pb2 as apb

VERSION = 1
PROTOCOL = b"brahma-attach-v1"
PATH = "/brahma/attach/v1"
NONCE_BYTES = 32
KEY_BYTES = 32
MAX_MESSAGE = 8 << 20            # bytes per WebSocket message
CHUNK = 1 << 20                  # weight bytes per WeightChunk
HEARTBEAT_S = 2.0
IDLE_CLOSE_S = 10.0
D2P, P2D = b"d2p\x00", b"p2d\x00"  # direction tags in the AES-GCM nonce
CLEAR_KINDS = {"hello", "challenge", "proof", "error"}


class ProtocolError(Exception):
    """The peer broke the protocol; the connection must close."""


def _hkdf(ikm: bytes, salt: bytes | None, info: bytes, length: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(ikm)


def device_key(mesh_key: str, device_id: str) -> bytes:
    """HKDF-SHA256(ikm = mesh key UTF-8, no salt, info = "brahma-device-v1|" + device id), 32 bytes."""
    return _hkdf(mesh_key.encode(), None, b"brahma-device-v1|" + device_id.encode(), KEY_BYTES)


def _transcript(role: bytes, device_id: str, device_nonce: bytes, parent_nonce: bytes,
                parent_node_id: int) -> bytes:
    return (PROTOCOL + b"|" + role + b"|" + device_id.encode() + b"|" + device_nonce + parent_nonce
            + struct.pack("<I", parent_node_id))


def parent_proof(key: bytes, device_id: str, device_nonce: bytes, parent_nonce: bytes, parent_node_id: int) -> bytes:
    return hmac.new(key, _transcript(b"parent", device_id, device_nonce, parent_nonce, parent_node_id),
                    hashlib.sha256).digest()


def device_proof(key: bytes, device_id: str, device_nonce: bytes, parent_nonce: bytes, parent_node_id: int) -> bytes:
    return hmac.new(key, _transcript(b"device", device_id, device_nonce, parent_nonce, parent_node_id),
                    hashlib.sha256).digest()


def session_keys(key: bytes, device_nonce: bytes, parent_nonce: bytes) -> tuple[bytes, bytes]:
    """-> (device-to-parent key, parent-to-device key)."""
    okm = _hkdf(key, device_nonce + parent_nonce, PROTOCOL + b"|session", 2 * KEY_BYTES)
    return okm[:KEY_BYTES], okm[KEY_BYTES:]


def clear(frame: apb.Frame) -> bytes:
    """A handshake frame: seq 0, then the Frame protobuf in the clear."""
    if frame.WhichOneof("kind") not in CLEAR_KINDS:
        raise ProtocolError(f"{frame.WhichOneof('kind')} may not be sent in the clear")
    return struct.pack("<Q", 0) + frame.SerializeToString()


class Sealer:
    """Seals outgoing frames: seq (u64 LE, from 1) || AES-256-GCM(key, nonce = dir || seq, aad = seq header)."""

    def __init__(self, key: bytes, direction: bytes):
        self.aead, self.dir, self.seq = AESGCM(key), direction, 0

    def seal(self, frame: apb.Frame) -> bytes:
        self.seq += 1
        head = struct.pack("<Q", self.seq)
        return head + self.aead.encrypt(self.dir + head, frame.SerializeToString(), head)


class Opener:
    """Opens incoming sealed frames; any gap, replay, reorder or bad tag is a ProtocolError."""

    def __init__(self, key: bytes, direction: bytes):
        self.aead, self.dir, self.seq = AESGCM(key), direction, 0

    def open(self, msg: bytes) -> apb.Frame:
        if len(msg) < 8 + 16:
            raise ProtocolError("short frame")
        head = msg[:8]
        seq = struct.unpack("<Q", head)[0]
        if seq != self.seq + 1:
            raise ProtocolError(f"sequence {seq}, expected {self.seq + 1}")
        try:
            body = self.aead.decrypt(self.dir + head, msg[8:], head)
        except Exception as e:                       # InvalidTag
            raise ProtocolError("bad frame tag") from e
        self.seq = seq
        f = apb.Frame()
        f.ParseFromString(body)
        return f


def open_clear(msg: bytes) -> apb.Frame:
    if len(msg) < 8 or struct.unpack("<Q", msg[:8])[0] != 0:
        raise ProtocolError("expected a clear handshake frame (seq 0)")
    f = apb.Frame()
    f.ParseFromString(msg[8:])
    if f.WhichOneof("kind") not in CLEAR_KINDS:
        raise ProtocolError(f"{f.WhichOneof('kind')} sent in the clear")
    return f


# -- pairing links -------------------------------------------------------------------------------

def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


@dataclass(frozen=True)
class Link:
    host: str
    port: int
    device_id: str
    key: bytes
    node_id: int = 0
    name: str = ""

    def url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        q = f"id={quote(self.device_id)}&key={_b64(self.key)}&node={self.node_id}"
        if self.name:
            q += f"&name={quote(self.name)}"
        return f"brahma-attach://{host}:{self.port}/?{q}"

    def ws_url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"ws://{host}:{self.port}{PATH}"


def parse_link(url: str) -> Link:
    u = urlsplit(url.strip())
    if u.scheme != "brahma-attach" or not u.hostname or not u.port:
        raise ValueError("not a brahma-attach:// link")
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    key = _unb64(q["key"])
    if len(key) != KEY_BYTES:
        raise ValueError("device key must be 32 bytes")
    return Link(u.hostname, int(u.port), q["id"], key, int(q.get("node", 0)), q.get("name", ""))


HOST_PATH = "/brahma/host"       # the browser device page (served by brahma-expertd's devices port)


def browser_url(link: Link) -> str:
    """The browser device page for a pairing link (printed by `brahma device pair`). The link rides in
    the fragment, which browsers never send to a server; the page drops it from the address bar."""
    host = f"[{link.host}]" if ":" in link.host else link.host
    return f"http://{host}:{link.port}{HOST_PATH}#link={quote(link.url(), safe='')}"


def secure_browser_url(link: Link, origin: str) -> str:
    """The same page on the node's secure address (docs/node-https.md), e.g. https://<name>:47181."""
    return f"{origin}{HOST_PATH}#link={quote(link.url(), safe='')}"


def tensor_bytes(numel: int, encoding: int) -> int:
    """Exact byte length of a Tensor's data: INT8 and INT4 carry whole groups of 64, padding included."""
    if encoding == apb.FP32:
        return 4 * numel
    if encoding == apb.FP16:
        return 2 * numel
    groups = -(-numel // 64)
    if encoding == apb.INT8:
        return 2 * groups + 64 * groups
    if encoding == apb.INT4:
        return 2 * groups + 32 * groups
    raise ValueError(f"unknown encoding {encoding}")


# -- brahma-expert-raw-v1 ------------------------------------------------------------------------

def raw_expert(w: dict) -> tuple[bytes, int, int]:
    """FP16 little-endian gate [F,H] || up [F,H] || down [H,F], row-major. -> (payload, H, F)."""
    gate, up, down = (w[k].detach().cpu().to(torch.float16).contiguous() for k in ("gate", "up", "down"))
    f, h = gate.shape
    if tuple(up.shape) != (f, h) or tuple(down.shape) != (h, f):
        raise ValueError("expert shapes do not match gate [F,H], up [F,H], down [H,F]")
    payload = b"".join(t.numpy().astype("<f2").tobytes() for t in (gate, up, down))
    return payload, int(h), int(f)


def parse_raw(payload: bytes, hidden: int, ffn: int) -> dict[str, np.ndarray]:
    n = hidden * ffn
    if len(payload) != 6 * n:
        raise ValueError(f"raw expert is {len(payload)} bytes, expected {6 * n}")
    a = np.frombuffer(payload, dtype="<f2")
    return {"gate": a[:n].reshape(ffn, hidden), "up": a[n:2 * n].reshape(ffn, hidden),
            "down": a[2 * n:].reshape(hidden, ffn)}


def spec_for(eid: str, payload: bytes, hidden: int, ffn: int) -> apb.ExpertSpec:
    return apb.ExpertSpec(expert_id=eid, hidden=hidden, ffn=ffn, size=len(payload),
                          sha256=hashlib.sha256(payload).digest())
