// SPDX-License-Identifier: AGPL-3.0-only
//! The small part of HTTP/1.1 and WebSocket (RFC 6455) the devices port needs: read one request
//! head, answer it with a plain response or the 101 upgrade, then exchange messages.
//!
//! Server side: client frames must be masked (5.1), ours are not. Fragmented messages are
//! reassembled, control frames may come between fragments, a message over `max` bytes is an
//! error (the connection closes), and no extension is negotiated (no compression). A ping is
//! handed to the caller to answer; a close is answered by the caller closing.

use base64::Engine as _;
use sha1::{Digest, Sha1};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt,
};

/// A request head larger than this is refused.
pub const MAX_HEAD: usize = 16 * 1024;
const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

pub const OP_CONT: u8 = 0x0;
pub const OP_TEXT: u8 = 0x1;
pub const OP_BINARY: u8 = 0x2;
pub const OP_CLOSE: u8 = 0x8;
pub const OP_PING: u8 = 0x9;
pub const OP_PONG: u8 = 0xA;

fn bad(s: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, s.into())
}

/// One request head.
#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    /// the request target as sent, query included
    pub path: String,
    pub headers: Vec<(String, String)>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn has_token(&self, name: &str, token: &str) -> bool {
        self.header(name)
            .is_some_and(|v| v.split(',').any(|t| t.trim().eq_ignore_ascii_case(token)))
    }

    /// A WebSocket opening handshake (4.2.1): GET, Upgrade: websocket, Connection: Upgrade,
    /// version 13 and a key.
    pub fn upgrade_key(&self) -> Option<&str> {
        let ok = self.method == "GET"
            && self.has_token("upgrade", "websocket")
            && self.has_token("connection", "upgrade")
            && self.header("sec-websocket-version") == Some("13");
        self.header("sec-websocket-key").filter(|_| ok).filter(|k| {
            base64::engine::general_purpose::STANDARD
                .decode(k.trim())
                .is_ok_and(|b| b.len() == 16)
        })
    }
}

/// Read one request head (through the blank line). Bytes after it stay in the reader. At most
/// MAX_HEAD + 1 bytes are ever buffered: a longer head is refused as it arrives.
pub async fn read_request<R: AsyncBufRead + Unpin>(r: &mut R) -> std::io::Result<Request> {
    let mut head = Vec::new();
    loop {
        let room = (MAX_HEAD + 1 - head.len()) as u64;
        let n = (&mut *r).take(room).read_until(b'\n', &mut head).await?;
        if head.len() > MAX_HEAD {
            return Err(bad("request head too large"));
        }
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        if head.ends_with(b"\r\n\r\n") || head.ends_with(b"\n\n") {
            break;
        }
    }
    let text = std::str::from_utf8(&head).map_err(|_| bad("not an HTTP request"))?;
    let mut lines = text.lines();
    let mut first = lines.next().unwrap_or("").split(' ');
    let (method, path, version) = (first.next(), first.next(), first.next());
    let (Some(method), Some(path), Some(version)) = (method, path, version) else {
        return Err(bad("not an HTTP request"));
    };
    if !version.starts_with("HTTP/1.") || method.is_empty() || path.is_empty() {
        return Err(bad("not an HTTP request"));
    }
    let mut headers = Vec::new();
    for line in lines.take_while(|l| !l.trim_end_matches('\r').is_empty()) {
        let Some((k, v)) = line.split_once(':') else {
            return Err(bad("bad header line"));
        };
        if k.is_empty() || k.bytes().any(|b| b <= b' ' || b >= 0x7f) || headers.len() >= 64 {
            return Err(bad("bad header line"));
        }
        headers.push((k.to_string(), v.trim().to_string()));
    }
    Ok(Request {
        method: method.to_string(),
        path: path.to_string(),
        headers,
    })
}

/// Sec-WebSocket-Accept for a key.
pub fn accept_key(key: &str) -> String {
    let mut h = Sha1::new();
    h.update(key.trim().as_bytes());
    h.update(GUID.as_bytes());
    base64::engine::general_purpose::STANDARD.encode(h.finalize())
}

pub fn upgrade_response(key: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n",
        accept_key(key)
    )
    .into_bytes()
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        426 => "Upgrade Required",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

/// A complete response that closes the connection: status line, the headers given, then
/// Content-Length and Connection: close, then the body.
pub fn response(status: u16, headers: &[(&str, String)], body: &[u8]) -> Vec<u8> {
    let mut out = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    for (k, v) in headers {
        out.push_str(&format!("{k}: {v}\r\n"));
    }
    out.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    ));
    let mut out = out.into_bytes();
    out.extend_from_slice(body);
    out
}

/// A short plain-text answer ("not found\n", "busy\n").
pub fn text_response(status: u16, body: &str) -> Vec<u8> {
    response(
        status,
        &[("Content-Type", "text/plain; charset=utf-8".to_string())],
        body.as_bytes(),
    )
}

/// One frame, masked with `mask` when given (a client's frames).
pub fn encode(opcode: u8, payload: &[u8], mask: Option<[u8; 4]>) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 14);
    out.push(0x80 | opcode);
    let m = if mask.is_some() { 0x80 } else { 0 };
    let n = payload.len();
    if n < 126 {
        out.push(m | n as u8);
    } else if n <= 0xffff {
        out.push(m | 126);
        out.extend_from_slice(&(n as u16).to_be_bytes());
    } else {
        out.push(m | 127);
        out.extend_from_slice(&(n as u64).to_be_bytes());
    }
    match mask {
        Some(k) => {
            out.extend_from_slice(&k);
            out.extend(payload.iter().enumerate().map(|(i, b)| b ^ k[i % 4]));
        }
        None => out.extend_from_slice(payload),
    }
    out
}

/// A close frame's payload: the code, then a short reason.
pub fn close_payload(code: u16, why: &str) -> Vec<u8> {
    let mut p = code.to_be_bytes().to_vec();
    p.extend_from_slice(&why.as_bytes()[..why.len().min(120)]);
    p
}

/// What the peer sent.
#[derive(Debug, PartialEq, Eq)]
pub enum Msg {
    Binary(Vec<u8>),
    Text(Vec<u8>),
    Ping(Vec<u8>),
    /// the close code, when the frame carried one
    Close(Option<u16>),
}

/// Reads messages from one side of a connection.
pub struct Reader<R> {
    r: R,
    /// the largest message accepted, in bytes
    pub max: usize,
    /// frames must be masked (we are the server)
    masked: bool,
    /// a fragmented message in progress (opcode, data so far); a control frame may come between
    partial: Option<(u8, Vec<u8>)>,
}

impl<R: AsyncRead + Unpin> Reader<R> {
    pub fn server(r: R, max: usize) -> Reader<R> {
        Reader {
            r,
            max,
            masked: true,
            partial: None,
        }
    }

    pub fn client(r: R, max: usize) -> Reader<R> {
        Reader {
            r,
            max,
            masked: false,
            partial: None,
        }
    }

    async fn frame(&mut self, room: usize) -> std::io::Result<(bool, u8, Vec<u8>)> {
        let mut h = [0u8; 2];
        self.r.read_exact(&mut h).await?;
        let fin = h[0] & 0x80 != 0;
        if h[0] & 0x70 != 0 {
            return Err(bad("reserved bits set (no extension was negotiated)"));
        }
        let op = h[0] & 0x0f;
        let masked = h[1] & 0x80 != 0;
        if masked != self.masked {
            return Err(bad(if self.masked {
                "client frame not masked"
            } else {
                "server frame masked"
            }));
        }
        let mut n = (h[1] & 0x7f) as u64;
        if n == 126 {
            let mut b = [0u8; 2];
            self.r.read_exact(&mut b).await?;
            n = u16::from_be_bytes(b) as u64;
        } else if n == 127 {
            let mut b = [0u8; 8];
            self.r.read_exact(&mut b).await?;
            n = u64::from_be_bytes(b);
        }
        let control = op >= 0x8;
        if control && (n > 125 || !fin) {
            return Err(bad("bad control frame"));
        }
        if !control && n > room as u64 {
            return Err(bad(format!("message over {} bytes", self.max)));
        }
        let mut key = [0u8; 4];
        if masked {
            self.r.read_exact(&mut key).await?;
        }
        let mut p = vec![0u8; n as usize];
        self.r.read_exact(&mut p).await?;
        if masked {
            for (i, b) in p.iter_mut().enumerate() {
                *b ^= key[i % 4];
            }
        }
        Ok((fin, op, p))
    }

    /// The next message (pongs are skipped). An error means the connection is unusable.
    pub async fn recv(&mut self) -> std::io::Result<Msg> {
        loop {
            let msg = &mut self.partial;
            let room = self.max - msg.as_ref().map_or(0, |m| m.1.len());
            let (fin, op, p) = self.frame(room).await?;
            let msg = &mut self.partial;
            match op {
                OP_PING => return Ok(Msg::Ping(p)),
                OP_PONG => continue,
                OP_CLOSE => {
                    return Ok(Msg::Close(
                        (p.len() >= 2).then(|| u16::from_be_bytes([p[0], p[1]])),
                    ))
                }
                OP_TEXT | OP_BINARY if msg.is_none() => *msg = Some((op, p)),
                OP_CONT if msg.is_some() => msg.as_mut().unwrap().1.extend_from_slice(&p),
                _ => return Err(bad(format!("unexpected opcode {op}"))),
            }
            if fin {
                let (op, data) = msg.take().unwrap();
                return Ok(if op == OP_TEXT {
                    Msg::Text(data)
                } else {
                    Msg::Binary(data)
                });
            }
        }
    }
}

/// Write one unmasked frame (the server's) and flush.
pub async fn send<W: AsyncWrite + Unpin>(w: &mut W, op: u8, payload: &[u8]) -> std::io::Result<()> {
    w.write_all(&encode(op, payload, None)).await?;
    w.flush().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::BufReader;

    #[test]
    fn accept_key_matches_rfc6455() {
        // RFC 6455 section 1.3
        assert_eq!(
            accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[tokio::test]
    async fn reads_a_handshake_and_fragmented_masked_messages() {
        let head = "GET /brahma/attach/v1 HTTP/1.1\r\nHost: a:1\r\nUpgrade: websocket\r\nConnection: keep-alive, Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n";
        let mut wire = head.as_bytes().to_vec();
        let m = Some([1, 2, 3, 4]);
        // "hel" + ping + "lo", then a 70000-byte message, then a close
        let mut first = encode(OP_BINARY, b"hel", m);
        first[0] &= 0x7f; // not FIN
        wire.extend(first);
        wire.extend(encode(OP_PING, b"p", m));
        wire.extend(encode(OP_CONT, b"lo", m));
        wire.extend(encode(OP_BINARY, &vec![9u8; 70000], m));
        wire.extend(encode(OP_CLOSE, &close_payload(1000, "bye"), m));
        let mut r = BufReader::new(&wire[..]);
        let req = read_request(&mut r).await.unwrap();
        assert_eq!(req.path, "/brahma/attach/v1");
        assert_eq!(req.upgrade_key(), Some("dGhlIHNhbXBsZSBub25jZQ=="));
        let mut rd = Reader::server(r, 1 << 20);
        assert_eq!(rd.recv().await.unwrap(), Msg::Ping(b"p".to_vec()));
        assert_eq!(rd.recv().await.unwrap(), Msg::Binary(b"hello".to_vec()));
        assert_eq!(rd.recv().await.unwrap(), Msg::Binary(vec![9u8; 70000]));
        assert_eq!(rd.recv().await.unwrap(), Msg::Close(Some(1000)));
    }

    #[tokio::test]
    async fn refuses_a_head_past_the_limit_without_reading_it_all() {
        // one long line, no newline: refused once MAX_HEAD + 1 bytes are in, the rest unread
        let mut wire = b"GET /".to_vec();
        wire.extend(vec![b'a'; 4 * MAX_HEAD]);
        let mut r = BufReader::with_capacity(1024, &wire[..]);
        let e = read_request(&mut r).await.unwrap_err();
        assert!(e.to_string().contains("too large"), "{e}");
        let mut rest = Vec::new();
        r.read_to_end(&mut rest).await.unwrap();
        assert_eq!(rest.len(), wire.len() - (MAX_HEAD + 1));
        // many short header lines adding up past the limit
        let mut wire = b"GET / HTTP/1.1\r\n".to_vec();
        while wire.len() <= MAX_HEAD {
            wire.extend(b"X-Pad: 0123456789abcdef\r\n");
        }
        wire.extend(b"\r\n");
        let e = read_request(&mut BufReader::new(&wire[..]))
            .await
            .unwrap_err();
        assert!(e.to_string().contains("too large"), "{e}");
    }

    #[tokio::test]
    async fn refuses_unmasked_and_oversized_frames() {
        let w = encode(OP_BINARY, b"x", None);
        assert!(Reader::server(&w[..], 10).recv().await.is_err());
        let w = encode(OP_BINARY, &[0u8; 11], Some([0; 4]));
        assert!(Reader::server(&w[..], 10).recv().await.is_err());
        // two fragments that only together pass the limit
        let mut a = encode(OP_BINARY, &[0u8; 6], Some([0; 4]));
        a[0] &= 0x7f;
        a.extend(encode(OP_CONT, &[0u8; 6], Some([0; 4])));
        assert!(Reader::server(&a[..], 10).recv().await.is_err());
        let w = encode(OP_BINARY, b"ok", None);
        assert_eq!(
            Reader::client(&w[..], 10).recv().await.unwrap(),
            Msg::Binary(b"ok".to_vec())
        );
    }

    #[test]
    fn a_plain_request_has_no_upgrade_key() {
        let req = Request {
            method: "GET".into(),
            path: "/".into(),
            headers: vec![("Upgrade".into(), "websocket".into())],
        };
        assert_eq!(req.upgrade_key(), None);
        let r = text_response(404, "not found\n");
        assert!(String::from_utf8(r)
            .unwrap()
            .starts_with("HTTP/1.1 404 Not Found\r\n"));
    }
}
