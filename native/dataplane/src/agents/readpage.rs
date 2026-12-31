// SPDX-License-Identifier: AGPL-3.0-only
//! Read a public web page as text. The model names the address, so a page must not be able to
//! steer it at this machine or the network it is on: https only, every address the name resolves
//! to must be public, the connection goes to an address that was checked (a second DNS answer is
//! never asked for), and each redirect is checked the same way. Sizes and time are capped. No
//! cookies, no proxy, no scripts.

use super::{cut, permit::site_of};
use http_body_util::{BodyExt as _, Empty};
use regex::Regex;
use reqwest::Url;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, ToSocketAddrs as _};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

const MAX_BYTES: usize = 2 << 20;
const MAX_REDIRECTS: usize = 5;
const TOTAL: Duration = Duration::from_secs(30);
/// One connect or one read.
const STEP: Duration = Duration::from_secs(10);
const NOT_AN_ADDRESS: &str = "that is not a web address";
/// The start of what is said of a page that its scripts draw, such as a map.
pub const NEEDS_BROWSER: &str =
    "This page shows its content only in a web browser, so it can't be read here";
/// A page with scripts, no links and fewer characters than this beside its title is such a page.
const DRAWN: usize = 200;

fn regex(s: &str) -> Regex {
    Regex::new(s).expect("a regex")
}

static TEXT: LazyLock<Regex> =
    LazyLock::new(|| regex(r"(?i)^(text/|application/(json|xml|[\w.-]+\+(json|xml)))"));
static CHARSET: LazyLock<Regex> = LazyLock::new(|| regex(r#"charset=["']?([\w-]+)"#));
static META_CHARSET: LazyLock<Regex> =
    LazyLock::new(|| regex(r#"(?i)<meta[^>]+charset=["']?([\w-]+)"#));
static BLANKS: LazyLock<Regex> = LazyLock::new(|| regex(r"[ \t\r\x0c\x0b\u{a0}]+"));

/// A public unicast address, also when an IPv6 address carries an IPv4 one inside.
fn is_public(ip: IpAddr) -> bool {
    let IpAddr::V6(v6) = ip else {
        return crate::publicnet::is_global(ip);
    };
    let s = v6.segments();
    let v4 = |hi: u16, lo: u16| Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo));
    let inner = match s {
        [0, 0, 0, 0, 0, 0xffff, a, b] => Some(v4(a, b)),
        [0x2002, a, b, ..] => Some(v4(a, b)),      // 6to4
        [0x2001, 0, .., a, b] => Some(v4(!a, !b)), // Teredo
        [0x64, 0xff9b, 0, 0, 0, 0, a, b] => Some(v4(a, b)), // NAT64
        _ => None,
    };
    match inner {
        Some(v4) => is_public(v4.into()),
        // only 2000::/3 is given out, and 3fff::/20 of it is for documentation
        None => {
            let given = s[0] >> 13 == 1 && (s[0], s[1] >> 12) != (0x3fff, 0);
            given && crate::publicnet::is_global(ip)
        }
    }
}

/// How a page is reached; the tests have their own site.
struct Net {
    look_up: fn(&str, u16) -> std::io::Result<Vec<SocketAddr>>,
    is_public: fn(IpAddr) -> bool,
    tls: Arc<rustls::ClientConfig>,
}

fn look_up(host: &str, port: u16) -> std::io::Result<Vec<SocketAddr>> {
    (host, port).to_socket_addrs().map(Iterator::collect)
}

/// The page's text, at most about `room` characters, with its final address on the first line.
/// Err: why it was not read, for the model and the owner. It blocks for half a minute at most, so
/// call it through `Stop::wait`. `stay`: a redirect to another website is not followed, for a site
/// the owner allowed for good: that yes is not one for where the site leads.
pub fn read(url: &str, room: usize, stay: bool) -> Result<String, String> {
    let net = Net {
        look_up,
        is_public,
        tls: Arc::new(crate::auth::net::client_config()?),
    };
    net.read(url, room, stay)
}

struct Page {
    ctype: String,
    data: Vec<u8>,
}

enum Got {
    Page(Page),
    Moved(String),
}

/// `url` split, when it is one this tool may ask for.
fn checked(url: &str) -> Result<Url, String> {
    let (scheme, rest) = url.split_once(':').unwrap_or(("", url));
    if !scheme.eq_ignore_ascii_case("https") {
        return Err("only https pages are read".into());
    }
    let rest = rest.strip_prefix("//").ok_or(NOT_AN_ADDRESS)?;
    let host = rest.split(['/', '\\', '?', '#']).next().unwrap_or("");
    if host.is_empty() || host.contains('@') {
        return Err(NOT_AN_ADDRESS.into());
    }
    Url::parse(url).map_err(|_| NOT_AN_ADDRESS.into())
}

impl Net {
    fn read(&self, url: &str, room: usize, stay: bool) -> Result<String, String> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?;
        let all = async { tokio::time::timeout(TOTAL, self.follow(url.trim(), stay)).await };
        let (url, page) = rt
            .block_on(all)
            .map_err(|_| "the page took too long".to_string())??;
        page.show(&url, room)
    }

    async fn follow(&self, url: &str, stay: bool) -> Result<(String, Page), String> {
        let mut url = url.to_string();
        let site = site_of(&url);
        for _ in 0..=MAX_REDIRECTS {
            let at = checked(&url)?;
            match self.get(&at).await? {
                Got::Page(p) => return Ok((url, p)),
                Got::Moved(to) => url = at.join(&to).map_err(|_| NOT_AN_ADDRESS)?.into(),
            }
            if stay && site_of(&url) != site {
                return Err(format!(
                    "that page leads to another website: {url}\nTo read it, ask for that address."
                ));
            }
        }
        Err("the page redirects too many times".into())
    }

    async fn get(&self, url: &Url) -> Result<Got, String> {
        let host = url.host_str().unwrap_or("").trim_matches(['[', ']']);
        let port = url.port().unwrap_or(443);
        let found = (self.look_up)(host, port).unwrap_or_default();
        if found.is_empty() {
            return Err(format!("{host} was not found"));
        }
        if !found.iter().all(|a| (self.is_public)(a.ip())) {
            return Err(format!(
                "{host} is on this computer or a private network, which this tool never reads"
            ));
        }
        let mut why = String::new();
        for at in found.into_iter().take(3) {
            match self.ask(url, host, at).await {
                Ok(r) => return answer(r).await,
                Err(e) => why = e,
            }
        }
        Err(format!("{host} did not answer ({why})"))
    }

    /// One GET over a connection to `at`, with `host` as the name asked for and proved.
    async fn ask(
        &self,
        url: &Url,
        host: &str,
        at: SocketAddr,
    ) -> Result<http::Response<hyper::body::Incoming>, String> {
        fn why(e: impl std::fmt::Display) -> String {
            e.to_string()
        }
        async fn step<T>(f: impl std::future::Future<Output = T>) -> Result<T, String> {
            tokio::time::timeout(STEP, f)
                .await
                .map_err(|_| "timed out".into())
        }
        let name = rustls_pki_types::ServerName::try_from(host.to_string()).map_err(why)?;
        let tcp = step(tokio::net::TcpStream::connect(at))
            .await?
            .map_err(why)?;
        let tls = tokio_rustls::TlsConnector::from(self.tls.clone());
        let tls = step(tls.connect(name, tcp)).await?.map_err(why)?;
        let io = hyper_util::rt::TokioIo::new(tls);
        let (mut send, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .map_err(why)?;
        tokio::spawn(conn);
        let query = url.query().map_or(String::new(), |q| format!("?{q}"));
        let port = url.port().map_or(String::new(), |p| format!(":{p}"));
        let req = http::Request::get(format!("{}{query}", url.path()))
            .header("Host", format!("{}{port}", url.host_str().unwrap_or(host)))
            .header("User-Agent", "Mozilla/5.0 (compatible; Brahma)")
            .header("Accept", "text/html,text/*,application/json")
            .header("Accept-Encoding", "identity")
            .header("Connection", "close")
            .body(Empty::<bytes::Bytes>::new())
            .map_err(why)?;
        step(send.send_request(req)).await?.map_err(why)
    }
}

async fn answer(r: http::Response<hyper::body::Incoming>) -> Result<Got, String> {
    let head = |k: &str| {
        let v = r.headers().get(k)?;
        Some(String::from_utf8_lossy(v.as_bytes()).into_owned())
    };
    let status = r.status();
    if let (301 | 302 | 303 | 307 | 308, Some(to)) = (status.as_u16(), head("location")) {
        return Ok(Got::Moved(to));
    }
    if status != 200 {
        return Err(format!("the site answered {status}"));
    }
    let ctype = head("content-type").unwrap_or_else(|| "text/html".into());
    if !TEXT.is_match(&ctype) {
        let kind = ctype.split(';').next().unwrap_or("");
        return Err(format!("that address is not a page of text ({kind})"));
    }
    if head("content-encoding").is_some_and(|e| !e.eq_ignore_ascii_case("identity")) {
        return Err("the site sent the page in a form this tool does not read".into());
    }
    let chunked = head("transfer-encoding").is_some();
    let (mut body, mut data) = (r.into_body(), Vec::new());
    while data.len() < MAX_BYTES {
        let next = tokio::time::timeout(STEP, body.frame()).await;
        match next.map_err(|_| "the page stopped loading (timed out)")? {
            None => break,
            Some(Ok(f)) => data.extend_from_slice(f.data_ref().map_or(&[], |d| d)),
            // many sites just hang up at the end
            Some(Err(e)) if !chunked && hung_up(&e) => break,
            Some(Err(e)) => return Err(format!("the page stopped loading ({e})")),
        }
    }
    data.truncate(MAX_BYTES);
    Ok(Got::Page(Page { ctype, data }))
}

fn hung_up(e: &hyper::Error) -> bool {
    let mut at = std::error::Error::source(e);
    while let Some(e) = at {
        if let Some(io) = e.downcast_ref::<std::io::Error>() {
            return io.kind() == std::io::ErrorKind::UnexpectedEof;
        }
        at = e.source();
    }
    false
}

impl Page {
    fn show(&self, url: &str, room: usize) -> Result<String, String> {
        let start = String::from_utf8_lossy(&self.data[..self.data.len().min(4096)]);
        let named = CHARSET.captures(&self.ctype);
        let named = named.or_else(|| META_CHARSET.captures(&start));
        let (mut text, wrong) = decode(&self.data, named.as_ref().map_or("utf-8", |c| &c[1]));
        let first = cut(text.trim_start(), 15).to_lowercase();
        let html = first.starts_with("<!doctype html") || first.starts_with("<html");
        if html || self.ctype.contains("html") {
            let scripts = text.to_ascii_lowercase().contains("<script");
            let (whole, bare) = to_text(&text, url);
            if scripts && bare {
                let seen = whole.split_whitespace().collect::<Vec<_>>().join(" ");
                return Err(format!(
                    "{NEEDS_BROWSER}. All it says without one: \"{}\"",
                    cut(&seen, 2 * DRAWN)
                ));
            }
            text = whole;
        }
        let shown = cut(&text, room);
        let more = shown.len() < text.len() || self.data.len() >= MAX_BYTES;
        let note = match more {
            true => "\n[the page is longer; this is its start]",
            false => "",
        };
        Ok(format!("{url}\n\n{wrong}{shown}{note}"))
    }
}

/// 0x80 to 0x9f in windows-1252.
const WINDOWS: &str = "€\u{81}‚ƒ„…†‡ˆ‰Š‹Œ\u{8d}Ž\u{8f}\u{90}‘’“”•–—˜™š›œ\u{9d}žŸ";

fn windows_1252(b: u8) -> char {
    let high = (b as usize).checked_sub(0x80);
    high.and_then(|i| WINDOWS.chars().nth(i))
        .unwrap_or(b.into())
}

/// The page's text in `charset`, and a word to the model where that can't be read. Latin-1 is read
/// as windows-1252, as browsers do.
fn decode(data: &[u8], charset: &str) -> (String, String) {
    let name = charset.to_lowercase().replace('_', "-");
    let text = match name.as_str() {
        "utf-8" | "utf8" | "us-ascii" | "ascii" => None,
        "windows-1252" | "cp1252" | "iso-8859-1" | "iso8859-1" | "latin-1" | "latin1" => {
            return (
                data.iter().map(|&b| windows_1252(b)).collect(),
                String::new(),
            );
        }
        name => Some(system_charset(name).and_then(|(name, page)| convert(data, &name, page))),
    };
    let note = match text {
        Some(Some(text)) => return (text, String::new()),
        Some(None) => format!(
            "[the page is written in the character set {}, which this computer can't read: \
             characters below may be wrong or missing]\n",
            cut(charset, 40)
        ),
        None => String::new(),
    };
    (String::from_utf8_lossy(data).into_owned(), note)
}

/// Other character sets, as pages name them: iconv's name, and Windows' code page.
const CHARSETS: [(&str, &str, u32); 9] = [
    (
        "shift-jis shiftjis sjis x-sjis ms932 cp932 windows-31j",
        "CP932",
        932,
    ),
    ("euc-jp eucjp x-euc-jp", "EUC-JP", 20932),
    // GB18030 holds the other two
    ("gb18030 gbk x-gbk gb2312 euc-cn cp936", "GB18030", 54936),
    ("big5 big5-hkscs cn-big5 cp950", "BIG5", 950),
    (
        "euc-kr euckr ks-c-5601-1987 ksc5601 uhc cp949 windows-949",
        "CP949",
        949,
    ),
    ("koi8-r", "KOI8-R", 20866),
    ("koi8-u", "KOI8-U", 21866),
    ("ibm866 cp866", "CP866", 866),
    ("tis-620 windows-874 cp874 iso-8859-11", "CP874", 874),
];

/// Only these: a page may not choose any converter the system has.
fn system_charset(name: &str) -> Option<(String, u32)> {
    let all = |c: &&(&str, &str, u32)| c.0.split(' ').any(|n| n == name);
    if let Some((_, iconv, page)) = CHARSETS.iter().find(all) {
        return Some((iconv.to_string(), *page));
    }
    let number = |start: &str| name.strip_prefix(start)?.parse::<u32>().ok();
    if let Some(n) = number("iso-8859-").or_else(|| number("iso8859-")) {
        return (2..=16)
            .contains(&n)
            .then(|| (format!("ISO-8859-{n}"), 28590 + n));
    }
    let n = number("windows-").or_else(|| number("cp"))?;
    (1250..=1258).contains(&n).then(|| (format!("CP{n}"), n))
}

/// `data` read by the system's iconv, or None when it doesn't have this character set.
#[cfg(unix)]
fn convert(data: &[u8], charset: &str, _page: u32) -> Option<String> {
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::ptr::null_mut;
    #[cfg_attr(target_vendor = "apple", link(name = "iconv"))]
    extern "C" {
        fn iconv_open(to: *const c_char, from: *const c_char) -> *mut c_void;
        fn iconv(
            cd: *mut c_void,
            from: *mut *mut c_char,
            left: *mut usize,
            to: *mut *mut c_char,
            room: *mut usize,
        ) -> usize;
        fn iconv_close(cd: *mut c_void) -> c_int;
    }
    const BAD: &[u8] = "\u{fffd}".as_bytes();
    let charset = CString::new(charset).ok()?;
    // no byte of these becomes more than four
    let mut out = vec![0u8; data.len() * 4 + 16];
    // SAFETY: iconv reads and writes within the two buffers, whose ends `left` and `room` are,
    // and moves both on; it does not write to what it reads
    unsafe {
        let cd = iconv_open(c"UTF-8".as_ptr(), charset.as_ptr());
        if cd as isize == -1 {
            return None;
        }
        let (mut from, mut left) = (data.as_ptr() as *mut c_char, data.len());
        let (mut to, mut room) = (out.as_mut_ptr().cast::<c_char>(), out.len());
        while left > 0 {
            iconv(cd, &mut from, &mut left, &mut to, &mut room);
            // it stopped at a byte that is no character
            if left > 0 {
                if room < BAD.len() {
                    break;
                }
                std::ptr::copy_nonoverlapping(BAD.as_ptr(), to.cast(), BAD.len());
                (to, room) = (to.add(BAD.len()), room - BAD.len());
                (from, left) = (from.add(1), left - 1);
            }
        }
        // some hold the last character back, for an accent that may follow
        iconv(cd, null_mut(), null_mut(), &mut to, &mut room);
        iconv_close(cd);
        out.truncate(out.len() - room);
    }
    Some(String::from_utf8_lossy(&out).into_owned())
}

/// `data` read by Windows, or None when it doesn't have this code page.
#[cfg(windows)]
fn convert(data: &[u8], _charset: &str, page: u32) -> Option<String> {
    use windows_sys::Win32::Globalization::MultiByteToWideChar;
    let len = i32::try_from(data.len()).ok()?;
    if len == 0 {
        return Some(String::new());
    }
    // no byte becomes more than two
    let mut out = vec![0u16; data.len() * 2];
    // SAFETY: it reads `len` bytes and writes at most the length it is given
    let n = unsafe {
        MultiByteToWideChar(
            page,
            0,
            data.as_ptr(),
            len,
            out.as_mut_ptr(),
            out.len() as i32,
        )
    };
    let n = usize::try_from(n).ok().filter(|n| *n > 0)?;
    Some(String::from_utf16_lossy(&out[..n]))
}

// -- HTML ----------------------------------------------------------------------------------------

/// What is in these is not shown.
const SKIP: [&str; 6] = ["script", "style", "noscript", "svg", "template", "iframe"];
/// These start a line.
const BLOCK: [&str; 25] = [
    "p",
    "div",
    "br",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "pre",
    "table",
    "ul",
    "ol",
    "header",
    "footer",
    "nav",
    "main",
    "blockquote",
    "dt",
    "dd",
    "hr",
];
/// Up to their end tag, a `<` in these is text.
const RAW: [&str; 6] = ["script", "style", "xmp", "iframe", "noembed", "noframes"];
/// The same, but `&amp;` is read.
const RAW_TEXT: [&str; 2] = ["textarea", "title"];
const LINKS: usize = 20;

struct Tag<'a> {
    name: String,
    href: Option<&'a str>,
    /// `<br/>`
    closed: bool,
    /// where it ends
    end: usize,
}

/// The tag whose name starts at `at`, or None when it never ends.
fn tag(html: &str, at: usize) -> Option<Tag<'_>> {
    let b = html.as_bytes();
    let blank = |c: u8| matches!(c, b'\t' | b'\n' | b'\r' | 0x0c | b' ');
    let find = |from: usize, end: &dyn Fn(u8) -> bool| {
        let n = b[from..].iter().position(|&c| end(c));
        n.map_or(b.len(), |n| from + n)
    };
    let mut i = find(at, &|c| blank(c) || c == b'/' || c == b'>');
    let name = html[at..i].to_ascii_lowercase();
    let (mut href, mut closed) = (None, false);
    loop {
        match *b.get(i)? {
            b'>' => {
                let end = i + 1;
                return Some(Tag {
                    name,
                    href,
                    closed,
                    end,
                });
            }
            c if blank(c) || c == b'/' => {
                closed = c == b'/';
                i += 1;
                continue;
            }
            _ => closed = false,
        }
        let from = i;
        i = find(i + 1, &|c| blank(c) || matches!(c, b'/' | b'=' | b'>'));
        let key = &html[from..i];
        let eq = find(i, &|c| !blank(c));
        if b.get(eq) != Some(&b'=') {
            continue;
        }
        let from = find(eq + 1, &|c| !blank(c));
        let value;
        match b.get(from) {
            Some(&q @ (b'"' | b'\'')) => {
                let end = find(from + 1, &|c| c == q);
                b.get(end)?;
                (value, i) = (&html[from + 1..end], end + 1);
            }
            _ => {
                i = find(from, &|c| blank(c) || c == b'>');
                value = &html[from..i];
            }
        }
        if key.eq_ignore_ascii_case("href") {
            href = Some(value);
        }
    }
}

struct Text {
    base: Option<Url>,
    out: String,
    links: Vec<String>,
    title: String,
    skip: usize,
    in_title: bool,
}

impl Text {
    fn start(&mut self, t: &Tag) {
        let name = t.name.as_str();
        if SKIP.contains(&name) {
            self.skip += 1;
        } else if BLOCK.contains(&name) {
            self.out.push('\n');
        } else if name == "title" {
            self.in_title = true;
        } else if name == "a" && self.skip == 0 && self.links.len() < LINKS {
            let href = t.href.map(|h| unescape(h, true));
            let to = self.base.as_ref().zip(href);
            let Some(mut to) = to.and_then(|(b, h)| b.join(h.trim()).ok()) else {
                return;
            };
            to.set_fragment(None);
            let known =
                self.base.as_ref() == Some(&to) || self.links.iter().any(|l| l == to.as_str());
            if to.scheme() == "https" && !known {
                self.links.push(to.into());
            }
        }
    }

    fn end(&mut self, name: &str) {
        if SKIP.contains(&name) {
            self.skip = self.skip.saturating_sub(1);
        } else if BLOCK.contains(&name) {
            self.out.push('\n');
        } else if name == "title" {
            self.in_title = false;
        }
    }

    fn data(&mut self, s: &str) {
        if self.in_title {
            self.title += s;
        } else if self.skip == 0 {
            self.out += s;
        }
    }

    /// As Python's html.parser reads it, which is how a browser does. What is cut off at the end
    /// is dropped.
    fn feed(&mut self, html: &str) {
        let mut i = 0;
        while i < html.len() {
            let rest = &html[i..];
            let Some(at) = rest.find('<') else {
                return self.data(&unescape(rest, false));
            };
            self.data(&unescape(&rest[..at], false));
            i += at;
            let rest = &html[i..];
            let after = |from: usize, end: &str| {
                let n = rest.get(from..)?.find(end)?;
                Some(i + from + n + end.len())
            };
            let letter = |at: usize| rest.as_bytes().get(at).is_some_and(u8::is_ascii_alphabetic);
            let next = if letter(1) {
                let Some(t) = tag(html, i + 1) else { return };
                self.start(&t);
                if t.closed {
                    self.end(&t.name);
                    Some(t.end)
                } else {
                    Some(self.raw(html, &t))
                }
            } else if rest.starts_with("</") && letter(2) {
                let Some(t) = tag(html, i + 2) else { return };
                self.end(&t.name);
                Some(t.end)
            } else if let Some(comment) = rest.strip_prefix("<!--") {
                match comment {
                    r if r.starts_with('>') => Some(i + 5),
                    r if r.starts_with("->") => Some(i + 6),
                    r => {
                        let ends = |s: &str| s.ends_with("--") || s.ends_with("--!");
                        let mut marks = r.match_indices('>').map(|m| m.0);
                        marks.find(|&n| ends(&r[..n])).map(|n| i + 4 + n + 1)
                    }
                }
            } else if rest.starts_with("<![CDATA[") {
                after(9, "]]>")
            } else if rest.starts_with("</") || rest.starts_with("<!") || rest.starts_with("<?") {
                after(2, ">")
            } else {
                self.data("<");
                Some(i + 1)
            };
            let Some(next) = next else {
                if rest == "</" {
                    self.data(rest);
                }
                return;
            };
            i = next;
        }
    }

    /// Past the text of an element that holds no tags: to its end tag.
    fn raw(&mut self, html: &str, t: &Tag) -> usize {
        let name = t.name.as_str();
        let escaped = RAW_TEXT.contains(&name);
        if !escaped && !RAW.contains(&name) && name != "plaintext" {
            return t.end;
        }
        let rest = &html[t.end..];
        let ends = |at: &usize| {
            let after = rest.as_bytes().get(at + 2..).unwrap_or(&[]);
            let (word, next) = after.split_at(name.len().min(after.len()));
            word.eq_ignore_ascii_case(name.as_bytes())
                && matches!(
                    next.first(),
                    Some(b'\t' | b'\n' | b'\r' | 0x0c | b' ' | b'/' | b'>')
                )
        };
        let end = match name {
            "plaintext" => None,
            _ => rest.match_indices("</").map(|m| m.0).find(ends),
        };
        let end = end.unwrap_or(rest.len());
        match escaped {
            true => self.data(&unescape(&rest[..end], false)),
            false => self.data(&rest[..end]),
        }
        t.end + end
    }
}

/// The page as text, and whether there is next to nothing in it but its title.
fn to_text(html: &str, base: &str) -> (String, bool) {
    let mut base = Url::parse(base).ok();
    if let Some(b) = &mut base {
        b.set_fragment(None);
    }
    let mut t = Text {
        base,
        out: String::new(),
        links: Vec::new(),
        title: String::new(),
        skip: 0,
        in_title: false,
    };
    t.feed(html);
    let lines = t.out.split('\n').map(|l| BLANKS.replace_all(l, " "));
    let lines: Vec<String> = lines.map(|l| l.trim().to_string()).collect();
    let lines: Vec<String> = lines.into_iter().filter(|l| !l.is_empty()).collect();
    let title: Vec<&str> = t.title.split_whitespace().collect();
    let mut out = String::new();
    if !title.is_empty() {
        out = title.join(" ") + "\n\n";
    }
    out += &lines.join("\n");
    let words: usize = lines.iter().map(|l| l.chars().count()).sum();
    if !t.links.is_empty() {
        out += &format!("\n\nLinks:\n{}", t.links.join("\n"));
    }
    (out, t.links.is_empty() && words < DRAWN)
}

// -- &amp; and the like ----------------------------------------------------------------------------

/// HTML 5's names, as Python's html.entities.html5 lists them: a name with its `;`, and those of
/// old that are read without it too, then the numbers of its one or two characters.
const ENTITIES: &str = include_str!("entities.txt");

type Names = HashMap<&'static str, String>;

/// The names that need their `;`, and those that don't.
static NAMES: LazyLock<(Names, Names)> = LazyLock::new(|| {
    let (mut whole, mut bare) = (Names::new(), Names::new());
    for line in ENTITIES.lines() {
        let (name, codes) = line.split_once(' ').unwrap_or_default();
        let codes = codes.split(' ').map(|c| u32::from_str_radix(c, 16).ok());
        let text = codes.filter_map(|c| char::from_u32(c?)).collect();
        match name.strip_suffix(';') {
            Some(name) => whole.insert(name, text),
            None => bare.insert(name, text),
        };
    }
    (whole, bare)
});

/// The character numbered by `digits`, or "" for one that is not text.
fn numbered(digits: &str) -> String {
    let n = match digits.strip_prefix(['x', 'X']) {
        Some(hex) => u32::from_str_radix(hex, 16),
        None => digits.parse(),
    };
    match n.unwrap_or(u32::MAX) {
        0 => "\u{fffd}".into(),
        n @ 0x80..=0x9f => windows_1252(n as u8).into(),
        1..=8 | 0xb | 0xe..=0x1f | 0x7f | 0xfdd0..=0xfdef => String::new(),
        n if n <= 0x10ffff && n & 0xfffe == 0xfffe => String::new(),
        n => char::from_u32(n).unwrap_or('\u{fffd}').into(),
    }
}

/// `s` with its character references read. In an attribute a name without its `;` counts only
/// when nothing follows it: `?a=1&copy=2` is an address.
fn unescape(s: &str, attribute: bool) -> String {
    let (whole, bare) = &*NAMES;
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find('&') {
        out += &rest[..at];
        rest = &rest[at + 1..];
        let hash = usize::from(rest.starts_with('#'));
        let x = hash + usize::from(hash == 1 && rest[1..].starts_with(['x', 'X']));
        let ends = |c: char| match (hash, x) {
            (0, _) => !c.is_ascii_alphanumeric(),
            (_, 1) => !c.is_ascii_digit(),
            _ => !c.is_ascii_hexdigit(),
        };
        let mut end = x + rest[x..].find(ends).unwrap_or(rest.len() - x);
        let semicolon = rest[end..].starts_with(';');
        let word = &rest[hash..end];
        let read = if hash == 1 {
            (end > x).then(|| numbered(word))
        } else if semicolon && whole.contains_key(word) {
            whole.get(word).cloned()
        } else if attribute {
            let known = bare.get(word);
            known.filter(|_| !rest[end..].starts_with('=')).cloned()
        } else {
            // the longest name it starts with; none has more than six letters
            let known = (2..=end.min(6))
                .rev()
                .find(|&n| bare.contains_key(&word[..n]));
            end = known.unwrap_or(end);
            known.and_then(|n| bare.get(&word[..n]).cloned())
        };
        match read {
            Some(c) => {
                out += &c;
                rest = rest[end..].strip_prefix(';').unwrap_or(&rest[end..]);
            }
            None => out.push('&'),
        }
    }
    out + rest
}

#[cfg(test)]
#[path = "readpage_tests.rs"]
mod tests;
