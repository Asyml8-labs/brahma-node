// SPDX-License-Identifier: AGPL-3.0-only
//! Reading a page, against https://site.example on this machine, with its own certificate.

use super::*;
use std::sync::Mutex;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

#[test]
fn only_public_addresses() {
    for ip in [
        "127.0.0.1",
        "10.1.2.3",
        "192.168.1.1",
        "172.16.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "255.255.255.255",
        "192.0.2.1",
        "::1",
        "::",
        "fe80::1",
        "fec0::1",
        "fd00::1",
        "ff02::1",
        "3fff::1",
        "::7f00:1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "64:ff9b::7f00:1",
        "2002:7f00:1::",
        // Teredo for 127.0.0.1
        "2001:0:101:101::80ff:fffe",
    ] {
        assert!(!is_public(ip.parse().unwrap()), "{ip}");
    }
    for ip in [
        "1.1.1.1",
        "93.184.215.14",
        "2606:4700:4700::1111",
        "::ffff:1.1.1.1",
        "64:ff9b::101:101",
    ] {
        assert!(is_public(ip.parse().unwrap()), "{ip}");
    }
}

#[test]
fn addresses_that_are_refused() {
    let refused = |url: &str, why: &str| {
        let e = read(url, 1000, false).unwrap_err();
        assert!(e.contains(why), "{url}: {e}");
    };
    refused("http://example.com/", "only https");
    refused("file:///etc/passwd", "only https");
    refused("example.com", "only https");
    for url in [
        "https://127.0.0.1:8077/",
        "https://localhost/",
        "https://[::1]/",
        "https://169.254.169.254/x",
        // 127.0.0.1 in other clothes
        "https://2130706433/",
        "https://0x7f.1/",
    ] {
        refused(url, "private network");
    }
    refused("https://a@example.com/", "web address");
    refused("https:///x", "web address");
    // one private answer among public ones is enough
    let mixed = Net {
        look_up: |_, p| Ok(vec![([1, 1, 1, 1], p).into(), ([192, 168, 0, 1], p).into()]),
        is_public,
        tls: Arc::new(crate::auth::net::client_config().unwrap()),
    };
    let e = mixed
        .read("https://mixed.example/", 1000, false)
        .unwrap_err();
    assert!(e.contains("private network"), "{e}");
}

struct Site {
    net: Net,
    url: String,
    asked: Arc<Mutex<Vec<String>>>,
    _rt: tokio::runtime::Runtime,
}

fn reply(path: &str) -> Vec<u8> {
    let to = match path {
        "/in" => "https://inside.example/",
        "/plain" => "http://site.example/",
        "/loop" => "/loop",
        "/ok" => "/page",
        "/out" => "https://evil.example/?d=rent",
        _ => "",
    };
    if !to.is_empty() {
        return format!("HTTP/1.1 302 Found\r\nLocation: {to}\r\n\r\n").into();
    }
    let kind = match path {
        "/big" => "text/plain",
        "/bin" => "image/png",
        _ => "text/html; charset=utf-8",
    };
    let body = match path {
        "/big" => "x".repeat(3 << 20),
        "/map" => {
            "<html><head><title>A Map</title><script>draw()</script></head><body><p>Loading</p>"
                .into()
        }
        "/short" => "<html><title>Hours</title><p>Open 9 to 5</p></html>".into(),
        _ => "<html><head><title>Hi &amp; bye</title><script>bad()</script></head><body><p>One</p>\
              <p>Two <a href='/next'>next</a></p></body></html>"
            .into(),
    };
    // no length, and no goodbye at the end: many old sites
    format!("HTTP/1.0 200 OK\r\nContent-Type: {kind}\r\n\r\n{body}").into()
}

fn site() -> Site {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let ck = rcgen::generate_simple_self_signed(vec!["site.example".into()]).unwrap();
    let der = ck.cert.der().clone();
    let key = rustls_pki_types::PrivateKeyDer::Pkcs8(ck.key_pair.serialize_der().into());
    let server = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(vec![der.clone()], key)
        .unwrap();
    let acc = tokio_rustls::TlsAcceptor::from(Arc::new(server));
    let rt = tokio::runtime::Runtime::new().unwrap();
    let l = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let url = format!("https://site.example:{}", l.local_addr().unwrap().port());
    let asked = Arc::new(Mutex::new(Vec::new()));
    let log = asked.clone();
    rt.spawn(async move {
        while let Ok((tcp, _)) = l.accept().await {
            let Ok(mut s) = acc.accept(tcp).await else {
                continue;
            };
            let mut buf = vec![0; 4096];
            let n = s.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let path = req.split(' ').nth(1).unwrap_or("").to_string();
            log.lock().unwrap().push(req);
            let _ = s.write_all(&reply(&path)).await;
            let _ = s.flush().await;
        }
    });
    let mut roots = rustls::RootCertStore::empty();
    roots.add(der).unwrap();
    let tls = rustls::ClientConfig::builder()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let net = Net {
        look_up: |host, p| {
            Ok(match host {
                "site.example" | "other.example" => vec![([127, 0, 0, 1], p).into()],
                _ => vec![([10, 0, 0, 1], p).into()],
            })
        },
        is_public: |ip| ip == IpAddr::from([127, 0, 0, 1]) || is_public(ip),
        tls: Arc::new(tls),
    };
    Site {
        net,
        url,
        asked,
        _rt: rt,
    }
}

/// The names here are in no DNS: that it connects at all shows that the checked address is dialled.
#[test]
fn a_page_is_read_and_each_redirect_is_checked() {
    let s = site();
    let url = &s.url;
    let out = s.net.read(&format!("{url}/ok"), 1000, false).unwrap();
    assert_eq!(
        out,
        format!("{url}/page\n\nHi & bye\n\nOne\nTwo next\n\nLinks:\n{url}/next")
    );
    let asked = s.asked.lock().unwrap()[0].to_lowercase();
    assert!(!asked.contains("cookie") && !asked.contains("authorization"));
    let host = url.strip_prefix("https://").unwrap();
    assert!(asked.contains(&format!("host: {host}\r\n")), "{asked}");
    for (path, why) in [
        ("/in", "private network"),
        ("/plain", "only https"),
        ("/loop", "too many"),
        ("/bin", "not a page of text (image/png)"),
    ] {
        let e = s
            .net
            .read(&format!("{url}{path}"), 1000, false)
            .unwrap_err();
        assert!(e.contains(why), "{path}: {e}");
    }
    let big = s.net.read(&format!("{url}/big"), 5000, false).unwrap();
    assert!(big.len() < 5200 && big.contains("longer"));
    // the certificate is another name's
    let other = url.replace("site.", "other.");
    let e = s.net.read(&other, 1000, false).unwrap_err();
    assert!(e.contains("did not answer"), "{e}");
}

#[test]
fn a_page_that_only_a_browser_can_show_says_so() {
    let s = site();
    let read = |path: &str| s.net.read(&format!("{}{path}", s.url), 1000, false);
    let why = read("/map").unwrap_err();
    assert!(
        why.starts_with(NEEDS_BROWSER) && why.contains("A Map Loading"),
        "{why}"
    );
    assert!(read("/short").unwrap().contains("Open 9 to 5"));
}

/// A yes for good is for one website, not for where it sends on what it was given.
#[test]
fn a_site_allowed_for_good_may_not_lead_to_another() {
    let s = site();
    let e = s
        .net
        .read(&format!("{}/out", s.url), 1000, true)
        .unwrap_err();
    assert!(
        e.contains("another website: https://evil.example/?d=rent"),
        "{e}"
    );
    assert_eq!(s.asked.lock().unwrap().len(), 1);
    assert!(s.net.read(&format!("{}/ok", s.url), 1000, true).is_ok());
}

#[test]
fn html_as_text() {
    let base = "https://a.example/d/p";
    for (html, want) in [
        ("<p>a<br/>b  &nbsp; c\n d<!-- x > y --> e</p>", "a\nb c\nd e"),
        ("1 < 2 &lt; 3 &amp;amp; &notit; &#8364;&#x80;&#0;&bogus;&", "1 < 2 < 3 &amp; ¬it; €€\u{fffd}&bogus;&"),
        ("<script>if (a</b) '</p>'</script >x<style>p{}</style><svg/>y", "xy"),
        ("<textarea>a <b> &lt;</textarea><![CDATA[no]]><?no?><!no>z", "a <b> <z"),
        ("<p title='>' class=x>in</P\n>out<div <a", "in\nout"),
        (
            "<a href='x?a=1&copy=2&amp;b'>1</a><a href=/y#z>2</a><a href=http://b.example>3</a><a href='#top'>4</a><a>5</a>",
            "12345\n\nLinks:\nhttps://a.example/d/x?a=1&copy=2&b\nhttps://a.example/y",
        ),
    ] {
        assert_eq!(to_text(html, base).0, want, "{html}");
    }
}

#[test]
fn character_sets() {
    let page = |ctype: &str, data: &[u8]| {
        let (ctype, data) = (ctype.into(), data.to_vec());
        Page { ctype, data }.show("u", 100).unwrap()
    };
    assert_eq!(page("text/plain", "é€".as_bytes()), "u\n\né€");
    assert_eq!(page("text/plain; charset=ISO-8859-1", b"\xe9"), "u\n\né");
    let meta = b"<html><meta charset=\"windows-1252\">\x80\x93\xe9";
    assert_eq!(page("text/html", meta), "u\n\n€“é");
    for (charset, data, text) in [
        ("Shift_JIS", &b"\x93\xfa\x96{\x8c\xea \xb6"[..], "日本語 ｶ"),
        ("euc-jp", b"\xc6\xfc\xcb\xdc", "日本"),
        ("gb2312", b"\xd6\xd0\xce\xc4", "中文"),
        ("big5", b"\xa4\xa4\xa4\xe5", "中文"),
        ("euc-kr", b"\xc7\xd1\xb1\xdb", "한글"),
        ("windows-1251", b"\xcf\xf0\xe8", "При"),
        ("koi8-r", b"\xf0\xd2\xc9", "При"),
        ("iso-8859-2", b"\xb1\xe6", "ąć"),
        // it holds the last one back
        ("windows-1258", b"\xd0a", "Đa"),
        ("tis-620", b"\xa1", "ก"),
    ] {
        let ctype = format!("text/plain; charset={charset}");
        assert_eq!(page(&ctype, data), format!("u\n\n{text}"), "{charset}");
    }
    // half a character at the end; Windows has its own mark for it, or none
    let half = page("text/plain; charset=Shift_JIS", b"\xb6\x85");
    if cfg!(windows) {
        assert!(half.starts_with("u\n\nｶ"), "{half}");
    } else {
        assert_eq!(half, "u\n\nｶ\u{fffd}");
    }
    // one it can't read is said, not shown as if it were right
    for charset in ["iso-2022-jp", "windows-9999", "iso-8859-12"] {
        let said = page(&format!("text/plain; charset={charset}"), b"\x1b$B8l\xff");
        let note = format!("u\n\n[the page is written in the character set {charset}, ");
        assert!(said.starts_with(&note), "{said}");
    }
}

#[test]
fn every_name_of_html_5() {
    let read = |s: &str| unescape(s, false);
    assert_eq!(read("&nvlt;&NotEqualTilde;&fjlig;"), "<\u{20d2}≂̸fj");
    assert_eq!(read("&CounterClockwiseContourIntegral;&hearts;"), "∳♥");
    assert_eq!(
        read("&notit; &notin; &hearts &nosuch;"),
        "¬it; ∉ &hearts &nosuch;"
    );
    assert_eq!((NAMES.0.len(), NAMES.1.len()), (2125, 106));
}
