// SPDX-License-Identifier: AGPL-3.0-only
//! Passive discovery of what a connector could use. Nothing here scans other machines.
//!
//! * mDNS / DNS-SD: listen for services that announce themselves (3 s).
//! * SSDP / UPnP: one M-SEARCH to the standard multicast group, and the ST and SERVER headers of
//!   the answers (2 s). Device descriptions are not fetched.
//! * This machine only: a TCP connect to 127.0.0.1 on the ports the catalog lists.
//! * Mounted network volumes: `mount` (macOS), /proc/mounts (Linux), drive letters (Windows).
//!
//! All four run at once and end within about 4 s. A result carries host names, ports and mount
//! points only: a user name or password in a mount's source is dropped, and so are TXT keys that
//! look like secrets.

use super::catalog::{Catalog, Entry, Kind};
use regex::Regex;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// Looked for whether or not a connector uses them. The macOS app's NSBonjourServices must list
/// them (tests/test_desktop.py).
pub const GENERIC_MDNS: [&str; 9] = [
    "_smb._tcp",
    "_afpovertcp._tcp",
    "_nfs._tcp",
    "_webdav._tcp",
    "_webdavs._tcp",
    "_home-assistant._tcp",
    "_http._tcp",
    "_mcp._tcp",
    "_brahma._tcp",
];
#[cfg_attr(windows, allow(dead_code))]
const NETWORK_FS: [&str; 10] = [
    "smbfs",
    "afpfs",
    "nfs",
    "nfs4",
    "webdav",
    "cifs",
    "smb3",
    "davfs",
    "fuse.davfs",
    "fuse.sshfs",
];
const SSDP: (Ipv4Addr, u16) = (Ipv4Addr::new(239, 255, 255, 250), 1900);
const MDNS_TIME: Duration = Duration::from_secs(3);
const SSDP_TIME: Duration = Duration::from_secs(2);
const PORT_TIME: Duration = Duration::from_millis(200);
/// for all of it: a probe that takes longer is left out
const TIME: Duration = Duration::from_secs(4);
const MAX_TXT: usize = 12;
const MAX_ANSWERS: usize = 256;

static SECRETISH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(pass|secret|token|key|auth|cred)").unwrap());

/// Something a connector might use.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Found {
    /// mdns, ssdp, localhost or volume
    pub source: &'static str,
    pub service: String,
    pub name: String,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub address: Option<String>,
    pub txt: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mount: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub types: Vec<String>,
    /// the connectors that fit, and the values to fill in for each
    pub matches: Vec<String>,
    pub prefill: BTreeMap<String, BTreeMap<String, String>>,
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// (host, port) of a URL, without a user name or password.
fn host_port(url: &str) -> (Option<String>, Option<u16>) {
    let u = url.parse::<http::Uri>().ok();
    let host = u.as_ref().and_then(http::Uri::host).map(str::to_string);
    (host, u.and_then(|u| u.port_u16()))
}

// -- mounted volumes ------------------------------------------------------------------------------

/// The host and the share's name in a mount's source, without a user name or password.
pub(super) fn share(source: &str) -> (String, String) {
    let rest = source.split_once("://").map_or(source, |(_, r)| r);
    let after_login = |s: &str| s.rsplit('@').next().unwrap_or(s).to_string();
    let host = if source.contains("://") || source.starts_with("//") {
        let machine = rest.trim_start_matches('/').split('/').next();
        let machine = after_login(machine.unwrap_or(""));
        machine.split(':').next().unwrap_or("").to_string()
    } else if let Some((h, _)) = source.split_once(':').filter(|_| !source.starts_with('/')) {
        after_login(h) // host:/export
    } else if let Some((_, h)) = source.rsplit_once('@') {
        h.split('/').next().unwrap_or("").to_string() // afp_xxx@host/share
    } else {
        String::new()
    };
    let path = rest.trim_end_matches('/');
    let name = path.rsplit('/').next().unwrap_or(path);
    (host, after_login(name))
}

fn volume(fs: &str, mount: String, source: &str) -> Found {
    let (host, name) = share(source);
    Found {
        source: "volume",
        service: fs.into(),
        name,
        host: Some(host).filter(|h| !h.is_empty()),
        mount: Some(mount),
        ..Found::default()
    }
}

/// macOS `mount`: `<source> on <mount point> (<type>, options...)`.
#[cfg(any(target_os = "macos", test))]
pub(super) fn parse_mount(text: &str) -> Vec<Found> {
    static LINE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?m)^(.+?) on (.+) \(([^,)\n]+)").unwrap());
    LINE.captures_iter(text)
        .filter(|c| NETWORK_FS.contains(&c[3].trim()))
        .map(|c| volume(c[3].trim(), c[2].into(), &c[1]))
        .collect()
}

/// Linux /proc/mounts: `<source> <mount point> <type> <options> 0 0`, a space written `\040`.
#[cfg(any(all(unix, not(target_os = "macos")), test))]
pub(super) fn parse_proc_mounts(text: &str) -> Vec<Found> {
    static OCTAL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\([0-3][0-7]{2})").unwrap());
    let plain = |s: &str| {
        let char_of = |c: &regex::Captures<'_>| {
            let code = u8::from_str_radix(&c[1], 8).unwrap_or(b'?');
            char::from(code).to_string()
        };
        OCTAL.replace_all(s, char_of).into_owned()
    };
    text.lines()
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let (source, mount, fs) = (f.next()?, f.next()?, f.next()?);
            let network = NETWORK_FS.contains(&fs);
            network.then(|| volume(fs, plain(mount), &plain(source)))
        })
        .collect()
}

#[cfg(target_os = "macos")]
fn volumes() -> Vec<Found> {
    let out = std::process::Command::new("/sbin/mount").output();
    out.map(|o| parse_mount(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default()
}

#[cfg(all(unix, not(target_os = "macos")))]
fn volumes() -> Vec<Found> {
    parse_proc_mounts(&std::fs::read_to_string("/proc/mounts").unwrap_or_default())
}

#[cfg(windows)]
fn volumes() -> Vec<Found> {
    const NETWORK: u32 = 4;
    super::drives::windows::letters()
        .into_iter()
        .filter(|(_, kind)| *kind == NETWORK)
        .filter_map(|(root, _)| {
            let source = super::drives::windows::share(&root)?.replace('\\', "/");
            Some(volume("cifs", root, &source))
        })
        .collect()
}

// -- SSDP -----------------------------------------------------------------------------------------

/// One SSDP answer's type (ST), as a device: only ST, SERVER and LOCATION's host and port.
pub(super) fn parse_ssdp(data: &[u8], address: &str) -> Option<Found> {
    let text = String::from_utf8_lossy(&data[..data.len().min(4096)]);
    let mut lines = text.lines();
    let first = lines.next()?;
    if !first.starts_with("HTTP/1.1 200") && !first.starts_with("NOTIFY") {
        return None;
    }
    let head: HashMap<String, String> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_uppercase(), cut(v.trim(), 200)))
        .collect();
    let get = |k: &str| head.get(k).cloned().unwrap_or_default();
    let (host, port) = host_port(&get("LOCATION"));
    let server = get("SERVER");
    let kind = Some(get("ST"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| get("NT"));
    Some(Found {
        source: "ssdp",
        name: server.clone(),
        host,
        port,
        address: Some(address.into()),
        txt: [("server".to_string(), server)].into(),
        types: vec![kind],
        ..Found::default()
    })
}

/// One result for each device (address and SERVER): its service is the first `...:device:...`
/// type it gave, and all its types are kept for matching.
pub(super) fn group_ssdp(answers: Vec<Found>) -> Vec<Found> {
    let mut out: Vec<Found> = Vec::new();
    for a in answers {
        let same = |r: &Found| r.address == a.address && r.name == a.name;
        let at = out.iter().position(same).unwrap_or_else(|| {
            out.push(Found {
                types: Vec::new(),
                ..a.clone()
            });
            out.len() - 1
        });
        let r = &mut out[at];
        for t in a.types {
            if t.contains(":device:") && r.service.is_empty() {
                r.service = t.clone();
            }
            if !t.is_empty() && !r.types.contains(&t) && r.types.len() < 16 {
                r.types.push(t);
            }
        }
    }
    for r in &mut out {
        if r.service.is_empty() {
            r.service = r.types.first().cloned().unwrap_or("upnp".into());
        }
    }
    out
}

fn ssdp() -> std::io::Result<Vec<Found>> {
    let s = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
    s.set_multicast_ttl_v4(2)?;
    s.set_read_timeout(Some(Duration::from_millis(250)))?;
    s.send_to(
        b"M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nMAN: \"ssdp:discover\"\r\n\
          MX: 1\r\nST: ssdp:all\r\n\r\n",
        SSDP,
    )?;
    let end = Instant::now() + SSDP_TIME;
    let mut buf = [0u8; 8192];
    let mut out = Vec::new();
    while Instant::now() < end && out.len() < MAX_ANSWERS {
        // a time-out, or Windows passing on that a device closed its port: listen on
        if let Ok((n, from)) = s.recv_from(&mut buf) {
            out.extend(parse_ssdp(&buf[..n], &from.ip().to_string()));
        }
    }
    Ok(group_ssdp(out))
}

// -- mDNS -----------------------------------------------------------------------------------------

pub(super) fn clean_txt<'a>(
    props: impl Iterator<Item = (&'a str, &'a str)>,
) -> BTreeMap<String, String> {
    props
        .filter(|(k, _)| !SECRETISH.is_match(k))
        .take(MAX_TXT)
        .map(|(k, v)| (cut(k, 40), cut(v, 120)))
        .collect()
}

fn mdns(types: &BTreeSet<&str>) -> mdns_sd::Result<Vec<Found>> {
    use mdns_sd::{ServiceDaemon, ServiceEvent};
    let daemon = ServiceDaemon::new()?;
    let mut heard = Vec::new();
    for t in types {
        if let Ok(rx) = daemon.browse(&format!("{t}.local.")) {
            heard.push((*t, rx));
        }
    }
    std::thread::sleep(MDNS_TIME);
    let mut out: BTreeMap<String, Found> = BTreeMap::new();
    for (t, rx) in &heard {
        for ev in rx.try_iter().take(MAX_ANSWERS * 4) {
            let ServiceEvent::ServiceResolved(s) = ev else {
                continue;
            };
            let ips = s.get_addresses().iter().map(|a| a.to_ip_addr());
            let found = Found {
                source: "mdns",
                service: t.to_string(),
                name: mdns_sd::instance_name_unescaped(s.get_fullname()),
                host: Some(s.get_hostname().trim_end_matches('.').to_string()),
                port: Some(s.get_port()),
                address: ips.min().map(|a| a.to_string()), // IPv4 sorts first
                txt: clean_txt(s.get_properties().iter().map(|p| (p.key(), p.val_str()))),
                ..Found::default()
            };
            out.insert(s.get_fullname().to_string(), found);
        }
    }
    let _ = daemon.shutdown();
    Ok(out.into_values().take(MAX_ANSWERS).collect())
}

// -- this machine's ports -------------------------------------------------------------------------

async fn local(port: u16) -> Option<Found> {
    let open = tokio::net::TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port)));
    tokio::time::timeout(PORT_TIME, open).await.ok()?.ok()?;
    Some(Found {
        source: "localhost",
        service: format!("tcp/{port}"),
        name: format!("port {port}"),
        host: Some("127.0.0.1".into()),
        port: Some(port),
        address: Some("127.0.0.1".into()),
        ..Found::default()
    })
}

// -- matching -------------------------------------------------------------------------------------

fn fits(r: &Found, e: &Entry) -> bool {
    let d = &e.discovery;
    match r.source {
        "mdns" => d.mdns.contains(&r.service),
        "volume" => d.fs_types.contains(&r.service),
        "localhost" => r.port.is_some_and(|p| d.ports.contains(&p)),
        _ => d.ssdp.iter().any(|m| {
            !m.is_empty() && (r.name.contains(m) || r.types.iter().any(|t| t.contains(m)))
        }),
    }
}

fn prefill(r: &Found, e: &Entry) -> BTreeMap<String, String> {
    let named = |h: &Option<String>| h.clone().filter(|h| !h.is_empty());
    let host = match r.source {
        "volume" => None,
        "mdns" => named(&r.host).or_else(|| r.address.clone()),
        _ => named(&r.host),
    };
    e.config
        .iter()
        .filter_map(|f| {
            let v = match f.kind {
                Kind::Folder => r.mount.clone()?,
                Kind::Host => host.clone()?,
                Kind::Port => r.port?.to_string(),
                Kind::Url => {
                    let scheme = f.default.split_once("://").map_or("http", |(s, _)| s);
                    let host = host.as_ref()?;
                    // an IPv6 address in a URL stands in brackets
                    if host.contains(':') {
                        format!("{scheme}://[{host}]:{}", r.port?)
                    } else {
                        format!("{scheme}://{host}:{}", r.port?)
                    }
                }
                _ => return None,
            };
            Some((f.name.clone(), v))
        })
        .collect()
}

/// `found` without repeats, each with the connectors that fit it.
pub(super) fn matched(found: Vec<Found>, catalog: &Catalog) -> Vec<Found> {
    let mut seen = HashSet::new();
    found
        .into_iter()
        .filter(|r| {
            let at = r.host.clone().or_else(|| r.address.clone());
            seen.insert((r.source, r.service.clone(), at, r.port, r.mount.clone()))
        })
        .map(|mut r| {
            for e in catalog.iter().filter(|e| fits(&r, e)).collect::<Vec<_>>() {
                r.matches.push(e.id.clone());
                r.prefill.insert(e.id.clone(), prefill(&r, e));
            }
            r
        })
        .collect()
}

/// Every probe at once.
pub async fn discover(catalog: &Catalog) -> Vec<Found> {
    use tokio::task::spawn_blocking;
    let hints = || catalog.iter().map(|e| &e.discovery);
    let types: BTreeSet<String> = hints()
        .flat_map(|d| d.mdns.iter().cloned())
        .chain(GENERIC_MDNS.map(String::from))
        .collect();
    let ports: BTreeSet<u16> = hints().flat_map(|d| d.ports.iter().copied()).collect();
    let within = |t: tokio::task::JoinHandle<Vec<Found>>| async move {
        let r = tokio::time::timeout(TIME, t).await;
        r.ok().and_then(Result::ok).unwrap_or_default()
    };
    let (mut out, ssdp, volumes, local) = tokio::join!(
        within(spawn_blocking(move || {
            mdns(&types.iter().map(String::as_str).collect()).unwrap_or_default()
        })),
        within(spawn_blocking(|| ssdp().unwrap_or_default())),
        within(spawn_blocking(volumes)),
        futures::future::join_all(ports.into_iter().map(local)),
    );
    out.extend(ssdp);
    out.extend(volumes);
    out.extend(local.into_iter().flatten());
    matched(out, catalog)
}
