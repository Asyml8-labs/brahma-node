// SPDX-License-Identifier: AGPL-3.0-only
//! One connection to an MCP server, over the official SDK (rmcp).
//!
//! A server is started on first use, in its own process group (a job object on Windows), with an
//! environment made here from nothing: no mesh key, no token, no Brahma setting reaches it. Each
//! request has a time limit and each answer a size limit. Answers become plain JSON here, so
//! nothing of the SDK goes further.

use super::bundled;
use super::catalog::{Run, Values};
use super::oauth;
use super::store::{Item, Store};
use super::{Refusal, Res};
use base64::Engine as _;
use rmcp::model::{
    CallToolRequestParams, ClientCapabilities, ClientConfig, ContentBlock, Implementation,
    ProtocolVersion, ReadResourceRequestParams, ResourceContents, Tool,
};
use rmcp::service::{Peer, RunningService};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{StreamableHttpClientTransport, TokioChildProcess};
use rmcp::{RoleClient, ServiceError, ServiceExt as _};
use serde_json::{json, Map, Value};
use std::ffi::OsString;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CLOSE: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// one request
    pub call: Duration,
    /// the first tool call of a started server, which may open a browser: up to half a minute on
    /// an Intel Mac
    pub first: Duration,
    /// a start: the first run of npx or uvx may download the pinned package
    pub start: Duration,
    /// characters of one answer
    pub size: usize,
    /// unused for this long, a server is stopped
    pub idle: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            call: Duration::from_secs(20),
            first: Duration::from_secs(60),
            start: Duration::from_secs(120),
            size: 200_000,
            idle: Duration::from_secs(300),
        }
    }
}

// -- the program and its environment --------------------------------------------------------------

/// Where Homebrew, npm, uv and winget put programs: a node started by the desktop has a short PATH.
#[cfg(not(windows))]
const EXTRA_PATH: [(&str, &str); 7] = [
    ("", "/opt/homebrew/bin"),
    ("", "/usr/local/bin"),
    ("HOME", ".local/bin"),
    ("HOME", ".cargo/bin"),
    ("HOME", ".volta/bin"),
    ("", "/usr/bin"),
    ("", "/bin"),
];
#[cfg(windows)]
const EXTRA_PATH: [(&str, &str); 6] = [
    ("PROGRAMFILES", "nodejs"),
    ("APPDATA", "npm"),
    ("USERPROFILE", r".local\bin"),
    ("USERPROFILE", r".cargo\bin"),
    ("LOCALAPPDATA", r"Microsoft\WinGet\Links"),
    ("LOCALAPPDATA", r"Volta\bin"),
];

/// What a server is given of this process's environment. Windows programs, Node and uv among
/// them, find their files (and even open a socket) through the second list.
const ENV: [&str; 6] = ["HOME", "LANG", "LC_ALL", "TMPDIR", "USER", "LOGNAME"];
const WINDOWS_ENV: [&str; 16] = [
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERNAME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROCESSOR_ARCHITECTURE",
];

pub(crate) fn search_dirs() -> Vec<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let extra = EXTRA_PATH.iter().filter_map(|(var, dir)| match *var {
        "" => Some(PathBuf::from(dir)),
        "HOME" => Some(super::user_home()?.join(dir)),
        v => Some(PathBuf::from(std::env::var_os(v)?).join(dir)),
    });
    let mut out: Vec<PathBuf> = Vec::new();
    for d in std::env::split_paths(&path).chain(extra) {
        if !d.as_os_str().is_empty() && !out.contains(&d) {
            out.push(d);
        }
    }
    out
}

fn is_program(p: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    p.is_file()
}

pub(super) fn find(command: &str, dirs: &[PathBuf]) -> Res<PathBuf> {
    let endings: &[&str] = if cfg!(windows) {
        &[".exe", ".cmd", ".bat"]
    } else {
        &[""]
    };
    dirs.iter()
        .flat_map(|d| endings.iter().map(move |e| d.join(format!("{command}{e}"))))
        .find(|p| is_program(p))
        .ok_or_else(|| {
            let looked: Vec<_> = dirs.iter().map(|d| d.display().to_string()).collect();
            Refusal::Failed(format!(
                "{command} is not installed (looked in {})",
                looked.join(", ")
            ))
        })
}

/// Windows: npm installs `npx.cmd`, and cmd.exe would read the arguments again, so a folder named
/// "R&D" breaks the command. Node runs npm's own npx script instead: (program, first arguments).
pub(super) fn without_cmd(exe: PathBuf, dirs: &[PathBuf]) -> Res<(PathBuf, Vec<PathBuf>)> {
    let batch = exe
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"));
    let (Some(dir), Some(stem), true) = (exe.parent(), exe.file_stem(), batch) else {
        return Ok((exe, Vec::new()));
    };
    let mut script = stem.to_os_string();
    script.push("-cli.js");
    let js = dir
        .join("node_modules")
        .join("npm")
        .join("bin")
        .join(script);
    if !js.is_file() {
        return Err(Refusal::Failed(format!(
            "{} is missing; install Node.js from nodejs.org again",
            js.display()
        )));
    }
    let beside = dir.join("node.exe");
    let node = if beside.is_file() {
        beside
    } else {
        find("node", dirs)?
    };
    Ok((node, vec![js]))
}

/// What a program started for the owner gets of this process's environment: a full PATH, and none
/// of the node's keys.
pub(crate) fn base_env() -> Vec<(OsString, OsString)> {
    let path = std::env::join_paths(search_dirs()).unwrap_or_default();
    let more: &[&str] = if cfg!(windows) { &WINDOWS_ENV } else { &[] };
    let kept = ENV.iter().chain(more);
    let kept = kept.filter_map(|k| Some((OsString::from(k), std::env::var_os(k)?)));
    std::iter::once(("PATH".into(), path)).chain(kept).collect()
}

/// The Python uv runs a server with. uv would take the newest one, and a package that Python is too
/// new for has nothing ready to install: Chroma, Qdrant, Elasticsearch and DuckDB fail on 3.15.
const UV_PYTHON: &str = "3.13";

fn command(
    command: &str,
    args: &[String],
    env: &Values,
    cwd: &Path,
) -> Res<tokio::process::Command> {
    let mut dirs = search_dirs();
    let tools = bundled::folder();
    let start = tools
        .as_ref()
        .and_then(|t| bundled::start(t, command, args));
    let (exe, first, args) = match start {
        Some(s) => (s.program, s.first, &args[s.instead_of..]),
        None => {
            let exe = match command {
                // the file server (files.rs)
                "{brahma}" => {
                    std::env::current_exe().map_err(|e| Refusal::Failed(e.to_string()))?
                }
                // a development catalog's server (BRAHMA_CONNECTOR_CATALOG_EXTRA)
                "{python}" => find("python3", &dirs).or_else(|_| find("python", &dirs))?,
                c => find(c, &dirs)?,
            };
            let (exe, first) = without_cmd(exe, &dirs)?;
            (exe, first.into_iter().map(OsString::from).collect(), args)
        }
    };
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(first).args(args).current_dir(cwd).env_clear();
    cmd.envs(base_env());
    if command == "uvx" {
        cmd.env("UV_PYTHON", UV_PYTHON);
    }
    if let Some(t) = tools {
        // npm's scripts and Web Fetch start `node` by name
        dirs.insert(0, t);
        cmd.env("PATH", std::env::join_paths(dirs).unwrap_or_default());
        cmd.envs(bundled::UV_ENV);
    }
    cmd.envs(env);
    Ok(cmd)
}

fn spawn(cmd: tokio::process::Command, log: &Path) -> std::io::Result<TokioChildProcess> {
    let mut o = std::fs::OpenOptions::new();
    o.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        o.mode(0o600);
    }
    if let Some(d) = log.parent() {
        crate::auth::make_private_dir(d)?;
    }
    let log = o.open(log)?;
    #[cfg(windows)]
    let cmd = {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut w = process_wrap::tokio::CommandWrap::from(cmd);
        w.wrap(process_wrap::tokio::CreationFlags(CREATE_NO_WINDOW));
        w
    };
    let (child, _) = TokioChildProcess::builder(cmd).stderr(log).spawn()?;
    Ok(child)
}

fn http_client(headers: &Values) -> Result<reqwest::Client, String> {
    let mut map = http::HeaderMap::new();
    for (k, v) in headers {
        let name: http::HeaderName = k.parse().map_err(|_| format!("bad header name {k}"))?;
        let mut value: http::HeaderValue = v
            .parse()
            .map_err(|_| format!("the {k} header has characters it can't hold"))?;
        value.set_sensitive(true);
        map.insert(name, value);
    }
    // no redirects: they would carry the headers' secrets to another address
    reqwest::Client::builder()
        .default_headers(map)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .tls_backend_preconfigured(crate::auth::net::client_config()?)
        .build()
        .map_err(|e| e.to_string())
}

// -- one connector's server -----------------------------------------------------------------------

struct Live {
    service: RunningService<RoleClient, ClientConfig>,
    tools: Option<Arc<Vec<Value>>>,
    /// a tool was called since the start
    called: bool,
}

pub struct Conn {
    pub item: Item,
    run: Run,
    store: Store,
    limits: Limits,
    log: PathBuf,
    live: Mutex<Option<Live>>,
    starting: tokio::sync::Mutex<()>,
    used: Mutex<Instant>,
    /// why the last start failed
    error: Mutex<Option<String>>,
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

impl Conn {
    pub fn new(item: Item, run: Run, store: Store, limits: Limits, log: PathBuf) -> Conn {
        Conn {
            item,
            run,
            store,
            limits,
            log,
            live: Mutex::new(None),
            starting: tokio::sync::Mutex::new(()),
            used: Mutex::new(Instant::now()),
            error: Mutex::new(None),
        }
    }

    fn peer(&self) -> Option<Peer<RoleClient>> {
        let live = held(&self.live);
        let s = &live.as_ref()?.service;
        (!s.is_closed() && !s.peer().is_transport_closed()).then(|| s.peer().clone())
    }

    pub fn running(&self) -> bool {
        self.peer().is_some()
    }

    pub fn error(&self) -> Option<String> {
        held(&self.error).clone()
    }

    pub fn idle(&self) -> bool {
        self.running() && held(&self.used).elapsed() > self.limits.idle
    }

    fn touch(&self) {
        *held(&self.used) = Instant::now();
    }

    /// What the running server calls itself.
    pub fn server(&self) -> Value {
        let info = self.peer().and_then(|p| p.peer_info());
        match info.as_ref().and_then(|i| i.server_info.as_ref()) {
            Some(s) => json!({"name": s.name, "version": s.version}),
            None => json!({"name": "", "version": ""}),
        }
    }

    /// The server's peer, started first when it is not running. The start goes on when the one
    /// who asked has left (a closed page): the next ask finds it done.
    pub async fn start(self: &Arc<Self>) -> Res<Peer<RoleClient>> {
        if let Some(p) = self.peer() {
            return Ok(p);
        }
        let me = self.clone();
        tokio::spawn(async move { me.start_now().await })
            .await
            .unwrap_or_else(|e| Err(Refusal::Failed(e.to_string())))
    }

    async fn start_now(&self) -> Res<Peer<RoleClient>> {
        let _one = self.starting.lock().await;
        if let Some(p) = self.peer() {
            return Ok(p);
        }
        let started = tokio::time::timeout(self.limits.start, self.connect())
            .await
            .unwrap_or_else(|_| {
                let s = self.limits.start.as_secs();
                Err(format!("the server did not start within {s} s"))
            });
        self.touch();
        match started {
            Ok(service) => {
                let peer = service.peer().clone();
                *held(&self.error) = None;
                *held(&self.live) = Some(Live {
                    service,
                    tools: None,
                    called: false,
                });
                Ok(peer)
            }
            Err(e) => {
                let e = cut(&e, 500);
                *held(&self.error) = Some(e.clone());
                Err(Refusal::Failed(format!("{}: {e}", self.item.id)))
            }
        }
    }

    async fn connect(&self) -> Result<RunningService<RoleClient, ClientConfig>, String> {
        // no capability is offered: a server can't ask this side for files, a model or a form
        let me = ClientConfig::new(
            ClientCapabilities::default(),
            Implementation::new("brahma", env!("CARGO_PKG_VERSION")),
        )
        // `serve` opens with `initialize`, which MCP 2026-07-28 took away: a server that knows that
        // version refuses a handshake that names it, and the SDK names its newest by default
        .with_protocol_version(ProtocolVersion::LATEST_WITH_INITIALIZE);
        match &self.run {
            Run::Stdio {
                command: c,
                args,
                env,
                cwd,
            } => {
                let cmd = command(c, args, env, cwd).map_err(|e| e.to_string())?;
                let child = spawn(cmd, &self.log).map_err(|e| format!("{c} did not start: {e}"))?;
                me.serve(child)
                    .await
                    .map_err(|e| format!("{e} (its messages are in {})", self.log.display()))
            }
            Run::Http {
                url,
                headers,
                sign_in,
            } => {
                let client = http_client(headers)?;
                let mut cfg = StreamableHttpClientTransportConfig::default();
                cfg.uri = url.as_str().into();
                let served = if sign_in.is_some() {
                    let client = oauth::signed_in(&self.store, &self.item.id, url, client).await?;
                    me.serve(StreamableHttpClientTransport::with_client(client, cfg))
                        .await
                } else {
                    me.serve(StreamableHttpClientTransport::with_client(client, cfg))
                        .await
                };
                served.map_err(|e| self.explain(e.to_string()))
            }
        }
    }

    /// A service that no longer takes the sign-in: forget it, and say what to do.
    fn explain(&self, e: String) -> String {
        let signs_in = matches!(&self.run, Run::Http { sign_in, .. } if sign_in.is_some());
        if !signs_in || (self.store.signed_in(&self.item.id) && !oauth::refused(&e)) {
            return e;
        }
        if let Err(e) = self.store.sign_out(&self.item.id) {
            log::warn!("connectors: {e}");
        }
        oauth::SIGN_IN.into()
    }

    pub async fn close(&self) {
        let live = held(&self.live).take();
        if let Some(mut l) = live {
            let _ = l.service.close_with_timeout(CLOSE).await;
        }
    }

    /// The time a tool call may take: longer for the first one since the start.
    fn call_limit(&self) -> Duration {
        let first = held(&self.live)
            .as_mut()
            .is_some_and(|l| !std::mem::replace(&mut l.called, true));
        if first {
            self.limits.first
        } else {
            self.limits.call
        }
    }

    /// One request within the time limit.
    async fn ask<T, F>(self: &Arc<Self>, f: impl FnOnce(Peer<RoleClient>) -> F) -> Res<T>
    where
        F: Future<Output = Result<T, ServiceError>>,
    {
        self.ask_within(self.limits.call, f).await
    }

    async fn ask_within<T, F>(
        self: &Arc<Self>,
        limit: Duration,
        f: impl FnOnce(Peer<RoleClient>) -> F,
    ) -> Res<T>
    where
        F: Future<Output = Result<T, ServiceError>>,
    {
        let peer = self.start().await?;
        self.touch();
        let r = tokio::time::timeout(limit, f(peer)).await;
        self.touch();
        match r {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(e)) => {
                let e = self.explain(e.to_string());
                Err(Refusal::Failed(cut(&format!("{}: {e}", self.item.id), 500)))
            }
            Err(_) => Err(Refusal::Failed(format!(
                "{}: no answer within {limit:?}",
                self.item.id
            ))),
        }
    }

    fn capped(&self, mut out: Value) -> Value {
        if cap(&mut out, self.limits.size) {
            out["truncated"] = true.into();
        }
        out
    }

    /// The server's tools, asked for again.
    pub async fn tools(self: &Arc<Self>) -> Res<Arc<Vec<Value>>> {
        let list = self
            .ask(|p| async move { p.list_all_tools().await })
            .await?;
        let list: Arc<Vec<Value>> = Arc::new(list.iter().map(tool).collect());
        if let Some(l) = held(&self.live).as_mut() {
            l.tools = Some(list.clone());
        }
        Ok(list)
    }

    /// The server's tools, as this run of it first listed them.
    pub async fn known_tools(self: &Arc<Self>) -> Res<Arc<Vec<Value>>> {
        self.start().await?;
        let known = held(&self.live).as_ref().and_then(|l| l.tools.clone());
        match known {
            Some(t) => Ok(t),
            None => self.tools().await,
        }
    }

    pub async fn resources(self: &Arc<Self>) -> Res<Value> {
        let info = self.start().await?.peer_info();
        if info.is_some_and(|i| i.capabilities.resources.is_none()) {
            return Ok(json!([]));
        }
        let list = self
            .ask(|p| async move { p.list_all_resources().await })
            .await?;
        Ok(list
            .iter()
            .map(|r| {
                json!({"uri": r.uri, "name": r.name, "title": r.title,
                       "description": cut(r.description.as_deref().unwrap_or(""), 1000),
                       "mime_type": r.mime_type, "size": r.size})
            })
            .collect())
    }

    pub async fn read(self: &Arc<Self>, uri: &str) -> Res<Value> {
        let params = ReadResourceRequestParams::new(uri);
        let r = self
            .ask(|p| async move { p.read_resource(params).await })
            .await?;
        let contents: Vec<Value> = r
            .contents
            .iter()
            .map(|c| {
                let mut v = contents(c);
                if v.get("bytes").is_some() {
                    v["note"] = "binary content not passed to the chat".into();
                }
                v
            })
            .collect();
        Ok(self.capped(json!({ "contents": contents })))
    }

    pub async fn call(self: &Arc<Self>, name: &str, args: Map<String, Value>) -> Res<Value> {
        let params = CallToolRequestParams::new(name.to_string()).with_arguments(args);
        self.start().await?;
        let r = self
            .ask_within(
                self.call_limit(),
                |p| async move { p.call_tool(params).await },
            )
            .await?;
        let content: Vec<Value> = r.content.iter().map(block).collect();
        let mut out = json!({"content": content, "is_error": r.is_error == Some(true)});
        if let Some(s) = r.structured_content {
            out["structured"] = s;
        }
        Ok(self.capped(out))
    }
}

// -- the SDK's types as JSON ----------------------------------------------------------------------

fn tool(t: &Tool) -> Value {
    let mut hints = Map::new();
    if let Some(a) = &t.annotations {
        for (k, v) in [
            ("read_only_hint", a.read_only_hint),
            ("destructive_hint", a.destructive_hint),
            ("idempotent_hint", a.idempotent_hint),
            ("open_world_hint", a.open_world_hint),
        ] {
            if let Some(v) = v {
                hints.insert(k.into(), v.into());
            }
        }
    }
    json!({"name": t.name, "title": t.title,
           "description": cut(t.description.as_deref().unwrap_or(""), 2000),
           "input_schema": *t.input_schema, "annotations": hints})
}

/// How many bytes base64 text stands for.
fn bytes(b64: &str) -> usize {
    base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_or(b64.len() / 4 * 3, |b| b.len())
}

fn contents(c: &ResourceContents) -> Value {
    match c {
        ResourceContents::TextResourceContents {
            uri,
            mime_type,
            text,
            ..
        } => json!({"uri": uri, "mime_type": mime_type, "text": text}),
        ResourceContents::BlobResourceContents {
            uri,
            mime_type,
            blob,
            ..
        } => json!({"uri": uri, "mime_type": mime_type, "bytes": bytes(blob)}),
        _ => json!({}), // a kind newer than this SDK
    }
}

fn block(c: &ContentBlock) -> Value {
    match c {
        ContentBlock::Text(t) => json!({"type": "text", "text": t.text}),
        ContentBlock::Image(i) => {
            json!({"type": "image", "mime_type": i.mime_type, "bytes": bytes(&i.data)})
        }
        ContentBlock::Audio(a) => {
            json!({"type": "audio", "mime_type": a.mime_type, "bytes": bytes(&a.data)})
        }
        ContentBlock::Resource(r) => {
            let mut v = contents(&r.resource);
            v["type"] = "resource".into();
            v
        }
        ContentBlock::ResourceLink(r) => {
            json!({"type": "resource_link", "uri": r.uri, "name": r.name})
        }
        _ => json!({"type": "unknown"}),
    }
}

/// Cut the text in `v` so that all of it holds at most `limit` characters. True: some was cut.
pub(super) fn cap(v: &mut Value, limit: usize) -> bool {
    fn walk(v: &mut Value, room: &mut usize) -> bool {
        match v {
            Value::String(s) => {
                let end = s.char_indices().nth(*room).map(|(i, _)| i);
                if let Some(i) = end {
                    s.truncate(i);
                    *room = 0;
                } else {
                    *room -= s.chars().count();
                }
                end.is_some()
            }
            Value::Array(a) => {
                let mut cut = false;
                let mut kept = 0;
                for x in a.iter_mut() {
                    if *room == 0 {
                        break;
                    }
                    cut |= walk(x, room);
                    kept += 1;
                }
                cut |= kept < a.len();
                a.truncate(kept);
                cut
            }
            Value::Object(m) => {
                let mut cut = false;
                for x in m.values_mut() {
                    cut |= walk(x, room); // the rest too, once there is no room
                }
                cut
            }
            _ => false,
        }
    }
    let mut room = limit;
    walk(v, &mut room)
}
