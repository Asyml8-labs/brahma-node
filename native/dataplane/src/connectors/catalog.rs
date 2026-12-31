// SPDX-License-Identifier: AGPL-3.0-only
//! The curated connector marketplace (catalog.json) and how an entry turns into a launch spec.
//!
//! An entry names a real MCP server package at a pinned version (or a documented HTTP endpoint),
//! the config fields the user fills in, what the server can read and write, where it sends data,
//! and the passive discovery hints that let Brahma offer it when the matching service is seen.
//!
//! Rules enforced here:
//! * launch commands are only `npx`, `uvx` and `{brahma}`, this program (plus `{python}` for
//!   development catalogs);
//! * a `secret` field may only be substituted into environment variables or HTTP headers, never
//!   into command-line arguments (visible in `ps`) or URLs (logged by proxies);
//! * every value is type-checked before it is substituted, and an argument may never start with
//!   `-` after substitution, so a config value cannot smuggle in a flag.

use super::{bundled, drives, Refusal, Res};
use regex::{Captures, Regex};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

const CATALOG: &str = include_str!("catalog.json");
/// dev/test only: a JSON file with extra entries
pub const EXTRA_ENV: &str = "BRAHMA_CONNECTOR_CATALOG_EXTRA";

const COMMANDS: [&str; 4] = ["npx", "uvx", "{brahma}", "{python}"];
/// `{drives}`: the mounted drives, one argument each (drives.rs). `{browser}`: which browser to use
/// (bundled.rs)
const BUILTINS: [&str; 3] = ["workdir", "drives", "browser"];
const URL_SCHEMES: [&str; 10] = [
    "http",
    "https",
    "bolt",
    "bolt+s",
    "bolt+ssc",
    "neo4j",
    "neo4j+s",
    "neo4j+ssc",
    "redis",
    "rediss",
];
const MAX_TEXT: usize = 1024;
const MAX_SECRET: usize = 8192;

static PLACEHOLDER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\{([a-z_][a-z0-9_]*)\}").unwrap());
static HOST: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\A[A-Za-z0-9][A-Za-z0-9.\-]{0,252}\z").unwrap());

/// Config or secret values by field name.
pub type Values = BTreeMap<String, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Text,
    Folder,
    File,
    Host,
    Port,
    Url,
    Secret,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Field {
    pub name: String,
    pub label: String,
    #[serde(rename = "type")]
    pub kind: Kind,
    pub required: bool,
    #[serde(default)]
    pub default: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Package {
    pub registry: String,
    pub name: String,
    pub version: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Launch {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Endpoint {
    pub url: String,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// the user signs in on the service's own page (oauth.rs)
    #[serde(default)]
    pub sign_in: Option<SignIn>,
}

/// How the service's sign-in is asked for.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct SignIn {
    /// what to ask for when the server does not say what it needs
    #[serde(default)]
    pub scopes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Access {
    pub summary: String,
    pub writes: bool,
    #[serde(default)]
    pub write_tools: Vec<String>,
    /// looking something up uses paid credits, so every tool asks
    #[serde(default)]
    pub spends: bool,
    pub remote_service: Option<String>,
    #[serde(default)]
    pub notes: String,
}

/// The tool of a search service that takes a question as the user wrote it (agents/tools.rs
/// `search`).
#[derive(Debug, Clone, Deserialize)]
pub struct Search {
    pub tool: String,
    /// the arguments that take the question
    pub text: Vec<String>,
    /// those that take it as a list of one
    #[serde(default)]
    pub lists: Vec<String>,
    /// the others
    #[serde(default)]
    pub more: Map<String, Value>,
}

/// What passive discovery looks for (discovery.rs).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Hints {
    pub mdns: Vec<String>,
    pub ssdp: Vec<String>,
    pub ports: Vec<u16>,
    pub fs_types: Vec<String>,
}

/// How the server is reached: a program on this machine, or an address.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "transport", rename_all = "lowercase")]
pub enum Reach {
    Stdio { launch: Launch },
    Http { endpoint: Endpoint },
}

#[derive(Debug, Clone, Deserialize)]
struct Spec {
    id: String,
    name: String,
    publisher: String,
    trust: String,
    package: Package,
    config: Vec<Field>,
    access: Access,
    #[serde(default)]
    discovery: Hints,
    #[serde(default)]
    system: bool,
    #[serde(default)]
    search: Option<Search>,
    #[serde(flatten)]
    reach: Reach,
}

/// One connector of the marketplace.
#[derive(Debug, Clone)]
pub struct Entry {
    pub id: String,
    pub name: String,
    pub publisher: String,
    pub trust: String,
    pub package: Package,
    pub config: Vec<Field>,
    pub access: Access,
    pub discovery: Hints,
    pub system: bool,
    pub search: Option<Search>,
    pub reach: Reach,
    /// the entry as catalog.json writes it
    raw: Map<String, Value>,
}

/// What the client runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Run {
    Stdio {
        command: String,
        args: Vec<String>,
        env: Values,
        cwd: PathBuf,
    },
    Http {
        url: String,
        headers: Values,
        sign_in: Option<SignIn>,
    },
}

fn bad<T>(msg: String) -> Res<T> {
    Err(Refusal::Bad(msg))
}

fn placeholders(s: &str) -> impl Iterator<Item = &str> {
    PLACEHOLDER
        .captures_iter(s)
        .filter_map(|c| c.get(1))
        .map(|m| m.as_str())
}

impl Entry {
    fn parse(v: Value) -> Result<Entry, String> {
        let raw = v.as_object().cloned().unwrap_or_default();
        let id = raw
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_string();
        let s: Spec = serde_json::from_value(v).map_err(|e| format!("{id}: {e}"))?;
        let e = Entry {
            id: s.id,
            name: s.name,
            publisher: s.publisher,
            trust: s.trust,
            package: s.package,
            config: s.config,
            access: s.access,
            discovery: s.discovery,
            system: s.system,
            search: s.search,
            reach: s.reach,
            raw,
        };
        e.check()?;
        Ok(e)
    }

    /// The rules a JSON schema can't express.
    fn check(&self) -> Result<(), String> {
        let id = &self.id;
        let field = |p: &str| self.config.iter().find(|f| f.name == p);
        let secret = |p: &str| field(p).is_some_and(|f| f.kind == Kind::Secret);
        // every placeholder of `s` is a field (or, for a launch, a builtin), and no secret where
        // `why` says it would be seen
        let place = |s: &str, at: &str, builtins: bool, why: Option<&str>| {
            for p in placeholders(s) {
                if field(p).is_none() && !(builtins && BUILTINS.contains(&p)) {
                    return Err(format!("{id}: unknown placeholder {{{p}}} in {at}"));
                }
                if let Some(why) = why.filter(|_| secret(p)) {
                    return Err(format!(
                        "{id}: secret {{{p}}} may not appear in {at} ({why})"
                    ));
                }
            }
            Ok(())
        };
        match &self.reach {
            Reach::Stdio { launch } => {
                if !COMMANDS.contains(&launch.command.as_str()) {
                    return Err(format!("{id}: command must be one of {COMMANDS:?}"));
                }
                for a in &launch.args {
                    place(a, "args", true, Some("visible in ps"))?;
                }
                for v in launch.env.values() {
                    place(v, "env", true, None)?;
                }
                let p = &self.package;
                let pins = [
                    format!("{}@{}", p.name, p.version),
                    format!("{}=={}", p.name, p.version),
                ];
                if p.registry != "none"
                    && !launch
                        .args
                        .iter()
                        .any(|a| pins.iter().any(|x| a.contains(x)))
                {
                    return Err(format!("{id}: launch args must pin {}", pins[0]));
                }
            }
            Reach::Http { endpoint } => {
                place(&endpoint.url, "url", false, Some("logged by proxies"))?;
                for v in endpoint.headers.values() {
                    place(v, "headers", false, None)?;
                }
                let named = endpoint.headers.keys();
                if endpoint.sign_in.is_some()
                    && named
                        .into_iter()
                        .any(|h| h.eq_ignore_ascii_case("authorization"))
                {
                    return Err(format!("{id}: a sign-in and an Authorization header"));
                }
            }
        }
        if !self.access.writes && !self.access.write_tools.is_empty() {
            return Err(format!("{id}: write_tools listed but writes is false"));
        }
        Ok(())
    }

    /// The exact command line, or address, that connecting would use.
    pub fn runs(&self) -> String {
        match &self.reach {
            Reach::Stdio { launch } => {
                let mut words = vec![match launch.command.as_str() {
                    "{brahma}" => "brahma-expertd",
                    c => c,
                }];
                words.extend(launch.args.iter().map(String::as_str));
                words.join(" ")
            }
            Reach::Http { endpoint } => format!("HTTP {}", endpoint.url),
        }
    }

    /// What the marketplace page shows: the entry, plus what would run.
    pub fn public(&self) -> Value {
        let mut out = self.raw.clone();
        out.insert("runs".into(), self.runs().into());
        let remote = self.access.remote_service.as_ref();
        out.insert(
            "remote".into(),
            remote.is_some_and(|r| !r.is_empty()).into(),
        );
        out.into()
    }

    /// Whether the user signs in on the service's page.
    pub fn signs_in(&self) -> bool {
        matches!(&self.reach, Reach::Http { endpoint } if endpoint.sign_in.is_some())
    }

    /// The service, when what is looked up goes to one that answers anybody: a search, a flight
    /// finder. With the others the user reads an account of their own.
    pub fn answers_anybody(&self) -> Option<&str> {
        let needs = self.config.iter().any(|f| f.required);
        let open = self.search.is_some() || !(needs || self.signs_in());
        self.access.remote_service.as_deref().filter(|_| open)
    }

    /// A system connector that needs nothing from the user: always installed, always on.
    pub fn always_on(&self) -> bool {
        self.system
            && !self
                .config
                .iter()
                .any(|f| f.required && f.default.is_empty())
    }

    /// The user's input against the entry's fields: (config, secrets), cleaned. Unknown keys are
    /// dropped. A secret is only taken from `secrets`, and anything else only from `config`.
    pub fn validate(
        &self,
        config: &Map<String, Value>,
        secrets: &Map<String, Value>,
    ) -> Res<(Values, Values)> {
        let (mut cfg, mut sec) = (Values::new(), Values::new());
        for f in &self.config {
            let is_secret = f.kind == Kind::Secret;
            let given = match (if is_secret { secrets } else { config }).get(&f.name) {
                None | Some(Value::Null) => "".into(),
                Some(Value::String(s)) => Cow::Borrowed(s.as_str()),
                Some(v) => v.to_string().into(),
            };
            let given = if given.is_empty() && !is_secret {
                Cow::Borrowed(f.default.as_str())
            } else {
                given
            };
            let v = clean(f, &given)?;
            if v.is_empty() {
                if f.required {
                    return bad(format!("{} is required", f.label));
                }
                continue;
            }
            (if is_secret { &mut sec } else { &mut cfg }).insert(f.name.clone(), v);
        }
        Ok((cfg, sec))
    }

    /// Whether this is the Browser connector: its window is where the user signs in to sites.
    pub(super) fn has_window(&self) -> bool {
        matches!(&self.reach, Reach::Stdio { launch } if launch.args.iter().any(|a| a == "{browser}"))
    }

    /// The entry with validated values in place: what the client runs, in `workdir`.
    pub fn render(&self, config: &Values, secrets: &Values, workdir: &Path) -> Res<Run> {
        self.render_with(config, secrets, workdir, drives::mounted)
    }

    pub(super) fn render_with(
        &self,
        config: &Values,
        secrets: &Values,
        workdir: &Path,
        mounted: impl Fn() -> Vec<String>,
    ) -> Res<Run> {
        let dir = workdir.to_string_lossy();
        let value = |p: &str| -> &str {
            match p {
                "workdir" => &dir,
                _ => config
                    .get(p)
                    .or_else(|| secrets.get(p))
                    .map_or("", String::as_str),
            }
        };
        let sub = |s: &str| -> String {
            PLACEHOLDER
                .replace_all(s, |c: &Captures<'_>| value(&c[1]).to_string())
                .into_owned()
        };
        // an optional field left empty: the variable or header is left out, not set to ""
        let filled = |m: &BTreeMap<String, String>| -> Values {
            m.iter()
                .filter(|(_, v)| placeholders(v).all(|p| !value(p).is_empty()))
                .map(|(k, v)| (k.clone(), sub(v)))
                .collect()
        };
        let launch = match &self.reach {
            Reach::Http { endpoint } => {
                return Ok(Run::Http {
                    url: sub(&endpoint.url),
                    headers: filled(&endpoint.headers),
                    sign_in: endpoint.sign_in.clone(),
                })
            }
            Reach::Stdio { launch } => launch,
        };
        let mut args: Vec<String> = Vec::new();
        let mut env = filled(&launch.env);
        for a in &launch.args {
            if a == "{drives}" {
                let found = mounted();
                if found.is_empty() {
                    return bad("No drive mounted".into());
                }
                args.extend(found);
                continue;
            }
            if a == "{browser}" {
                env.extend(bundled::screen());
                let found = bundled::connector_browser(workdir);
                args.extend(found.map_err(|e| Refusal::Failed(e.to_string()))?);
                continue;
            }
            let has = placeholders(a).next().is_some();
            if has && placeholders(a).all(|p| value(p).is_empty()) {
                if args.last().is_some_and(|l| l.starts_with('-') && l != "--") {
                    args.pop(); // "--flag" whose value is empty
                }
                continue;
            }
            let v = sub(a);
            if has && v.starts_with('-') {
                let start: String = v.chars().take(20).collect();
                return bad(format!("a value may not start with '-': {start}"));
            }
            args.push(v);
        }
        Ok(Run::Stdio {
            command: launch.command.clone(),
            args,
            env,
            cwd: workdir.to_path_buf(),
        })
    }
}

/// True unless the tool is known to be read-only: it needs the user's yes when the catalog lists
/// it as able to write or its lookups as spending credits, when the server marks it destructive, or when the server does not mark it
/// read-only. Annotations are hints from untrusted code: they can only make a tool more
/// restricted, never exempt one the catalog lists.
pub fn requires_confirmation(entry: &Entry, name: &str, hints: &Value) -> bool {
    entry.access.spends
        || entry.access.write_tools.iter().any(|t| t == name)
        || hints["destructive_hint"] == json!(true)
        || hints["read_only_hint"] != json!(true)
}

fn clean(f: &Field, raw: &str) -> Res<String> {
    let name = &f.name;
    if raw.contains(['\0', '\n', '\r']) {
        return bad(format!("{name}: control characters are not allowed"));
    }
    if f.kind == Kind::Secret {
        if raw.chars().count() > MAX_SECRET {
            return bad(format!("{name}: too long"));
        }
        return Ok(raw.to_string());
    }
    let v = raw.trim();
    if v.is_empty() {
        return Ok(String::new());
    }
    match f.kind {
        Kind::Folder | Kind::File => {
            let p = expand_user(v);
            if !p.is_absolute() {
                return bad(format!("{name}: use an absolute path"));
            }
            let real = real_path(&p);
            let what = match f.kind {
                Kind::Folder if !real.is_dir() => "folder",
                Kind::File if !real.is_file() => "file",
                _ => {
                    return real
                        .into_os_string()
                        .into_string()
                        .or_else(|_| bad(format!("{name}: the path is not valid text")))
                }
            };
            bad(format!("{name}: {} is not a {what}", real.display()))
        }
        Kind::Host => {
            if let Ok(ip) = v.trim_matches(['[', ']']).parse::<std::net::IpAddr>() {
                return Ok(ip.to_string());
            }
            if !HOST.is_match(v) || v.contains("..") {
                return bad(format!("{name}: not a host name or IP address"));
            }
            Ok(v.to_string())
        }
        Kind::Port => match v.parse::<u16>() {
            Ok(p) if p > 0 && v.bytes().all(|b| b.is_ascii_digit()) => Ok(p.to_string()),
            _ => bad(format!("{name}: port must be 1-65535")),
        },
        Kind::Url => {
            let ok = v.split_once("://").is_some_and(|(scheme, rest)| {
                let host = rest.split(['/', '?', '#']).next().unwrap_or("");
                URL_SCHEMES.contains(&scheme.to_ascii_lowercase().as_str()) && !host.is_empty()
            });
            if !ok || v.contains(char::is_whitespace) {
                return bad(format!("{name}: not a valid URL (http, https...)"));
            }
            Ok(v.trim_end_matches('/').to_string())
        }
        Kind::Text | Kind::Secret => {
            if v.chars().count() > MAX_TEXT {
                return bad(format!("{name}: too long"));
            }
            Ok(v.to_string())
        }
    }
}

/// `~` and `~/x` in the user's home folder.
pub(super) fn expand_user(p: &str) -> PathBuf {
    let rest = match p.strip_prefix('~') {
        Some(r) if r.is_empty() || r.starts_with(['/', std::path::MAIN_SEPARATOR]) => r,
        _ => return PathBuf::from(p),
    };
    match super::user_home() {
        Some(h) => h.join(rest.trim_start_matches(['/', std::path::MAIN_SEPARATOR])),
        None => PathBuf::from(p),
    }
}

/// The path with its links resolved, without Windows' `\\?\` prefix (programs given it as an
/// argument don't all read it).
fn real_path(p: &Path) -> PathBuf {
    let Ok(real) = std::fs::canonicalize(p) else {
        return p.to_path_buf();
    };
    if cfg!(windows) {
        let s = real.to_string_lossy();
        if let Some(share) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{share}"));
        }
        if let Some(drive) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(drive);
        }
    }
    real
}

/// The marketplace.
#[derive(Debug)]
pub struct Catalog {
    entries: Vec<Entry>,
}

impl Catalog {
    /// Brahma's own entries, and `extra`'s when that file exists.
    pub fn load(extra: Option<&Path>) -> Result<Catalog, String> {
        let mut entries = read(CATALOG)?;
        if let Some(p) = extra.filter(|p| p.exists()) {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            entries.extend(read(&text)?);
        }
        let mut seen = HashSet::new();
        if let Some(e) = entries.iter().find(|e| !seen.insert(e.id.as_str())) {
            return Err(format!("duplicate connector id {}", e.id));
        }
        Ok(Catalog { entries })
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Entry> {
        self.entries.iter()
    }

    pub fn find(&self, id: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.id == id)
    }

    pub fn get(&self, id: &str) -> Res<&Entry> {
        self.find(id)
            .ok_or_else(|| Refusal::Bad(format!("no connector '{id}' in the catalog")))
    }
}

fn read(text: &str) -> Result<Vec<Entry>, String> {
    let doc: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let list = match doc {
        Value::Object(mut m) => m.remove("connectors").unwrap_or(Value::Null),
        v => v,
    };
    let Value::Array(list) = list else {
        return Err("the connector catalog has no list of connectors".into());
    };
    list.into_iter().map(Entry::parse).collect()
}
