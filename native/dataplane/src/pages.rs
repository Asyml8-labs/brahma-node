// SPDX-License-Identifier: AGPL-3.0-only
//! The node's web pages: the chat, the owner pages and the activation screen, with the app's
//! manifest and icons and the network globe's files (phase 5a of the Rust node runtime).
//!
//! The HTML, scripts and styles live under `src/pages/` and are compiled in. Each page is put
//! together here, per request, the way every page of the node's web UI is:
//!
//! - the one navigation all owner pages share (`<!--APPNAV-->`, `/*APPNAV_CSS*/`), with the page
//!   you are on marked and the source offer's link at its end;
//! - the stylebook's colours, the theme script and the install tags (`<!--APPTHEME-->`);
//! - `live(fn)`, how a page follows the mesh (`/*APPLIVE*/`, `pages/applive.js`);
//! - `ask(text)`, a question in the page (`/*APPASK*/`, `pages/appask.js`): the Mac app shows no confirm();
//! - the help icon (`help`), which opens the guide at the section about the page you are on;
//! - `wifi(status)`, the devices found on this Wi-Fi (`/*APPWIFI*/`, `pages/appwifi.js`);
//! - for the chat, the Effort menu, the capabilities of this machine, their scripts, and what a
//!   signed-in account sees (`render_chat`). Settings is a view of the chat page, beside its chats.
//!
//! What a page needs that only the Python node knows comes in as [`Facts`]: the source offer
//! (brahma/legal.py: the commit, the license, the edition), the effort levels (brahma/effort.py),
//! the capabilities' state and scripts (brahma/capabilities), and who is signed in. The dashboard
//! front (dashfront.rs) asks the Python dashboard for them on each page request
//! (`GET /api/pagefacts`), which also applies the activation gate and counts the page view;
//! the phone and team listeners, still in Python, render through `brahma._native.render_page`.

use bytes::Bytes;
use serde_json::Value;

/// The owner pages, in nav order: (path, name). A member signed in over the public listener only
/// ever gets /chat, so these links never reach them.
pub const NAV: [(&str, &str); 9] = [
    ("/chat", "Chat"),
    ("/settings", "Settings"),
    ("/viz", "Live view"),
    ("/network", "Network"),
    ("/explore", "Explorer"),
    ("/graph", "Model graph"),
    ("/marketplace", "Marketplace"),
    ("/operator", "Operator"),
    ("/", "Mesh dashboard"),
];
/// How many of them stand in the row; the rest open under More.
const NAV_MAIN: usize = 3;

/// The pages served here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Dashboard,
    Viz,
    Graph,
    Explore,
    Operator,
    Connectors,
    Marketplace,
    Settings,
    Network,
    Chat,
    Activate,
}

/// What a path is, in the order the dashboard has always matched them (a page by its prefix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// fixed public bytes: the app's manifest and icons, and the guide; answered before any key
    Public,
    /// fixed bytes behind the key: the globe's script and map
    File,
    /// under /netmap/ but not one of its files
    Missing,
    /// a page: put together with the Python node's [`Facts`]
    Page(Page),
}

pub fn route(path: &str) -> Option<Route> {
    if APP_FILES.iter().any(|(p, _)| *p == path) || help_file(path).is_some() {
        return Some(Route::Public);
    }
    let page = |p| Some(Route::Page(p));
    if path.starts_with("/connectors") {
        page(Page::Connectors)
    } else if path.starts_with("/marketplace") {
        page(Page::Marketplace)
    } else if path == "/settings" {
        page(Page::Settings)
    } else if path.starts_with("/operator") {
        page(Page::Operator)
    } else if path.starts_with("/explore") {
        page(Page::Explore)
    } else if path.starts_with("/graph") {
        page(Page::Graph)
    } else if path.starts_with("/netmap/") {
        Some(if NETMAP_FILES.iter().any(|(p, _)| *p == path) {
            Route::File
        } else {
            Route::Missing
        })
    } else if path.starts_with("/network") {
        page(Page::Network)
    } else if path.starts_with("/viz") {
        page(Page::Viz)
    } else if path.starts_with("/chat") {
        page(Page::Chat)
    } else if path == "/activate" {
        page(Page::Activate)
    } else if path == "/" {
        page(Page::Dashboard)
    } else {
        None
    }
}

/// The text of a source file under src/pages/ without its SPDX header line.
fn body(src: &'static str) -> &'static str {
    match src.split_once('\n') {
        Some((first, rest)) if first.contains("SPDX-License-Identifier") => rest,
        _ => src,
    }
}

const ICON_192: &[u8] = include_bytes!("pages/app/icon-192.png");
const ICON_512: &[u8] = include_bytes!("pages/app/icon-512.png");
const GEO: &[u8] = include_bytes!("pages/netmap/geo.json");
const GLOBE: &[u8] = include_bytes!("pages/netmap/globe.js");

const APP_FILES: [(&str, &str); 3] = [
    ("/app/manifest.webmanifest", "application/manifest+json"),
    ("/app/icon-192.png", "image/png"),
    ("/app/icon-512.png", "image/png"),
];
const NETMAP_FILES: [(&str, &str); 2] = [
    ("/netmap/geo.json", "application/json"),
    ("/netmap/globe.js", "text/javascript; charset=utf-8"),
];

/// The guide's pictures, `/help/img/<name>`.
macro_rules! help_pictures {
    ($($name:literal)*) => {
        const HELP_PICTURES: &[(&str, &[u8])] =
            &[$(($name, include_bytes!(concat!("pages/help/img/", $name)))),*];
    };
}
help_pictures! {
    "activate.webp"
    "code-open.webp"
    "code-slash.webp"
    "code-work.webp"
    "connectors.webp"
    "dark.webp"
    "explorer.webp"
    "linux-1-deb.svg"
    "linux-2-appimage.svg"
    "live.webp"
    "lookup.webp"
    "mac-1-done.svg"
    "mac-2-open-anyway.svg"
    "mac-3-confirm.svg"
    "mac-4-firewall.svg"
    "model.webp"
    "network.webp"
    "notion.webp"
    "parts.webp"
    "phone-chat.webp"
    "plugins.webp"
    "plus.webp"
    "reply.webp"
    "set-account.webp"
    "set-agents.webp"
    "set-apps.webp"
    "set-borrow.webp"
    "set-camera.webp"
    "set-import.webp"
    "set-learn.webp"
    "set-look.webp"
    "set-models.webp"
    "set-more.webp"
    "set-phone.webp"
    "set-photos.webp"
    "set-senses.webp"
    "set-voice.webp"
    "set-wifi.webp"
    "spec-review.webp"
    "spec-run.webp"
    "spec-stopped.webp"
    "tools-ask.webp"
    "tools-done.webp"
    "windows-1-more-info.svg"
    "windows-2-run-anyway.svg"
}

/// The guide to Mybrahma (`/help/`): the pages under pages/help/, compiled in, so it opens offline,
/// before activation, on a paired phone, and in the browser that the app hands its links to. The
/// website's copy is made from it (scripts/site_guide.py).
fn help_file(path: &str) -> Option<(&'static str, Bytes)> {
    const JS: &str = "text/javascript; charset=utf-8";
    const CSS: &str = "text/css; charset=utf-8";
    let text = |s: &'static str| Bytes::from_static(body(s).as_bytes());
    Some(match path {
        "/help" | "/help/" => {
            let page = with_theme(include_str!("pages/help/index.html"));
            ("text/html; charset=utf-8", Bytes::from(page))
        }
        "/help/guide.js" => (JS, text(include_str!("pages/help/guide.js"))),
        "/help/guide.css" => (CSS, text(include_str!("pages/help/guide.css"))),
        "/help/app.css" => (CSS, text(include_str!("pages/help/app.css"))),
        _ => {
            let name = path.strip_prefix("/help/img/")?;
            let (_, bytes) = HELP_PICTURES.iter().find(|(n, _)| *n == name)?;
            let ctype = if name.ends_with(".svg") {
                "image/svg+xml"
            } else {
                "image/webp"
            };
            (ctype, Bytes::from_static(bytes))
        }
    })
}

/// A fixed file by its path, (content type, bytes): the app's manifest and icons, the guide, the
/// globe's script and map.
pub fn file(path: &str) -> Option<(&'static str, Bytes)> {
    let bytes = match path {
        "/app/manifest.webmanifest" => Bytes::from(manifest()),
        "/app/icon-192.png" => Bytes::from_static(ICON_192),
        "/app/icon-512.png" => Bytes::from_static(ICON_512),
        "/netmap/geo.json" => Bytes::from_static(GEO),
        "/netmap/globe.js" => Bytes::from_static(GLOBE),
        _ => return help_file(path),
    };
    let ctype = APP_FILES
        .iter()
        .chain(NETMAP_FILES.iter())
        .find(|(p, _)| *p == path)
        .map(|(_, c)| *c)?;
    Some((ctype, bytes))
}

// -- the stylebook's colours (every page's <!--APPTHEME-->) ---------------------------------------

/// The product UI colours in light and dark. Pages read the same names, so a page uses only the
/// ones it needs: surfaces (bg panel soft fg mut line code), actions (accent*, focus), meaning
/// (ok warn bad), the model (head neu), boards (b1 b2 b0 dim), kinds of node and traffic (self
/// lan wan www unk call reply move), graph wires and a switch that is off (wire off). Dark --mut
/// is a step lighter than the stylebook's app-mut so muted text on --soft clears 4.5:1.
pub const LIGHT: [(&str, &str); 31] = [
    ("bg", "#faf9f5"),
    ("panel", "#ffffff"),
    ("soft", "#f0eee6"),
    ("fg", "#28261f"),
    ("mut", "#6f6c62"),
    ("line", "#e7e4da"),
    ("code", "#f3f1ea"),
    ("accent", "#7c4f2c"),
    ("accent-ink", "#ffffff"),
    ("accent-strong", "#6a4225"),
    ("accent-text", "#7c4f2c"),
    ("focus", "#2c6482"),
    ("ok", "#2c7a5a"),
    ("warn", "#b4532a"),
    ("bad", "#b3261e"),
    ("head", "#2c6482"),
    ("neu", "#736b5d"),
    ("b1", "#36602d"),
    ("b2", "#a25a28"),
    ("b0", "#8a6a1c"),
    ("dim", "#d9d1bf"),
    ("self", "#2a2520"),
    ("lan", "#36602d"),
    ("wan", "#2c6482"),
    ("www", "#8a6a1c"),
    ("unk", "#736b5d"),
    ("call", "#a25a28"),
    ("reply", "#736b5d"),
    ("move", "#2b6b67"),
    ("wire", "#d9d5c9"),
    ("off", "#c9c6bb"),
];
pub const DARK: [(&str, &str); 31] = [
    ("bg", "#262624"),
    ("panel", "#30302e"),
    ("soft", "#3a3a37"),
    ("fg", "#ecebe4"),
    ("mut", "#a6a49a"),
    ("line", "#3d3d3a"),
    ("code", "#1f1f1d"),
    ("accent", "#c8905f"),
    ("accent-ink", "#1b1915"),
    ("accent-strong", "#d6a274"),
    ("accent-text", "#c8905f"),
    ("focus", "#9cc6dc"),
    ("ok", "#6cc49c"),
    ("warn", "#e59a6e"),
    ("bad", "#f2948a"),
    ("head", "#7fb1cc"),
    ("neu", "#958c7a"),
    ("b1", "#8fbf72"),
    ("b2", "#dc9a62"),
    ("b0", "#d9b867"),
    ("dim", "#44443f"),
    ("self", "#ece6d7"),
    ("lan", "#8fbf72"),
    ("wan", "#7fb1cc"),
    ("www", "#d9b867"),
    ("unk", "#958c7a"),
    ("call", "#dc9a62"),
    ("reply", "#958c7a"),
    ("move", "#72b8af"),
    ("wire", "#4a4a45"),
    ("off", "#55544f"),
];

/// A colour token by name.
pub fn token(theme: &[(&'static str, &'static str)], name: &str) -> &'static str {
    theme
        .iter()
        .find(|(k, _)| *k == name)
        .map_or("", |(_, v)| v)
}

fn decls(theme: &[(&str, &str)]) -> String {
    theme
        .iter()
        .map(|(k, v)| format!("--{k}:{v}"))
        .collect::<Vec<_>>()
        .join(";")
}

/// `urllib.parse.quote`: everything but letters, digits, `_.-~` and `/` percent-encoded.
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"_.-~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The Brahma mark (the golden egg, six blades, the bindu) as a CSS url(), in one theme's gold
/// and clay: it stands before every page's "Mybrahma." wordmark.
fn mark(gold: &str, clay: &str) -> String {
    let blades: String = (0..6)
        .map(|i| {
            format!(
                "<path d=\"M50 50C50 30 58 13 78 11C78 31 68 45 50 50Z\" \
                 transform=\"translate(50 59) scale(.52) translate(-50 -50) rotate({} 50 50)\"/>",
                i * 60
            )
        })
        .collect();
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\">\
         <path d=\"M50 9C73 9 85 40 85 59C85 79 69 91 50 91C31 91 15 79 15 59C15 40 27 9 50 9Z\" fill=\"none\" \
         stroke=\"{gold}\" stroke-width=\"5\" transform=\"translate(50 59) scale(.94) translate(-50 -59)\"/>\
         <g fill=\"{gold}\">{blades}</g><circle fill=\"{clay}\" cx=\"50\" cy=\"59\" r=\"6\"/></svg>"
    );
    format!("url(\"data:image/svg+xml,{}\")", quote(&svg))
}

/// The stylebook's tokens for a page: light, dark by the system or by the saved choice
/// (localStorage brahma.theme, set on <html> as data-theme), the focus ring, reduced motion,
/// and the mark before the wordmark.
pub fn theme_css() -> String {
    let (light, dark) = (decls(&LIGHT), decls(&DARK));
    let dark_mark = mark("#d9b867", "#dc9a62");
    format!(
        ":root{{{light};color-scheme:light}}\
         @media (prefers-color-scheme:dark){{:root:not([data-theme=\"light\"]){{{dark};color-scheme:dark}}}}\
         :root[data-theme=\"dark\"]{{{dark};color-scheme:dark}}\
         :focus-visible{{outline:3px solid var(--focus);outline-offset:3px}}\
         @media (prefers-reduced-motion:reduce){{*,*::before,*::after{{animation-duration:.01ms!important;\
         animation-iteration-count:1!important;transition-duration:.01ms!important}}}}\
         .logo::before{{content:\"\";display:inline-block;width:1.15em;height:1.15em;margin-right:.3em;\
         vertical-align:-.2em;background:{} center/contain no-repeat}}\
         @media (prefers-color-scheme:dark){{:root:not([data-theme=\"light\"]) .logo::before{{background-image:{dark_mark}}}}}\
         :root[data-theme=\"dark\"] .logo::before{{background-image:{dark_mark}}}",
        mark("#8a6a1c", "#a25a28")
    )
}

/// Runs before first paint, so a saved light or dark choice never flashes the other theme.
pub const THEME_JS: &str = "try{const t=localStorage.getItem('brahma.theme');\
if(t==='light'||t==='dark')document.documentElement.dataset.theme=t}catch(e){}";

/// What `<!--APPTHEME-->` becomes: the theme script, the tokens, and the install tags (every
/// page is the installable app's too: its manifest, icon and theme colours).
pub fn theme_head() -> String {
    format!(
        "<script>{THEME_JS}</script><style>{}</style>\
         <link rel=\"manifest\" href=\"/app/manifest.webmanifest\">\
         <link rel=\"icon\" href=\"/app/icon-192.png\">\
         <link rel=\"apple-touch-icon\" href=\"/app/icon-192.png\">\
         <meta name=\"theme-color\" content=\"{}\" media=\"(prefers-color-scheme: light)\">\
         <meta name=\"theme-color\" content=\"{}\" media=\"(prefers-color-scheme: dark)\">",
        theme_css(),
        token(&LIGHT, "bg"),
        token(&DARK, "bg")
    )
}

/// The web app manifest: a browser installs the node's chat as its own window (docs/app.md).
pub fn manifest() -> String {
    let bg = token(&LIGHT, "bg");
    format!(
        "{{\"id\": \"/chat\", \"name\": \"Brahma\", \"short_name\": \"Brahma\", \"start_url\": \"/chat\", \
         \"scope\": \"/\", \"display\": \"standalone\", \"background_color\": \"{bg}\", \"theme_color\": \"{bg}\", \
         \"icons\": [{{\"src\": \"/app/icon-192.png\", \"sizes\": \"192x192\", \"type\": \"image/png\"}}, \
         {{\"src\": \"/app/icon-512.png\", \"sizes\": \"512x512\", \"type\": \"image/png\"}}, \
         {{\"src\": \"/app/icon-512.png\", \"sizes\": \"512x512\", \"type\": \"image/png\", \"purpose\": \"maskable\"}}]}}"
    )
}

// -- what only the Python node knows ------------------------------------------------------------

/// `html.escape(s, quote=True)`.
pub fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            c => out.push(c),
        }
    }
    out
}

/// A string as Python's `json.dumps` writes it (ASCII only).
fn py_json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The page's facts from the Python node (`brahma/pages.py facts()`), as JSON:
///
/// ```text
/// {"source": {...GET /source...}, "enterprise": bool, "source_line": str,
///  "effort": [{"id", "label", "note"}...], "effort_default": str,      the chat only:
///  "caps": [[ref, on]...], "scripts": [src...], "user": null | {"role": str},
///  "phone": bool}                                                      a paired phone's page
/// ```
pub struct Facts<'a>(pub &'a Value);

impl<'a> Facts<'a> {
    fn str(&self, k: &str) -> &'a str {
        self.0.get(k).and_then(Value::as_str).unwrap_or("")
    }

    fn list(&self, k: &str) -> &'a [Value] {
        self.0
            .get(k)
            .and_then(Value::as_array)
            .map_or(&[], Vec::as_slice)
    }

    /// The source offer's link (brahma/legal.py): the source at the running commit, or in the
    /// enterprise build GET /source itself.
    pub fn source_link(&self) -> String {
        let info = self.0.get("source").cloned().unwrap_or(Value::Null);
        let get = |k: &str| info.get(k).and_then(Value::as_str).unwrap_or("");
        let short: String = get("commit").chars().take(12).collect();
        let license = get("license");
        if self.0.get("enterprise").and_then(Value::as_bool) == Some(true) {
            let title = if short.is_empty() {
                format!("Build ({license})")
            } else {
                format!("Build {short} ({license})")
            };
            return format!(
                "<a class=\"source-link\" href=\"/source\" title=\"{}\">Build</a>",
                esc(&title)
            );
        }
        let title = if short.is_empty() {
            format!("Source code ({license})")
        } else {
            format!("Source code ({license}) at commit {short}")
        };
        format!(
            "<a class=\"source-link\" href=\"{}\" rel=\"noopener\" title=\"{}\">Source</a>",
            esc(get("url")),
            esc(&title)
        )
    }

    /// The account signed in over the public listener: None on 127.0.0.1 and on a phone.
    fn user_role(&self) -> Option<&'a str> {
        let u = self.0.get("user").filter(|u| !u.is_null())?;
        Some(u.get("role").and_then(Value::as_str).unwrap_or(""))
    }
}

// -- the shared parts of every owner page ---------------------------------------------------------

const APPNAV_CSS: &str = include_str!("pages/appnav.css");
const APPLIVE_JS: &str = include_str!("pages/applive.js");
const APPASK_JS: &str = include_str!("pages/appask.js");
const APPWIFI_JS: &str = include_str!("pages/appwifi.js");
const MTABS_CSS: &str = include_str!("pages/mtabs.css");
const PILL_JS: &str = include_str!("pages/pill.js");

/// The help icon: opens the guide (`/help/`) at `section`, one of its ids, in a new window. From
/// the app that is the browser, so the guide stands beside the app and can be printed.
fn help(section: &str, about: &str) -> String {
    format!(
        "<a class=\"help\" href=\"/help/#{section}\" target=\"_blank\" rel=\"noopener\" aria-label=\"Help: {about}\" \
         title=\"Help: {about}\"><svg width=\"18\" height=\"18\" viewBox=\"0 0 24 24\" fill=\"none\" \
         stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\" \
         aria-hidden=\"true\"><circle cx=\"12\" cy=\"12\" r=\"9\"/><path d=\"M9.2 9.2a2.9 2.9 0 0 1 5.6 1c0 1.9-2.8 2.4-2.8 \
         4M12 17.4v.1\"/></svg></a>"
    )
}

/// The guide's section about each page in the nav (the chat and Settings have their own icons).
fn help_section(path: &str) -> &'static str {
    match path {
        "/network" => "network",
        "/marketplace" => "connectors",
        _ => "set-more",
    }
}

/// Each `<!--HELP:section|what it is about-->` in a page as a help icon.
fn with_help(page: &str) -> String {
    let mut parts = page.split("<!--HELP:");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let (marker, rest) = part.split_once("-->").unwrap_or((part, ""));
        let (section, about) = marker.split_once('|').unwrap_or((marker, "this page"));
        out.push_str(&help(section, about));
        out.push_str(rest);
    }
    out
}

/// The nav, with `current` marked as the page you are on and the source link at its end.
pub fn nav(current: &str, source_link: &str) -> String {
    let link = |(path, name): &(&str, &str)| {
        let cur = if *path == current {
            " aria-current=\"page\""
        } else {
            ""
        };
        format!("<a href=\"{}\"{cur}>{}</a>", esc(path), esc(name))
    };
    let (main, more) = NAV.split_at(NAV_MAIN);
    let main: String = main
        .iter()
        .map(|x| format!("<li>{}</li>", link(x)))
        .collect();
    let more: String = more.iter().map(link).collect();
    format!(
        "<nav class=\"appnav-nav\" aria-label=\"Brahma pages\"><ul class=\"appnav\">{main}<li><details><summary>More</summary><div>{more}</div></details></li></ul>{source_link}{}</nav>",
        help(help_section(current), "this page")
    )
}

/// The same pages as a plain list of links (Settings > More), but the chat and Settings, which
/// they stand on. They open in the same window: a new one from the app is the browser, which has
/// no launch key.
pub fn links() -> String {
    NAV.iter()
        .filter(|(p, _)| !matches!(*p, "/chat" | "/settings"))
        .map(|(p, n)| format!("<a href=\"{}\">{}</a>", esc(p), esc(n)))
        .collect()
}

fn with_nav(page: &str, current: &str, source_link: &str) -> String {
    page.replace("/*APPNAV_CSS*/", body(APPNAV_CSS))
        .replace("<!--APPNAV-->", &nav(current, source_link))
}

fn with_theme(page: &str) -> String {
    page.replacen("<!--APPTHEME-->", &theme_head(), 1)
}

fn with_ask(page: &str) -> String {
    page.replace("/*APPASK*/", body(APPASK_JS))
}

fn with_wifi(page: &str) -> String {
    page.replace("/*APPWIFI*/", body(APPWIFI_JS))
}

fn with_live(page: &str) -> String {
    page.replace("/*APPLIVE*/", body(APPLIVE_JS))
}

fn with_tabs(page: &str) -> String {
    page.replace("/*TABS_CSS*/", body(MTABS_CSS))
        .replace("/*PILL_JS*/", body(PILL_JS))
}

// -- the chat -------------------------------------------------------------------------------------

const CHAT: &str = include_str!("pages/chat.html");

/// Settings, a view of the chat page: what everyone has (voice, camera, appearance), and the
/// owner's sections around it. A member and a paired phone get the first, after the model picker.
const CHAT_SETTINGS: &str = include_str!("pages/settings-chat.html");
const OWNER_SETTINGS: &str = include_str!("pages/settings.html");
const MODEL_SETTINGS: &str =
    "<section class=\"cap\" aria-labelledby=\"sh-model\"><h2 id=\"sh-model\">Model</h2><!--HELP:switch-model|Model-->\
<div id=\"smodel\"></div></section>\n";

/// The empty chat's ideas: the three starters and what the ball turns up. brahma/blueprints/ says
/// which experts answer them (native/engine/examples/blueprint.rs records it).
const STARTERS: &str = include_str!("pages/starters.json");

/// The theme hint under Settings > Appearance: the owner's, and a member's (who has only the chat).
pub const THEME_HINT: &str = "Saved in this browser for the chat and the node pages under More. \
Account, team and sign-in pages follow the system.";
pub const MEMBER_THEME_HINT: &str = "Saved in this browser for this chat page.";

fn owner_links() -> String {
    format!("<div class=\"links\">{}</div>", links())
}

fn effort_options(f: &Facts) -> String {
    let default = f.str("effort_default");
    f.list("effort")
        .iter()
        .map(|lv| {
            let s = |k: &str| lv.get(k).and_then(Value::as_str).unwrap_or("");
            format!(
                "<option value=\"{}\" data-note=\"{}\"{}>{}</option>",
                s("id"),
                esc(s("note")),
                if s("id") == default { " selected" } else { "" },
                esc(s("label"))
            )
        })
        .collect()
}

/// The chat page with this machine's capabilities filled in (docs/capabilities.md): their state
/// for the page's script, the scripts of enabled capabilities, and the voice controls hidden
/// while hearing is off. A member's page (signed in over the public listener, not the owner) has
/// no capabilities (the camera and microphone are the node's). A member and a paired phone get
/// neither the owner's settings nor links to the owner's pages; everyone signed in gets their
/// account page. /settings is this page too: its script opens Settings there.
pub fn render_chat(f: &Facts) -> String {
    let owner = owner_links();
    let role = f.user_role();
    let member = role.is_some_and(|r| r != "owner");
    let phone = f.0.get("phone").and_then(Value::as_bool) == Some(true);
    let settings = if member || phone {
        format!("{MODEL_SETTINGS}{}", body(CHAT_SETTINGS))
    } else {
        with_wifi(body(OWNER_SETTINGS)).replace("<!--CHAT_SETTINGS-->\n", body(CHAT_SETTINGS))
    };
    let mut page = with_theme(
        &with_help(&with_ask(CHAT).replace("<!--SETTINGS-->\n", &settings))
            .replace("<!--BRAHMA_EFFORT-->", &effort_options(f))
            .replace("/*BRAHMA_STARTERS*/{}", STARTERS.trim_end())
            .replace("/*KITTEN_CSS*/\n", body(include_str!("pages/kitten.css")))
            .replace("/*KITTEN_JS*/\n", body(include_str!("pages/kitten.js")))
            .replace("<!--OWNER_LINKS-->", &owner),
    );
    let mut caps: Vec<(&str, bool)> = f
        .list("caps")
        .iter()
        .filter_map(|p| Some((p.get(0)?.as_str()?, p.get(1)?.as_bool()?)))
        .collect();
    let scripts: String = if member {
        String::new()
    } else {
        f.list("scripts")
            .iter()
            .filter_map(Value::as_str)
            .map(|src| {
                format!(
                    "<script src=\"{}\" defer onerror=\"this.remove()\"></script>",
                    esc(src)
                )
            })
            .collect()
    };
    if member {
        caps.iter_mut().for_each(|c| c.1 = false);
    }
    let hearing = caps
        .iter()
        .rev()
        .find(|(k, _)| *k == "perception.hearing")
        .map_or(true, |(_, on)| *on);
    if member || phone {
        page = page.replace(THEME_HINT, MEMBER_THEME_HINT);
    }
    if phone {
        page = page.replace(&owner, "");
    }
    if role.is_some() {
        let mine = format!(
            "<a href=\"/account\">Your account</a>{}",
            if member {
                ""
            } else {
                "<a href=\"/team\">Team</a>"
            }
        );
        let to = if member {
            format!("<div class=\"links\">{mine}</div>")
        } else {
            owner.replace("</div>", &format!("{mine}</div>"))
        };
        page = page.replace(&owner, &to);
    }
    let body_class = [(phone, "phone"), (!hearing, "nohear")]
        .iter()
        .filter_map(|(on, class)| on.then_some(*class))
        .collect::<Vec<_>>()
        .join(" ");
    let src = f.source_link();
    let mut lit = String::from("{");
    for (i, (k, on)) in caps.iter().enumerate() {
        if i > 0 {
            lit.push_str(", ");
        }
        py_json_str(k, &mut lit);
        lit.push_str(if *on { ": true" } else { ": false" });
    }
    lit.push('}');
    let lit = lit
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026");
    page.replace("<!--SOURCE_LINE-->", &esc(f.str("source_line")))
        .replace("<!--SOURCE_LINK-->", &src)
        .replace(
            "<!--SOURCE_LINK_PANE-->",
            &src.replacen("class=\"source-link\"", "class=\"source-link pane-src\"", 1),
        )
        .replace("/*BRAHMA_CAPS*/{}", &lit)
        .replace("<!--BRAHMA_SCRIPTS-->", &scripts)
        .replace(
            "class=\"/*BRAHMA_BODY*/\"",
            &format!("class=\"{body_class}\""),
        )
}

// -- every page -----------------------------------------------------------------------------------

/// A page as HTML.
pub fn render(page: Page, f: &Facts) -> String {
    let src = f.source_link();
    match page {
        Page::Chat | Page::Settings => render_chat(f),
        Page::Dashboard => with_live(&with_theme(&with_nav(
            include_str!("pages/dashboard.html"),
            "/",
            &src,
        ))),
        Page::Viz => with_live(&with_theme(&with_nav(
            include_str!("pages/viz.html"),
            "/viz",
            &src,
        ))),
        Page::Graph => with_live(&with_theme(&with_nav(
            include_str!("pages/graph.html"),
            "/graph",
            &src,
        ))),
        Page::Explore => with_live(&with_theme(&with_nav(
            include_str!("pages/explore.html"),
            "/explore",
            &src,
        ))),
        Page::Network => with_ask(&with_live(&with_nav(
            include_str!("pages/network.html"),
            "/network",
            &src,
        ))),
        Page::Operator => with_theme(&with_nav(
            include_str!("pages/operator.html"),
            "/operator",
            &src,
        )),
        Page::Connectors => with_ask(&with_theme(&with_nav(
            &with_tabs(include_str!("pages/connectors.html")),
            "/marketplace",
            &src,
        ))),
        Page::Marketplace => with_theme(&with_nav(
            &with_tabs(include_str!("pages/marketplace.html")),
            "/marketplace",
            &src,
        )),
        Page::Activate => with_help(&with_wifi(&with_theme(include_str!("pages/activate.html")))),
    }
}

/// An answer for one GET.
pub struct Reply {
    pub status: u16,
    pub ctype: &'static str,
    pub body: Bytes,
    /// Cache-Control: no-store (the activation screen, and a page that redirects)
    pub no_store: bool,
    /// a 303 to here (the activation gate)
    pub location: Option<String>,
}

impl Reply {
    fn ok(ctype: &'static str, body: Bytes) -> Reply {
        Reply {
            status: 200,
            ctype,
            body,
            no_store: false,
            location: None,
        }
    }
}

/// GET `path`, or None when it is not served here. `facts` is what `GET /api/pagefacts`
/// answers: {"redirect": where, or "facts": {...}}; only a page reads it.
pub fn get(path: &str, answer: &Value) -> Option<Reply> {
    match route(path)? {
        Route::Public | Route::File => {
            let (ctype, body) = file(path)?;
            Some(Reply::ok(ctype, body))
        }
        Route::Missing => Some(Reply {
            status: 404,
            ..Reply::ok(
                "application/json",
                Bytes::from_static(b"{\"error\": \"not found\"}"),
            )
        }),
        Route::Page(page) => {
            if let Some(to) = answer.get("redirect").and_then(Value::as_str) {
                return Some(Reply {
                    status: 303,
                    no_store: true,
                    location: Some(to.to_string()),
                    ..Reply::ok("text/html; charset=utf-8", Bytes::new())
                });
            }
            let facts = answer.get("facts").unwrap_or(&Value::Null);
            let html = render(page, &Facts(facts));
            Some(Reply {
                no_store: page == Page::Activate,
                ..Reply::ok("text/html; charset=utf-8", Bytes::from(html))
            })
        }
    }
}

#[cfg(test)]
#[path = "pages_tests.rs"]
mod tests;
