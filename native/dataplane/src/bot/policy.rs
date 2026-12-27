// SPDX-License-Identifier: AGPL-3.0-only
//! Which browser calls run: reading always, acting with the user's yes for each site.

use regex::Regex;
use reqwest::Url;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::sync::LazyLock;

type Args = Map<String, Value>;

const READ: [&str; 10] = [
    "browser_navigate",
    "browser_navigate_back",
    "browser_snapshot",
    "browser_take_screenshot",
    "browser_wait_for",
    "browser_console_messages",
    "browser_network_requests",
    "browser_hover",
    "browser_resize",
    "browser_find",
];
/// Asked every time, whatever was allowed: an upload reads the user's files, closing can lose
/// unsaved work.
const ALWAYS_ASK: [&str; 2] = ["browser_file_upload", "browser_close"];
/// Acting tools this version knows: they ask per site. Any other tool asks every time, even with
/// `--auto`.
const ACT: [&str; 9] = [
    "browser_click",
    "browser_type",
    "browser_fill_form",
    "browser_select_option",
    "browser_press_key",
    "browser_handle_dialog",
    "browser_drag",
    "browser_drop",
    "browser_emulate_media",
];
/// Never offered to the model, and never run.
pub const NEVER: [&str; 6] = [
    "browser_evaluate",
    "browser_run_code_unsafe",
    "browser_cookie_set",
    "browser_localstorage_set",
    "browser_sessionstorage_set",
    "browser_install",
];
/// Results whose text is the page's own (console lines, requests, found text): they can print a
/// fake page header.
const PAGE_TEXT: [&str; 4] = [
    "browser_console_messages",
    "browser_network_requests",
    "browser_network_request",
    "browser_find",
];

fn text<'a>(args: &'a Args, key: &str) -> &'a str {
    args.get(key).and_then(Value::as_str).unwrap_or("")
}

/// The host a browser opens for `url`, read by the rules browsers use (the WHATWG URL standard):
/// "https://evil.com\@shop.example" is evil.com. "" when there is none.
pub fn site_of(url: &str) -> String {
    let url = Url::parse(url).ok();
    url.and_then(|u| Some(u.host_str()?.to_string()))
        .unwrap_or_default()
}

pub fn is_web(url: &str) -> bool {
    Url::parse(url).is_ok_and(|u| matches!(u.scheme(), "http" | "https"))
}

/// An `--allow-site` value as a site: "Shop.example" and "https://shop.example/x" are
/// shop.example.
fn host(site: &str) -> String {
    if site.contains("://") {
        site_of(site)
    } else {
        site_of(&format!("http://{}", site.trim()))
    }
}

/// The URL a call opens in the browser (navigating, or a new tab at a URL).
pub fn opens<'a>(name: &str, args: &'a Args) -> Option<&'a str> {
    let opens =
        name == "browser_navigate" || (name == "browser_tabs" && text(args, "action") == "new");
    opens.then(|| text(args, "url")).filter(|u| !u.is_empty())
}

fn reads(name: &str, args: &Args) -> bool {
    READ.contains(&name)
        || (name == "browser_tabs" && matches!(text(args, "action"), "list" | "select" | "new"))
}

fn always_asks(name: &str, args: &Args) -> bool {
    if name == "browser_tabs" {
        return text(args, "action") == "close";
    }
    ALWAYS_ASK.contains(&name) || !(READ.contains(&name) || ACT.contains(&name))
}

/// The call may put the browser on another page without naming it (back, another tab).
pub fn moves(name: &str, args: &Args) -> bool {
    matches!(name, "browser_navigate_back" | "browser_close")
        || (name == "browser_tabs" && matches!(text(args, "action"), "select" | "close" | "new"))
}

/// The site a result says the browser is on. Two different page headers mean that one is page
/// text: then no site is trusted, so the next action asks.
pub fn page_site(name: &str, out: &str, fallback: &str) -> String {
    /// the header Playwright MCP puts on a result
    static HEADER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?m)^### Page\r?\n- Page URL: (\S+)").expect("a regex"));
    if PAGE_TEXT.contains(&name) {
        return fallback.into();
    }
    let urls: BTreeSet<&str> = HEADER
        .captures_iter(out)
        .filter_map(|c| Some(c.get(1)?.as_str()))
        .collect();
    match (urls.first(), urls.len()) {
        (None, _) => fallback.into(),
        (Some(u), 1) => site_of(u),
        _ => String::new(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    Yes,
    /// and for this site from now on
    Always,
    No,
}

/// The user, asked about a tool, its arguments and the site it acts on.
pub type AskUser = Box<dyn FnMut(&str, &Args, &str) -> Answer + Send>;

pub struct Policy {
    ask: AskUser,
    /// every site is allowed (`--auto`)
    auto: bool,
    pub sites: BTreeSet<String>,
}

const SAID_NO: &str = "the user said no to this step; try another way or stop";

impl Policy {
    pub fn new(ask: AskUser, auto: bool, allow: &[String]) -> Policy {
        let sites = allow.iter().map(|s| host(s)).filter(|s| !s.is_empty());
        Policy {
            ask,
            auto,
            sites: sites.collect(),
        }
    }

    /// Whether the call runs, or why not (told to the model). `site` is where it acts (for
    /// opening a page, the site it opens); `here` is the site the browser is on.
    pub fn decide(
        &mut self,
        name: &str,
        args: &Args,
        site: &str,
        here: &str,
    ) -> Result<(), String> {
        if NEVER.contains(&name) {
            return Err(format!("{name} is not allowed"));
        }
        if let Some(Value::String(f)) = args.get("filename") {
            let path = f.contains(['/', '\\']) || (cfg!(windows) && f.contains(':'));
            if path || matches!(f.as_str(), "" | "." | "..") {
                return Err(
                    "filename must be a plain file name: files go in the bot's own folder".into(),
                );
            }
        }
        let known = !site.is_empty();
        let every_time = always_asks(name, args); // not covered by "always" or --auto
        let free = if every_time {
            false
        } else if opens(name, args).is_some() {
            // a new site is a new place to act as the user
            self.auto || (known && (site == here || self.sites.contains(site)))
        } else {
            reads(name, args) || self.auto || (known && self.sites.contains(site))
        };
        if free {
            return Ok(());
        }
        match (self.ask)(name, args, if known { site } else { "this page" }) {
            Answer::No => return Err(SAID_NO.into()),
            Answer::Always if known && !every_time => {
                self.sites.insert(site.into());
            }
            _ => {}
        }
        Ok(())
    }
}
