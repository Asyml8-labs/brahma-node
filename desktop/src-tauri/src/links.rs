// SPDX-License-Identifier: AGPL-3.0-only
//! mybrahma:// links: the approval email's `mybrahma://activate?key=...` and another device's
//! `mybrahma://pair?token=...` (brahma/activation_key.py, brahma/mybrahma/api.py).
//!
//! A link only fills in the setup screen. Any web page can open a mybrahma:// link, so the app
//! never activates or pairs from a link alone: the person presses Activate or Pair.

use url::Url;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Link {
    Activate { key: String },
    /// The whole link, as `brahma pair` takes it.
    Pair { link: String },
}

impl Link {
    /// The node's activation page with this link filled in (native/dataplane/src/pages/activate.html).
    pub fn page(&self) -> String {
        let (k, v) = match self {
            Link::Activate { key } => ("key", key),
            Link::Pair { link } => ("token", link),
        };
        format!("activate?{}", url::form_urlencoded::Serializer::new(String::new()).append_pair(k, v).finish())
    }
}

const MAX_LEN: usize = 512;

/// A value the app will pass to the CLI as one argument. Nothing that argparse could read as an
/// option (a leading '-'), no whitespace or control characters, and not too long.
pub fn clean_arg(s: &str) -> Option<String> {
    let s = s.trim();
    if s.is_empty() || s.len() > MAX_LEN || s.starts_with('-') {
        return None;
    }
    if s.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return None;
    }
    Some(s.to_string())
}

/// A device name for `--name`: printable, at most 64 characters (the node cuts it there too).
pub fn clean_name(s: &str) -> Option<String> {
    let s: String = s.trim().chars().filter(|c| !c.is_control()).take(64).collect();
    let s = s.trim().to_string();
    if s.is_empty() || s.starts_with('-') {
        None
    } else {
        Some(s)
    }
}

pub fn parse(raw: &str) -> Option<Link> {
    if raw.len() > MAX_LEN * 2 {
        return None;
    }
    let u = Url::parse(raw.trim()).ok()?;
    if u.scheme() != "mybrahma" {
        return None;
    }
    // mybrahma://activate?key=... parses with "activate" as the host; accept mybrahma:activate too.
    let what = u.host_str().filter(|h| !h.is_empty()).unwrap_or_else(|| u.path().trim_matches('/'));
    let q = |name: &str| u.query_pairs().find(|(k, _)| k == name).map(|(_, v)| v.into_owned());
    match what {
        "activate" => clean_arg(&q("key")?).map(|key| Link::Activate { key }),
        "pair" => {
            clean_arg(&q("token")?)?;
            clean_arg(raw.trim()).map(|link| Link::Pair { link })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activate_link_gives_the_key() {
        assert_eq!(parse("mybrahma://activate?key=MB1-ABCD-EFGH"),
                   Some(Link::Activate { key: "MB1-ABCD-EFGH".into() }));
        // activation_key.deep_link quotes like encodeURIComponent, keeping '*'
        assert_eq!(parse("mybrahma://activate?key=MB1%2DAB*CD"), Some(Link::Activate { key: "MB1-AB*CD".into() }));
        assert_eq!(parse("mybrahma:activate?key=MB1-X"), Some(Link::Activate { key: "MB1-X".into() }));
    }

    #[test]
    fn pair_link_is_kept_whole() {
        let l = "mybrahma://pair?token=abc.def-ghi";
        assert_eq!(parse(l), Some(Link::Pair { link: l.into() }));
    }

    #[test]
    fn a_link_fills_in_the_nodes_activation_page() {
        assert_eq!(parse("mybrahma://activate?key=MB1-AB").unwrap().page(), "activate?key=MB1-AB");
        assert_eq!(parse("mybrahma://pair?token=a.b").unwrap().page(), "activate?token=mybrahma%3A%2F%2Fpair%3Ftoken%3Da.b");
    }

    #[test]
    fn refuses_other_schemes_actions_and_option_like_values() {
        assert_eq!(parse("https://mybrahma.com/activate?key=MB1-X"), None);
        assert_eq!(parse("mybrahma://open?key=MB1-X"), None);
        assert_eq!(parse("mybrahma://activate"), None);
        assert_eq!(parse("mybrahma://activate?key="), None);
        assert_eq!(parse("mybrahma://activate?key=--url%3Dhttps://evil"), None);
        assert_eq!(parse("mybrahma://activate?key=MB1%20X"), None);
        assert_eq!(parse("mybrahma://pair?token=-x"), None);
        assert_eq!(parse(&format!("mybrahma://activate?key={}", "A".repeat(600))), None);
    }

    #[test]
    fn names_are_trimmed_and_bounded() {
        assert_eq!(clean_name("  Studio Mac \n"), Some("Studio Mac".into()));
        assert_eq!(clean_name("-x"), None);
        assert_eq!(clean_name("   "), None);
        assert_eq!(clean_name(&"n".repeat(100)).unwrap().len(), 64);
    }
}
