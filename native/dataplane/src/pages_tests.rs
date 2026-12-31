// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use serde_json::json;
use sha2::{Digest, Sha256};

const FIXTURES: &str = include_str!("pages/testdata/pages.json");

fn fixtures() -> Value {
    serde_json::from_str(FIXTURES).unwrap()
}

/// The facts of one edition, and of one chat case ("" for the other pages).
fn facts(fx: &Value, edition: &str, chat: &str) -> Value {
    let mut f = fx["editions"][edition].clone();
    f["effort"] = fx["effort"].clone();
    f["effort_default"] = fx["effort_default"].clone();
    if let Some(c) = fx["chats"].get(chat) {
        for k in ["caps", "scripts", "user"] {
            f[k] = c[k].clone();
        }
    }
    f
}

fn check(fx: &Value, name: &str, got: &[u8]) {
    let want = &fx["expect"][name];
    assert!(!want.is_null(), "no fixture for {name}");
    assert_eq!(
        got.len() as u64,
        want["len"].as_u64().unwrap(),
        "{name}: length"
    );
    assert_eq!(
        hex::encode(Sha256::digest(got)),
        want["sha256"].as_str().unwrap(),
        "{name}: bytes"
    );
}

#[test]
fn every_page_is_byte_for_byte_what_python_served() {
    let fx = fixtures();
    let pages = [
        ("root", Page::Dashboard),
        ("viz", Page::Viz),
        ("graph", Page::Graph),
        ("explore", Page::Explore),
        ("operator", Page::Operator),
        ("connectors", Page::Connectors),
        ("marketplace", Page::Marketplace),
        ("network", Page::Network),
        ("activate", Page::Activate),
    ];
    for edition in ["community", "enterprise"] {
        let f = facts(&fx, edition, "");
        for (name, page) in pages {
            check(
                &fx,
                &format!("{edition}_{name}"),
                render(page, &Facts(&f)).as_bytes(),
            );
        }
        for chat in [
            "chat",
            "chat-hearing-off",
            "chat-owner",
            "chat-member",
            "chat-odd",
        ] {
            let f = facts(&fx, edition, chat);
            check(
                &fx,
                &format!("{edition}_{chat}"),
                render(Page::Chat, &Facts(&f)).as_bytes(),
            );
        }
    }
    check(&fx, "manifest", manifest().as_bytes());
}

#[test]
fn paths_match_as_the_dashboard_always_did() {
    let p = |path| route(path);
    assert_eq!(p("/"), Some(Route::Page(Page::Dashboard)));
    assert_eq!(p("/chat"), Some(Route::Page(Page::Chat)));
    assert_eq!(p("/chat/anything"), Some(Route::Page(Page::Chat)));
    assert_eq!(p("/connectors"), Some(Route::Page(Page::Connectors)));
    assert_eq!(p("/settings"), Some(Route::Page(Page::Settings)));
    assert_eq!(p("/settings/x"), None);
    assert_eq!(p("/activate"), Some(Route::Page(Page::Activate)));
    assert_eq!(p("/netmap/globe.js"), Some(Route::File));
    assert_eq!(p("/netmap/nope"), Some(Route::Missing));
    assert_eq!(p("/network"), Some(Route::Page(Page::Network)));
    assert_eq!(p("/app/icon-192.png"), Some(Route::Public));
    assert_eq!(p("/help/"), Some(Route::Public));
    assert_eq!(p("/help/img/reply.webp"), Some(Route::Public));
    assert_eq!(p("/help/../chats"), None);
    for other in [
        "/api/state",
        "/api/chats",
        "/source",
        "/team",
        "/senses/eyes.js",
        "/foo",
    ] {
        assert_eq!(p(other), None, "{other}");
    }
}

#[test]
fn every_owner_page_has_the_same_nav_with_its_own_page_marked() {
    // was tests/test_appnav.py
    let fx = fixtures();
    let f = facts(&fx, "community", "chat");
    let link = Facts(&f).source_link();
    for (page, current) in [
        (Page::Dashboard, "/"),
        (Page::Viz, "/viz"),
        (Page::Graph, "/graph"),
        (Page::Explore, "/explore"),
        (Page::Network, "/network"),
        (Page::Operator, "/operator"),
        (Page::Marketplace, "/marketplace"),
        (Page::Connectors, "/marketplace"),
    ] {
        let html = render(page, &Facts(&f));
        assert_eq!(html.matches("class=\"appnav-nav\"").count(), 1, "{page:?}");
        assert!(html.contains(&nav(current, &link)), "{page:?}");
        assert_eq!(html.matches("aria-current=\"page\"").count(), {
            // the marketplace's tab bar marks its own tab too
            if matches!(page, Page::Marketplace | Page::Connectors) {
                2
            } else {
                1
            }
        });
        for marker in [
            "<!--APPNAV-->",
            "/*APPNAV_CSS*/",
            "<!--APPTHEME-->",
            "/*APPLIVE*/",
            "/*TABS_CSS*/",
            "/*PILL_JS*/",
        ] {
            assert!(!html.contains(marker), "{page:?} {marker}");
        }
        assert!(!html.contains("SPDX-License-Identifier"), "{page:?}");
    }
    // every page in the nav, in order, once
    let n = nav("/viz", "");
    let mut at = 0;
    for (path, name) in NAV {
        let a = format!("<a href=\"{path}\"");
        let i = n[at..].find(&a).unwrap_or_else(|| panic!("{path}")) + at;
        assert!(n[i..].starts_with(&a) && n[i..].contains(name));
        at = i + 1;
    }
    assert!(n.contains("<a href=\"/viz\" aria-current=\"page\">Live view</a>"));
    // Settings, in the chat page, lists them under More, but the chat and itself
    let chat = render(Page::Chat, &Facts(&f));
    assert!(chat.contains(&owner_links()));
    assert!(!links().contains("href=\"/chat\"") && !links().contains("href=\"/settings\""));
}

#[test]
fn settings_is_a_view_of_the_chat_page() {
    let fx = fixtures();
    let mut f = facts(&fx, "community", "chat");
    let page = render(Page::Settings, &Facts(&f));
    assert_eq!(page, render(Page::Chat, &Facts(&f)));
    assert!(page.contains("id=\"pane\"") && !page.contains("<dialog class"));
    // the chat's own sections and the owner's, each once; no marker or header left
    let own = ["svoicesec", "scam", "sh-look", "smodel"];
    let owners = [
        "dm", "ph", "mb", "lan", "apps", "agents", "import", "know", "devs", "caps",
    ];
    for id in own.iter().chain(&owners) {
        assert_eq!(page.matches(&format!("id=\"{id}\"")).count(), 1, "{id}");
    }
    for marker in [
        "<!--SETTINGS-->",
        "<!--CHAT_SETTINGS-->",
        "/*APPWIFI*/",
        "/*APPASK*/",
        "SPDX-License",
    ] {
        assert!(!page.contains(marker), "{marker}");
    }
    // a paired phone and a member have only the chat's own, and no links to the owner's pages
    f["phone"] = json!(true);
    let phone = render(Page::Chat, &Facts(&f));
    let member = render(Page::Chat, &Facts(&facts(&fx, "community", "chat-member")));
    assert!(phone.contains("<body class=\"phone\">") && member.contains("<body class=\"nohear\">"));
    for page in [phone, member] {
        for id in own {
            assert_eq!(page.matches(&format!("id=\"{id}\"")).count(), 1, "{id}");
        }
        for id in owners {
            assert!(!page.contains(&format!("id=\"{id}\"")), "{id}");
        }
        assert!(!page.contains("href=\"/viz\"") && page.contains(MEMBER_THEME_HINT));
    }
}

#[test]
fn the_chat_follows_capabilities_and_who_is_signed_in() {
    let fx = fixtures();
    let owner = render(Page::Chat, &Facts(&facts(&fx, "community", "chat")));
    assert!(owner.contains("<body class=\"\">"));
    assert!(
        owner.contains("<script src=\"senses/eyes.js\" defer onerror=\"this.remove()\"></script>")
    );
    assert!(owner.contains(
        "const CAPS={\"perception\": true, \"perception.vision\": true, \"perception.hearing\": true};"
    ));
    assert!(owner.contains(THEME_HINT) && !owner.contains("/account"));
    let off = render(
        Page::Chat,
        &Facts(&facts(&fx, "community", "chat-hearing-off")),
    );
    assert!(off.contains("<body class=\"nohear\">") && !off.contains("senses/eyes.js\" defer"));
    let member = render(Page::Chat, &Facts(&facts(&fx, "community", "chat-member")));
    assert!(member.contains("<body class=\"nohear\">"));
    assert!(!member.contains("senses/eyes.js\" defer"));
    assert!(member.contains(MEMBER_THEME_HINT) && !member.contains(THEME_HINT));
    assert!(member.contains("<div class=\"links\"><a href=\"/account\">Your account</a></div>"));
    assert!(!member.contains("href=\"/viz\""));
    let signed_owner = render(Page::Chat, &Facts(&facts(&fx, "community", "chat-owner")));
    assert!(signed_owner.contains("<a href=\"/team\">Team</a></div>"));
    // no capability name can close the script element
    let odd = render(Page::Chat, &Facts(&facts(&fx, "community", "chat-odd")));
    assert!(odd.contains("{\"a\\u003c/script\\u003e\": true, \"b\\u2028\": false}"));
    assert!(odd.contains("<script src=\"x&quot;y.js\""));
    // the effort menu: every level, the default selected
    for lv in fx["effort"].as_array().unwrap() {
        assert!(owner.contains(&format!("<option value=\"{}\"", lv["id"].as_str().unwrap())));
    }
    assert!(owner.contains(&format!(
        "<option value=\"{}\" data-note",
        fx["effort_default"].as_str().unwrap()
    )));
    assert_eq!(owner.matches(" selected>").count(), 1);
}

#[test]
fn the_source_offer_links_the_running_commit() {
    let fx = fixtures();
    let c = facts(&fx, "community", "");
    assert_eq!(
        Facts(&c).source_link(),
        "<a class=\"source-link\" href=\"https://github.com/Asyml8-labs/brahma-node/tree/0123456789abcdef0123456789abcdef01234567\" \
         rel=\"noopener\" title=\"Source code (Test-License-1.0) at commit 0123456789ab\">Source</a>"
    );
    let unknown = json!({"source": {"url": "https://x.example/r", "commit": null, "license": "L"}});
    assert!(Facts(&unknown)
        .source_link()
        .contains("title=\"Source code (L)\""));
    let e = facts(&fx, "enterprise", "");
    assert_eq!(
        Facts(&e).source_link(),
        "<a class=\"source-link\" href=\"/source\" title=\"Build fedcba987654 (LicenseRef-Brahma-Commercial)\">Build</a>"
    );
    let chat = render(Page::Chat, &Facts(&facts(&fx, "enterprise", "chat")));
    assert!(chat.contains("Brahma Enterprise, under the Brahma commercial license:"));
    assert!(chat.contains("class=\"source-link pane-src\" href=\"/source\""));
}

#[test]
fn the_app_files_and_the_globe() {
    // was tests/test_appinstall.py
    let m: Value = serde_json::from_str(&manifest()).unwrap();
    assert_eq!(m["start_url"], "/chat");
    assert_eq!(m["display"], "standalone");
    for icon in m["icons"].as_array().unwrap() {
        let (ctype, body) = file(icon["src"].as_str().unwrap()).unwrap();
        assert_eq!(ctype, "image/png");
        assert!(body.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
    let (ctype, _) = file("/app/manifest.webmanifest").unwrap();
    assert_eq!(ctype, "application/manifest+json");
    let head = theme_head();
    assert!(head.contains("<link rel=\"manifest\" href=\"/app/manifest.webmanifest\">"));
    assert!(head.contains("<link rel=\"apple-touch-icon\" href=\"/app/icon-192.png\">"));
    let (_, geo) = file("/netmap/geo.json").unwrap();
    let geo: Value = serde_json::from_slice(&geo).unwrap();
    assert!(geo.get("tz").is_some());
    let (ctype, _) = file("/netmap/globe.js").unwrap();
    assert!(ctype.starts_with("text/javascript"));
    assert!(file("/netmap/other").is_none());
}

#[test]
fn a_page_answer_redirects_renders_or_misses() {
    let fx = fixtures();
    let r = get("/chat", &json!({"redirect": "/activate"})).unwrap();
    assert_eq!(
        (r.status, r.location.as_deref(), r.no_store),
        (303, Some("/activate"), true)
    );
    let f = facts(&fx, "community", "chat");
    let r = get("/activate", &json!({"facts": f})).unwrap();
    assert_eq!((r.status, r.no_store), (200, true));
    let r = get("/viz", &json!({"facts": f})).unwrap();
    assert_eq!(
        (r.status, r.ctype, r.no_store),
        (200, "text/html; charset=utf-8", false)
    );
    let r = get("/netmap/x", &Value::Null).unwrap();
    assert_eq!(r.status, 404);
    assert!(get("/api/state", &Value::Null).is_none());
}

#[test]
fn quote_is_urllib_quote() {
    assert_eq!(quote("a b/<c>~_.-\"#é"), "a%20b/%3Cc%3E~_.-%22%23%C3%A9");
}

#[test]
fn theme_tokens_hold_their_contrast_in_both_themes() {
    // was tests/test_appnav.py
    fn lum(h: &str) -> f64 {
        let c: Vec<f64> = (0..3)
            .map(|i| u8::from_str_radix(&h[1 + 2 * i..3 + 2 * i], 16).unwrap() as f64 / 255.0)
            .map(|x| {
                if x <= 0.03928 {
                    x / 12.92
                } else {
                    ((x + 0.055) / 1.055).powf(2.4)
                }
            })
            .collect();
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }
    fn ratio(a: &str, b: &str) -> f64 {
        let (x, y) = (lum(a), lum(b));
        (x.max(y) + 0.05) / (x.min(y) + 0.05)
    }
    for (name, t) in [("light", &LIGHT), ("dark", &DARK)] {
        let k = |n| token(t, n);
        for ground in ["bg", "panel", "soft"] {
            assert!(ratio(k("fg"), k(ground)) >= 4.5, "{name} fg {ground}");
            assert!(ratio(k("mut"), k(ground)) >= 4.5, "{name} mut {ground}");
        }
        assert!(
            ratio(k("accent-ink"), k("accent")) >= 4.5,
            "{name} accent-ink"
        );
        assert!(
            ratio(k("accent-text"), k("bg")) >= 4.5,
            "{name} accent-text"
        );
        for ground in ["bg", "panel"] {
            assert!(ratio(k("focus"), k(ground)) >= 3.0, "{name} focus {ground}");
        }
        for s in ["ok", "warn", "bad"] {
            assert!(ratio(k(s), k("panel")) >= 4.5, "{name} {s}");
        }
        // chips and map cells print --bg on these
        for s in ["head", "neu", "b0", "b1", "b2"] {
            assert!(ratio(k("bg"), k(s)) >= 3.0, "{name} {s}");
        }
    }
    let names = |t: &[(&'static str, &'static str)]| t.iter().map(|(k, _)| *k).collect::<Vec<_>>();
    assert_eq!(names(&LIGHT), names(&DARK));
}

#[test]
fn every_page_shows_the_brahma_mark_in_both_themes() {
    // was tests/test_startup_sound.py
    let css = theme_css();
    // light, dark by system, dark by choice
    assert_eq!(css.matches(".logo::before").count(), 3);
    assert!(!css.contains("GOLD") && !css.contains("CLAY"));
    // the favicon's gold, light and dark
    assert!(css.contains("%238a6a1c") && css.contains("%23d9b867"));
}

/// The guide sections that a page's help icons open.
fn help_links(html: &str) -> Vec<&str> {
    html.split("href=\"/help/#")
        .skip(1)
        .map(|x| x.split('"').next().unwrap())
        .collect()
}

fn guide() -> String {
    String::from_utf8(file("/help/").unwrap().1.to_vec()).unwrap()
}

#[test]
fn every_page_has_a_help_icon_that_opens_its_section_of_the_guide() {
    let fx = fixtures();
    let guide = guide();
    let mut owner = vec![
        "chat",
        "settings",
        "set-models",
        "phone",
        "set-account",
        "set-wifi",
        "set-apps",
        "set-agents",
        "set-import",
        "set-learn",
        "set-voice",
        "set-camera",
        "set-look",
        "set-borrow",
        "set-senses",
    ];
    owner.sort_unstable();
    for (page, want) in [
        (Page::Dashboard, vec!["set-more"]),
        (Page::Viz, vec!["set-more"]),
        (Page::Graph, vec!["set-more"]),
        (Page::Explore, vec!["set-more"]),
        (Page::Operator, vec!["set-more"]),
        (Page::Network, vec!["network"]),
        (Page::Marketplace, vec!["connectors"]),
        (Page::Connectors, vec!["connectors"]),
        (Page::Activate, vec!["activate"]),
        (Page::Settings, owner.clone()),
        (Page::Chat, owner),
    ] {
        let html = render(page, &Facts(&facts(&fx, "community", "chat")));
        let mut got = help_links(&html);
        got.sort_unstable();
        assert_eq!(got, want, "{page:?}");
        assert!(!html.contains("<!--HELP:"), "{page:?}: a marker is left");
        for id in got {
            assert!(guide.contains(&format!(" id=\"{id}\"")), "{page:?}: {id}");
        }
    }
    // a member and a paired phone get help with what they have
    let mut f = facts(&fx, "community", "chat");
    f["phone"] = json!(true);
    let html = render(Page::Chat, &Facts(&f));
    let want = [
        "chat",
        "settings",
        "switch-model",
        "set-voice",
        "set-camera",
        "set-look",
    ];
    assert_eq!(help_links(&html), want);
}

#[test]
fn the_guide_is_whole_and_asks_nothing_of_the_internet() {
    let guide = guide();
    assert!(!guide.contains("<!--"), "a marker is left");
    let attr = |name: &str| {
        let open = format!(" {name}=\"");
        guide
            .split(&open)
            .skip(1)
            .map(|x| x.split('"').next().unwrap().to_string())
            .collect::<Vec<_>>()
    };
    // what the page loads comes from the node, and every picture packed is used
    let src = attr("src");
    for s in src.iter().filter(|s| !s.starts_with("data:")) {
        assert!(s.starts_with("/help/") && file(s).is_some(), "{s}");
    }
    for (name, _) in HELP_PICTURES {
        assert!(src.contains(&format!("/help/img/{name}")), "{name}");
    }
    for h in attr("href") {
        let ok = match h.strip_prefix('#') {
            Some(id) => guide.contains(&format!(" id=\"{id}\"")),
            None => h.starts_with("https://") || file(&h).is_some(),
        };
        assert!(ok, "{h}");
    }
    for path in ["/help/guide.css", "/help/app.css"] {
        let css = String::from_utf8(file(path).unwrap().1.to_vec()).unwrap();
        assert!(!css.contains("url(") && !css.contains("@import"), "{path}");
        assert!(!css.contains("SPDX"), "{path}");
    }
}
