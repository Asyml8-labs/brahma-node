// SPDX-License-Identifier: AGPL-3.0-only
//! What an agent may never touch, and what the owner is asked about every time.

use crate::desktop::{App, Node};

/// What the owner is asked. `UseApp` is asked once for each app; the others every time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    LookUp,
    UseApp,
    Send,
    Delete,
    Spend,
    Other,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::LookUp => "look_up",
            Kind::UseApp => "use_app",
            Kind::Send => "send",
            Kind::Delete => "delete",
            Kind::Spend => "spend",
            Kind::Other => "other",
        }
    }
}

pub const TERMINALS: &str = "a terminal runs commands outside the sandbox; use run_command";
const SECRETS: &str = "it holds passwords and keys";
const SYSTEM: &str = "it changes this computer's security and settings";
const OURS: &str = "it is Brahma itself, where the owner gives permission";

/// Names of apps and of their programs, in lower case, with the reason they are refused.
const REFUSED: &[(&str, &[&str])] = &[
    (
        TERMINALS,
        &[
            "terminal",
            "iterm",
            "iterm2",
            "warp",
            "alacritty",
            "kitty",
            "wezterm",
            "wezterm-gui",
            "ghostty",
            "hyper",
            "tabby",
            "konsole",
            "gnome-terminal",
            "gnome-terminal-server",
            "kgx",
            "ptyxis",
            "tilix",
            "terminator",
            "xterm",
            "uxterm",
            "urxvt",
            "rxvt",
            "foot",
            "st",
            "xfce4-terminal",
            "mate-terminal",
            "lxterminal",
            "qterminal",
            "deepin-terminal",
            "guake",
            "yakuake",
            "windowsterminal",
            "windows terminal",
            "wt",
            "cmd",
            "command prompt",
            "powershell",
            "powershell_ise",
            "windows powershell",
            "windows powershell ise",
            "pwsh",
            "conhost",
            "openconsole",
            "wsl",
            "ubuntu",
            "git-bash",
            "mintty",
            "putty",
            "script editor",
            "automator",
            "shortcuts",
            "console",
        ],
    ),
    (
        SECRETS,
        &[
            "keychain access",
            "passwords",
            "1password",
            "bitwarden",
            "lastpass",
            "dashlane",
            "keepass",
            "keepassxc",
            "keeper",
            "keeperpasswordmanager",
            "enpass",
            "nordpass",
            "proton pass",
            "protonpass",
            "roboform",
            "seahorse",
            "passwords and keys",
            "gnome-secrets",
            "kwalletmanager",
            "kwalletmanager5",
            "authy",
            "authy desktop",
            "ledger live",
            "ledger wallet",
            "trezor suite",
            "exodus",
            "electrum",
        ],
    ),
    (
        SYSTEM,
        &[
            "system settings",
            "system preferences",
            "settings",
            "systemsettings",
            "control panel",
            "control",
            "regedit",
            "registry editor",
            "mmc",
            "taskmgr",
            "task manager",
            "activity monitor",
            "gnome-control-center",
            "unity-control-center",
            "xfce4-settings-manager",
            "gnome-system-monitor",
            "securityagent",
            "coreauthui",
            "consent",
            "credentialuibroker",
            "windows security",
            "sechealthui",
            "polkit-gnome-authentication-agent-1",
            "polkit-kde-authentication-agent-1",
            "loginwindow",
            "lockapp",
            "logonui",
            "disk utility",
            "gnome-disks",
            "gparted",
            "firewall",
            "dconf-editor",
        ],
    ),
    (
        OURS,
        &["mybrahma", "brahma", "brahma-hands", "brahma-expertd"],
    ),
];

/// Programs that run other people's apps: "always" for one would be "always" for all of them.
const RUNNERS: &[&str] = &[
    "python",
    "python3",
    "pythonw",
    "node",
    "java",
    "javaw",
    "ruby",
    "perl",
    "wine",
    "wine64",
    "wine-preloader",
    "wine64-preloader",
    "electron",
    "gjs",
    "gjs-console",
    "mono",
    "dotnet",
    "osascript",
    "wscript",
    "mshta",
    "bwrap",
    "flatpak",
    "snap",
    "applicationframehost",
    "qemu-system-x86_64",
];

/// A program's name without its folder, its ending or a version: "python3.12" is "python3".
fn stem(path: &str) -> String {
    let file = path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .to_lowercase();
    let file = [".app", ".exe", ".lnk", ".desktop"]
        .iter()
        .find_map(|e| file.strip_suffix(e))
        .unwrap_or(&file);
    match file.rsplit_once('.') {
        Some((a, b)) if !a.is_empty() && b.chars().all(|c| c.is_ascii_digit()) => a.to_string(),
        _ => file.to_string(),
    }
}

/// "1password 7" is "1password".
fn unversioned(name: &str) -> &str {
    match name.rsplit_once(' ') {
        Some((a, b)) if b.chars().all(|c| c.is_ascii_digit() || c == '.') => a.trim_end(),
        _ => name,
    }
}

/// Why an app is never read or worked, if it is one of those.
pub fn refused(app: &App) -> Option<&'static str> {
    let names = [app.name.trim().to_lowercase(), stem(&app.path)];
    REFUSED
        .iter()
        .find(|(_, list)| {
            names
                .iter()
                .any(|n| list.contains(&n.as_str()) || list.contains(&unversioned(n)))
        })
        .map(|(why, _)| *why)
        .or_else(|| names[0].starts_with("mybrahma").then_some(OURS))
}

/// Whether the owner's "always" can be kept for this app. It is kept for its program's path, so there
/// must be one, and it must be this app's own.
pub fn remembered(app: &App) -> bool {
    !app.path.is_empty() && !RUNNERS.contains(&stem(&app.path).as_str())
}

/// A page or window of Brahma's own: an agent that could press its buttons could answer the questions
/// asked about itself.
pub fn is_ours(node: &Node) -> bool {
    let title = node.name.trim_start_matches(['●', ' ']);
    match node.role.as_str() {
        "window" | "dialog" | "web_area" => ["Brahma ", "Brahma:", "Activate Brahma", "Mybrahma"]
            .iter()
            .any(|t| title.starts_with(t)),
        // an address bar
        "text_field" | "combo_box" => is_local(&node.value),
        _ => false,
    }
}

/// The terminal inside an editor, as VS Code and its kin name it: "Terminal 1, zsh". A line typed there
/// is a command outside the sandbox.
pub fn is_terminal(node: &Node) -> bool {
    let name = node.name.trim().to_lowercase();
    let Some(rest) = name.strip_prefix("terminal") else {
        return false;
    };
    // a form's own "Terminal" (an airport's) is a field of one line
    node.role == "text_area"
        || (node.editable
            && rest
                .trim_start()
                .starts_with(|c: char| c.is_ascii_digit() || c == ','))
}

/// An address on this computer, where Brahma's pages are.
pub fn is_local(text: &str) -> bool {
    let t = text.trim().to_lowercase();
    let t = t.split_once("://").map_or(t.as_str(), |(_, rest)| rest);
    let t = t.rsplit_once('@').map_or(t, |(_, host)| host);
    let host = t.split(['/', '?', '#']).next().unwrap_or("");
    let bare = match host.rsplit_once(':') {
        Some((h, port)) if port.chars().all(|c| c.is_ascii_digit()) => h,
        _ => host,
    };
    let bare = bare.trim_end_matches('.');
    bare == "localhost"
        || bare.ends_with(".localhost")
        || matches!(bare, "[::1]" | "[::]" | "0.0.0.0" | "0")
        || bare.starts_with("[::ffff:")
        || is_loopback_number(bare)
}

/// 127.0.0.1 in any of the ways a browser reads it: 127.1, 0x7f000001, 2130706433.
fn is_loopback_number(host: &str) -> bool {
    let part = |p: &str| -> Option<u64> {
        if let Some(h) = p.strip_prefix("0x") {
            u64::from_str_radix(h, 16).ok()
        } else if p.len() > 1 && p.starts_with('0') {
            u64::from_str_radix(&p[1..], 8).ok()
        } else {
            p.parse().ok()
        }
    };
    let Some(nums) = host.split('.').map(part).collect::<Option<Vec<_>>>() else {
        return false;
    };
    match nums.as_slice() {
        [n] => n >> 24 == 127 || (*n == 0 && !host.is_empty()),
        [first, .., _] if nums.len() <= 4 => *first == 127 || nums.iter().all(|n| *n == 0),
        _ => false,
    }
}

/// Words on a button, in the languages the app is used in most. A button in another language is not
/// recognised (docs/computer-use.md says so).
const WORDS: &[(Kind, &[&str])] = &[
    (
        Kind::Spend,
        &[
            "pay",
            "buy",
            "purchase",
            "order",
            "checkout",
            "subscribe",
            "donate",
            "transfer",
            "bid",
            "withdraw",
            "deposit",
            "tip",
            "comprar",
            "pagar",
            "payer",
            "acheter",
            "commander",
            "bezahlen",
            "kaufen",
            "bestellen",
            "comprare",
            "paga",
            "acquista",
            "betalen",
            "kopen",
            "支付",
            "购买",
            "付款",
            "購入",
            "支払",
            "구매",
            "결제",
            "оплатить",
            "купить",
            "खरीदें",
            "भुगतान",
        ],
    ),
    (
        Kind::Delete,
        &[
            "delete",
            "remove",
            "erase",
            "trash",
            "discard",
            "wipe",
            "destroy",
            "purge",
            "uninstall",
            "clear",
            "reset",
            "format",
            "unsubscribe",
            "deactivate",
            "overwrite",
            "replace",
            "revoke",
            "eliminar",
            "borrar",
            "supprimer",
            "effacer",
            "löschen",
            "entfernen",
            "elimina",
            "excluir",
            "apagar",
            "remover",
            "verwijderen",
            "删除",
            "清除",
            "削除",
            "삭제",
            "удалить",
            "हटाएं",
            "मिटाएं",
        ],
    ),
    (
        Kind::Send,
        &[
            "send",
            "post",
            "reply",
            "publish",
            "forward",
            "submit",
            "share",
            "tweet",
            "invite",
            "comment",
            "call",
            "confirm",
            "agree",
            "accept",
            "approve",
            "allow",
            "authorize",
            "authorise",
            "sign",
            "grant",
            "install",
            "upload",
            "join",
            "book",
            "apply",
            "request",
            "enviar",
            "publicar",
            "responder",
            "confirmar",
            "aceptar",
            "envoyer",
            "publier",
            "répondre",
            "accepter",
            "confirmer",
            "senden",
            "antworten",
            "veröffentlichen",
            "bestätigen",
            "zustimmen",
            "invia",
            "pubblica",
            "rispondi",
            "conferma",
            "verzenden",
            "versturen",
            "aceitar",
            "发送",
            "发布",
            "提交",
            "确认",
            "同意",
            "送信",
            "投稿",
            "返信",
            "確認",
            "보내기",
            "전송",
            "게시",
            "확인",
            "отправить",
            "опубликовать",
            "भेजें",
        ],
    ),
];

fn risky(text: &str) -> Option<Kind> {
    let low = text.to_lowercase();
    let words: Vec<&str> = low.split(|c: char| !c.is_alphanumeric()).collect();
    WORDS.iter().find_map(|(kind, list)| {
        list.iter()
            // Chinese and Japanese have no spaces to split on
            .any(|w| {
                if w.is_ascii() {
                    words.contains(w)
                } else {
                    low.contains(w)
                }
            })
            .then_some(*kind)
    })
}

/// Things that only take the focus or show more: pressing one changes nothing by itself.
const HARMLESS: &[&str] = &[
    "text_field",
    "text_area",
    "tab",
    "combo_box",
    "heading",
    "static_text",
    "list_item",
    "tree_item",
    "table_cell",
    "table_row",
    "scroll_bar",
    "scroll_thumb",
    "menu",
    "list",
    "table",
    "web_area",
    "window",
    "tab_group",
    "tooltip",
];

/// What pressing this needs. A button that says nothing about itself is asked about every time.
pub fn pressing(node: &Node) -> Kind {
    if HARMLESS.contains(&node.role.as_str()) {
        return Kind::UseApp;
    }
    let text = format!("{} {}", node.name, node.about);
    if text.trim().is_empty() {
        return Kind::Other;
    }
    risky(&text).unwrap_or(Kind::UseApp)
}

/// Shortcuts with Ctrl or Cmd that do the same in every app and send, delete and pay nothing.
const PLAIN: &str = "abcfghiklnoprstuvwxyz0123456789+-=,";

/// What a key press needs, given what has the keyboard, or why it is refused.
pub fn keys(held: &[&str], key: &str, focus: Option<&Node>) -> Result<Kind, String> {
    let has = |k: &str| held.contains(&k);
    let mac = cfg!(target_os = "macos");
    let leaves = if mac {
        (has("meta") && matches!(key, "space" | "tab" | "`"))
            || (has("ctrl")
                && (matches!(key, "up" | "down" | "left" | "right" | "space")
                    || key.starts_with('f')))
            || (has("meta") && has("alt") && key == "escape")
            || (has("meta") && has("ctrl"))
            || (has("meta") && has("shift") && matches!(key, "3" | "4" | "5" | "q"))
    } else {
        has("meta")
            || (has("alt") && matches!(key, "tab" | "escape" | "f2"))
            || (has("ctrl") && has("alt"))
            || (has("ctrl") && key == "escape")
    };
    if leaves {
        return Err("those keys leave the app for the rest of the computer".into());
    }
    let types = key.chars().count() == 1 && !has("ctrl") && !has("meta");
    if focus.is_some_and(|f| f.password) && (types || (key == "v" && !has("alt"))) {
        return Err("only the owner types a password".into());
    }
    if focus.is_some_and(is_terminal) {
        return Err(TERMINALS.into());
    }
    let writing = focus.is_some_and(|f| f.editable);
    // Shift+Cmd+D sends in Apple's Mail, Alt+S in Outlook, and # alone deletes in Gmail
    let shortcut = key.chars().count() == 1
        && match has("ctrl") || has("meta") {
            true => has("alt") || !PLAIN.contains(key),
            false => has("alt") || !writing,
        };
    Ok(match key {
        "enter" => Kind::Send,
        "delete" | "backspace" if !writing || has("shift") => Kind::Delete,
        "space" if !writing => focus.map_or(Kind::Other, pressing),
        _ if shortcut => Kind::Other,
        _ => Kind::UseApp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app(name: &str, path: &str) -> App {
        App {
            pid: 1,
            name: name.into(),
            path: path.into(),
            front: false,
        }
    }

    fn node(role: &str, name: &str) -> Node {
        Node {
            role: role.into(),
            name: name.into(),
            ..Node::default()
        }
    }

    #[test]
    fn some_apps_are_never_worked() {
        for (name, path) in [
            ("Terminal", "/System/Applications/Utilities/Terminal.app"),
            ("Some shell", "C:\\Windows\\System32\\cmd.exe"),
            ("Passwords", ""),
            ("Mybrahma", "/Applications/Mybrahma.app"),
            ("Mybrahma 0.7", ""),
            ("renamed", "/usr/bin/gnome-control-center"),
            ("1Password 7", "/Applications/1Password 7.app"),
        ] {
            assert!(refused(&app(name, path)).is_some(), "{name} {path}");
        }
        assert_eq!(
            refused(&app("Notes", "/System/Applications/Notes.app")),
            None
        );
    }

    #[test]
    fn always_is_kept_only_for_an_apps_own_program() {
        assert!(remembered(&app("Notes", "/System/Applications/Notes.app")));
        assert!(!remembered(&app("Notes", "")));
        assert!(!remembered(&app("My tool", "/usr/bin/python3.12")));
        assert!(!remembered(&app("My tool", "C:\\Java\\javaw.exe")));
    }

    #[test]
    fn brahmas_own_pages_are_known() {
        assert!(is_ours(&node("window", "● Brahma Chat - Google Chrome")));
        assert!(is_ours(&node("web_area", "Brahma Settings")));
        assert!(!is_ours(&node("window", "The god Brahma - Wikipedia")));
        assert!(!is_ours(&node("button", "Brahma Chat")));
        let mut bar = node("text_field", "Address");
        bar.value = "127.0.0.1:11435/chat".into();
        assert!(is_ours(&bar));
    }

    #[test]
    fn local_addresses_in_every_spelling() {
        for a in [
            "localhost",
            "http://localhost:80/x",
            "127.0.0.1",
            "127.1",
            "2130706433",
            "0x7f.1",
            "0177.0.0.1",
            "http://me@127.0.0.1/",
            "[::1]:8080",
            "LOCALHOST.",
            "a.localhost/",
            "0.0.0.0:1",
            "[::ffff:127.0.0.1]",
        ] {
            assert!(is_local(a), "{a}");
        }
        for a in [
            "",
            "example.com",
            "https://example.com/?u=localhost",
            "10.0.0.1",
            "hello",
            "12",
            "1.5",
        ] {
            assert!(!is_local(a), "{a}");
        }
    }

    #[test]
    fn sending_deleting_and_paying_are_told_apart() {
        for (name, kind) in [
            ("Send", Kind::Send),
            ("Delete forever", Kind::Delete),
            ("Pay $20", Kind::Spend),
            ("Enviar", Kind::Send),
            ("Löschen", Kind::Delete),
            ("确认购买", Kind::Spend),
            ("Bold", Kind::UseApp),
            ("Sender list", Kind::UseApp),
            ("", Kind::Other),
        ] {
            assert_eq!(pressing(&node("button", name)), kind, "{name}");
        }
        assert_eq!(pressing(&node("text_field", "Send to")), Kind::UseApp);
    }

    /// Cmd is a key of its own only on a Mac: elsewhere it is refused.
    fn mac(kind: Kind) -> Option<Kind> {
        cfg!(target_os = "macos").then_some(kind)
    }

    #[test]
    fn keys_that_send_delete_or_leave() {
        let mut text = node("text_area", "Body");
        text.editable = true;
        let mut secret = node("text_field", "Password");
        (secret.editable, secret.password) = (true, true);
        assert_eq!(keys(&[], "enter", Some(&text)), Ok(Kind::Send));
        assert_eq!(keys(&[], "backspace", Some(&text)), Ok(Kind::UseApp));
        assert_eq!(keys(&[], "delete", None), Ok(Kind::Delete));
        assert_eq!(keys(&["ctrl"], "s", Some(&text)), Ok(Kind::UseApp));
        assert_eq!(
            keys(&[], "space", Some(&node("button", "Send"))),
            Ok(Kind::Send)
        );
        // what a shortcut does is the app's own business, but for the usual ones
        assert_eq!(
            keys(&["meta", "shift"], "d", Some(&text)).ok(),
            mac(Kind::Other)
        );
        assert_eq!(keys(&["alt"], "s", Some(&text)), Ok(Kind::Other));
        assert_eq!(keys(&[], "#", None), Ok(Kind::Other));
        assert_eq!(keys(&["shift"], "#", Some(&text)), Ok(Kind::UseApp));
        assert_eq!(keys(&[], "down", None), Ok(Kind::UseApp));
        let mut shell = node("text_area", "Terminal 1, zsh");
        shell.editable = true;
        assert!(is_terminal(&shell) && keys(&[], "enter", Some(&shell)).is_err());
        shell.role = "text_field".into();
        assert!(is_terminal(&shell));
        shell.name = "Terminal".into();
        assert!(!is_terminal(&shell));
        assert!(keys(&[], "a", Some(&secret)).is_err());
        assert!(keys(&["ctrl"], "v", Some(&secret)).is_err());
        assert!(keys(
            &["meta"],
            if cfg!(target_os = "macos") {
                "space"
            } else {
                "r"
            },
            None
        )
        .is_err());
    }
}
