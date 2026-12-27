// SPDX-License-Identifier: AGPL-3.0-only
//! The node's data directory and what the app can read from it without starting Python.
//!
//! The app and the CLI (install.sh, install.ps1) share one data directory, so a machine that
//! already runs a node keeps its keys, model and chats: BRAHMA_HOME, else ~/.brahma, else
//! %LOCALAPPDATA%\Brahma on Windows (brahma/osplat.py, default_home).

use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
};

use serde_json::Value;

/// BRAHMA_HOME with a leading ~ expanded, else the platform default.
pub fn brahma_home() -> PathBuf {
    home_from(env::var_os("BRAHMA_HOME"), user_home(), env::var_os("LOCALAPPDATA"))
}

pub fn user_home() -> Option<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    env::var_os(var).filter(|v| !v.is_empty()).map(PathBuf::from)
}

pub fn home_from(brahma_home: Option<OsString>, user: Option<PathBuf>, local_app_data: Option<OsString>) -> PathBuf {
    let user = user.unwrap_or_else(|| PathBuf::from("."));
    if let Some(h) = brahma_home.filter(|h| !h.is_empty()) {
        let s = h.to_string_lossy();
        if s == "~" {
            return user;
        }
        if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
            return user.join(rest);
        }
        return PathBuf::from(h);
    }
    if cfg!(windows) {
        let base = local_app_data
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| user.join("AppData").join("Local"));
        return base.join("Brahma");
    }
    user.join(".brahma")
}

fn read_json(path: &Path) -> Option<Value> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// What the first-launch screen needs to know.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct Setup {
    /// The node is on a Mybrahma account (brahma/mybrahma/store.py, Store.activated): an account
    /// in state.json and a certificate on disk. A lapsed certificate still counts.
    pub activated: bool,
    /// config.json exists and names a model directory that exists (`brahma init` ran).
    pub configured: bool,
    /// The model directory config.json names, there or not (a folder on a drive that is not plugged in).
    pub model_dir: Option<PathBuf>,
    /// The dashboard port from config.json (8077 when there is none).
    pub dashboard_port: u16,
}

pub const DEFAULT_DASHBOARD_PORT: u16 = 8077;

pub fn setup(home: &Path) -> Setup {
    let mb = home.join("mybrahma");
    let account = read_json(&mb.join("state.json"))
        .and_then(|s| s.get("account").cloned())
        .map(|a| truthy(&a))
        .unwrap_or(false);
    let cert = fs::read_to_string(mb.join("certificate.jws"))
        .map(|c| !c.trim().is_empty())
        .unwrap_or(false);
    let cfg = read_json(&home.join("config.json"));
    let model_dir = cfg.as_ref().and_then(|c| c.get("model_dir")).and_then(Value::as_str).map(PathBuf::from);
    let configured = model_dir.as_deref().is_some_and(Path::is_dir);
    let dashboard_port = cfg
        .as_ref()
        .and_then(|c| c.get("dashboard_port"))
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .filter(|p| *p != 0)
        .unwrap_or(DEFAULT_DASHBOARD_PORT);
    Setup { activated: account && cert, configured, model_dir, dashboard_port }
}

/// Python's truthiness for a JSON value (state.json's "account" is a dict or a string).
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// How the app shows a path: under the user's home folder as ~/..., else as it is.
pub fn display(path: &Path, user: Option<&Path>) -> String {
    if let Some(u) = user.filter(|u| !u.as_os_str().is_empty()) {
        if let Ok(rest) = path.strip_prefix(u) {
            let sep = if cfg!(windows) { "\\" } else { "/" };
            return if rest.as_os_str().is_empty() { "~".into() } else { format!("~{sep}{}", rest.display()) };
        }
    }
    path.display().to_string()
}

/// The user's home folder, for display().
pub fn user_dir() -> Option<PathBuf> {
    user_home()
}

/// The launch record a running dashboard writes (brahma/auth/local.py, path()).
pub fn launch_record(home: &Path, port: u16) -> PathBuf {
    home.join("run").join(format!("dashboard-{port}.json"))
}

/// The app's own settings, kept beside the node's (desktop.json).
pub fn app_settings_path(home: &Path) -> PathBuf {
    home.join("desktop.json")
}

/// desktop.json as a JSON object (keys the app does not know are kept when it writes).
pub fn read_settings(home: &Path) -> Value {
    read_json(&app_settings_path(home)).filter(Value::is_object).unwrap_or_else(|| Value::Object(Default::default()))
}

/// Write desktop.json, marked as Mybrahma's (the Brahma app's had no "app" key: migrate.rs).
pub fn write_settings(home: &Path, settings: &Value) -> std::io::Result<()> {
    let mut v = settings.clone();
    if let Some(o) = v.as_object_mut() {
        o.insert("app".into(), Value::from("mybrahma"));
    }
    fs::create_dir_all(home)?;
    fs::write(app_settings_path(home), serde_json::to_string_pretty(&v)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmp(name: &str) -> PathBuf {
        let d = env::temp_dir().join(format!("brahma-desktop-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn home_uses_brahma_home_and_expands_tilde() {
        let user = Some(PathBuf::from("/u"));
        assert_eq!(home_from(Some("/data/b".into()), user.clone(), None), PathBuf::from("/data/b"));
        assert_eq!(home_from(Some("~/x".into()), user.clone(), None), PathBuf::from("/u/x"));
        assert_eq!(home_from(Some("~".into()), user.clone(), None), PathBuf::from("/u"));
    }

    #[test]
    fn home_default_matches_osplat() {
        let user = Some(PathBuf::from("/u"));
        let got = home_from(None, user.clone(), Some("/lad".into()));
        if cfg!(windows) {
            assert_eq!(got, PathBuf::from("/lad").join("Brahma"));
            assert_eq!(home_from(None, user, None), PathBuf::from("/u").join("AppData").join("Local").join("Brahma"));
        } else {
            assert_eq!(got, PathBuf::from("/u/.brahma"));
        }
        // An empty BRAHMA_HOME is unset, as os.environ.get(...) or default would not treat it.
        assert_eq!(home_from(Some("".into()), Some(PathBuf::from("/u")), None).file_name().unwrap(),
                   if cfg!(windows) { "Brahma" } else { ".brahma" });
    }

    #[test]
    fn setup_reads_activation_and_config() {
        let h = tmp("setup");
        assert_eq!(setup(&h), Setup { dashboard_port: 8077, ..Default::default() });

        fs::create_dir_all(h.join("mybrahma")).unwrap();
        fs::write(h.join("mybrahma/state.json"), r#"{"account": {"id": "a1"}}"#).unwrap();
        assert!(!setup(&h).activated, "an account without a certificate is not activated");
        fs::write(h.join("mybrahma/certificate.jws"), "  \n").unwrap();
        assert!(!setup(&h).activated, "an empty certificate file is no certificate");
        fs::write(h.join("mybrahma/certificate.jws"), "eyJ.x.y\n").unwrap();
        assert!(setup(&h).activated);
        fs::write(h.join("mybrahma/state.json"), r#"{"account": {}}"#).unwrap();
        assert!(!setup(&h).activated, "an unpaired node has an empty account");

        let model = h.join("models/granite");
        fs::write(h.join("config.json"),
                  format!(r#"{{"model_dir": {:?}, "dashboard_port": 9100}}"#,
                          model.to_string_lossy())).unwrap();
        let s = setup(&h);
        assert!(!s.configured, "the model directory must exist");
        assert_eq!(s.model_dir.as_deref(), Some(model.as_path()), "named, though not there");
        assert_eq!(s.dashboard_port, 9100);
        fs::create_dir_all(&model).unwrap();
        assert!(setup(&h).configured);

        fs::write(h.join("config.json"), "not json").unwrap();
        assert_eq!(setup(&h).dashboard_port, 8077);
        let _ = fs::remove_dir_all(&h);
    }

    #[test]
    fn paths_under_home_show_with_a_tilde() {
        let u = PathBuf::from("/home/ada");
        assert_eq!(display(&u.join(".brahma"), Some(&u)), if cfg!(windows) { "~\\.brahma" } else { "~/.brahma" });
        assert_eq!(display(&u, Some(&u)), "~");
        assert_eq!(display(Path::new("/tmp/Brahma"), Some(&u)), "/tmp/Brahma");
        assert_eq!(display(Path::new("/home/adam/.brahma"), Some(&u)), "/home/adam/.brahma", "a prefix of the name is not home");
        assert_eq!(display(Path::new("/tmp/Brahma"), None), "/tmp/Brahma");
    }

    #[test]
    fn settings_keep_unknown_keys_and_are_marked() {
        let h = tmp("settings");
        assert_eq!(read_settings(&h), serde_json::json!({}));
        fs::write(app_settings_path(&h), r#"{"login_item_set": true, "later": 3}"#).unwrap();
        let mut s = read_settings(&h);
        s["startup_sound"] = false.into();
        write_settings(&h, &s).unwrap();
        let back = read_settings(&h);
        assert_eq!(back["later"], 3);
        assert_eq!(back["startup_sound"], false);
        assert_eq!(back["app"], "mybrahma");
        fs::write(app_settings_path(&h), "[1]").unwrap();
        assert_eq!(read_settings(&h), serde_json::json!({}), "not an object: start over");
        let _ = fs::remove_dir_all(&h);
    }

    #[test]
    fn a_setting_that_could_not_be_written_says_so() {
        let h = tmp("settings-unwritable");
        let not_a_dir = h.join("file");
        fs::write(&not_a_dir, "x").unwrap();
        assert!(write_settings(&not_a_dir, &serde_json::json!({"login_item_set": true})).is_err());
        let _ = fs::remove_dir_all(&h);
    }

    #[test]
    fn launch_record_path_matches_the_node() {
        assert_eq!(launch_record(Path::new("/h"), 8077), Path::new("/h").join("run").join("dashboard-8077.json"));
    }
}
