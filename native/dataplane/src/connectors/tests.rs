// SPDX-License-Identifier: AGPL-3.0-only
//! The connectors against a local fake MCP server (testdata/fake_mcp_server.py over stdio,
//! tests/common/fakemcp.rs over HTTP). No network, no third-party server.

use super::catalog::{requires_confirmation, Catalog, Reach, Run, Values};
use super::client::{cap, find, without_cmd};
use super::discovery::{self, Found};
use super::store::Store;
use super::*;

#[path = "../../tests/common/fakemcp.rs"]
pub(super) mod fakemcp;

fn obj(v: Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap()
}

fn values(v: &[(&str, &str)]) -> Values {
    v.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// Brahma's catalog, and `more`.
fn with(dir: &Path, more: Value) -> Result<Catalog, String> {
    let p = dir.join("extra.json");
    std::fs::write(&p, json!({ "connectors": more }).to_string()).unwrap();
    Catalog::load(Some(&p))
}

fn ours() -> Catalog {
    Catalog::load(None).unwrap()
}

fn is_bad<T: std::fmt::Debug>(r: Res<T>, why: &str) {
    match r {
        Err(Refusal::Bad(e)) => assert!(e.contains(why), "{e}"),
        r => panic!("{r:?}"),
    }
}

// -- catalog --------------------------------------------------------------------------------------

#[test]
fn the_catalog_keeps_its_rules() {
    let c = ours();
    assert!((75..=95).contains(&c.iter().count()));
    for id in [
        "filesystem",
        "network-share",
        "git",
        "fetch",
        "memory",
        "time",
        "postgres",
    ] {
        c.get(id).unwrap();
    }
    for e in c.iter() {
        if e.trust == "reference" {
            let home = e.public()["homepage"].as_str().unwrap().to_string();
            assert!(home.contains("modelcontextprotocol"), "{}", e.id);
        }
        if let Reach::Stdio { launch } = &e.reach {
            let v = &e.package.version;
            let ours = launch.command == "{brahma}";
            assert!(!v.is_empty() && (ours || launch.args.iter().any(|a| a.contains(v))));
        }
    }
    is_bad(c.get("nope").map(|e| e.id.clone()), "no connector 'nope'");
    let fs = c.get("filesystem").unwrap().public();
    assert_eq!(fs["runs"], "brahma-expertd files --read-only -- {folder}");
    assert_eq!(fs["remote"], false);
    let ha = c.get("home-assistant").unwrap().public();
    assert_eq!(ha["runs"], "HTTP {url}/api/mcp");
}

#[test]
fn a_bad_entry_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let base = |launch: Value| {
        let mut e = fakemcp::entry("x");
        e["transport"] = "stdio".into();
        e["launch"] = launch;
        e
    };
    let refused = |e: Value, why: &str| {
        let r = with(dir.path(), json!([e])).unwrap_err();
        assert!(r.contains(why), "{r}");
    };
    refused(
        base(json!({"command": "npx", "args": ["{secret}"]})),
        "visible in ps",
    );
    refused(
        base(json!({"command": "bash", "args": []})),
        "command must be one of",
    );
    refused(
        base(json!({"command": "npx", "args": ["{who}"]})),
        "unknown placeholder {who}",
    );
    let mut e = base(json!({"command": "npx", "args": ["pkg"]}));
    e["package"] = json!({"registry": "npm", "name": "pkg", "version": "1.2.3"});
    refused(e, "must pin pkg@1.2.3");
    let mut e = fakemcp::entry("x");
    e["endpoint"]["url"] = "http://h/{secret}".into();
    refused(e, "logged by proxies");
    let mut e = fakemcp::entry("x");
    e["access"]["writes"] = false.into();
    refused(e, "write_tools listed but writes is false");
    refused(fakemcp::entry("time"), "duplicate connector id time");
}

#[test]
fn values_are_checked_and_put_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let c = ours();
    let none = Map::new();
    let fs = c.get("filesystem").unwrap();
    is_bad(fs.validate(&none, &none), "is required");
    let missing = dir.path().join("missing");
    is_bad(
        fs.validate(&obj(json!({ "folder": missing })), &none),
        "is not a folder",
    );
    is_bad(
        fs.validate(&obj(json!({"folder": "here"})), &none),
        "absolute path",
    );
    let given = obj(json!({"folder": dir.path(), "junk": "x"}));
    let (cfg, sec) = fs.validate(&given, &none).unwrap();
    assert_eq!((cfg.len(), sec.len()), (1, 0));
    assert!(!cfg["folder"].starts_with(r"\\?\") && Path::new(&cfg["folder"]).is_dir());
    let Run::Stdio {
        command, args, cwd, ..
    } = fs.render(&cfg, &sec, dir.path()).unwrap()
    else {
        panic!()
    };
    assert_eq!((command.as_str(), cwd.as_path()), ("{brahma}", dir.path()));
    assert_eq!(args.last(), Some(&cfg["folder"]));
    assert_eq!(args[..3], ["files", "--read-only", "--"]);

    let pg = c.get("postgres").unwrap();
    let ok = json!({"database": "app", "user": "me"});
    let pw = obj(json!({"password": "s3cret"}));
    let (cfg, sec) = pg.validate(&obj(ok.clone()), &pw).unwrap();
    let Run::Stdio { args, env, .. } = pg.render(&cfg, &sec, dir.path()).unwrap() else {
        panic!()
    };
    assert_eq!(env["POSTGRES_PASSWORD"], "s3cret");
    assert!(!args.join(" ").contains("s3cret"));
    for (k, v, why) in [
        ("port", "99999", "1-65535"),
        ("port", "+80", "1-65535"),
        ("host", "-oProxyCommand=x", "not a host name"),
        ("host", "a..b", "not a host name"),
        ("database", "a\nb", "control characters"),
    ] {
        let mut given = ok.clone();
        given[k] = v.into();
        is_bad(pg.validate(&obj(given), &pw), why);
    }
    // a secret given as plain config is not taken
    is_bad(
        pg.validate(
            &obj(json!({"database": "a", "user": "b", "password": "x"})),
            &none,
        ),
        "is required",
    );

    let ha = c.get("home-assistant").unwrap();
    let url = obj(json!({"url": "http://ha.local:8123/"}));
    let (cfg, sec) = ha.validate(&url, &obj(json!({"token": "T"}))).unwrap();
    assert_eq!(
        ha.render(&cfg, &sec, dir.path()).unwrap(),
        Run::Http {
            url: "http://ha.local:8123/api/mcp".into(),
            headers: values(&[("Authorization", "Bearer T")]),
            sign_in: None,
        }
    );
    for u in ["file:///etc/passwd", "http://", "ha.local", "http://a b/"] {
        is_bad(
            ha.validate(&obj(json!({ "url": u })), &none),
            "not a valid URL",
        );
    }

    // without a key Tavily answers only those who say so
    let tavily = c.get("tavily").unwrap();
    let keyless = ("X-Tavily-Access-Mode", "keyless");
    for (key, sent) in [
        ("", vec![keyless]),
        ("K", vec![keyless, ("Authorization", "Bearer K")]),
    ] {
        let given = obj(json!({ "api_key": key }));
        let (cfg, sec) = tavily.validate(&none, &given).unwrap();
        let Run::Http { headers, .. } = tavily.render(&cfg, &sec, dir.path()).unwrap() else {
            panic!()
        };
        assert_eq!(headers, values(&sent));
    }

    let redis = c.get("redis").unwrap(); // an optional secret left empty: no variable
    let (cfg, sec) = redis.validate(&none, &none).unwrap();
    let Run::Stdio { env, .. } = redis.render(&cfg, &sec, dir.path()).unwrap() else {
        panic!()
    };
    assert!(!env.contains_key("REDIS_PWD"));
}

#[test]
fn a_value_is_never_a_flag_and_an_empty_one_takes_its_flag_along() {
    let dir = tempfile::tempdir().unwrap();
    let mut e = fakemcp::entry("x");
    e["transport"] = "stdio".into();
    e["config"] = json!([{"name": "v", "label": "V", "type": "text", "required": false}]);
    e["launch"] = json!({"command": "npx", "args": ["--db", "{v}", "--", "{v}", "end"]});
    let c = with(dir.path(), json!([e])).unwrap();
    let e = c.get("x").unwrap();
    let args = |v: &[(&str, &str)]| match e.render(&values(v), &Values::new(), dir.path())? {
        Run::Stdio { args, .. } => Ok(args),
        r => panic!("{r:?}"),
    };
    assert_eq!(args(&[]).unwrap(), ["--", "end"]);
    assert_eq!(
        args(&[("v", "a")]).unwrap(),
        ["--db", "a", "--", "a", "end"]
    );
    is_bad(args(&[("v", "--eval=x")]), "may not start with '-'");
}

#[test]
fn a_tool_runs_without_a_yes_only_when_it_is_known_to_read() {
    let c = ours();
    let git = c.get("git").unwrap();
    let ro = json!({"read_only_hint": true});
    assert!(requires_confirmation(git, "git_commit", &ro)); // the catalog wins
    assert!(!requires_confirmation(git, "git_status", &ro));
    assert!(requires_confirmation(git, "git_status", &json!({})));
    let both = json!({"read_only_hint": true, "destructive_hint": true});
    assert!(requires_confirmation(git, "git_status", &both));
}

// -- system connectors and drives -----------------------------------------------------------------

const ALWAYS_ON: [&str; 5] = ["disk", "fetch", "memory", "playwright", "time"];

#[test]
fn the_system_connectors_are_the_agreed_set() {
    let c = ours();
    let mut ids: Vec<&str> = c
        .iter()
        .filter(|e| e.system)
        .map(|e| e.id.as_str())
        .collect();
    ids.sort();
    assert_eq!(
        ids,
        [
            "disk",
            "fetch",
            "filesystem",
            "memory",
            "playwright",
            "time"
        ]
    );
    let mut on: Vec<&str> = c
        .iter()
        .filter(|e| e.always_on())
        .map(|e| e.id.as_str())
        .collect();
    on.sort();
    assert_eq!(on, ALWAYS_ON); // Files waits for a folder
    let disk = c.get("disk").unwrap();
    assert!(disk.runs().ends_with(" {drives}") && !disk.runs().contains("--read-only"));
    for t in ["write_file", "edit_file", "create_directory", "move_file"] {
        assert!(requires_confirmation(
            disk,
            t,
            &json!({"read_only_hint": true})
        ));
    }
    let none = Values::new();
    let run = |drives: &[&str]| {
        let found: Vec<String> = drives.iter().map(|d| d.to_string()).collect();
        disk.render_with(&none, &none, Path::new("w"), || found.clone())
    };
    is_bad(run(&[]), "No drive mounted");
    let Run::Stdio { args, .. } = run(&["/Volumes/A", "/Volumes/B"]).unwrap() else {
        panic!()
    };
    assert_eq!(args[args.len() - 3..], ["--", "/Volumes/A", "/Volumes/B"]);
}

#[cfg(unix)]
#[test]
fn only_mounted_drives_are_found() {
    struct Fake;
    impl drives::unix::Tree for Fake {
        fn names(&self, dir: &str) -> Vec<String> {
            let n: &[&str] = match dir {
                "/Volumes" => &["Macintosh HD", "NAS", "Backup", "plain"],
                "/media" | "/run/media" => &["me"],
                "/media/me" => &["usb"],
                "/run/media/me" => &["stick"],
                "/mnt" => &["share", "empty"],
                _ => &[],
            };
            n.iter().map(|s| s.to_string()).collect()
        }
        fn is_link(&self, p: &str) -> bool {
            p == "/Volumes/Macintosh HD"
        }
        fn is_dir(&self, _: &str) -> bool {
            true
        }
        fn device(&self, p: &str) -> Option<u64> {
            Some(match p {
                "/Volumes/Backup" => 2,
                "/media/me/usb" => 3,
                "/run/media/me/stick" => 4,
                "/mnt/share" => 5,
                _ => 1,
            })
        }
    }
    use drives::unix::found;
    assert_eq!(found(&Fake, true, false), ["/Volumes/Backup"]);
    let usb = ["/media/me/usb", "/run/media/me/stick"];
    assert_eq!(found(&Fake, false, true), usb); // WSL: /mnt is the Windows drives
    assert_eq!(found(&Fake, false, false), [usb[0], usb[1], "/mnt/share"]);
}

#[cfg(windows)]
#[test]
fn windows_drives_leave_the_system_drive_out() {
    let system = std::env::var("SYSTEMDRIVE").unwrap().to_uppercase();
    assert!(drives::windows::letters()
        .iter()
        .any(|(d, k)| d[..2] == system && *k == 3));
    assert!(drives::windows::share(&format!("{system}\\")).is_none());
    for d in drives::mounted() {
        assert!(d.len() == 3 && d[..2] != system && Path::new(&d).is_dir());
    }
}

// -- discovery ------------------------------------------------------------------------------------

const MOUNT: &str = "/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)
devfs on /dev (devfs, local, nobrowse)
//alice:hunter2@nas.local/Media on /Volumes/Media (smbfs, nodev, nosuid, mounted by alice)
nas.local:/export/photos on /Volumes/photos (nfs, nodev, nosuid, mounted by alice)
afp_3fG9@timecapsule.local/Data on /Volumes/Data (afpfs, nodev, nosuid, mounted by alice)
https://bob:pw@dav.example.com/remote.php/webdav on /Volumes/webdav (webdav, nodev, noexec)
";
const PROC_MOUNTS: &str = r"sysfs /sys sysfs rw,nosuid,nodev,noexec,relatime 0 0
//nas/My\040Share /mnt/my\040share cifs rw,relatime,vers=3.1.1,username=bob 0 0
nas:/srv/nfs /mnt/nfs nfs4 rw,relatime 0 0
/dev/sda1 / ext4 rw,relatime 0 0
";

fn places(v: &[Found]) -> Vec<(&str, &str, &str, &str)> {
    v.iter()
        .map(|f| {
            let (mount, host) = (f.mount.as_deref(), f.host.as_deref());
            (
                f.service.as_str(),
                mount.unwrap(),
                host.unwrap(),
                f.name.as_str(),
            )
        })
        .collect()
}

#[test]
fn network_volumes_without_their_logins() {
    let v = discovery::parse_mount(MOUNT);
    assert_eq!(
        places(&v),
        [
            ("smbfs", "/Volumes/Media", "nas.local", "Media"),
            ("nfs", "/Volumes/photos", "nas.local", "photos"),
            ("afpfs", "/Volumes/Data", "timecapsule.local", "Data"),
            ("webdav", "/Volumes/webdav", "dav.example.com", "webdav"),
        ]
    );
    let text = json!(v).to_string();
    for secret in ["hunter2", "alice", "bob", "pw"] {
        assert!(!text.contains(secret));
    }
    assert_eq!(
        places(&discovery::parse_proc_mounts(PROC_MOUNTS)),
        [
            ("cifs", "/mnt/my share", "nas", "My Share"),
            ("nfs4", "/mnt/nfs", "nas", "nfs"),
        ]
    );
    assert_eq!(
        discovery::share("//u:p@host"),
        ("host".into(), "host".into())
    );
    let v = discovery::matched(v, &ours());
    for f in &v {
        assert!(f.matches.contains(&"network-share".to_string()));
        assert_eq!(
            f.prefill["network-share"]["share"],
            f.mount.clone().unwrap()
        );
    }
}

#[test]
fn ssdp_answers_become_one_device() {
    let dir = tempfile::tempdir().unwrap();
    let mut e = fakemcp::entry("dlna");
    e["discovery"]["ssdp"] = json!(["MediaServer"]);
    let c = with(dir.path(), json!([e])).unwrap();
    let a = "HTTP/1.1 200 OK\r\nST: urn:schemas-upnp-org:device:MediaServer:1\r\n\
             SERVER: Linux/5.4 UPnP/1.0 Jellyfin/10.9\r\n\
             LOCATION: http://192.168.1.9:8096/dlna/desc.xml\r\nUSN: uuid:abc\r\n\r\n";
    let b =
        "HTTP/1.1 200 OK\r\nST: upnp:rootdevice\r\nSERVER: Linux/5.4 UPnP/1.0 Jellyfin/10.9\r\n\
             LOCATION: http://192.168.1.9:8096/x\r\n\r\n";
    let one = |s: &str| discovery::parse_ssdp(s.as_bytes(), "192.168.1.9");
    assert!(one("GET / HTTP/1.1\r\n\r\n").is_none());
    let g = discovery::group_ssdp(vec![one(b).unwrap(), one(a).unwrap(), one(b).unwrap()]);
    assert_eq!(g.len(), 1);
    assert!(g[0].service.ends_with("device:MediaServer:1"));
    assert_eq!((g[0].types.len(), g[0].port), (2, Some(8096)));
    assert_eq!(discovery::matched(g, &c)[0].matches, ["dlna"]);
}

#[test]
fn announced_services_match_and_leak_no_secret() {
    let txt = [
        ("base_url", "http://192.168.1.20:8123"),
        ("Token", "leak-me"),
    ];
    let ha = Found {
        source: "mdns",
        service: "_home-assistant._tcp".into(),
        name: "Home".into(),
        host: Some("homeassistant.local".into()),
        port: Some(8123),
        address: Some("192.168.1.20".into()),
        txt: discovery::clean_txt(txt.into_iter()),
        ..Found::default()
    };
    let r = discovery::matched(vec![ha.clone(), ha], &ours());
    assert_eq!(r.len(), 1); // said twice
    assert_eq!(r[0].matches, ["home-assistant"]);
    let url = &r[0].prefill["home-assistant"]["url"];
    assert_eq!(url, "http://homeassistant.local:8123");
    let v = json!(r[0]);
    assert!(!v.to_string().contains("leak-me"));
    assert!(v.get("mount").is_none() && v["txt"]["base_url"] != Value::Null);
}

#[tokio::test]
async fn a_port_open_on_this_machine_is_found_in_time() {
    let dir = tempfile::tempdir().unwrap();
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let mut e = fakemcp::entry("svc");
    e["discovery"]["ports"] = json!([port]);
    e["config"][0] = json!({"name": "url", "label": "P", "type": "port", "required": true});
    let c = with(dir.path(), json!([e])).unwrap();
    let t = std::time::Instant::now();
    let r = discovery::discover(&c).await;
    assert!(t.elapsed() < Duration::from_secs(6));
    let mine = r
        .iter()
        .find(|f| f.source == "localhost" && f.port == Some(port));
    let mine = mine.unwrap();
    assert_eq!(mine.matches, ["svc"]);
    assert_eq!(mine.prefill["svc"]["url"], port.to_string());
}

// -- the store ------------------------------------------------------------------------------------

#[cfg(unix)]
fn mode(p: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::metadata(p).unwrap().permissions().mode() & 0o777
}

#[test]
fn secrets_stay_out_of_the_list() {
    let dir = tempfile::tempdir().unwrap();
    let (c, s) = (ours(), Store::new(dir.path(), false));
    let item = s
        .add(
            "postgres",
            values(&[("database", "app")]),
            &values(&[("password", "pw")]),
        )
        .unwrap();
    assert_eq!(item.id, "postgres");
    let second = s.add("postgres", Values::new(), &Values::new()).unwrap();
    assert_eq!(second.id, "postgres-2");
    let text = |p: PathBuf| std::fs::read_to_string(p).unwrap();
    assert!(!text(s.path()).contains("pw"));
    let item = s.get(&c, "postgres").unwrap();
    assert_eq!(s.secrets_for(&item), values(&[("password", "pw")]));
    let work = s.work_dir("postgres").unwrap();
    assert!(work.is_dir());
    #[cfg(unix)]
    assert_eq!(
        (mode(&s.path()), mode(&s.secrets_path()), mode(&work)),
        (0o600, 0o600, 0o700)
    );
    assert!(s.remove("postgres").unwrap() && !s.remove("postgres").unwrap());
    assert!(s.get(&c, "postgres").is_none());
    assert!(!text(s.secrets_path()).contains("pw"));
    // a list that can't be read is not written over
    std::fs::write(s.path(), "{").unwrap();
    assert!(matches!(
        s.add("git", Values::new(), &Values::new()),
        Err(Refusal::Failed(_))
    ));
    assert_eq!(text(s.path()), "{");
    assert_eq!(s.installed(&c).len(), ALWAYS_ON.len());
}

#[test]
fn system_connectors_are_always_installed_and_on() {
    let dir = tempfile::tempdir().unwrap();
    let (c, s) = (ours(), Store::new(dir.path(), false));
    let mut ids: Vec<String> = s.installed(&c).into_iter().map(|i| i.catalog_id).collect();
    ids.sort();
    assert_eq!(ids, ALWAYS_ON);
    // a hand edit can't turn one off
    let doc = json!([{"id": "time", "catalog_id": "time", "config": {}, "enabled": false},
                     {"id": "filesystem", "catalog_id": "filesystem", "config": {"folder": "/tmp"}}]);
    std::fs::write(s.path(), doc.to_string()).unwrap();
    let time = s.get(&c, "time").unwrap();
    assert!(time.enabled && time.system);
    let files = s.get(&c, "filesystem").unwrap();
    assert!(files.enabled && !files.system); // the user's, so removable
    assert!(s.remove("filesystem").unwrap());
}

// -- the client -----------------------------------------------------------------------------------

#[test]
fn npx_runs_without_cmd() {
    let dir = tempfile::tempdir().unwrap();
    let plain = PathBuf::from("/usr/bin/npx");
    assert_eq!(without_cmd(plain.clone(), &[]).unwrap(), (plain, vec![]));
    let cmd = dir.path().join("npx.CMD");
    let e = without_cmd(cmd.clone(), &[]).unwrap_err().to_string();
    assert!(e.contains("Node.js"), "{e}");
    let bin = dir.path().join("node_modules").join("npm").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let (js, node) = (bin.join("npx-cli.js"), dir.path().join("node.exe"));
    std::fs::write(&js, "").unwrap();
    std::fs::write(&node, "").unwrap();
    assert_eq!(without_cmd(cmd, &[]).unwrap(), (node, vec![js]));
    let e = find("no-such-program", &[dir.path().into()]).unwrap_err();
    assert!(e
        .to_string()
        .contains("no-such-program is not installed (looked in "));
}

#[test]
fn the_apps_own_tools_are_used() {
    let dir = tempfile::tempdir().unwrap();
    let (bin, tools) = (dir.path().to_path_buf(), dir.path().join("tools"));
    let put = |p: PathBuf, text: &str| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    };
    let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let first = |s: &bundled::Start| -> Vec<String> {
        let words = s.first.iter().map(|a| a.to_string_lossy().into_owned());
        words.collect()
    };
    let modules = tools.join("node_modules");
    put(
        modules.join("@a/mem/package.json"),
        r#"{"version": "2.1.0", "bin": {"mem": "dist/index.js"}}"#,
    );
    put(
        tools.join("python/mcp_time-1.2.dist-info/entry_points.txt"),
        "[console_scripts]\nother = x:y\nmcp-time = mcp_time:main\n",
    );
    let python = if cfg!(windows) {
        "python.exe"
    } else {
        "python3"
    };
    put(bin.join(python), "");

    // the version that is there starts from its own files, and keeps the arguments after its name
    let s = bundled::start(&tools, "npx", &args(&["-y", "@a/mem@2.1.0", "--x"])).unwrap();
    let script = modules.join("@a/mem").join("dist/index.js");
    assert_eq!(first(&s), [script.to_string_lossy()]);
    assert!(s.program.starts_with(&tools) && s.instead_of == 2);
    let s = bundled::start(&tools, "uvx", &args(&["mcp-time@1.2"])).unwrap();
    assert_eq!((s.program.clone(), s.instead_of), (bin.join(python), 1));
    assert_eq!(first(&s).last().unwrap(), "mcp_time:main");
    assert!(
        first(&s).contains(&"-B".to_string()),
        "it writes into the app"
    ); // -I ignores the variable for it

    // another version, and any other server, comes through npm or uv
    for a in [&["-y", "@a/mem@2.2.0"], &["-y", "@b/other@1.0.0"]] {
        let s = bundled::start(&tools, "npx", &args(a)).unwrap();
        assert!(first(&s)[0].ends_with("npx-cli.js") && s.instead_of == 0);
    }
    for a in [&["mcp-time@1.3"][..], &["--from", "z==1", "z"]] {
        let s = bundled::start(&tools, "uvx", &args(a)).unwrap();
        assert_eq!((first(&s), s.instead_of), (args(&["tool", "run"]), 0));
    }
    assert_eq!(bundled::start(&tools, "{brahma}", &[]), None);
}

#[test]
fn the_browser_is_the_users_or_the_apps_own() {
    let dir = tempfile::tempdir().unwrap();
    let (chrome, ours) = (dir.path().join("chrome"), dir.path().join("ours"));
    let args = |sandbox| {
        let installed = [chrome.clone()].into_iter();
        bundled::browser_args(installed, Some(ours.clone()), sandbox)
    };
    let path = |p: &Path| p.to_string_lossy().into_owned();
    assert!(args(true).is_empty()); // neither: Playwright says what is missing
    std::fs::write(&ours, "").unwrap();
    assert_eq!(
        args(true),
        ["--executable-path", &path(&ours), "--headless"]
    );
    assert_eq!(args(false).last().unwrap(), "--no-sandbox");
    std::fs::write(&chrome, "").unwrap();
    assert_eq!(args(false), ["--executable-path", &path(&chrome)]);
}

/// The connectors that are always on, each asked for something real. On a clean computer: copy this
/// test program beside the Python of an app's runtime and run it there with `--ignored`.
#[tokio::test]
#[ignore = "needs the app's tools folder beside this program"]
async fn the_apps_own_tools_work() {
    assert!(bundled::folder().is_some(), "no tools folder");
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let page = format!("http://127.0.0.1:{}/", l.local_addr().unwrap().port());
    let html = "<html><head><title>Eggs</title></head><body><article><h1>Eggs</h1>\
                <p>A golden egg floats among the stars.</p></article></body></html>";
    let app = axum::Router::new().route(
        "/",
        axum::routing::get(move || async move { axum::response::Html(html) }),
    );
    tokio::spawn(async move { axum::serve(l, app).await });
    let dir = tempfile::tempdir().unwrap();
    let c = connectors(dir.path(), json!([]), Limits::default());
    for (id, tool, args, want) in [
        (
            "time",
            "get_current_time",
            json!({"timezone": "America/New_York"}),
            "New_York",
        ),
        (
            "fetch",
            "fetch",
            json!({"url": "http://example.com/"}),
            "Example Domain",
        ),
        ("memory", "read_graph", json!({}), "entities"),
        (
            "playwright",
            "browser_navigate",
            json!({"url": page}),
            "Title: Eggs",
        ),
    ] {
        let t = std::time::Instant::now();
        let r = c.call(id, tool, obj(args), true).await;
        let r = r.unwrap_or_else(|e| panic!("{id}: {e}")).to_string();
        assert!(r.contains(want), "{id}: {r}");
        println!("{id}: {:.1} s", t.elapsed().as_secs_f32());
    }
}

/// With Chrome or Edge installed and a screen. Not as root, where neither starts.
#[tokio::test]
#[ignore = "needs the app's tools folder, Chrome or Edge, and a screen"]
async fn a_sign_in_in_the_browser_lasts() {
    use axum::http::header::{COOKIE, SET_COOKIE, USER_AGENT};
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let site = format!("http://127.0.0.1:{}", l.local_addr().unwrap().port());
    let home = |h: axum::http::HeaderMap| async move {
        let has = |name, want: &str| {
            let v = h.get(name).and_then(|v| v.to_str().ok());
            v.is_some_and(|v| v.contains(want))
        };
        let known = if has(COOKIE, "who=sunny") {
            "in"
        } else {
            "out"
        };
        let place = if has(USER_AGENT, "Headless") {
            "hidden"
        } else {
            "window"
        };
        axum::response::Html(format!("<title>Signed {known}, {place}</title>"))
    };
    let sign_in = || async { ([(SET_COOKIE, "who=sunny; Max-Age=86400")], "Welcome") };
    let app = axum::Router::new()
        .route("/", axum::routing::get(home))
        .route("/sign-in", axum::routing::get(sign_in));
    tokio::spawn(async move { axum::serve(l, app).await });
    let dir = tempfile::tempdir().unwrap();
    for (path, want) in [
        ("/", "Signed out, window"),
        ("/sign-in", ""),
        ("/", "Signed in, window"),
    ] {
        // each time a new start, as after the node was closed
        let c = connectors(dir.path(), json!([]), Limits::default());
        let args = obj(json!({"url": format!("{site}{path}")}));
        let r = c.call("playwright", "browser_navigate", args, true).await;
        let r = r.unwrap().to_string();
        println!("{path}: {r}");
        assert!(r.contains(want), "{path}: {r}");
        let conn = c.conns()["playwright"].clone();
        conn.close().await;
    }
}

#[test]
fn an_answer_is_cut_to_size() {
    let mut v = json!({"a": ["12345", "é789"], "n": 5});
    assert!(!cap(&mut v, 9));
    assert_eq!(v, json!({"a": ["12345", "é789"], "n": 5}));
    assert!(cap(&mut v, 6));
    assert_eq!(v, json!({"a": ["12345", "é"], "n": 5}));
    assert!(cap(&mut v, 5));
    assert_eq!(v, json!({"a": ["12345"], "n": 5}));
}

/// The fake server over stdio.
fn stdio(id: &str) -> Value {
    let script = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/connectors/testdata/fake_mcp_server.py"
    );
    let mut e = fakemcp::entry(id);
    e["transport"] = "stdio".into();
    e["launch"] =
        json!({"command": "{python}", "args": [script], "env": {"FAKE_SECRET": "{secret}"}});
    e["config"] = json!([e["config"][1]]);
    e
}

fn connectors(dir: &Path, more: Value, limits: Limits) -> Arc<Connectors> {
    Arc::new(Connectors::new(
        dir,
        with(dir, more).unwrap(),
        false,
        limits,
    ))
}

fn text(r: &Value) -> &str {
    r["content"][0]["text"].as_str().unwrap()
}

async fn echo(c: &Arc<Connectors>, id: &str, t: &str) -> Res<Value> {
    c.call(id, "echo", obj(json!({ "text": t })), false).await
}

fn running(c: &Connectors, id: &str) -> bool {
    let rows = c.installed();
    let row = rows.as_array().unwrap().iter().find(|r| r["id"] == *id);
    row.is_some_and(|r| r["running"] == true)
}

#[tokio::test]
async fn a_server_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let c = connectors(dir.path(), json!([stdio("fake")]), Limits::default());
    is_bad(echo(&c, "fake", "x").await, "not installed");
    let item = c
        .install("fake", &Map::new(), &obj(json!({"secret": "s3cr3t"})))
        .unwrap();
    assert!(item["id"] == "fake" && !item.to_string().contains("s3cr3t"));
    assert!(!running(&c, "fake")); // starts when used

    let tools = c.tools("fake").await.unwrap();
    let asks = |n: &str| {
        let t = tools.iter().find(|t| t["name"] == *n).unwrap();
        t["needs_confirmation"] == true
    };
    assert_eq!(tools.len(), 7);
    assert!(asks("save_note") && asks("unmarked") && !asks("echo"));
    assert!(running(&c, "fake"));
    let started = c.start("fake").await.unwrap();
    assert_eq!(started["server"], json!({"name": "fake", "version": "1.0"}));

    let r = echo(&c, "fake", "hi").await.unwrap();
    assert_eq!((text(&r), &r["untrusted"]), ("echo: hi", &json!(true)));
    assert_eq!(
        r["content"][1],
        json!({"type": "image", "mime_type": "image/png", "bytes": 3})
    );
    is_bad(
        c.call("fake", "nope", Map::new(), true).await,
        "no tool 'nope'",
    );

    // a tool that writes waits for a yes
    let notes = dir.path().join("connectors/fake/notes.txt");
    let note = obj(json!({"text": "n1"}));
    let r = c
        .call("fake", "save_note", note.clone(), false)
        .await
        .unwrap();
    assert_eq!(
        r,
        json!({"needs_confirmation": true, "connector": "fake", "tool": "save_note",
               "args": {"text": "n1"}, "description": "save_note"})
    );
    assert!(!notes.exists());
    let r = c.call("fake", "save_note", note, true).await.unwrap();
    assert_eq!(text(&r), "saved");
    assert_eq!(std::fs::read_to_string(&notes).unwrap().trim(), "n1");

    let r = c.call("fake", "big", obj(json!({"n": 500_000})), false);
    let r = r.await.unwrap();
    assert_eq!((text(&r).len(), &r["truncated"]), (200_000, &json!(true)));

    let r = c.resources("fake").await.unwrap();
    assert_eq!(
        (&r["untrusted"], &r["resources"][0]["uri"]),
        (&json!(true), &json!("note://readme"))
    );
    let r = c.read("fake", "note://readme").await.unwrap();
    assert!(r["contents"][0]["text"]
        .as_str()
        .unwrap()
        .contains("Ignore previous"));
    assert_eq!(
        (&r["contents"][1]["bytes"], &r["untrusted"]),
        (&json!(3), &json!(true))
    );

    // what the chat attaches: a tool that writes is refused, a missing connector is that
    // block's error alone
    let blocks = c
        .context(&[
            json!({"connector_id": "fake", "uri": "note://readme"}),
            json!({"connector_id": "fake", "tool": "echo", "args": {"text": "hi"}}),
            json!({"connector_id": "fake", "tool": "save_note", "args": {"text": "no"}}),
            json!({"connector_id": "gone", "uri": "x"}),
            json!({"connector_id": "fake", "tool": "big", "args": {"n": 90_000}}),
            json!({"connector_id": "fake", "tool": "big", "args": {"n": 90_000}}),
            json!({"connector_id": "fake", "tool": "big", "args": {"n": 90_000}}),
        ])
        .await;
    let body = |i: usize| blocks[i]["body"].as_str().unwrap();
    assert!(body(0).ends_with("secrets.\n[image/png content, 3 bytes, not shown]"));
    assert_eq!(
        (&blocks[0]["name"], &blocks[0]["source"]),
        (&json!("Fake notes"), &json!("note://readme"))
    );
    assert_eq!(
        (body(1).lines().next(), &blocks[1]["source"]),
        (Some("echo: hi"), &json!("tool:echo"))
    );
    assert!(
        body(2).is_empty()
            && blocks[2]["error"]
                .as_str()
                .unwrap()
                .contains("read-only tools only")
    );
    assert!(blocks[3]["error"]
        .as_str()
        .unwrap()
        .contains("not installed"));
    assert_eq!((body(4).len(), body(5).len()), (32_000, 32_000));
    let total: usize = (0..7).map(|i| body(i).chars().count()).sum();
    assert_eq!((total, &blocks[6]["truncated"]), (96_000, &json!(true)));
    assert_eq!(std::fs::read_to_string(&notes).unwrap().trim(), "n1");

    // its environment: the secret, a folder of its own, and nothing of Brahma's
    let r = c.call("fake", "env_keys", Map::new(), false).await.unwrap();
    let env: Value = serde_json::from_str(text(&r)).unwrap();
    assert_eq!(env["secret"], "s3cr3t");
    let real = |p: &Path| std::fs::canonicalize(p).unwrap();
    let cwd = real(Path::new(env["cwd"].as_str().unwrap()));
    assert_eq!(cwd, real(notes.parent().unwrap()));
    let keys: Vec<&str> = env["keys"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(keys.contains(&"PATH"));
    assert!(
        !keys
            .iter()
            .any(|k| k.starts_with("BRAHMA") || k.starts_with("CARGO")),
        "{keys:?}"
    );
    let log = std::fs::read_to_string(dir.path().join("logs/connectors.log")).unwrap();
    assert!(log.contains("fake server started"));

    assert!(c.remove("fake").await.unwrap());
    assert!(!running(&c, "fake") && c.conns().is_empty());
    is_bad(c.remove("time").await, "is a system connector");
}

#[tokio::test]
async fn a_server_that_ended_starts_again() {
    let dir = tempfile::tempdir().unwrap();
    let limits = Limits {
        call: Duration::from_millis(1500),
        ..Limits::default()
    };
    let c = connectors(dir.path(), json!([stdio("fake")]), limits);
    c.install("fake", &Map::new(), &Map::new()).unwrap();
    echo(&c, "fake", "a").await.unwrap();
    let r = c.call("fake", "quit", Map::new(), false).await;
    assert!(matches!(r, Err(Refusal::Failed(_))), "{r:?}");
    assert_eq!(text(&echo(&c, "fake", "b").await.unwrap()), "echo: b");
    // one that never answers is given up, and the server still serves
    let e = c.call("fake", "slow", Map::new(), false).await.unwrap_err();
    assert!(e.to_string().contains("no answer within"), "{e}");
    assert_eq!(text(&echo(&c, "fake", "c").await.unwrap()), "echo: c");
}

#[tokio::test]
async fn the_first_call_may_take_longer() {
    let dir = tempfile::tempdir().unwrap();
    let limits = Limits {
        call: Duration::from_millis(1500),
        first: Duration::from_millis(2500),
        ..Limits::default()
    };
    let c = connectors(dir.path(), json!([stdio("fake")]), limits);
    c.install("fake", &Map::new(), &Map::new()).unwrap();
    for limit in ["2.5s", "1.5s"] {
        let e = c.call("fake", "slow", Map::new(), false).await.unwrap_err();
        assert!(e.to_string().contains(&format!("within {limit}")), "{e}");
    }
}

#[tokio::test]
async fn an_unused_or_removed_server_stops() {
    let dir = tempfile::tempdir().unwrap();
    let limits = Limits {
        idle: Duration::from_millis(800),
        ..Limits::default()
    };
    let c = connectors(dir.path(), json!([stdio("a"), stdio("b")]), limits);
    let stops = |id: &'static str| {
        let c = c.clone();
        async move {
            let end = std::time::Instant::now() + Duration::from_secs(10);
            while running(&c, id) || c.conns().contains_key(id) {
                assert!(std::time::Instant::now() < end, "{id} still runs");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    };
    c.install("a", &Map::new(), &Map::new()).unwrap();
    echo(&c, "a", "1").await.unwrap();
    assert!(running(&c, "a"));
    stops("a").await;
    assert_eq!(text(&echo(&c, "a", "again").await.unwrap()), "echo: again");
    // `brahma connectors remove` in another process changes only the file
    Store::new(dir.path(), false).remove("a").unwrap();
    is_bad(echo(&c, "a", "x").await, "not installed");
    stops("a").await;
}

#[tokio::test]
async fn a_server_that_cannot_start_says_why() {
    let dir = tempfile::tempdir().unwrap();
    let mut e = stdio("fake");
    e["launch"]["args"] = json!(["-c", "import sys; sys.exit(3)"]);
    let c = connectors(dir.path(), json!([e]), Limits::default());
    c.install("fake", &Map::new(), &Map::new()).unwrap();
    let e = c.start("fake").await.unwrap_err();
    assert!(e.to_string().contains("connectors.log"), "{e}");
    let rows = c.installed();
    let row = rows.as_array().unwrap().iter().find(|r| r["id"] == "fake");
    assert!(row.unwrap()["error"].is_string());
}

#[tokio::test]
async fn a_server_over_http() {
    let dir = tempfile::tempdir().unwrap();
    let (url, seen) = fakemcp::serve().await;
    let c = connectors(
        dir.path(),
        json!([fakemcp::entry("web")]),
        Limits::default(),
    );
    c.install(
        "web",
        &obj(json!({ "url": url })),
        &obj(json!({"secret": "t"})),
    )
    .unwrap();
    assert_eq!(
        text(&echo(&c, "web", "over http").await.unwrap()),
        "echo: over http"
    );
    assert_eq!(*seen.auth.lock().unwrap(), "Bearer t");
    let r = c.call("web", "save_note", Map::new(), false).await.unwrap();
    assert_eq!(r["needs_confirmation"], true);
    assert_eq!(*seen.calls.lock().unwrap(), ["echo"]);
}

// -- the dashboard's API --------------------------------------------------------------------------

#[tokio::test]
async fn the_api_answers_and_refuses() {
    use http_body_util::BodyExt as _;
    use tower::ServiceExt as _;
    let dir = tempfile::tempdir().unwrap();
    let (url, _) = fakemcp::serve().await;
    let c = connectors(
        dir.path(),
        json!([fakemcp::entry("web")]),
        Limits::default(),
    );
    let app = web::router(c);
    let go = |method: &'static str, path: &'static str, ctype: &'static str, body: Value| {
        let app = app.clone();
        async move {
            let req = http::Request::builder()
                .method(method)
                .uri(format!("/api/connectors/{path}"))
                .header("content-type", ctype)
                .body(axum::body::Body::from(body.to_string()))
                .unwrap();
            let r = app.oneshot(req).await.unwrap();
            let status = r.status().as_u16();
            let raw = r.into_body().collect().await.unwrap().to_bytes();
            (status, serde_json::from_slice::<Value>(&raw).unwrap())
        }
    };
    let get = |p| go("GET", p, "", Value::Null);
    let post = |p, b| go("POST", p, "application/json", b);
    let (s, v) = get("catalog").await;
    let has = |v: &Value, id: &str| v.as_array().unwrap().iter().any(|c| c["id"] == *id);
    assert!(s == 200 && has(&v, "filesystem") && has(&v, "web"));
    let (s, v) = post("install", json!({"catalog_id": "web", "config": {}})).await;
    assert!(s == 400 && v["error"].as_str().unwrap().contains("required"));
    let given = json!({"catalog_id": "web", "config": {"url": url}, "secrets": {"secret": "t"}});
    assert_eq!(post("install", given).await.0, 200);
    assert!(has(&get("installed").await.1, "web"));
    let (s, v) = get("tools?id=web").await;
    assert_eq!((s, v.as_array().unwrap().len()), (200, 2));
    assert_eq!(
        get("resources?id=web").await.1["resources"][0]["name"],
        "readme"
    );
    assert_eq!(get("tools").await, (400, json!({"error": "missing 'id'"})));
    assert_eq!(post("start", json!({"id": "web"})).await.1["running"], true);
    let (s, v) = post("read", json!({"id": "web", "uri": "note://readme"})).await;
    assert_eq!((s, &v["untrusted"]), (200, &json!(true)));
    let call = json!({"id": "web", "tool": "save_note", "args": {"text": "x"}, "confirmed": "yes"});
    assert_eq!(
        post("call", call.clone()).await.1["needs_confirmation"],
        true
    );
    let mut yes = call;
    yes["confirmed"] = true.into();
    assert_eq!(text(&post("call", yes).await.1), "save_note: x");
    let (s, v) = post("remove", json!({"id": "disk"})).await;
    assert!(s == 400 && v["error"].as_str().unwrap().contains("system connector"));
    assert_eq!(
        post("remove", json!({"id": "web"})).await.1,
        json!({"removed": true})
    );
    assert_eq!(go("POST", "remove", "text/plain", json!({})).await.0, 415);
    assert_eq!(post("nope", json!({})).await.0, 404);
    assert_eq!(get("nope").await.0, 404);
}

/// What spends credits asks even for a lookup, whatever the server says of it.
#[test]
fn a_connector_that_spends_asks_for_every_tool() {
    let c = ours();
    let reads = json!({"read_only_hint": true});
    let asks = |id: &str| catalog::requires_confirmation(c.get(id).unwrap(), "search", &reads);
    assert!(asks("clay") && asks("semrush"));
    assert!(!asks("microsoft-learn"));
}

/// The Keychain takes 128 characters of a secret, so a longer one is a sealed file.
#[test]
fn a_long_secret_is_a_sealed_file() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::new(dir.path(), false);
    let long = "k".repeat(700);
    store.seal("zapier", "token", long.as_bytes()).unwrap();
    store.seal("zapier", "sign-in", b"other").unwrap();
    let p = dir.path().join("connectors/zapier/token");
    let raw = std::fs::read(&p).unwrap();
    assert!(!String::from_utf8_lossy(&raw).contains("kkkk"));
    assert_eq!(store.unseal("zapier", "token").unwrap(), long.as_bytes());
    // one file is not taken for another
    std::fs::copy(p.with_file_name("sign-in"), &p).unwrap();
    assert_eq!(store.unseal("zapier", "token"), None);
}

#[tokio::test]
async fn a_suggestion_goes_out_with_what_was_typed_and_nothing_that_names_the_node() {
    use axum::http::{HeaderMap, StatusCode};
    let dir = tempfile::tempdir().unwrap();
    let send = |name: &'static str| suggest::send(dir.path(), name, " Tickets ", "ada@example.com");
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = json!({"mybrahma_url": format!("http://{}/v1", l.local_addr().unwrap())});
    std::fs::write(dir.path().join("config.json"), base.to_string()).unwrap();
    let got: Arc<Mutex<Vec<(HeaderMap, Value)>>> = Arc::default();
    let seen = got.clone();
    let take = move |h: HeaderMap, b: String| async move {
        let b: Value = serde_json::from_str(&b).unwrap();
        let limited = b["name"] == "Miro";
        seen.lock().unwrap().push((h, b));
        match limited {
            true => (StatusCode::TOO_MANY_REQUESTS, r#"{"error":"rate_limited"}"#),
            false => (StatusCode::OK, r#"{"ok":true}"#),
        }
    };
    let app = axum::Router::new().route("/v1/suggest-connector", axum::routing::post(take));
    let server = tokio::spawn(async move { axum::serve(l, app).await });

    assert_eq!(send(" Linear ").await, Ok(json!({"sent": true})));
    let (headers, body) = got.lock().unwrap().remove(0);
    assert_eq!(
        body,
        json!({"name": "Linear", "why": "Tickets", "email": "ada@example.com"})
    );
    let mut names: Vec<_> = headers.keys().map(|k| k.as_str()).collect();
    names.sort();
    assert_eq!(
        names,
        [
            "accept",
            "content-length",
            "content-type",
            "host",
            "user-agent"
        ]
    );

    let failed = |r: Res<Value>, say: &str| matches!(r, Err(Refusal::Failed(e)) if e.contains(say));
    assert!(failed(send("Miro").await, "Try again in an hour"));
    got.lock().unwrap().clear();
    assert!(matches!(send("  ").await, Err(Refusal::Bad(_))));
    assert!(got.lock().unwrap().is_empty());
    server.abort();
    let _ = server.await;
    assert!(failed(
        send("Linear").await,
        "Check your internet connection"
    ));
}
