// SPDX-License-Identifier: AGPL-3.0-only
//! The chat's tools on real files in a temporary folder, with the real sandbox where this machine
//! has one and the connector tests' fake MCP server.

use super::*;
use crate::connectors::files::tests::{docx, in_process};
use crate::connectors::{catalog::Catalog, Limits};
use serde_json::Map;

struct Here {
    home: tempfile::TempDir,
    _dir: tempfile::TempDir,
    folder: PathBuf,
    rt: tokio::runtime::Runtime,
    stop: Stop,
}

fn here() -> Here {
    let dir = tempfile::tempdir().unwrap();
    let folder = real(dir.path()).unwrap();
    std::fs::write(folder.join("notes.txt"), "milk\neggs\n").unwrap();
    Here {
        home: tempfile::tempdir().unwrap(),
        _dir: dir,
        folder,
        rt: tokio::runtime::Runtime::new().unwrap(),
        stop: Stop::default(),
    }
}

impl Here {
    fn connectors(&self, more: Value) -> Arc<Connectors> {
        let extra = self.home.path().join("extra.json");
        std::fs::write(&extra, json!({ "connectors": more }).to_string()).unwrap();
        let catalog = Catalog::load(Some(&extra)).unwrap();
        let all = Connectors::new(self.home.path(), catalog, false, Limits::default());
        Arc::new(all)
    }

    fn toolbox(&self, folder: bool, all: Arc<Connectors>, hands: Option<Arc<Hands>>) -> Toolbox {
        let folder = folder.then(|| self.folder.clone());
        let handle = self.rt.handle().clone();
        Toolbox::new(
            self.home.path(),
            folder,
            all,
            handle,
            hands,
            self.stop.clone(),
        )
    }

    fn files(&self) -> Toolbox {
        self.toolbox(true, self.connectors(json!([])), None)
    }

    fn write(&self, rel: &str, data: impl AsRef<[u8]>) {
        let p = self.folder.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, data).unwrap();
    }

    fn read(&self, rel: &str) -> String {
        std::fs::read_to_string(self.folder.join(rel)).unwrap()
    }
}

fn plan(b: &mut Toolbox, name: &str, args: Value) -> Result<Plan, Miss> {
    b.plan(name, args.as_object().unwrap())
}

fn run(b: &mut Toolbox, name: &str, args: Value) -> Out {
    let p = plan(b, name, args)?;
    b.run(&p)
}

/// Why it was refused: nobody is asked, and nothing is done.
fn refused(b: &mut Toolbox, name: &str, args: Value) -> String {
    match plan(b, name, args) {
        Err(Miss::Say(why)) => why,
        other => panic!("{other:?}"),
    }
}

fn why(r: Out) -> String {
    match r {
        Err(Miss::Say(why)) => why,
        other => panic!("{other:?}"),
    }
}

#[test]
fn read_then_edit_and_write() {
    let h = here();
    let mut b = h.files();
    let edit = json!({"path": "notes.txt", "old": "eggs", "new": "bread"});
    assert!(refused(&mut b, "edit_file", edit.clone()).contains("read_file first"));
    let p = plan(&mut b, "read_file", json!({"path": "notes.txt"})).unwrap();
    let file = h.folder.join("notes.txt");
    assert_eq!(
        (p.title.as_str(), p.kind.as_str()),
        ("Read notes.txt", permit::READ_FILES)
    );
    assert!(p.scope.as_ref() == Some(&file) && p.touches.is_none() && p.diff.is_none());
    assert_eq!(b.run(&p).unwrap(), "    1  milk\n    2  eggs");
    let p = plan(&mut b, "edit_file", edit).unwrap();
    assert_eq!(
        (p.title.as_str(), p.kind.as_str()),
        ("Edit notes.txt", permit::WRITE_FILES)
    );
    assert!(p.detail.contains("-eggs\n+bread\n") && p.diff.as_ref() == Some(&p.detail));
    assert_eq!(p.touches, Some(file));
    assert_eq!(h.read("notes.txt"), "milk\neggs\n", "a plan does nothing");
    assert_eq!(b.run(&p).unwrap(), "edited notes.txt");
    assert_eq!(h.read("notes.txt"), "milk\nbread\n");
    let twice = json!({"path": "notes.txt", "old": "\n", "new": ""});
    assert!(refused(&mut b, "edit_file", twice).contains("found 2 times"));
    // git is not needed, and a .gitignore says nothing here
    h.write(".gitignore", "new/\n");
    let list = json!({"path": "new/list.txt", "content": "a\r\n"});
    let p = plan(&mut b, "write_file", list.clone()).unwrap();
    assert_eq!(p.title, "Create new/list.txt");
    assert_eq!(b.run(&p).unwrap(), "created new/list.txt");
    assert!(why(b.run(&p)).contains("is there now"));
    assert_eq!(
        plan(&mut b, "write_file", list).unwrap().title,
        "Rewrite new/list.txt"
    );
    assert_eq!(h.read("new/list.txt"), "a\r\n");
    let gone = json!({"path": "new/list.txt"});
    let p = plan(&mut b, "delete_file", gone.clone()).unwrap();
    assert_eq!(p.kind, permit::DELETE);
    assert_eq!(b.run(&p).unwrap(), "deleted new/list.txt");
    assert!(refused(&mut b, "delete_file", gone).contains("no such file"));
}

#[test]
fn a_windows_file_keeps_its_line_ends() {
    let h = here();
    h.write("w.txt", "one\r\ntwo\r\nthree\r\n");
    let mut b = h.files();
    run(&mut b, "read_file", json!({"path": "w.txt"})).unwrap();
    let edit = json!({"path": "w.txt", "old": "one\ntwo", "new": "1\n2"});
    run(&mut b, "edit_file", edit).unwrap();
    assert_eq!(h.read("w.txt"), "1\r\n2\r\nthree\r\n");
}

#[test]
fn a_path_that_starts_with_the_folders_own_name_is_in_the_folder() {
    let h = here();
    let mut b = h.files();
    let name = h.folder.file_name().unwrap().to_str().unwrap().to_string();
    let hello = json!({"path": format!("{name}/hello.txt"), "content": "hi"});
    assert_eq!(
        plan(&mut b, "write_file", hello.clone())
            .unwrap()
            .target
            .as_deref(),
        Some("hello.txt")
    );
    run(&mut b, "write_file", hello.clone()).unwrap();
    assert_eq!(h.read("hello.txt"), "hi");
    assert!(!h.folder.join(&name).exists());
    for path in [name.clone(), format!("./{name}/"), format!("{name}//.")] {
        let out = run(&mut b, "list_files", json!({ "path": path })).unwrap();
        assert!(out.contains("hello.txt"), "{path}: {out}");
    }
    // the rules are those of the file it means, and a longer name is another one
    let e = refused(
        &mut b,
        "write_file",
        json!({"path": format!("{name}/.env"), "content": "x"}),
    );
    assert!(e.contains("never read or changed"), "{e}");
    refused(
        &mut b,
        "read_file",
        json!({"path": format!("{name}/../../x")}),
    );
    let near = json!({"path": format!("{name}s/a.txt"), "content": "x"});
    run(&mut b, "write_file", near).unwrap();
    assert_eq!(h.read(&format!("{name}s/a.txt")), "x");
    // a folder of that name inside it is the one meant
    h.write(&format!("{name}/old.txt"), "x");
    run(&mut b, "write_file", hello).unwrap();
    assert_eq!(h.read(&format!("{name}/hello.txt")), "hi");
}

#[test]
fn paths_that_leave_the_folder_and_secret_files() {
    let h = here();
    let other = tempfile::tempdir().unwrap();
    let outside = other.path().join("outside.txt");
    std::fs::write(&outside, "private").unwrap();
    for name in [".env", "server.key", "sub/.git/config"] {
        h.write(name, "TOP-SECRET eggs");
    }
    let mut b = h.files();
    let mut bad = vec!["../outside.txt", outside.to_str().unwrap()];
    let mut never = vec![".env", "server.key", ".ENV", "sub/.git/config"];
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&outside, h.folder.join("link.txt")).unwrap();
        symlink(other.path(), h.folder.join("dir")).unwrap();
        symlink(".env", h.folder.join("plain.txt")).unwrap();
        bad.extend(["link.txt", "dir/outside.txt", "dir/new.txt"]);
        never.push("plain.txt");
    }
    for path in bad.iter().chain(&never) {
        for tool in ["read_file", "write_file", "delete_file", "list_files"] {
            let e = refused(&mut b, tool, json!({"path": path, "content": "x"}));
            assert!(!e.contains("project"), "{e}");
            let want = if never.contains(path) {
                "never read"
            } else {
                "folder"
            };
            assert!(
                e.contains(want) || e.contains("project root"),
                "{path}: {e}"
            );
        }
    }
    for path in ["AGENTS.md", ".brahma/x", ".kiro/x"] {
        let e = refused(&mut b, "write_file", json!({"path": path, "content": "x"}));
        assert!(e.contains("only the owner"), "{path}: {e}");
    }
    assert!(refused(&mut b, "write_file", json!({"path": ".", "content": ""})).contains("folder"));
    assert!(refused(&mut b, "fly", json!({})).contains("no tool"));
    assert_eq!(std::fs::read_to_string(&outside).unwrap(), "private");
    let found = run(&mut b, "search_files", json!({"text": "EGGS"})).unwrap();
    assert_eq!(found, "notes.txt:2:eggs");
    let found = run(&mut b, "search_files", json!({"text": "note"})).unwrap();
    assert_eq!(found, "notes.txt");
    let named = json!({"text": "EGGS", "path": "notes.txt"}); // one file, not a folder
    assert_eq!(run(&mut b, "search_files", named).unwrap(), "notes.txt:2:eggs");
    let listed = run(&mut b, "list_files", json!({})).unwrap();
    assert!(
        listed.contains("notes.txt\n") && listed.contains("sub/"),
        "{listed}"
    );
    assert!(!listed.contains(".env") && !listed.contains("server.key"));
}

#[test]
fn documents_are_read_and_searched_but_never_written() {
    let h = here();
    h.write("sub/Offer.DOCX", docx("The rent is due"));
    h.write("a/broken.pdf", "%PDF-1.4 rent");
    let mut b = h.files();
    b.docs = in_process();
    let offer = json!({"path": "sub/Offer.DOCX"});
    let read = run(&mut b, "read_file", offer.clone()).unwrap();
    assert_eq!(read, "    1  The rent is due");
    let past = json!({"path": "sub/Offer.DOCX", "start": 5});
    let read = run(&mut b, "read_file", past).unwrap();
    assert!(read.contains("of 1]"), "{read}");
    let e = why(run(&mut b, "read_file", json!({"path": "a/broken.pdf"})));
    assert!(e.starts_with("a/broken.pdf: "), "{e}");
    h.write("rent.txt", "RENT 900");
    let found = run(&mut b, "search_files", json!({"text": "rent"})).unwrap();
    assert_eq!(
        found,
        "rent.txt\nrent.txt:1:RENT 900\nsub/Offer.DOCX:1:The rent is due\n\
         [1 documents could not be searched]"
    );
    let edit = json!({"path": "sub/Offer.DOCX", "old": "due", "new": "paid"});
    for (tool, args) in [
        ("edit_file", edit),
        (
            "write_file",
            json!({"path": "sub/Offer.DOCX", "content": "x"}),
        ),
        ("write_file", json!({"path": "new.pdf", "content": "x"})),
    ] {
        let e = refused(&mut b, tool, args);
        assert!(e.contains("only text files"), "{tool}: {e}");
    }
    assert!(plan(&mut b, "delete_file", offer).is_ok());
}

#[test]
fn a_3d_model_is_measured_and_can_be_written() {
    let h = here();
    let mut b = h.files();
    b.docs = in_process();
    let obj = "v 0 0 0\nv 30 0 0\nv 0 20 0\nv 0 0 10\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n";
    h.write("Wedge.OBJ", obj);
    let read = run(&mut b, "read_file", json!({"path": "Wedge.OBJ"})).unwrap();
    assert!(read.contains("Size: 30 x 20 x 10"), "{read}");
    let made = json!({"path": "new.obj", "content": obj});
    assert!(plan(&mut b, "write_file", made).is_ok());
    // a file of that name that holds something else is its text
    h.write("notes.obj", "only words");
    let read = run(&mut b, "read_file", json!({"path": "notes.obj"})).unwrap();
    assert_eq!(read, "    1  only words");
}

#[cfg(unix)]
#[test]
fn a_document_swapped_for_a_link_is_not_read() {
    let h = here();
    let other = tempfile::tempdir().unwrap();
    std::fs::write(other.path().join("o.docx"), docx("private")).unwrap();
    h.write("a.docx", docx("mine"));
    let mut b = h.files();
    b.docs = in_process();
    let p = plan(&mut b, "read_file", json!({"path": "a.docx"})).unwrap();
    std::fs::remove_file(h.folder.join("a.docx")).unwrap();
    std::os::unix::fs::symlink(other.path().join("o.docx"), h.folder.join("a.docx")).unwrap();
    let e = why(b.run(&p));
    assert!(!e.contains("private"), "{e}");
}

#[cfg(unix)]
#[test]
fn a_link_swapped_in_while_the_question_waits_is_not_followed() {
    let h = here();
    let other = tempfile::tempdir().unwrap();
    let outside = other.path().join("o.txt");
    std::fs::write(&outside, "keep").unwrap();
    let mut b = h.files();
    let p = plan(
        &mut b,
        "write_file",
        json!({"path": "notes.txt", "content": "x"}),
    )
    .unwrap();
    std::fs::remove_file(h.folder.join("notes.txt")).unwrap();
    std::os::unix::fs::symlink(&outside, h.folder.join("notes.txt")).unwrap();
    why(b.run(&p));
    assert_eq!(std::fs::read_to_string(&outside).unwrap(), "keep");
}

#[test]
fn a_search_stops_at_its_limit_and_at_stop() {
    let h = here();
    for n in 0..SEARCH_MAX + 5 {
        h.write(&format!("many/f{n:03}"), "x");
    }
    h.write("node_modules/f", "x");
    let mut b = h.files();
    let out = run(&mut b, "search_files", json!({"text": "f"})).unwrap();
    assert!(out.starts_with("many/f000\n") && out.ends_with("a longer text]"));
    assert_eq!(out.lines().count(), SEARCH_MAX + 1);
    h.stop.set();
    let out = run(&mut b, "search_files", json!({"text": "f"}));
    assert_eq!(out, Err(Miss::Halt(Halt::Stopped)));
}

#[test]
fn a_folder_with_private_files_cant_be_chosen() {
    let h = here();
    let home = real(h.home.path()).unwrap();
    std::fs::create_dir_all(home.join("agents")).unwrap();
    std::fs::create_dir_all(h.folder.join(".aws")).unwrap();
    let folder = h.folder.to_str().unwrap();
    assert_eq!(check_folder(&home, folder), Ok(h.folder.clone()));
    let agents = home.join("agents");
    let aws = h.folder.join(".aws");
    let up = home.parent().unwrap();
    let top = home.ancestors().last().unwrap(); // "/", or a drive on Windows
    for bad in [&*home, &agents, up, Path::new("~"), top, &aws] {
        let e = check_folder(&home, bad.to_str().unwrap()).unwrap_err();
        assert!(e.contains("private files"), "{}: {e}", bad.display());
    }
    assert!(check_folder(&home, "notes")
        .unwrap_err()
        .contains("full path"));
    let file = h.folder.join("notes.txt");
    assert!(check_folder(&home, file.to_str().unwrap())
        .unwrap_err()
        .contains("not there"));
}

#[cfg(unix)]
#[test]
fn a_command_runs_in_the_folder_and_ends_with_stop() {
    let h = here();
    let mut b = h.files();
    let p = plan(
        &mut b,
        "run_command",
        json!({"command": "cat notes.txt; env; exit 3"}),
    )
    .unwrap();
    assert_eq!(
        (p.kind.as_str(), &p.scope),
        (permit::RUN_COMMANDS, &Some(h.folder.clone()))
    );
    assert_eq!(
        p.detail.contains("has no sandbox"),
        b.sandbox.kind.is_none()
    );
    let out = b.run(&p).unwrap();
    assert!(out.starts_with("exit 3\nmilk\neggs\n"), "{out}");
    // the node's own environment stays here (cargo set this one)
    assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some() && !out.contains("CARGO_"));
    for bad in ["git push", "curl https://x", "pip install x", " "] {
        refused(&mut b, "run_command", json!({ "command": bad }));
    }
    // what was kept from the last command is kept from the next, without another search
    b.kept = Some(Kept::default());
    assert!(run(&mut b, "run_command", json!({"command": "pwd"})).is_ok() && b.kept.is_some());
    // a folder that was too large once is not searched again
    b.no_commands = true;
    refused(&mut b, "run_command", json!({"command": "pwd"}));
    b.no_commands = false;
    b.sandbox = Sandbox::default();
    let p = plan(&mut b, "run_command", json!({"command": "sleep 30"})).unwrap();
    assert!(p.detail.contains("has no sandbox"));
    let (stop, t0) = (h.stop.clone(), Instant::now());
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        stop.set();
    });
    assert_eq!(b.run(&p), Err(Miss::Halt(Halt::Stopped)));
    assert!(t0.elapsed() < Duration::from_secs(5));
}

// -- connectors -----------------------------------------------------------------------------------

/// The connector tests' server.
pub(in crate::agents) fn fake() -> Value {
    let script = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/connectors/testdata/fake_mcp_server.py"
    );
    let mut both = json!([{
        "id": "fake", "name": "Fake notes", "publisher": "tests", "trust": "community",
        "category": "dev", "description": "A fake MCP server for tests.",
        "homepage": "https://example.invalid",
        "package": {"registry": "none", "name": "", "version": ""}, "transport": "stdio",
        "launch": {"command": "{python}", "args": [script], "env": {}}, "config": [],
        "access": {"summary": "Echo and notes.", "writes": true, "write_tools": ["save_note"],
                   "read_only_option": "", "network": "none", "remote_service": null, "notes": ""},
        "discovery": {"mdns": [], "ssdp": [], "ports": [], "fs_types": []}}]);
    // the same server as a search service that needs no account
    let mut web = both[0].clone();
    web["id"] = "seek".into();
    web["name"] = "Seek".into();
    web["access"]["remote_service"] = "Seek Inc".into();
    web["search"] = json!({"tool": "echo", "text": ["text"], "more": {"n": 4}});
    // one whose free searches are used up
    let mut spent = web.clone();
    spent["id"] = "spent".into();
    spent["name"] = "Spent".into();
    spent["search"] = json!({"tool": "no_such_tool", "text": ["text"], "lists": ["also"]});
    both.as_array_mut().unwrap().extend([web, spent]);
    both
}

fn with_fake(h: &Here, folder: bool) -> Toolbox {
    let all = h.connectors(fake());
    all.install("fake", &Map::new(), &Map::new()).unwrap();
    h.toolbox(folder, all, None)
}

#[test]
fn a_connectors_tools_read_freely_and_ask_to_change() {
    let h = here();
    let mut b = with_fake(&h, false);
    b.pick("save this in my fake notes").unwrap();
    let has = |n: &str| b.shown.iter().any(|s| s == n);
    assert!(
        has("fake__echo") && has("fake__save_note") && has("find_tools"),
        "{:?}",
        b.shown
    );
    assert!(b.shown.len() <= SHOWN && !has("read_file"));
    let p = plan(&mut b, "fake__echo", json!({"text": "hi"})).unwrap();
    assert_eq!(
        (p.title.as_str(), p.kind.as_str()),
        ("Fake notes: echo", permit::LOOK_UP)
    );
    assert!(b.run(&p).unwrap().starts_with("echo: hi"));
    let p = plan(&mut b, "fake__save_note", json!({"text": "n1"})).unwrap();
    assert_eq!((p.kind.as_str(), &p.scope), (permit::OTHER, &None));
    assert_eq!(p.target.as_deref(), Some("Fake notes"));
    assert_eq!(p.detail, "{\n \"text\": \"n1\"\n}");
    let notes = h.home.path().join("connectors/fake/notes.txt");
    assert!(!notes.exists());
    assert_eq!(b.run(&p).unwrap(), "saved");
    assert_eq!(std::fs::read_to_string(notes).unwrap(), "n1\n");
    // one that never answers ends with Stop
    let p = plan(&mut b, "fake__slow", json!({})).unwrap();
    let (stop, t0) = (h.stop.clone(), Instant::now());
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        stop.set();
    });
    assert_eq!(b.run(&p), Err(Miss::Halt(Halt::Stopped)));
    assert!(t0.elapsed() < Duration::from_secs(2));
}

#[test]
fn a_tool_is_found_when_it_was_not_offered() {
    let h = here();
    let mut b = with_fake(&h, true);
    b.pick("hello").unwrap();
    assert_eq!(b.shown.len(), SHOWN);
    assert!(!b.shown.contains(&"delete_file".into()) && b.shown[6] == "run_command");
    // what there is, by name
    let find = b.specs().pop().unwrap()["function"]["description"].to_string();
    assert!(find.contains("There are tools for: ") && find.contains("Fake notes"));
    let out = run(&mut b, "find_tools", json!({"query": "fake notes echo"})).unwrap();
    assert!(
        out.starts_with("You can call these now:\n- fake__echo: Fake notes: echo"),
        "{out}"
    );
    assert!(b.shown.contains(&"fake__echo".into()) && b.shown.len() <= SHOWN);
    assert_eq!(b.specs().len(), b.shown.len());
    let out = run(&mut b, "find_tools", json!({"query": "command"})).unwrap();
    assert!(
        out.starts_with("You can call these now:\n- run_command: Run"),
        "{out}"
    );
    let out = run(&mut b, "find_tools", json!({"query": "zebra"})).unwrap();
    assert!(
        out.starts_with("No tool for that.")
            && out.contains("Fake notes")
            && out.contains("what you can't look up"),
        "{out}"
    );
    // one word of six is not a tool for it
    let much = json!({"query": "map directions route distance travel echo"});
    let out = run(&mut b, "find_tools", much).unwrap();
    assert!(out.starts_with("No tool for that."), "{out}");
    b.pick("delete both").unwrap();
    assert_eq!(b.shown[6..], ["delete_file", "find_tools"]);
}

#[test]
fn a_chosen_connector_shows_only_what_it_can_look_up() {
    let h = here();
    let mut b = with_fake(&h, true);
    assert_eq!(b.look_up_with("fake").unwrap(), "Fake notes");
    assert!(b.shown.contains(&"fake__echo".into()));
    // not what changes something, nor any other way out
    let other = |n: &String| n == "fake__save_note" || !n.starts_with("fake__");
    assert!(!b.shown.iter().any(other), "{:?}", b.shown);
    assert!(matches!(b.look_up_with("gone"), Err(Halt::Fail(_))));
}

#[test]
fn the_kind_of_a_connectors_tool() {
    let k = |name: &str, needs: bool, hints: Value| {
        kind_of(&json!({"name": name, "needs_confirmation": needs, "annotations": hints}))
    };
    assert_eq!(k("search_pages", false, json!({})), permit::LOOK_UP);
    assert_eq!(k("send_message", true, json!({})), "send");
    assert_eq!(k("replyToThread", true, json!({})), "send");
    assert_eq!(k("delete_entities", true, json!({})), permit::DELETE);
    assert_eq!(
        k("wipe", true, json!({"destructive_hint": true})),
        permit::DELETE
    );
    assert_eq!(k("create_order", true, json!({})), "spend");
    assert_eq!(k("frobnicate", true, json!({})), permit::OTHER);
    // nobody said that it only reads
    assert_eq!(kind_of(&json!({"name": "get_page"})), permit::OTHER);
    let schema = json!({"type": "object", "description": "x",
                        "properties": {"title": {"type": "string", "title": "T"}}});
    assert_eq!(
        slim(&schema),
        json!({"type": "object", "properties": {"title": {"type": "string"}}})
    );
}

// -- the computer's apps --------------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn files_and_apps_share_the_eight_places() {
    use super::super::{hands, Choice};
    let desk = hands::tests::desk();
    let (_person, apps) = desk.run(&[Choice::No]);
    let h = here();
    let mut b = h.toolbox(true, h.connectors(json!([])), Some(apps));
    b.pick("add milk to my list").unwrap();
    assert!(b.shown.contains(&"write_file".into()) && !b.shown.contains(&"press".into()));
    assert!(json!(b.specs())
        .to_string()
        .contains("apps on this computer"));
    run(&mut b, "find_tools", json!({"query": "work with an app"})).unwrap();
    assert!(b.shown.contains(&"look_at_app".into()) && b.shown.len() <= SHOWN);
    // about a file or a page: the apps do not take the others' places
    b.pick("open notes.txt and tell me what type of list it is")
        .unwrap();
    assert!(b.shown.contains(&"read_file".into()) && !b.shows_apps());
    let mut none = h.toolbox(false, h.connectors(json!([])), b.hands.clone());
    none.pick("open https://example.com").unwrap();
    assert_eq!(none.shown, ["read_page", "find_tools"]);
    none.pick("open Notes").unwrap();
    assert!(none.shows_apps());
    b.pick("look at the Notes app").unwrap();
    assert!(b.shown.contains(&"press".into()) && b.is_app("press") && !b.is_app("read_file"));
    let p = plan(&mut b, "look_at_app", json!({"app": "Notes"})).unwrap();
    assert_eq!(
        (p.kind.as_str(), p.target.as_deref()),
        (permit::USE_APP, Some("Notes"))
    );
    assert_eq!(b.may(&p), Ok(Some(false)));
    let p = plan(&mut b, "list_files", json!({})).unwrap();
    assert_eq!(b.may(&p), Ok(None));
    assert!(refused(&mut b, "look_at_app", json!({"app": "Terminal"})).contains("never used"));
}

#[test]
fn two_large_texts_with_nothing_in_common_are_compared_in_time() {
    let h = here();
    let mut x = 7u64;
    let mut lines = || -> String {
        let line = |_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            format!("{:08x}\n", x >> 40)
        };
        (0..22_000).map(line).collect()
    };
    h.write("big.txt", lines());
    let args = json!({"path": "big.txt", "content": lines()});
    let start = Instant::now();
    let p = plan(&mut h.files(), "write_file", args).unwrap();
    assert!(
        p.detail.starts_with("--- a/big.txt"),
        "{}",
        cut(&p.detail, 200)
    );
    // minutes without a limit
    assert!(start.elapsed() < Duration::from_secs(30));
}

/// `find ... | head` ends with exit 0 whether it found something or not.
#[test]
fn a_command_that_printed_nothing_says_what_that_means() {
    for (code, out) in [(0, ""), (0, "\n"), (1, ""), (0, "---\n===\n")] {
        let said = ran(code, out);
        assert!(
            said.starts_with(&format!("exit {code}\n{NO_OUTPUT}")),
            "{said}"
        );
        assert!(said.contains("nothing was found"), "{said}");
    }
    assert!(ran(2, "").contains("It failed"));
    assert_eq!(ran(0, "---\n0\n"), "exit 0\n---\n0\n");
}
